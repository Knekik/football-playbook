"""Stage 2: tracks.csv -> playbook (recurring plays, formations, pass network, corners).

    python build_playbook.py --tracks tracks.csv --team 0 --out playbook/

Input columns: frame, t, segment, track, role, team, x, y   (pitch metres, 105 x 68)
All output coordinates are normalised so the analysed team attacks left -> right.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans

L, W = 105.0, 68.0


# ---------------------------------------------------------------- preparation
def load(path, halftime):
    df = pd.read_csv(path)
    df["period"] = (df.t >= halftime).astype(int) if halftime else 0
    df = df.sort_values(["segment", "track", "frame"])
    # light smoothing against detection / homography jitter
    df[["x", "y"]] = df.groupby(["segment", "track"])[["x", "y"]].transform(
        lambda s: s.rolling(5, center=True, min_periods=1).median())
    return df


def attack_signs(df, team):
    """+1 if `team` attacks towards x = 105 in that period.

    A team's shape sits, on average, closer to its own goal than the opponent's shape does.
    """
    cx = df[df.team.isin([0, 1]) & (df.role == "player")].groupby(["period", "frame", "team"]).x.mean().unstack()
    diff = (cx[team] - cx[1 - team]).groupby("period").mean()
    return {p: (1 if d < 0 else -1) for p, d in diff.items()}


def normalise(df, signs):
    flip = df.period.map(signs).fillna(1) < 0
    df.loc[flip, "x"] = L - df.loc[flip, "x"]
    df.loc[flip, "y"] = W - df.loc[flip, "y"]
    return df


# ---------------------------------------------------------- possession events
def touches(df, radius, min_frames, dt):
    """Runs of frames in which the same player is the one closest to the ball."""
    out = []
    ball = df[df.role == "ball"].drop_duplicates("frame").set_index("frame")
    pl = df[df.team.isin([0, 1])]
    for seg, g in pl.groupby("segment"):
        b = ball[ball.segment == seg]
        if len(b) < 2:
            continue
        frames = np.sort(g.frame.unique())
        # fill short ball dropouts (detector misses the ball often), max 1 s
        b = b[["x", "y", "t"]].reindex(frames).interpolate(limit=int(1 / dt), limit_area="inside")
        m = g.merge(b.rename(columns={"x": "bx", "y": "by"})[["bx", "by"]], left_on="frame", right_index=True)
        m["d"] = np.hypot(m.x - m.bx, m.y - m.by)
        m = m.dropna(subset=["d"])  # frames in which the ball is missing for longer than the fill limit
        if m.empty:
            continue
        near = m.loc[m.groupby("frame").d.idxmin()]
        near = near[near.d <= radius].sort_values("frame")
        if near.empty:
            continue
        # ball velocity, to tell a real touch (ball changes course) from a pass flying past someone
        bt = b.dropna()
        vel = pd.DataFrame({"vx": np.gradient(bt.x, bt.t), "vy": np.gradient(bt.y, bt.t)}, index=bt.index) if len(bt) > 2 else None
        run = (near.track != near.track.shift()).cumsum()
        for _, r in near.groupby(run):
            f0, f1 = int(r.frame.iloc[0]), int(r.frame.iloc[-1])
            held = r.t.iloc[-1] - r.t.iloc[0]
            kink = 0.0
            if vel is not None:
                before, after = vel.loc[:f0].iloc[-4:-1], vel.loc[f1:].iloc[1:4]
                if len(before) and len(after):
                    kink = float(np.hypot(*(after.mean() - before.mean())))
            if len(r) >= min_frames and (held >= 0.4 or kink >= 4.0):
                out.append(dict(segment=seg, track=r.track.iloc[0], team=int(r.team.iloc[0]),
                                t0=r.t.iloc[0], t1=r.t.iloc[-1], f0=f0, f1=f1,
                                x0=r.bx.iloc[0], y0=r.by.iloc[0], x1=r.bx.iloc[-1], y1=r.by.iloc[-1]))
    return pd.DataFrame(out)


MIN_TRAVEL = 0.5   # m; same rule as the pass GT in bench.py (spot check on 10 valid clips, see docs/report.md)


def sequences(tc, team, max_gap, min_passes, window, min_travel=MIN_TRAVEL):
    """Possession chains of `team`, cut into runs of `window` passes (ball path touch to touch).

    min_travel: a change of the nearest player while the ball moves less than this (m) between the two touches is
    not a pass (ball standing still, scrambles); the possession simply continues."""
    seqs, passes, cur = [], [], []

    def close():
        n = len(cur) - 1  # passes in this possession
        if n < min_passes:
            return
        pts = np.array([(c["x0"], c["y0"]) for c in cur])
        w = n if not window or n < window else window
        for j in range(n - w + 1):  # every run of `w` consecutive passes is a candidate play
            seqs.append(dict(t0=cur[j]["t0"], t1=cur[j + w]["t1"], n_passes=w, path=pts[j:j + w + 1]))

    prev = None
    for c in tc.to_dict("records"):
        linked = prev is not None and c["segment"] == prev["segment"] and c["t0"] - prev["t1"] <= max_gap
        if c["team"] == team and linked and prev["team"] == team:
            moved = np.hypot(c["x0"] - prev["x1"], c["y0"] - prev["y1"]) >= min_travel
            if c["track"] != prev["track"] and moved:
                passes.append(dict(t=prev["t1"], f_from=prev["f1"], f_to=c["f0"], a=prev["track"], b=c["track"],
                                   x0=prev["x1"], y0=prev["y1"], x1=c["x0"], y1=c["y0"]))
                cur.append(c)
            else:
                cur[-1] = {**cur[-1], "t1": c["t1"], "x1": c["x1"], "y1": c["y1"]}
        else:
            close()
            cur = [c] if c["team"] == team else []
        prev = c
    close()
    return seqs, pd.DataFrame(passes)


# ------------------------------------------------------------ recurring plays
def resample(path, k=8):
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return np.repeat(path[:1], k, axis=0)
    u = np.linspace(0, s[-1], k)
    return np.c_[np.interp(u, s, path[:, 0]), np.interp(u, s, path[:, 1])]


def cluster_plays(seqs, tol, min_support):
    """Group possessions whose ball paths stay within ~`tol` metres of each other."""
    if len(seqs) < 2:
        return []
    R = np.array([resample(s["path"]) for s in seqs])
    X = R.reshape(len(R), -1) / np.sqrt(R.shape[1])  # euclid distance == RMS point distance (m)
    lab = AgglomerativeClustering(None, distance_threshold=tol, linkage="average").fit_predict(X)
    plays = []
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        if len(idx) < min_support:
            continue
        end = R[idx, -1]
        plays.append(dict(
            count=int(len(idx)), share=round(len(idx) / len(seqs), 3),
            mean_path=R[idx].mean(0).round(1).tolist(), member_paths=R[idx].round(1).tolist(),
            avg_passes=round(float(np.mean([seqs[i]["n_passes"] for i in idx])), 1),
            reaches_final_third=round(float((end[:, 0] > 70).mean()), 2),
            reaches_box=round(float(((end[:, 0] > L - 16.5) & (np.abs(end[:, 1] - W / 2) < 20.16)).mean()), 2),
            clips_sec=[[round(seqs[i]["t0"], 1), round(seqs[i]["t1"], 1)] for i in idx]))
    return sorted(plays, key=lambda p: -p["count"])


# ----------------------------------------------------------------- formations
def formation(df, team, frames, min_visible):
    """Average shape relative to the team centroid -> 10 role positions -> lines."""
    g = df[(df.team == team) & (df.role == "player") & df.frame.isin(frames)]
    g = g[g.groupby("frame").x.transform("size") >= min_visible]
    if g.frame.nunique() < 30:
        return None
    rel = g[["x", "y"]] - g.groupby("frame")[["x", "y"]].transform("mean")
    roles = KMeans(10, n_init=5, random_state=0).fit(rel).cluster_centers_
    # iterative role assignment: one player per role per frame, then re-average
    for _ in range(3):
        acc, n = np.zeros_like(roles), np.zeros(10)
        for _, fr in rel.groupby(g.frame):
            p = fr.to_numpy()
            r, c = linear_sum_assignment(np.linalg.norm(p[:, None] - roles[None], axis=2))
            acc[c] += p[r]
            n[c] += 1
        roles = np.where(n[:, None] > 0, acc / np.maximum(n, 1)[:, None], roles)
    # split into lines along the attacking axis; pick 3 or 4 lines by compactness
    best = None
    for k in (3, 4):
        km = KMeans(k, n_init=5, random_state=0).fit(roles[:, :1])
        score = km.inertia_ + 12.0 * k  # penalty against over-splitting
        if best is None or score < best[0]:
            best = (score, km)
    km = best[1]
    order = np.argsort(km.cluster_centers_.ravel())
    shape = "-".join(str(int((km.labels_ == o).sum())) for o in order)
    return dict(shape=shape, roles=roles.round(1).tolist(), frames_used=int(g.frame.nunique()))


def pass_network(df, passes, team, roles):
    """Passes between roles (track ids break at every camera cut, roles do not)."""
    roles = np.array(roles)
    M = np.zeros((10, 10), int)
    pl = df[(df.team == team) & (df.role == "player")].set_index(["frame", "track"]).sort_index()
    cent = pl.groupby("frame")[["x", "y"]].mean()

    def role_of(frame, track):
        if (frame, track) not in pl.index:
            return None
        p = pl.loc[(frame, track), ["x", "y"]].to_numpy(float).reshape(-1, 2)[0] - cent.loc[frame].to_numpy()
        return int(np.linalg.norm(roles - p, axis=1).argmin())

    for p in passes.itertuples():
        a, b = role_of(p.f_from, p.a), role_of(p.f_to, p.b)
        if a is not None and b is not None and a != b:
            M[a, b] += 1
    return M


# -------------------------------------------------------------------- corners
def corners(df, tc, team, dt):
    """Restart from a corner arc: where does the first delivery go?"""
    zones = []
    ball = df[df.role == "ball"].drop_duplicates("frame").sort_values("frame")
    at_corner = ball[(ball.x > L - 3) & ((ball.y < 3) | (ball.y > W - 3))]
    if at_corner.empty or tc.empty:
        return zones
    grp = (at_corner.t.diff() > 10).cumsum()  # separate corners: >10 s apart
    for _, c in at_corner.groupby(grp):
        nxt = tc[(tc.t0 > c.t.iloc[-1]) & (tc.t0 < c.t.iloc[-1] + 8) & (tc.segment == c.segment.iloc[-1])]
        nxt = nxt[np.hypot(nxt.x0 - c.x.iloc[-1], nxt.y0 - c.y.iloc[-1]) > 4]
        if nxt.empty:
            continue
        x, y = nxt.x0.iloc[0], nxt.y0.iloc[0]
        if c.y.iloc[-1] > W / 2:
            y = W - y  # mirror so every corner is taken from y = 0
        if np.hypot(x - L, y) < 18:
            z = "short"
        elif x < L - 16.5:
            z = "edge of box"
        elif y < W / 2 - 3:
            z = "near post"
        elif y > W / 2 + 3:
            z = "far post"
        else:
            z = "central"
        zones.append(dict(t=round(float(c.t.iloc[-1]), 1), zone=z, first_contact_team=int(nxt.team.iloc[0]),
                          x=round(float(x), 1), y=round(float(y), 1)))
    return zones


# ------------------------------------------------------------------- drawing
def draw_pitch(ax, x0=0.0, y0=0.0, s=1.0, lw=1.0):
    c = "#9aa3ad"
    def line(xs, ys):
        ax.plot(x0 + s * np.array(xs), y0 + s * np.array(ys), color=c, lw=lw, zorder=1)
    line([0, L, L, 0, 0], [0, 0, W, W, 0]); line([L / 2, L / 2], [0, W])
    for gx, d in ((0, 1), (L, -1)):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            line([gx, gx + d * depth, gx + d * depth, gx], [W / 2 - half, W / 2 - half, W / 2 + half, W / 2 + half])
    th = np.linspace(0, 2 * np.pi, 60)
    line(L / 2 + 9.15 * np.cos(th), W / 2 + 9.15 * np.sin(th))
    ax.set_aspect("equal"); ax.axis("off")
    if not ax.yaxis_inverted():
        ax.invert_yaxis()  # same orientation as the TV picture


def plot_plays(plays, path, top=6):
    n = min(top, len(plays))
    if n == 0:
        return
    cols = min(3, n); rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.7 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, p in enumerate(plays[:n]):
        ax = axes.ravel()[i]
        draw_pitch(ax)
        for m in p["member_paths"]:
            m = np.array(m); ax.plot(m[:, 0], m[:, 1], color="#4c78a8", alpha=.25, lw=1, zorder=2)
        m = np.array(p["mean_path"])
        ax.plot(m[:, 0], m[:, 1], color="#d1495b", lw=2.5, zorder=3)
        ax.annotate("", m[-1], m[-2], arrowprops=dict(arrowstyle="-|>", color="#d1495b", lw=2.5), zorder=4)
        ax.scatter(*m[0], color="#d1495b", s=30, zorder=4)
        ax.set_title(f"Play {i + 1}: {p['count']}x ({p['share']:.0%}) | {p['avg_passes']} passes | "
                     f"box {p['reaches_box']:.0%}", fontsize=10)
    fig.suptitle("Recurring plays (attack left to right)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_shape(forms, net, path):
    items = [(k, v) for k, v in forms.items() if v]
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(5.5 * len(items), 4.2), squeeze=False)
    for ax, (name, fm) in zip(axes[0], items):
        draw_pitch(ax)
        r = np.array(fm["roles"]) + [L / 2, W / 2]
        if name == "in_possession" and net is not None and net.max() > 0:
            for a in range(10):
                for b in range(10):
                    if net[a, b] >= max(2, 0.25 * net.max()):
                        ax.plot(*zip(r[a], r[b]), color="#4c78a8", lw=0.6 + 4 * net[a, b] / net.max(), alpha=.6, zorder=2)
        ax.scatter(r[:, 0], r[:, 1], s=220, color="#d1495b", edgecolor="white", zorder=3)
        for i, (x, y) in enumerate(r):
            ax.text(x, y, str(i), color="white", ha="center", va="center", fontsize=8, zorder=4)
        ax.set_title(f"{name.replace('_', ' ')}: {fm['shape']}", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--team", type=int, default=0, choices=[0, 1])
    ap.add_argument("--out", default="playbook")
    ap.add_argument("--halftime-sec", type=float, default=0, help="video time of the 2nd-half kick-off (teams switch ends)")
    ap.add_argument("--radius", type=float, default=2.5, help="max player-ball distance for possession (m)")
    ap.add_argument("--tol", type=float, default=11.0, help="how different two ball paths may be within one play (m)")
    ap.add_argument("--min-support", type=int, default=3, help="a play must occur at least this often")
    ap.add_argument("--min-passes", type=int, default=2)
    ap.add_argument("--min-travel", type=float, default=MIN_TRAVEL, help="ball travel between two touches needed for a pass (m)")
    ap.add_argument("--window", type=int, default=3, help="passes per play; 0 = compare whole possessions")
    ap.add_argument("--min-visible", type=int, default=7, help="outfield players in frame needed for formation")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = load(a.tracks, a.halftime_sec)
    frames = np.sort(df.frame.unique())
    dt = float(np.median(np.diff(df.drop_duplicates("frame").sort_values("frame").t))) or 0.04
    df = normalise(df, attack_signs(df, a.team))

    tc = touches(df, a.radius, min_frames=max(2, int(0.15 / dt)), dt=dt)
    if tc.empty:
        raise SystemExit("No ball possession found - check ball detection and the homography.")
    tc = tc.sort_values(["segment", "t0"]).reset_index(drop=True)
    seqs, passes = sequences(tc, a.team, max_gap=6.0, min_passes=a.min_passes, window=a.window, min_travel=a.min_travel)
    plays = cluster_plays(seqs, a.tol, a.min_support)

    # frames in / out of possession: owner of the latest touch
    owner = pd.Series(np.nan, index=frames)
    for c in tc.itertuples():
        owner.loc[c.f0:c.f1] = c.team
    owner = owner.ffill(limit=int(3 / dt))
    forms = dict(in_possession=formation(df, a.team, owner.index[owner == a.team], a.min_visible),
                 out_of_possession=formation(df, a.team, owner.index[owner == 1 - a.team], a.min_visible))
    net = pass_network(df, passes, a.team, forms["in_possession"]["roles"]) if forms["in_possession"] and len(passes) else None
    crn = corners(df, tc, a.team, dt)

    plot_plays(plays, out / "plays.png")
    plot_shape(forms, net, out / "shape.png")
    covered = sum(p["count"] for p in plays)
    result = dict(
        team=a.team, minutes_of_usable_footage=round(len(frames) * dt / 60, 1),
        pass_sequences_analysed=len(seqs), passes=int(len(passes)),
        sequences_in_a_recurring_play=covered,
        formations={k: (v and {"shape": v["shape"], "frames_used": v["frames_used"], "roles": v["roles"]}) for k, v in forms.items()},
        pass_network=net.tolist() if net is not None else None,
        corners=dict(count=len(crn), by_zone=pd.Series([c["zone"] for c in crn]).value_counts().to_dict() if crn else {}, events=crn),
        plays=[{k: v for k, v in p.items() if k != "member_paths"} for p in plays])
    (out / "playbook.json").write_text(json.dumps(result, indent=1))

    print(f"{result['minutes_of_usable_footage']} min usable footage | {len(seqs)} pass sequences | {len(passes)} passes")
    for k, v in forms.items():
        print(f"  {k}: {v['shape'] if v else 'not enough frames'}")
    print(f"  {len(plays)} recurring plays covering {covered}/{len(seqs)} sequences")
    for i, p in enumerate(plays[:6], 1):
        print(f"   play {i}: {p['count']}x, {p['avg_passes']} passes, box {p['reaches_box']:.0%}, first clip at {p['clips_sec'][0][0]}s")
    print(f"  corners: {result['corners']['by_zone']}")
    print(f"-> {out}/playbook.json, plays.png, shape.png")


if __name__ == "__main__":
    main()
