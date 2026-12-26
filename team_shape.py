"""Position-based playbook of one team over all clips of a match.

Based on positions only (more reliable than passes):
- shape in and out of possession (10 role positions relative to the centroid, line structure),
- height of the last line, length and width of the team, distances between the lines,
- occupied zones (3 thirds x 3 corridors).

Team across clips: within a clip, the team that stands further left on average is "left"
(as bench.lr_mapping). Together with the half this gives one id for the whole match:
A = left in half 1 / right in half 2, B = the other. Measured on valid: correct in 57 of 58 clips.

Coordinates are normalised per team: own goal at x = 0, attacking towards x = 105.
Possession per frame: team of the last ball touch (build_playbook.touches), "open" after HOLD s without a touch.

Visibility: the TV camera shows only part of the pitch (so does the GT). Length, width and height of the
last line count only on frames with at least MIN_VIS visible outfield players of the team.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

import build_playbook as bp

L, W = bp.L, bp.W
HOLD = 1.0       # s; on valid: 81.7 % correct possession (1.5 s: 80.1 %, 3 s: 76.3 %) with hardly less coverage
MIN_VIS = 8      # visible outfield players per team and frame for length / width / height
ZX = (0, 35, 70, 105)     # thirds
ZY = (0, 22.67, 45.33, 68)  # corridors
PHASES = ("mit_ball", "gegen_ball")
METRICS = ("hoehe", "laenge", "breite", "schwerpunkt_x")


def lr_mapping(df):
    m = df[(df.role == "player") & df.team.isin([0, 1])].groupby("team").x.mean()
    if len(m) < 2:
        return {0: 0, 1: 1}
    return {0: 0, 1: 1} if m[0] <= m[1] else {0: 1, 1: 0}


def team_key(half, lr):
    """A = left in half 1 and right in half 2."""
    return "A" if (half == 1) == (lr == 0) else "B"


def possession(d, frames, times):
    """lr team in possession per frame (-1 = open). d: smoothed tracks (bp.load) with lr teams in `team`."""
    step = float(np.median(np.diff(np.sort(d.t.unique())))) or 0.04
    tc = bp.touches(d, 2.5, min_frames=max(2, int(0.15 / step)), dt=step)
    own = pd.Series(-1, index=frames)
    if tc.empty:
        return own
    tc = tc.sort_values("t0")
    i = np.searchsorted(tc.t0.values, times, side="right") - 1
    ok = i >= 0
    ic = np.clip(i, 0, None)
    live = ok & (times - tc.t1.values[ic] <= HOLD)
    own[live] = tc.team.values[ic][live]
    return own


def clip_team_frames(d, half, clip):
    """Smoothed tracks of a clip (team = lr: 0 left, 1 right) -> outfield players per team, normalised,
    with columns frame, clip, key (A/B), phase (mit_ball = in possession / gegen_ball = out of possession /
    offen = open), x, y."""
    frames = np.sort(d.frame.unique())
    times = d.drop_duplicates("frame").set_index("frame").t.reindex(frames).values
    own = possession(d, frames, times)
    pl = d[(d.role == "player") & d.team.isin([0, 1])].copy()
    flip = pl.team == 1                      # the right team defends the right goal -> mirror
    pl.loc[flip, "x"] = L - pl.loc[flip, "x"]
    pl.loc[flip, "y"] = W - pl.loc[flip, "y"]
    o = pl.frame.map(own)
    pl["phase"] = np.where(o < 0, "offen", np.where(o == pl.team, "mit_ball", "gegen_ball"))
    pl["key"] = [team_key(half, t) for t in pl.team]
    pl["clip"] = clip
    pl["fid"] = clip + ":" + pl.frame.astype(str)
    return pl[["clip", "frame", "fid", "key", "phase", "track", "x", "y"]]


def frame_metrics(p):
    """Per frame and team: number of visible outfield players, height of the last line (deepest outfield player),
    length (x span), width (y span), centroid. Column names: hoehe = height, laenge = length, breite = width,
    schwerpunkt_x = centroid x."""
    g = p.groupby(["clip", "fid", "key", "phase"] + (["cam"] if "cam" in p.columns else []))
    m = g.agg(n=("x", "size"), hoehe=("x", "min"), xmax=("x", "max"), ymin=("y", "min"), ymax=("y", "max"),
              schwerpunkt_x=("x", "mean")).reset_index()
    m["laenge"] = m.xmax - m.hoehe
    m["breite"] = m.ymax - m.ymin
    return m.drop(columns=["xmax", "ymin", "ymax"])


def zones(p):
    """Share of player frames per zone (3 x 3), order: third (own -> opposition) x corridor."""
    zx = np.clip(np.digitize(p.x, ZX[1:-1]), 0, 2)
    zy = np.clip(np.digitize(p.y, ZY[1:-1]), 0, 2)
    h = np.bincount(zx * 3 + zy, minlength=9).astype(float)
    return h / max(h.sum(), 1)


N_LINES = 3   # defence, midfield, attack; the line structure from bp.formation (2-4-4, 3-3-2-2 ...) is too unstable
              # (valid: 1 of 12 equal to GT), hence a fixed number of lines for the distances


def lines(form, k=N_LINES):
    """Lines of the shape (mean x per line, from back to front): KMeans with k lines on the 10 roles."""
    if not form:
        return []
    r = np.array(form["roles"])
    km = KMeans(k, n_init=5, random_state=0).fit(r[:, :1])
    return sorted(float(c) for c in km.cluster_centers_.ravel())


def formation(p, min_visible=7):
    """bp.formation on normalised outfield players of one team and phase."""
    if p.empty:
        return None
    d = p.assign(team=0, role="player", frame=pd.factorize(p.fid)[0])
    return bp.formation(d, 0, d.frame.unique(), min_visible)


def role_distance(fa, fb):
    """Mean distance of the 10 roles after the best assignment (m)."""
    if not fa or not fb:
        return np.nan
    a, b = np.array(fa["roles"]), np.array(fb["roles"])
    C = np.linalg.norm(a[:, None] - b[None], axis=2)
    r, k = linear_sum_assignment(C)
    return float(C[r, k].mean())


def summarise(p, min_vis=MIN_VIS):
    """Playbook of one team (p: normalised outfield players of all clips of a match, one team)."""
    out = {}
    fm = frame_metrics(p)
    for ph in PHASES:
        q = p[p.phase == ph]
        f = fm[(fm.phase == ph) & (fm.n >= min_vis)]
        form = formation(q)
        out[ph] = dict(
            bilder=int(q.fid.nunique()), bilder_sichtbar=int(len(f)),
            **{m: (round(float(f[m].mean()), 2) if len(f) else None) for m in METRICS},
            formation=form["shape"] if form else None,
            rollen=form["roles"] if form else None,
            linien_x=[round(v, 2) for v in lines(form)],
            linienabstaende=[round(b - a, 2) for a, b in zip(lines(form)[:-1], lines(form)[1:])],
            zonen=[round(float(v), 4) for v in zones(q)])
    return out


CAM_NAMES = ("own third", "middle third", "opposition third")   # "camera in the ..."


def add_camera(p):
    """Column cam (0/1/2): the third (in the team's coordinates) that holds the centre of the visible outfield players
    of both teams. The TV camera follows the ball; height, centroid etc. depend strongly on which part of the pitch
    is in the picture (found in review). Comparisons only within the same third."""
    xa = np.where(p.key == "A", p.x, L - p.x)                    # all players in A's coordinates
    cen = pd.Series(xa, index=p.index).groupby(p.fid).transform("mean")
    own = np.where(p.key == "A", cen, L - cen)
    return p.assign(cam=np.clip((own // (L / 3)).astype(int), 0, 2))


def bootstrap_strata(p, n=1000, seed=0, min_vis=MIN_VIS, q=(5, 95), min_clips=3):
    """Like bootstrap, but per phase and camera third: {phase: {cam: {metric: [lo, hi] | None, "wert_<m>" (value),
    "bilder" (frames), "clips"}}}. Interval None if fewer than min_clips clips have frames in this stratum."""
    fm = frame_metrics(p)
    fm = fm[fm.n >= min_vis]
    rng = np.random.default_rng(seed)
    clips = np.array(sorted(p["clip"].unique()))
    idx = [rng.integers(0, len(clips), len(clips)) for _ in range(n)]
    res = {}
    for ph in PHASES:
        res[ph] = {}
        for cam in range(3):
            f = fm[(fm.phase == ph) & (fm.cam == cam)]
            c = f.groupby("clip").size().reindex(clips, fill_value=0).values
            r = dict(bilder=int(len(f)), clips=int((c > 0).sum()))
            S = f.groupby("clip")[list(METRICS)].sum().reindex(clips, fill_value=0).values
            for j, m in enumerate(METRICS):
                r["wert_" + m] = round(float(f[m].mean()), 2) if len(f) else None
                if r["clips"] < min_clips:
                    r[m] = None
                    continue
                d = np.array([S[i, j].sum() / c[i].sum() for i in idx if c[i].sum() > 0])
                r[m] = [round(float(np.percentile(d, q[0])), 2), round(float(np.percentile(d, q[1])), 2)]
            res[ph][cam] = r
    return res


def bootstrap(p, n=1000, seed=0, min_vis=MIN_VIS, q=(5, 95)):
    """90 % intervals of the frame metrics per phase, bootstrap over clips (frames of one clip are correlated)."""
    fm = frame_metrics(p)
    fm = fm[fm.n >= min_vis]
    rng = np.random.default_rng(seed)
    clips = np.array(sorted(p["clip"].unique()))
    res = {}
    for ph in PHASES:
        f = fm[fm.phase == ph]
        s = f.groupby("clip")[list(METRICS)].sum().reindex(clips, fill_value=0)
        c = f.groupby("clip").size().reindex(clips, fill_value=0).values
        S = s.values
        if c.sum() == 0:                       # no frames in this phase: no interval
            res[ph] = {m: None for m in METRICS}
            continue
        draws = []
        for _ in range(n):
            i = rng.integers(0, len(clips), len(clips))
            if c[i].sum() > 0:
                draws.append(S[i].sum(0) / c[i].sum())
        draws = np.array(draws)
        res[ph] = {m: [round(float(np.percentile(draws[:, j], q[0])), 2), round(float(np.percentile(draws[:, j], q[1])), 2)]
                   for j, m in enumerate(METRICS)}
    return res
