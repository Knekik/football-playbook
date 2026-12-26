"""Pass network between zones and typical pass directions per team, with the error against GT (one attempt).

Passes by the same rule as bench.derive_passes (touches -> sequences, 0.5 m ball travel), but with the team.
Team A/B and mirroring as in team_shape: own goal at x = 0, attacking towards x = 105.

Metrics per team and match (JSON keys in brackets):
- forward / backward (vor / zurueck): share of passes gaining > 5 m / losing > 5 m
- length (laenge): mean pass length; long (lang): share > 25 m
- direction (richtung): distribution over 8 directions (45° sectors, 0 = forward)
- network (netz): pass network third -> third (3 x 3, own / middle / attacking third)

Stop rule, fixed before the measurement ("if the error is as large as the real differences, record it as a
negative result and stop"):
- per metric: ratio = mean |pipeline - GT| / mean |GT A - GT B| (over matches or match-teams)
- ratio >= 1: does not hold; 0.5 to 1: weak; < 0.5: holds
- if no metric holds, the attempt is a negative result; no clustering of plays.
In addition: noise of the GT itself (bootstrap over the GT passes), because the GT has only 20 to 40 passes per
team and match.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bench
import build_playbook as bp
import team_shape as ts

SCALARS = ("vor", "zurueck", "laenge", "lang")
DISTS = ("richtung", "netz")
LABEL = {"vor": "Share forward (> 5 m)", "zurueck": "Share backward (> 5 m)", "laenge": "Mean length (m)",
         "lang": "Share long (> 25 m)", "richtung": "Direction distribution (8 sectors)", "netz": "Pass network third -> third"}
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"


def loaded(df):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", dir=bench.CACHE, delete=False) as fh:
        df.to_csv(fh.name, index=False)
    try:
        return bp.load(fh.name, 0)
    finally:
        os.unlink(fh.name)


def team_passes(d, min_travel):
    """Passes of both lr teams of a clip (rule as bench.derive_passes), column lr."""
    if d.empty or not (d.role == "ball").any():
        return pd.DataFrame()
    step = float(np.median(np.diff(np.sort(d.t.unique())))) or 0.04
    tc = bp.touches(d, 2.5, min_frames=max(2, int(0.15 / step)), dt=step)
    if tc.empty:
        return pd.DataFrame()
    tc = tc.sort_values(["segment", "t0"]).reset_index(drop=True)
    out = []
    for team in (0, 1):
        p = bp.sequences(tc, team, max_gap=6.0, min_passes=2, window=3, min_travel=min_travel)[1]
        if len(p):
            out.append(p.assign(lr=team))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def collect(split, key):
    rows = []
    for c in bench.ordered_clips(bench.ROOT / "data" / "gsr" / split):
        tr = bench.CACHE / key / split / f"{c.name}.csv"
        if not tr.exists():
            continue
        info, gt = bench.load_gt(c)
        half = int(str(info["game_time_start"]).split("-")[0])
        pr = pd.read_csv(tr)
        pr["team"] = pr.team.map(ts.lr_mapping(pr)).fillna(-1).astype(int)
        for src, d, mt in (("pipeline", loaded(pr), bp.MIN_TRAVEL),
                           ("gt", loaded(gt.drop(columns=["jersey", "u", "v"])), bench.GT_MIN_TRAVEL)):
            p = team_passes(d, mt)
            if p.empty:
                continue
            fl = p.lr == 1
            for col, size in (("x0", ts.L), ("x1", ts.L), ("y0", ts.W), ("y1", ts.W)):
                p.loc[fl, col] = size - p.loc[fl, col]
            p["key"] = [ts.team_key(half, t) for t in p.lr]
            p["src"], p["clip"], p["spiel"] = src, c.name, str(info["game_id"])
            rows.append(p[["spiel", "clip", "src", "key", "t", "x0", "y0", "x1", "y1"]])
        print(c.name, "ok", flush=True)
    return pd.concat(rows, ignore_index=True)


def feats(p):
    dx, dy = (p.x1 - p.x0).values, (p.y1 - p.y0).values
    n = len(p)
    if n == 0:
        return None
    ln = np.hypot(dx, dy)
    sec = ((np.degrees(np.arctan2(dy, dx)) % 360 + 22.5) // 45).astype(int) % 8
    t0 = np.clip((p.x0.values // (ts.L / 3)).astype(int), 0, 2)
    t1 = np.clip((p.x1.values // (ts.L / 3)).astype(int), 0, 2)
    return dict(n=n, vor=float((dx > 5).mean()), zurueck=float((dx < -5).mean()), laenge=float(ln.mean()),
                lang=float((ln > 25).mean()), richtung=np.bincount(sec, minlength=8) / n,
                netz=np.bincount(t0 * 3 + t1, minlength=9) / n)


def tv(a, b):
    return float(0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum())


def boot(p, n=1000, seed=0):
    """90 % intervals of the metrics, bootstrap over clips, and spread (sd) over passes (sampling noise)."""
    rng = np.random.default_rng(seed)
    clips = p["clip"].unique()
    by = {c: g for c, g in p.groupby("clip")}
    draws = []
    for _ in range(n):
        q = pd.concat([by[c] for c in rng.choice(clips, len(clips))])
        draws.append([feats(q)[m] for m in SCALARS])
    d = np.array(draws)
    ci = {m: [round(float(np.percentile(d[:, j], 5)), 3), round(float(np.percentile(d[:, j], 95)), 3)]
          for j, m in enumerate(SCALARS)}
    sd = {}
    for m in SCALARS + DISTS:
        f0 = feats(p)[m]
        v = [feats(p.iloc[rng.integers(0, len(p), len(p))])[m] for _ in range(300)]
        sd[m] = round(float(np.std(v)) if m in SCALARS else float(np.mean([tv(x, f0) for x in v])), 3)
    return ci, sd


def evaluate(P, n_boot):
    res = {}
    for g in sorted(P.spiel.unique()):
        res[g] = {}
        for k in ("A", "B"):
            r = {}
            for src in ("pipeline", "gt"):
                q = P[(P.spiel == g) & (P.key == k) & (P.src == src)]
                f = feats(q)
                ci, sd = boot(q, n_boot)
                r[src] = dict(n=f["n"], **{m: round(f[m], 3) for m in SCALARS},
                              **{m: [round(float(v), 3) for v in f[m]] for m in DISTS}, ci=ci, rauschen=sd)
            r["fehler"] = {**{m: round(r["pipeline"][m] - r["gt"][m], 3) for m in SCALARS},
                           **{m: round(tv(r["pipeline"][m], r["gt"][m]), 3) for m in DISTS}}
            res[g][k] = r
        res[g]["unterschied_gt"] = {**{m: round(res[g]["A"]["gt"][m] - res[g]["B"]["gt"][m], 3) for m in SCALARS},
                                    **{m: round(tv(res[g]["A"]["gt"][m], res[g]["B"]["gt"][m]), 3) for m in DISTS}}
    return res


def verdict(res):
    out = {}
    for m in SCALARS + DISTS:
        err = np.mean([abs(res[g][k]["fehler"][m]) for g in res for k in ("A", "B")])
        dif = np.mean([abs(res[g]["unterschied_gt"][m]) for g in res])
        noise = np.mean([res[g][k]["gt"]["rauschen"][m] for g in res for k in ("A", "B")])
        ratio = err / dif if dif > 0 else np.inf
        out[m] = dict(fehler=round(float(err), 3), unterschied_gt=round(float(dif), 3), rauschen_gt=round(float(noise), 3),
                      verhaeltnis=round(float(ratio), 2), unterschied_ueber_rauschen=bool(dif > noise),
                      urteil="holds" if ratio < 0.5 else ("weak" if ratio < 1 else "does not hold"))
    return out


def statements(res, src):
    out = []
    for g in res:
        for m in SCALARS:
            a, b = res[g]["A"][src]["ci"][m], res[g]["B"][src]["ci"][m]
            if a[0] > b[1] or b[0] > a[1]:
                hi = "A" if a[0] > b[1] else "B"
                out.append(dict(key=f"{g}|{m}|{hi}", text=f"Game {g}: {LABEL[m]} larger for team {hi} "
                                f"({res[g][hi][src][m]:.2f} vs {res[g]['B' if hi == 'A' else 'A'][src][m]:.2f})"))
    return out


def fig_ratio(v, path):
    ms = list(v)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(ms))
    ax.scatter([v[m]["verhaeltnis"] for m in ms], y, s=60, color=BLUE, zorder=3)
    for yi, m in zip(y, ms):
        ax.text(v[m]["verhaeltnis"] + 0.05, yi, f"{v[m]['verhaeltnis']:.2f}  ({v[m]['urteil']})", va="center",
                fontsize=8, color=INK)
    ax.axvline(1, color=INK2, lw=1, ls="--"); ax.axvline(0.5, color=GRID, lw=1, ls="--")
    ax.set_yticks(y, [LABEL[m] for m in ms], fontsize=8, color=INK); ax.invert_yaxis()
    ax.set_xlabel("error pipeline vs GT / difference between the teams in the GT", fontsize=8, color=INK2)
    ax.set_xlim(0, max(2.0, max(v[m]["verhaeltnis"] for m in ms) + 0.6))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.suptitle("Passes per team: error relative to the real differences between the teams\n"
                 "1 or more: does not hold, 0.5 to 1: weak, below 0.5: holds (rule fixed before the measurement)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--key", default="897cfdb4d6")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--figs", default="docs/figures/playbook")
    a = ap.parse_args()
    cp = bench.CACHE / "team_shape" / f"passes_{a.split}_{a.key}.csv"
    if cp.exists():
        P = pd.read_csv(cp, dtype={"spiel": str})
    else:
        P = collect(a.split, a.key)
        cp.parent.mkdir(parents=True, exist_ok=True)
        P.to_csv(cp, index=False)
    res = evaluate(P, a.boot)
    v = verdict(res)
    sp, sg = statements(res, "pipeline"), statements(res, "gt")
    kg = {s["key"] for s in sg}
    for s in sp:
        s["gt_bestaetigt"] = s["key"] in kg
    out = dict(split=a.split, key=a.key, spiele=res, urteil=v, aussagen=dict(pipeline=sp, gt=sg))
    jp = Path("results") / f"pass_network_{a.split}_{a.key}.json"
    jp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    Path(a.figs).mkdir(parents=True, exist_ok=True)
    fig_ratio(v, Path(a.figs) / "pass_error_ratio.png")
    print(P.groupby(["spiel", "key", "src"]).size().unstack().to_string())
    print(f"\n{'Metric':34s}  Error  Difference GT     Noise GT       Ratio  Verdict      Difference > noise")
    for m, r in v.items():
        print(f"{LABEL[m]:34s} {r['fehler']:6.3f}  {r['unterschied_gt']:14.3f}  {r['rauschen_gt']:11.3f}  "
              f"{r['verhaeltnis']:10.2f}  {r['urteil']:12s} {'yes' if r['unterschied_ueber_rauschen'] else 'no'}")
    print(f"\nPipeline statements {len(sp)} (also made on GT {sum(s['gt_bestaetigt'] for s in sp)}), GT {len(sg)}")
    for s in sp:
        print("  ", "OK " if s["gt_bestaetigt"] else "-- ", s["text"])
    for s in sg:
        print("   GT:", s["text"])
    print("->", jp)


if __name__ == "__main__":
    main()
