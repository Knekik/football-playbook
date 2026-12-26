"""Demo clips and their best 10-15 s excerpt.

    python dev/demo_excerpts.py            # writes data/demo/excerpts.csv and prints the table

Clip choice (fixed before rendering): valid clips of games 2 and 5, rank sum of
foot-point error median (low), team accuracy (high) and ball recall (high) from
results/per_clip_valid_897cfdb4d6.csv; the five best.

Excerpt: per processed frame, against GT (used only for the choice, never drawn):
  pos  = share of annotated people whose foot point the pipeline homography puts <= 1 m off (bench .homo.csv)
  team = share of matched players (<= 5 m) with the right team (left/right mapping of bench.lr_mapping)
  ball = 1 if the GT ball is within 5 m of the pipeline ball, 0 if the GT has a ball and the pipeline misses it
Score of a window = mean of the three; windows of 10, 12.5 and 15 s in steps of 0.5 s, no scene cut inside.
Highest score wins; within 0.01 the longer window.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402

KEY, SPLIT, FPS, STRIDE = "897cfdb4d6", "valid", 25, 2
ROOT = bench.ROOT


def choose_clips(n=5):
    d = pd.read_csv(ROOT / "results" / f"per_clip_{SPLIT}_{KEY}.csv")
    s = d[d.game.isin([2, 5])].copy()
    s["rank_sum"] = s.err_median.rank() + s.team_acc.rank(ascending=False) + s.recall_ball.rank(ascending=False)
    return s.sort_values("rank_sum").head(n)


def per_frame(clip):
    cdir = bench.CACHE / KEY / SPLIT
    pr = pd.read_csv(cdir / f"{clip}.csv")
    ho = pd.read_csv(cdir / f"{clip}.homo.csv")
    _, gt = bench.load_gt(ROOT / "data" / "gsr" / SPLIT / clip)
    mp = bench.lr_mapping(pr)
    pr = pr.assign(lr=pr.team.map(mp))
    pos = ho[ho.usable == 1].groupby("frame").err.apply(lambda e: float((e <= 1.0).mean()))
    rows = []
    for f in range(0, int(gt.frame.max()) + 1, STRIDE):
        g, p = gt[gt.frame == f], pr[pr.frame == f]
        gp, pp = g[(g.role == "player") & (g.team >= 0)], p[(p.role == "player") & p.lr.isin([0, 1])]
        team = np.nan
        if len(gp) and len(pp):
            D = np.hypot(gp.x.to_numpy()[:, None] - pp.x.to_numpy()[None], gp.y.to_numpy()[:, None] - pp.y.to_numpy()[None])
            r, k = linear_sum_assignment(np.where(D <= 5, D, 1e6))
            ok = D[r, k] <= 5
            if ok.any():
                team = float((gp.team.to_numpy()[r[ok]] == pp.lr.to_numpy()[k[ok]]).mean())
        gb, pb = g[g.role == "ball"], p[p.role == "ball"]
        ball = np.nan
        if len(gb):
            ball = float(len(pb) > 0 and np.hypot(gb.x.iloc[0] - pb.x.to_numpy(), gb.y.iloc[0] - pb.y.to_numpy()).min() <= 5)
        seg = int(p.segment.iloc[0]) if len(p) else -1
        rows.append(dict(frame=f, pos=pos.get(f, np.nan), team=team, ball=ball, segment=seg))
    return pd.DataFrame(rows)


def best_window(pf):
    best = None
    for length in (10.0, 12.5, 15.0):
        n = int(length * FPS / STRIDE)
        for s in range(0, len(pf) - n + 1, int(0.5 * FPS / STRIDE)):
            w = pf.iloc[s:s + n]
            segs = w.segment[w.segment >= 0]
            if segs.nunique() > 1:
                continue
            parts = [w.pos.mean(), w.team.mean(), w.ball.mean()]
            if any(np.isnan(parts)):
                continue
            sc = float(np.mean(parts))
            if best is None or sc > best[0] + 0.01 or (abs(sc - best[0]) <= 0.01 and length > best[2]):
                best = (sc, int(w.frame.iloc[0]), length, parts)
    sc, f0, length, parts = best
    return dict(start_s=f0 / FPS, end_s=f0 / FPS + length, length_s=length, score=round(sc, 3),
                pos_le_1m=round(parts[0], 3), team=round(parts[1], 3), ball=round(parts[2], 3))


def main():
    clips = choose_clips()
    out = []
    for r in clips.itertuples():
        w = best_window(per_frame(r.clip))
        out.append(dict(clip=r.clip, game=r.game, action=r.action, err_mean=r.err_mean, err_median=r.err_median, err_p90=r.err_p90,
                        recall_players=r.recall_players, team_acc=r.team_acc, recall_ball=r.recall_ball,
                        idsw_per_min=r.idsw_per_min, gs_hota=r.gs_hota, rank_sum=r.rank_sum, **w))
    df = pd.DataFrame(out)
    (ROOT / "data" / "demo").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "data" / "demo" / "excerpts.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
