"""Position-based playbook per match and team, pipeline against GT (cached tracks).

    python eval_team_shape.py --split valid --key 897cfdb4d6 [--min-vis 8] [--boot 1000]

Writes results/team_shape_<split>_<key>.json (playbook + error per metric) and figures to
docs/figures/playbook/. Every metric is computed twice: on the pipeline tracks and on the
GSR positions. The difference is the error reported next to each statement.
JSON keys are German abbreviations: hoehe = height of the last line, laenge = length, breite = width,
schwerpunkt_x = centroid x, mit_ball / gegen_ball = in / out of possession, fehler = error, spiele = matches.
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

BLUE, ORANGE = "#257de0", "#f47230"      # pipeline, GT
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
LABEL = {"hoehe": "Height of last line (m from own goal)", "laenge": "Length (m)", "breite": "Width (m)",
         "schwerpunkt_x": "Centroid (m from own goal)"}
PH_NAME = {"mit_ball": "in possession", "gegen_ball": "out of possession"}


def loaded(df):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", dir=bench.CACHE, delete=False) as fh:
        df.to_csv(fh.name, index=False)
    try:
        return bp.load(fh.name, 0)
    finally:
        os.unlink(fh.name)


def collect(split, key):
    """-> dict game -> {"pr": frames, "gt": frames}; only clips with a cache."""
    out = {}
    for c in bench.ordered_clips(bench.ROOT / "data" / "gsr" / split):
        tr = bench.CACHE / key / split / f"{c.name}.csv"
        if not tr.exists():
            continue
        info, gt = bench.load_gt(c)
        half = int(str(info["game_time_start"]).split("-")[0])
        pr = pd.read_csv(tr)
        pr["team"] = pr.team.map(ts.lr_mapping(pr)).fillna(-1).astype(int)
        g = gt.drop(columns=["jersey", "u", "v"])
        g = g[g.frame % 2 == 0]                       # same frames as the pipeline (stride 2)
        o = out.setdefault(str(info["game_id"]), {"pr": [], "gt": []})
        o["pr"].append(ts.clip_team_frames(loaded(pr), half, c.name))
        o["gt"].append(ts.clip_team_frames(loaded(g), half, c.name))
        print(c.name, "ok", flush=True)
    return {g: {k: pd.concat(v, ignore_index=True) for k, v in d.items()} for g, d in out.items()}


def zone_tv(a, b):
    return round(0.5 * float(np.abs(np.array(a) - np.array(b)).sum()), 3)


def compare(sp, sg):
    """Error pipeline against GT per phase."""
    err = {}
    for ph in ts.PHASES:
        a, b = sp[ph], sg[ph]
        e = {m: (round(a[m] - b[m], 2) if a[m] is not None and b[m] is not None else None) for m in ts.METRICS}
        fa = {"roles": a["rollen"], "shape": a["formation"]} if a["rollen"] else None
        fb = {"roles": b["rollen"], "shape": b["formation"]} if b["rollen"] else None
        e["rollenabstand_m"] = round(ts.role_distance(fa, fb), 2) if fa and fb else None
        e["gleiche_linienform"] = (a["formation"] == b["formation"]) if fa and fb else None
        e["zonen_tv"] = zone_tv(a["zonen"], b["zonen"])
        la, lb = a["linienabstaende"], b["linienabstaende"]
        e["linienabstaende"] = [round(x - y, 2) for x, y in zip(la, lb)] if len(la) == len(lb) else None
        err[ph] = e
    return err


def _sep(a, b):
    return a is not None and b is not None and (a[0] > b[1] or b[0] > a[1])


def statements(res, ci="schichten", src="pipeline"):
    """Statements only within the same camera third (otherwise one measures where the camera was)
    and only if the 90 % intervals do not overlap. ci = "schichten" (pipeline strata) or "schichten_gt"."""
    out = []
    for g, r in res.items():
        for m in ts.METRICS:
            for ph in ts.PHASES:
                for cam in range(3):
                    A, B = r["A"][ci][ph][cam], r["B"][ci][ph][cam]
                    if _sep(A[m], B[m]):
                        hi = "A" if A[m][0] > B[m][1] else "B"
                        H, Lo = (A, B) if hi == "A" else (B, A)
                        out.append(dict(key=f"{g}|AB|{ph}|{cam}|{m}|{hi}", spiel=g, metrik=m, text=(
                            f"Game {g}, {PH_NAME[ph]}, camera in the {ts.CAM_NAMES[cam]}: {LABEL[m]} larger for team {hi} "
                            f"({H['wert_' + m]:.1f} vs {Lo['wert_' + m]:.1f} m)")))
            for k in ("A", "B"):
                for cam in range(3):
                    M, G = r[k][ci]["mit_ball"][cam], r[k][ci]["gegen_ball"][cam]
                    if _sep(M[m], G[m]):
                        big = "mit_ball" if M[m][0] > G[m][1] else "gegen_ball"
                        out.append(dict(key=f"{g}|{k}|phase|{cam}|{m}|{big}", spiel=g, metrik=m, text=(
                            f"Game {g}, team {k}, camera in the {ts.CAM_NAMES[cam]}: {LABEL[m]} larger {PH_NAME[big]} "
                            f"({M['wert_' + m]:.1f} in vs {G['wert_' + m]:.1f} m out of possession)")))
    return out


def check_statements(res):
    """Pipeline statements against the statements the same rule makes on the GT."""
    sp, sg = statements(res), statements(res, "schichten_gt", "gt")
    kg = {s["key"] for s in sg}
    kp = {s["key"] for s in sp}
    other = {"A": "B", "B": "A", "mit_ball": "gegen_ball", "gegen_ball": "mit_ball"}
    for s in sp:
        parts = s["key"].split("|")
        g, kind, ph, cam, m, hi = parts
        s["gt_bestaetigt"] = s["key"] in kg
        s["gt_gegenteil"] = "|".join(parts[:-1] + [other[hi]]) in kg
        T = res[g]
        cam = int(cam)
        if kind == "AB":
            a, b = T[hi]["schichten_gt"][ph][cam]["wert_" + m], T[other[hi]]["schichten_gt"][ph][cam]["wert_" + m]
        else:
            a, b = T[kind]["schichten_gt"][hi][cam]["wert_" + m], T[kind]["schichten_gt"][other[hi]][cam]["wert_" + m]
        s["gt_gleiche_richtung"] = bool(a is not None and b is not None and a > b)
    return dict(pipeline=sp, nur_gt=[s for s in sg if s["key"] not in kp],
                bestaetigt=sum(s["gt_bestaetigt"] for s in sp),
                gleiche_richtung=sum(s["gt_gleiche_richtung"] for s in sp),
                falsch=sum(s["gt_gegenteil"] for s in sp),
                n_pipeline=len(sp), n_gt=len(sg), tests=len(res) * len(ts.METRICS) * 3 * (len(ts.PHASES) + 2))


# ------------------------------------------------------------------- figures
def pitch(ax):
    ax.set_facecolor("white")
    kw = dict(color=GRID, lw=1, zorder=0)
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], **kw)
    ax.plot([L / 2, L / 2], [0, W], **kw)
    for x0, s in ((0, 1), (L, -1)):
        ax.plot([x0, x0 + s * 16.5, x0 + s * 16.5, x0], [13.85, 13.85, 54.15, 54.15], **kw)
    ax.add_patch(plt.Circle((L / 2, W / 2), 9.15, fill=False, **kw))
    ax.set_xlim(-2, L + 2); ax.set_ylim(W + 2, -2); ax.set_aspect("equal"); ax.axis("off")


def draw_form(ax, s, color, label, filled=True):
    if not s["rollen"]:
        return
    r = np.array(s["rollen"]) + [s["schwerpunkt_x"] or L / 2, W / 2]
    for x in s["linien_x"]:
        xx = x + (s["schwerpunkt_x"] or L / 2)
        ax.plot([xx, xx], [4, W - 4], color=color, lw=1, ls=(0, (3, 3)), alpha=.7, zorder=1)
    ax.scatter(r[:, 0], r[:, 1], s=70, zorder=3, label=label,
               facecolor=color if filled else "white", edgecolor=color if not filled else "white", linewidth=2)


def fig_game(g, r, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for i, k in enumerate(("A", "B")):
        for j, ph in enumerate(ts.PHASES):
            ax = axes[i, j]; pitch(ax)
            sp, sg = r[k]["pipeline"][ph], r[k]["gt"][ph]
            draw_form(ax, sg, ORANGE, f"GT {sg['formation']}", filled=False)
            draw_form(ax, sp, BLUE, f"Pipeline {sp['formation']}")
            e = r[k]["fehler"][ph]
            ax.set_title(f"Team {k}, {PH_NAME[ph]}  ·  role distance to GT {e['rollenabstand_m']} m",
                         fontsize=10, color=INK, loc="left")
            ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
            ax.annotate("attack →", (L - 1, -0.5), ha="right", va="bottom", fontsize=8, color=INK2)
    fig.suptitle(f"Game {g}: shape in and out of possession (roles relative to the centroid, dashed = lines)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_metrics(res, path):
    games = sorted(res)
    fig, axes = plt.subplots(1, len(ts.METRICS) - 1, figsize=(12, 4.2), sharey=True)
    rows = [(g, k, ph) for g in games for k in ("A", "B") for ph in ts.PHASES]
    y = np.arange(len(rows))
    for ax, m in zip(axes, ("hoehe", "laenge", "breite")):
        for yi, (g, k, ph) in zip(y, rows):
            ci = res[g][k]["ci"][ph][m]; vp = res[g][k]["pipeline"][ph][m]; vg = res[g][k]["gt"][ph][m]
            if vp is None:
                continue
            ax.plot(ci, [yi, yi], color=BLUE, lw=2, alpha=.45, solid_capstyle="round")
            ax.scatter([vp], [yi], s=40, color=BLUE, zorder=3, label="Pipeline (90 % interval)" if yi == 0 else None)
            if vg is not None:
                ax.scatter([vg], [yi], s=40, facecolor="white", edgecolor=ORANGE, linewidth=2, zorder=3,
                           label="GT" if yi == 0 else None)
        ax.set_title(LABEL[m], fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_yticks(y, [f"Game {g} · {k} · {PH_NAME[ph]}" for g, k, ph in rows], fontsize=8, color=INK)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0, -0.28), ncol=2)
    fig.suptitle("Pipeline against GT per team and phase. A vs B depends strongly on what the camera shows "
                 "and is not a team comparison", fontsize=9, color=INK2, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_zones(res, path):
    games = sorted(res)
    fig, axes = plt.subplots(len(games), 4, figsize=(12, 2.9 * len(games)), squeeze=False)
    vmax = max(max(res[g][k][src]["mit_ball"]["zonen"] + res[g][k][src]["gegen_ball"]["zonen"])
               for g in games for k in ("A", "B") for src in ("pipeline", "gt"))
    for i, g in enumerate(games):
        for j, (k, src) in enumerate((("A", "pipeline"), ("A", "gt"), ("B", "pipeline"), ("B", "gt"))):
            ax = axes[i, j]
            z = np.array(res[g][k][src]["gegen_ball"]["zonen"]).reshape(3, 3).T   # rows = corridor, columns = third
            ax.imshow(z, cmap="Blues", vmin=0, vmax=vmax, extent=(0, L, W, 0))
            for a in range(3):
                for b in range(3):
                    v = z[b, a]
                    ax.text(17.5 + 35 * a, 11.3 + 22.67 * b, f"{v:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 * vmax else INK)
            ax.set_xticks([]); ax.set_yticks([])
            tv = res[g][k]["fehler"]["gegen_ball"]["zonen_tv"]
            ax.set_title(f"Game {g} · team {k} · {'pipeline' if src == 'pipeline' else 'GT'}"
                         + (f" (dev. {tv:.0%})" if src == "pipeline" else ""), fontsize=9, color=INK, loc="left")
    fig.suptitle("Occupied zones out of possession (share of player frames; attacking to the right)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


L, W = ts.L, ts.W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--key", default="897cfdb4d6")
    ap.add_argument("--min-vis", type=int, default=ts.MIN_VIS)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--figs", default="docs/figures/playbook")
    a = ap.parse_args()
    cp = bench.CACHE / "team_shape" / f"{a.split}_{a.key}_h{ts.HOLD}.pkl"
    if cp.exists():
        data = pd.read_pickle(cp)
    else:
        data = collect(a.split, a.key)
        cp.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(data, cp)
    data = {g: {s: ts.add_camera(v) for s, v in d.items()} for g, d in data.items()}
    res = {}
    for g, d in sorted(data.items()):
        res[g] = {}
        for k in ("A", "B"):
            p, q = d["pr"][d["pr"].key == k], d["gt"][d["gt"].key == k]
            sp, sg = ts.summarise(p, a.min_vis), ts.summarise(q, a.min_vis)
            res[g][k] = dict(pipeline=sp, gt=sg, fehler=compare(sp, sg), ci=ts.bootstrap(p, a.boot, min_vis=a.min_vis),
                             ci_gt=ts.bootstrap(q, a.boot, min_vis=a.min_vis), clips=int(p["clip"].nunique()),
                             schichten=ts.bootstrap_strata(p, a.boot, min_vis=a.min_vis),
                             schichten_gt=ts.bootstrap_strata(q, a.boot, min_vis=a.min_vis))
    out = dict(split=a.split, key=a.key, min_vis=a.min_vis, hold_s=ts.HOLD, spiele=res, aussagen=check_statements(res))
    Path("results").mkdir(exist_ok=True)
    jp = Path("results") / f"team_shape_{a.split}_{a.key}.json"
    jp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    fd = Path(a.figs); fd.mkdir(parents=True, exist_ok=True)
    for g in res:
        fig_game(g, res[g], fd / f"shape_game{g}.png")
    fig_metrics(res, fd / "metrics.png")
    fig_zones(res, fd / "zones_out_of_possession.png")
    # summary
    print(f"\nmin_vis {a.min_vis}, HOLD {ts.HOLD} s")
    for g in res:
        for k in ("A", "B"):
            for ph in ts.PHASES:
                e, sp = res[g][k]["fehler"][ph], res[g][k]["pipeline"][ph]
                print(f"Game {g} {k} {ph:10s} shape {sp['formation']} (GT {res[g][k]['gt'][ph]['formation']}) "
                      f"roles {e['rollenabstand_m']} m | height {e['hoehe']} length {e['laenge']} width {e['breite']} "
                      f"centroid {e['schwerpunkt_x']} | zones TV {e['zonen_tv']} | frames {sp['bilder_sichtbar']}/{sp['bilder']}")
    au = out["aussagen"]
    print(f"\nPipeline statements {au['n_pipeline']}, confirmed in GT {au['bestaetigt']}, same direction {au['gleiche_richtung']}, opposite in GT {au['falsch']}; "
          f"GT statements {au['n_gt']}, missed by the pipeline {len(au['nur_gt'])}; comparisons per source {au['tests']}")
    for x in au["pipeline"]:
        print("  ", "OK " if x["gt_bestaetigt"] else ("WRONG" if x["gt_gegenteil"] else "-- "), x["text"])
    for x in au["nur_gt"]:
        print("   missed:", x["text"])
    print("->", jp)


if __name__ == "__main__":
    main()
