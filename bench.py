"""Benchmark: run the pipeline on SoccerNet-GSR clips and measure every stage against ground truth.

    python bench.py                      # valid split, all clips, prints the table, appends results/log.csv
    python bench.py --clips 12           # fixed subset (seed 0), spread evenly over the matches
    python bench.py --extract-only       # only fill the cache (long run, start in the background)
    python bench.py --no-extract         # evaluate whatever is cached so far

The pipeline itself is not touched: extract_tracks.py runs as a subprocess per clip and its
tracks.csv is cached under .cache/bench/<key>/, where <key> hashes the stage-1 code (extract_tracks.py,
stage1/*.py), the weights and the arguments.

Homography error: if extract_tracks.py offers --homo-out, the homographies the pipeline really used
(after smoothing, bridging, ...) are read from that file and applied to the annotated foot points.
Format: CSV with columns frame,h0..h8 (row-major 3x3, image pixels -> pitch metres), one row per
processed frame that has a homography. Without that option the per-frame et.pitch_homography is used.

Model runs are serialised across worktrees with a lock file (gpu_lock), the Mac has no fan.
The test split is refused unless --final is given (test is touched only once, for the final report).
"""
import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache" / "bench"
L, W = 105.0, 68.0
TAU = 5.0                                              # GS-HOTA distance tolerance (m)
SIGMA = np.sqrt(TAU ** 2 / (-2 * np.log(0.05)))        # same as sn-trackeval calculate_sigma()
WEIGHTS = {"player": "data/weights/football-player-detection.pt",
           "pitch": "data/weights/football-pitch-detection.pt",
           "ball": "data/weights/football-ball-detection-gsr46.pt"}   # fine-tuned on GSR train games 4 + 6 (train/train_ball.py)
BALL_ROBOFLOW = "data/weights/football-ball-detection.pt"   # original Roboflow ball model (--ball-weights roboflow)
SEED = 0
MIDFIELD = (35.0, 70.0)                                # frame counts as midfield if the mean GT x of all persons is in here


@contextlib.contextmanager
def gpu_lock():
    """One model run at a time on this machine, across all worktrees (they share .cache via symlink)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "gpu.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def stage1_files():
    return [ROOT / "extract_tracks.py"] + sorted((ROOT / "stage1").glob("**/*.py"))


def ordered_clips(data):
    """Fixed order that cycles through the matches, so the first N clips cover all of them evenly."""
    clips = sorted(p for p in data.iterdir() if (p / "Labels-GameState.json").exists())
    rng = np.random.default_rng(SEED)
    games = {}
    for c in clips:
        games.setdefault(str(load_gt(c)[0].get("game_id")), []).append(c)
    pools = [[g[i] for i in rng.permutation(len(g))] for _, g in sorted(games.items())]
    out = []
    while any(pools):
        out += [p.pop(0) for p in pools if p]
    return out


def auto_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ------------------------------------------------------------------ ground truth
def load_gt(clip_dir):
    """Labels-GameState.json -> (info, DataFrame in the tracks.csv convention + jersey, foot point in the image).

    GSR pitch coordinates have the origin at the centre spot, x to the right and y towards the camera;
    tracks.csv has the origin at the top-left corner of the TV picture, so only a shift is needed.
    team: 0 = left, 1 = right, -1 = none.  frame is 0-based (image 000001.jpg is frame 0).
    """
    cache = CACHE / "gt" / clip_dir.parent.name / f"{clip_dir.name}.csv"
    info_p = cache.with_suffix(".json")
    if cache.exists() and info_p.exists():
        return json.loads(info_p.read_text()), pd.read_csv(cache)
    d = json.loads((clip_dir / "Labels-GameState.json").read_text())
    info = d["info"]
    if float(info["version"]) < 1.3:
        raise SystemExit(f"{clip_dir.name}: annotation version {info['version']} < 1.3")
    fps = float(info.get("frame_rate", 25))
    idx = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
    rows = []
    for a in d["annotations"]:
        bp, bi = a.get("bbox_pitch"), a.get("bbox_image")
        if a.get("supercategory") != "object" or not bp or not bi or a["image_id"] not in idx:
            continue
        at = a.get("attributes") or {}
        role = at.get("role") or "other"
        role = "goalkeeper" if "goalkeeper" in role else role
        f = idx[a["image_id"]]
        rows.append((f, f / fps, 0, a["track_id"], role, {"left": 0, "right": 1}.get(at.get("team"), -1),
                     bp["x_bottom_middle"] + L / 2, bp["y_bottom_middle"] + W / 2,
                     at.get("jersey") if at.get("jersey") not in (None, "") else -1,
                     bi["x"] + bi["w"] / 2, bi["y"] + bi["h"]))
    df = pd.DataFrame(rows, columns=["frame", "t", "segment", "track", "role", "team", "x", "y", "jersey", "u", "v"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(cache, index=False)
    info_p.write_text(json.dumps(info))
    return info, df


# ------------------------------------------------------------------ run the pipeline (cached)
def pipeline_key(stride):
    files = stage1_files()
    h = hashlib.sha1(files[0].read_bytes())
    for f in files[1:]:
        h.update(f"{f.relative_to(ROOT)}".encode() + f.read_bytes())
    for w in WEIGHTS.values():
        p = ROOT / w
        h.update(f"{w}:{p.stat().st_size}".encode())
    h.update(f"stride={stride}".encode())
    return h.hexdigest()[:10]


def extract(clip_dir, out, stride, device):
    """extract_tracks.py, unchanged, on the image sequence of one clip."""
    tmp = out.with_suffix(".tmp.csv")
    cmd = [sys.executable, str(ROOT / "extract_tracks.py"), "--video", str(clip_dir / "img1" / "%06d.jpg"),
           "--player-model", str(ROOT / WEIGHTS["player"]), "--pitch-model", str(ROOT / WEIGHTS["pitch"]),
           "--ball-model", str(ROOT / WEIGHTS["ball"]), "--out", str(tmp), "--stride", str(stride), "--device", device]
    hfile = out.with_suffix(".H.csv")
    if "--homo-out" in (ROOT / "extract_tracks.py").read_text():
        cmd += ["--homo-out", str(hfile)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"})
    out.with_suffix(".log").write_text(r.stdout[-4000:] + "\n--- stderr ---\n" + r.stderr[-4000:])
    if r.returncode != 0 or not tmp.exists():
        # a crash is a result too: the clip counts with zero output
        pd.DataFrame(columns=["frame", "t", "segment", "track", "role", "x", "y", "team"]).to_csv(out, index=False)
        out.with_suffix(".failed").write_text(r.stderr[-2000:])
        tmp.unlink(missing_ok=True)
        hfile.unlink(missing_ok=True)
        return False
    tmp.rename(out)
    return True


def homography_errors(clip_dir, gt, out, stride, device, model):
    """Pipeline homography applied to the annotated foot points -> error in metres, independent of detection."""
    import cv2
    import extract_tracks as et
    rows = []
    people = gt[gt.role != "ball"]
    by_frame = {f: g for f, g in people.groupby("frame")}
    n = len(list((clip_dir / "img1").glob("*.jpg")))
    hfile = out.with_name(out.name.replace(".homo.csv", ".H.csv"))
    used = None
    if hfile.exists():      # homographies the pipeline really used
        hd = pd.read_csv(hfile)
        used = {int(r[0]): np.asarray(r[1:10], float).reshape(3, 3) for r in hd[["frame"] + [f"h{i}" for i in range(9)]].to_numpy()}
    for f in range(0, n, stride):
        if used is not None:
            H = used.get(f)
        else:
            frame = cv2.imread(str(clip_dir / "img1" / f"{f + 1:06d}.jpg"))
            if frame is None:
                continue
            H = et.pitch_homography(model(), frame, 0.5, device)
        g = by_frame.get(f)
        if g is None or H is None:
            rows.append((f, int(H is not None), -1, np.nan))
            continue
        p = et.to_pitch(H, g[["u", "v"]].to_numpy())
        err = np.hypot(p[:, 0] - g.x.to_numpy(), p[:, 1] - g.y.to_numpy())
        rows += [(f, 1, int(t), float(e)) for t, e in zip(g.track, err)]
    pd.DataFrame(rows, columns=["frame", "usable", "gt_track", "err"]).round(3).to_csv(out, index=False)


# ------------------------------------------------------------------ per-clip evaluation
def lr_mapping(pr):
    """Pipeline team ids 0/1 -> left/right (0/1): the team whose players stand further left on average."""
    m = pr[(pr.role == "player") & pr.team.isin([0, 1])].groupby("team").x.mean()
    if len(m) < 2:
        return {0: 0, 1: 1, -1: -1}
    return {0: 0, 1: 1, -1: -1} if m[0] <= m[1] else {0: 1, 1: 0, -1: -1}


def attr_match(g, p, use_role, use_team, use_jersey):
    """IdSim of GS-HOTA as in sn-trackeval: team only counts for players/goalkeepers, jersey only for players."""
    ok = np.ones((len(g), len(p)), bool)
    gr, pr_ = g.role.to_numpy()[:, None], p.role.to_numpy()[None, :]
    if use_role:
        ok &= gr == pr_
    if use_team:
        gt_t = np.where(np.isin(g.role, ["player", "goalkeeper"]), g.team, -9)[:, None]
        pr_t = np.where(np.isin(p.role, ["player", "goalkeeper"]), p.lr, -9)[None, :]
        ok &= gt_t == pr_t
    if use_jersey:
        gt_j = np.where(g.role == "player", g.jersey, -1)[:, None]
        ok &= gt_j == -1  # the pipeline predicts no jersey number, so only "not visible" can match
    return ok


def eval_clip(gt, pr, stride, n_frames, fps):
    """Counts for recall / id switches / teams plus the per-frame similarity matrices for HOTA."""
    pr = pr.copy()
    lr = lr_mapping(pr)
    pr["lr"] = pr.team.map(lr).fillna(-1).astype(int)
    gp, pp = gt[gt.role != "ball"], pr[pr.role != "ball"]
    gb, pb = gt[gt.role == "ball"], pr[pr.role == "ball"]
    g_by, p_by = dict(tuple(gp.groupby("frame"))), dict(tuple(pp.groupby("frame")))
    gb_by = gb.drop_duplicates("frame").set_index("frame")
    pb_by = pb.drop_duplicates("frame").set_index("frame")
    gid = {t: i for i, t in enumerate(sorted(gp.track.unique()))}
    pid = {t: i for i, t in enumerate(sorted(pp.track.unique()))}
    c = dict(gt_players=0, hit_players=0, gt_players_usable=0, pred_persons=0, pred_matched=0, gt_ball=0, hit_ball=0,
             team_n=0, team_same=0, team_swap=0, team_lr=0, gk_gt=0, gk_matched=0, gk_role_ok=0, gk_same=0, gk_swap=0, idsw=0, match_err_sum=0.0, frames=0, frames_out=0,
             ref_gt=0, ref_matched=0, ref_role_ok=0, ref_in_team=0, pl_matched=0, pl_as_ref=0)
    last, cur = {}, {}
    empty_i = np.zeros(0, int)
    variants = {"strict": (True, True, True), "no_jersey": (True, True, False), "role_only": (True, False, False),
                "loc_only": (False, False, False)}
    seqs = {(v, s): dict(gt_ids=[], tracker_ids=[], similarity_scores=[]) for v in variants for s in ("eval", "all")}
    for f in range(n_frames):
        evald = f % stride == 0
        g, p = g_by.get(f), p_by.get(f)
        ng, npd = (0 if g is None else len(g)), (0 if p is None else len(p))
        gi = np.array([gid[t] for t in g.track], int) if ng else empty_i
        pi = np.array([pid[t] for t in p.track], int) if npd else empty_i
        D = np.hypot(g.x.to_numpy()[:, None] - p.x.to_numpy()[None], g.y.to_numpy()[:, None] - p.y.to_numpy()[None]) if ng and npd else np.zeros((ng, npd))
        loc = np.exp(-0.5 * (D / SIGMA) ** 2)
        for v, flags in variants.items():
            sim = loc * attr_match(g, p, *flags) if ng and npd else loc
            for s in ("eval", "all"):
                if s == "eval" and not evald:
                    continue
                q = seqs[(v, s)]
                q["gt_ids"].append(gi); q["tracker_ids"].append(pi); q["similarity_scores"].append(sim)
        if not evald:
            continue
        c["frames"] += 1
        c["frames_out"] += int(npd > 0)
        is_pl = np.isin(g.role, ["player", "goalkeeper"]) if ng else np.zeros(0, bool)
        c["gk_gt"] += int(((g.role == "goalkeeper") & (g.team >= 0)).sum()) if ng else 0
        c["ref_gt"] += int((g.role == "referee").sum()) if ng else 0
        c["gt_players"] += int(is_pl.sum())
        c["gt_players_usable"] += int(is_pl.sum()) if npd else 0
        c["pred_persons"] += npd
        if ng and npd:
            r, k = linear_sum_assignment(np.where(D <= TAU, D, 1e6))
            keep = D[r, k] <= TAU
            r, k = r[keep], k[keep]
            c["pred_matched"] += len(r)
            c["hit_players"] += int(is_pl[r].sum())
            c["match_err_sum"] += float(D[r, k].sum())
            gteam, grole = g.team.to_numpy()[r], g.role.to_numpy()[r]
            pteam, plr = p.team.to_numpy()[k], p.lr.to_numpy()[k]
            m = (grole == "player") & (gteam >= 0)
            c["team_n"] += int(m.sum())
            c["team_same"] += int((pteam[m] == gteam[m]).sum())
            c["team_swap"] += int((pteam[m] == 1 - gteam[m]).sum())
            c["team_lr"] += int((plr[m] == gteam[m]).sum())
            mg = (grole == "goalkeeper") & (gteam >= 0)       # goalkeepers: counted separately, the player row is unaffected
            c["gk_matched"] += int(mg.sum())
            c["gk_role_ok"] += int((p.role.to_numpy()[k][mg] == "goalkeeper").sum())
            c["gk_same"] += int((pteam[mg] == gteam[mg]).sum())
            c["gk_swap"] += int((pteam[mg] == 1 - gteam[mg]).sum())
            # referees: recognised as referee / with team 0 or 1 (a team colour in the demo video).
            # cross-check: GT players and goalkeepers the pipeline calls referee.
            prole = p.role.to_numpy()[k]
            mr = grole == "referee"
            c["ref_matched"] += int(mr.sum())
            c["ref_role_ok"] += int((prole[mr] == "referee").sum())
            c["ref_in_team"] += int(((prole[mr] != "referee") & np.isin(pteam[mr], [0, 1])).sum())
            mp = np.isin(grole, ["player", "goalkeeper"])
            c["pl_matched"] += int(mp.sum())
            c["pl_as_ref"] += int((prole[mp] == "referee").sum())
        if ng and npd:
            # ID switches as in CLEAR-MOT: an existing match is kept while it stays within the tolerance; only the
            # rest is matched again with the Hungarian method. Re-matching every frame from scratch counts noise as switches
            # (GT identities with 1 m position noise would give ~3000 "switches" per minute instead of 0).
            pidx = {int(t): j for j, t in enumerate(pi)}
            fixed = {}
            for a_i, a in enumerate(gi):
                j = pidx.get(cur.get(int(a), -1))
                if j is not None and D[a_i, j] <= TAU and j not in fixed.values():
                    fixed[a_i] = j
            rg = [i for i in range(ng) if i not in fixed]
            rp = [j for j in range(npd) if j not in fixed.values()]
            if rg and rp:
                sub = D[np.ix_(rg, rp)]
                r2, k2 = linear_sum_assignment(np.where(sub <= TAU, sub, 1e6))
                for u, v in zip(r2, k2):
                    if sub[u, v] <= TAU:
                        fixed[rg[u]] = rp[v]
            cur = {int(gi[a_i]): int(pi[j]) for a_i, j in fixed.items()}
            for a, b in cur.items():
                if a in last and last[a] != b:
                    c["idsw"] += 1
                last[a] = b
        else:
            cur = {}
        if f in gb_by.index:
            c["gt_ball"] += 1
            if f in pb_by.index:
                c["hit_ball"] += int(np.hypot(gb_by.at[f, "x"] - pb_by.at[f, "x"], gb_by.at[f, "y"] - pb_by.at[f, "y"]) <= TAU)
    c["minutes"] = n_frames / fps / 60
    hota = {}
    for key, q in seqs.items():
        q.update(num_timesteps=len(q["gt_ids"]), num_gt_ids=len(gid), num_tracker_ids=len(pid),
                 num_gt_dets=int(sum(len(x) for x in q["gt_ids"])), num_tracker_dets=int(sum(len(x) for x in q["tracker_ids"])))
        hota[key] = q
    return c, hota


GT_MIN_TRAVEL = 0.5   # m (the pipeline uses build_playbook.MIN_TRAVEL, also 0.5 since Dec 2026); spot check of 90 GT touch transitions in 10 valid clips, not annotated by a human (docs/report.md, section 3)


def derive_passes(df, min_travel=None):
    """Passes of both teams with the rule set of build_playbook.py (touches -> sequences).
    For the ground truth min_travel = GT_MIN_TRAVEL: without it half of the derived GT passes are a standing ball or a
    scramble where the nearest player changes (spot check: 23 of 45 real passes, with 0.5 m 23 of 31, none lost)."""
    import build_playbook as bp
    min_travel = bp.MIN_TRAVEL if min_travel is None else min_travel
    with tempfile.NamedTemporaryFile("w", suffix=".csv", dir=CACHE, delete=False) as fh:
        df.to_csv(fh.name, index=False)
    try:
        d = bp.load(fh.name, 0)
    finally:
        os.unlink(fh.name)
    if d.empty or not (d.role == "ball").any():
        return pd.DataFrame(columns=["t", "x0", "y0", "x1", "y1"])
    step = float(np.median(np.diff(np.sort(d.t.unique())))) or 0.04
    tc = bp.touches(d, 2.5, min_frames=max(2, int(0.15 / step)), dt=step)
    if tc.empty:
        return pd.DataFrame(columns=["t", "x0", "y0", "x1", "y1"])
    tc = tc.sort_values(["segment", "t0"]).reset_index(drop=True)
    ps = [bp.sequences(tc, team, max_gap=6.0, min_passes=2, window=3, min_travel=min_travel)[1] for team in (0, 1)]
    ps = [p for p in ps if len(p)]
    return pd.concat(ps)[["t", "x0", "y0", "x1", "y1"]] if ps else pd.DataFrame(columns=["t", "x0", "y0", "x1", "y1"])


def match_passes(g, p, dt_max=1.0, d_max=10.0):
    if not len(g) or not len(p):
        return 0
    G, P = g.to_numpy(float), p.to_numpy(float)
    dtm = np.abs(G[:, None, 0] - P[None, :, 0])
    ok = (dtm <= dt_max) & (np.hypot(G[:, None, 1] - P[None, :, 1], G[:, None, 2] - P[None, :, 2]) <= d_max) \
        & (np.hypot(G[:, None, 3] - P[None, :, 3], G[:, None, 4] - P[None, :, 4]) <= d_max)
    r, k = linear_sum_assignment(np.where(ok, dtm, 1e6))
    return int(ok[r, k].sum())


# ------------------------------------------------------------------ playbook level
def synthetic_recovery():
    """Scripted moves of make_synthetic.py -> share found again by build_playbook.py (expected: 6 of 6)."""
    import build_playbook as bp
    tmp = Path(tempfile.mkdtemp(dir=CACHE))
    code = ("import runpy,json;g=runpy.run_path(r'%s');"
            "json.dump(dict(F=g['F433'].tolist(),M=g['MOVES'],W=g['W'],FPS=g['FPS']),open('truth.json','w'))") % (ROOT / "make_synthetic.py")
    subprocess.run([sys.executable, "-c", code], cwd=tmp, check=True, capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "build_playbook.py"), "--tracks", "demo_tracks.csv", "--team", "0", "--out", "out"],
                   cwd=tmp, check=True, capture_output=True)
    truth = json.loads((tmp / "truth.json").read_text())
    pb = json.loads((tmp / "out" / "playbook.json").read_text())
    shutil.rmtree(tmp, ignore_errors=True)
    F, drift = np.array(truth["F"]), 0.15 * int(.8 * truth["FPS"])
    exp = []
    for order in truth["M"].values():
        pts = np.array([(45 + drift * i + F[r][0], truth["W"] / 2 + F[r][1]) for i, r in enumerate(order)])
        exp += [bp.resample(pts[j:j + 4]) for j in range(len(order) - 3)]
    found = [np.array(p["mean_path"]) for p in pb["plays"]]
    if not found:
        return 0.0, 0, len(exp), pb["formations"]
    D = np.array([[np.sqrt(((e - f) ** 2).sum(1).mean()) for f in found] for e in exp])
    r, k = linear_sum_assignment(D)
    hit = int((D[r, k] <= 5.0).sum())
    return hit / len(exp), len(found) - hit, len(exp), pb["formations"]


def formation_stability(clips):
    """Same match, first vs second half: mean distance between the 10 role positions (m), teams switch ends.

    clips: list of (info, tracks) with team 0 = left, 1 = right.
    """
    import build_playbook as bp
    games = {}
    for n, (info, df) in enumerate(clips):
        try:
            half = int(str(info["game_time_start"]).split("-")[0])
        except (ValueError, KeyError):
            continue
        d = df[(df.role == "player") & df.team.isin([0, 1])].copy()
        d["frame"] += n * 100000
        games.setdefault(info["game_id"], {}).setdefault(half, []).append(d)
    dist, same, n_pairs = [], [], 0
    for halves in games.values():
        if 1 not in halves or 2 not in halves:
            continue
        for side in (0, 1):  # team defending the left goal in the first half defends the right one in the second
            forms = []
            for half, s in ((1, side), (2, 1 - side)):
                d = pd.concat(halves[half])
                d = d[d.team == s].copy()
                if s == 1:
                    d["x"], d["y"] = L - d.x, W - d.y
                d["team"] = 0
                forms.append(bp.formation(d, 0, d.frame.unique(), 7) if len(d) else None)
            n_pairs += 1
            if forms[0] and forms[1]:
                a, b = np.array(forms[0]["roles"]), np.array(forms[1]["roles"])
                C = np.linalg.norm(a[:, None] - b[None], axis=2)
                r, k = linear_sum_assignment(C)
                dist.append(float(C[r, k].mean()))
                same.append(forms[0]["shape"] == forms[1]["shape"])
    return (float(np.median(dist)) if dist else np.nan, float(np.mean(same)) if same else np.nan, len(dist), n_pairs)


# ------------------------------------------------------------------ main
def git_rev():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--final", action="store_true", help="required to touch the test split")
    ap.add_argument("--clips", type=int, default=0, help="evaluate only the first N clips of a fixed random order")
    ap.add_argument("--game", default="", help="only the clips of this game_id (e.g. 9 = holdout in train, SNGS-151..170)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--tag", default="", help="free text for results/log.csv")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--no-extract", action="store_true", help="do not run models, evaluate cached clips only")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--ball-weights", default="",
                    help="ball model: 'roboflow' for the original Roboflow model, or a path (default: the gsr46 fine-tune). "
                         "Results then differ from the published numbers, which use gsr46")
    a = ap.parse_args()
    if a.ball_weights:
        WEIGHTS["ball"] = BALL_ROBOFLOW if a.ball_weights == "roboflow" else a.ball_weights
        print(f"note: ball model {WEIGHTS['ball']} instead of the gsr46 fine-tune; numbers will differ from the published results")
    missing = [w for w in WEIGHTS.values() if not (ROOT / w).exists()]
    if missing and not a.no_extract:
        raise SystemExit(f"missing weights: {', '.join(missing)}. See README (data and weights); "
                         "without the gsr46 ball model use --ball-weights roboflow")
    if a.split == "test" and not a.final:
        raise SystemExit("The test split is only for the final report. Use --final if this is it.")
    np.random.seed(SEED)

    data = ROOT / "data" / "gsr" / a.split
    clips = ordered_clips(data)
    if a.game:
        clips = [c for c in clips if str(load_gt(c)[0].get("game_id")) == a.game]
        if not clips:
            raise SystemExit(f"no clips of game {a.game} in split {a.split}")
    n_split = len(clips)
    if a.clips:
        clips = clips[:a.clips]
    key = pipeline_key(a.stride)
    cdir = CACHE / key / a.split
    cdir.mkdir(parents=True, exist_ok=True)

    if not a.no_extract:
        device, loaded = auto_device(), []

        def model():
            if not loaded:
                import torch
                from ultralytics import YOLO
                torch.manual_seed(SEED)
                loaded.append(YOLO(str(ROOT / WEIGHTS["pitch"])))
            return loaded[0]

        for i, c in enumerate(clips):
            tr, ho = cdir / f"{c.name}.csv", cdir / f"{c.name}.homo.csv"
            if tr.exists() and ho.exists():
                continue
            with gpu_lock():        # per clip, so runs in other worktrees get their turn
                if not tr.exists():
                    ok = extract(c, tr, a.stride, device)
                    print(f"[{i + 1}/{len(clips)}] {c.name}: extract {'ok' if ok else 'FAILED'}", flush=True)
                if not ho.exists():
                    homography_errors(c, load_gt(c)[1], ho, a.stride, device, model)
    if a.extract_only:
        return

    from trackeval.metrics import HOTA
    hota_metric = HOTA()
    per_clip, hota_res, errs, errs_mid, form_gt, form_pr = [], {}, [], [], [], []
    tot = {}
    n_pass = dict(gt=0, pred=0, hit=0, clips=0)
    for c in clips:
        tr, ho = cdir / f"{c.name}.csv", cdir / f"{c.name}.homo.csv"
        if not tr.exists() or not ho.exists():
            continue
        info, gt = load_gt(c)
        pr = pd.read_csv(tr)
        fps, n_frames = float(info.get("frame_rate", 25)), int(info.get("seq_length", 750))
        cnt, hota = eval_clip(gt, pr, a.stride, n_frames, fps)
        for k, q in hota.items():
            hota_res.setdefault(k, {})[c.name] = hota_metric.eval_sequence(q)
        h = pd.read_csv(ho)
        fr = h.drop_duplicates("frame")
        e = h.err.dropna().to_numpy()
        errs.append(e)
        mx = gt[gt.role != "ball"].groupby("frame").x.mean()
        mid = h.frame.map(mx).between(*MIDFIELD)
        e_mid = h.err[mid].dropna().to_numpy()
        errs_mid.append(e_mid)
        # stage 2 may crash on real data; that is counted, and the clip is left out of the pass metric
        crash = ""
        try:
            gp = derive_passes(gt.drop(columns=["jersey", "u", "v"]), min_travel=GT_MIN_TRAVEL)
        except Exception as ex:  # noqa: BLE001
            gp, crash = None, f"gt:{type(ex).__name__}"
        try:
            pp = derive_passes(pr)
        except Exception as ex:  # noqa: BLE001
            pp, crash = None, crash + f" pred:{type(ex).__name__}"
        tot["stage2_crash_pred"] = tot.get("stage2_crash_pred", 0) + int(pp is None)
        tot["stage2_crash_gt"] = tot.get("stage2_crash_gt", 0) + int(gp is None)
        if gp is None or pp is None:
            hit, gp, pp = 0, gp if gp is not None else [], pp if pp is not None else []
        else:
            hit = match_passes(gp, pp)
            n_pass["gt"] += len(gp); n_pass["pred"] += len(pp); n_pass["hit"] += hit; n_pass["clips"] += 1
        for k, v in cnt.items():
            tot[k] = tot.get(k, 0) + v
        tot["homo_frames"] = tot.get("homo_frames", 0) + len(fr)
        tot["homo_usable"] = tot.get("homo_usable", 0) + int(fr.usable.sum())
        tot["team_best"] = tot.get("team_best", 0) + max(cnt["team_same"], cnt["team_swap"])
        # goalkeeper team under the label swap implied by the outfield players (not by the goalkeepers themselves)
        gk_ok = cnt["gk_swap"] if cnt["team_swap"] > cnt["team_same"] else cnt["gk_same"]
        tot["gk_correct"] = tot.get("gk_correct", 0) + gk_ok
        per_clip.append(dict(
            clip=c.name, game=info.get("game_id"), action=info.get("action_class"), failed=(cdir / f"{c.name}.failed").exists(),
            usable=round(fr.usable.mean(), 3), err_mean=round(float(e.mean()), 2) if len(e) else np.nan,
            err_median=round(float(np.median(e)), 2) if len(e) else np.nan,
            err_p90=round(float(np.percentile(e, 90)), 2) if len(e) else np.nan,
            err_median_mid=round(float(np.median(e_mid)), 2) if len(e_mid) else np.nan,
            recall_players=round(cnt["hit_players"] / max(cnt["gt_players"], 1), 3),
            recall_ball=round(cnt["hit_ball"] / max(cnt["gt_ball"], 1), 3),
            idsw_per_min=round(cnt["idsw"] / cnt["minutes"], 1),
            team_acc=round(max(cnt["team_same"], cnt["team_swap"]) / max(cnt["team_n"], 1), 3),
            gk_gt=cnt["gk_gt"], gk_matched=cnt["gk_matched"], gk_role_ok=cnt["gk_role_ok"], gk_correct=gk_ok,
            team_acc_gk=round(gk_ok / cnt["gk_gt"], 3) if cnt["gk_gt"] else np.nan,
            team_acc_incl_gk=round((max(cnt["team_same"], cnt["team_swap"]) + gk_ok) / max(cnt["team_n"] + cnt["gk_matched"], 1), 3),
            ref_matched=cnt["ref_matched"], ref_role_ok=cnt["ref_role_ok"], ref_in_team=cnt["ref_in_team"], pl_as_ref=cnt["pl_as_ref"],
            gs_hota=round(float(np.mean(hota_res[("strict", "all")][c.name]["HOTA"])), 4),
            hota_loc_only=round(float(np.mean(hota_res[("loc_only", "eval")][c.name]["HOTA"])), 4),
            passes_gt=len(gp), passes_pred=len(pp), passes_hit=hit, stage2_crash=crash.strip()))
        sub = gt[gt.frame % a.stride == 0].drop(columns=["jersey", "u", "v"])
        form_gt.append((info, sub))
        p2 = pr.copy()
        p2["team"] = p2.team.map(lr_mapping(pr)).fillna(-1).astype(int)
        form_pr.append((info, p2))
    if not per_clip:
        raise SystemExit("No cached clips to evaluate. Run without --no-extract first.")

    H = {k: float(np.mean(hota_metric.combine_sequences(v)["HOTA"])) for k, v in hota_res.items()}
    e = np.concatenate(errs) if errs else np.zeros(0)
    em = np.concatenate(errs_mid) if errs_mid else np.zeros(0)
    syn_rate, syn_false, syn_n, syn_forms = synthetic_recovery()
    fs_pr, fs_gt = formation_stability(form_pr), formation_stability(form_gt)
    prec = n_pass["hit"] / n_pass["pred"] if n_pass["pred"] else np.nan
    rec = n_pass["hit"] / n_pass["gt"] if n_pass["gt"] else np.nan
    m = dict(
        homo_usable=tot["homo_usable"] / max(tot["homo_frames"], 1),
        homo_err_mean=float(e.mean()) if len(e) else np.nan,
        homo_err_median=float(np.median(e)) if len(e) else np.nan,
        homo_err_p90=float(np.percentile(e, 90)) if len(e) else np.nan,
        homo_within_5m=float((e <= TAU).mean()) if len(e) else np.nan,
        homo_within_2m=float((e <= 2.0).mean()) if len(e) else np.nan,
        homo_err_median_mid=float(np.median(em)) if len(em) else np.nan,
        homo_err_p90_mid=float(np.percentile(em, 90)) if len(em) else np.nan,
        recall_players=tot["hit_players"] / max(tot["gt_players"], 1),
        precision_persons=tot["pred_matched"] / max(tot["pred_persons"], 1),
        recall_ball=tot["hit_ball"] / max(tot["gt_ball"], 1),
        idsw_per_min=tot["idsw"] / tot["minutes"],
        gs_hota=H[("strict", "all")], gs_hota_eval_frames=H[("strict", "eval")],
        hota_no_jersey=H[("no_jersey", "eval")], hota_role_only=H[("role_only", "eval")], hota_loc_only=H[("loc_only", "eval")],
        team_acc=tot["team_best"] / max(tot["team_n"], 1), team_acc_left_right=tot["team_lr"] / max(tot["team_n"], 1),
        gk_matched_rate=tot["gk_matched"] / max(tot["gk_gt"], 1), gk_role_rate=tot["gk_role_ok"] / max(tot["gk_matched"], 1),
        team_acc_gk=tot["gk_correct"] / max(tot["gk_gt"], 1), team_acc_gk_matched=tot["gk_correct"] / max(tot["gk_matched"], 1),
        team_acc_incl_gk=(tot["team_best"] + tot["gk_correct"]) / max(tot["team_n"] + tot["gk_matched"], 1),
        ref_matched_rate=tot["ref_matched"] / max(tot["ref_gt"], 1), ref_role_rate=tot["ref_role_ok"] / max(tot["ref_matched"], 1),
        ref_in_team_rate=tot["ref_in_team"] / max(tot["ref_matched"], 1), player_as_ref_rate=tot["pl_as_ref"] / max(tot["pl_matched"], 1),
        pass_precision=prec, pass_recall=rec, passes_gt=n_pass["gt"], passes_pred=n_pass["pred"], pass_clips=n_pass["clips"],
        stage2_crash_pred=tot["stage2_crash_pred"] / len(per_clip), stage2_crash_gt=tot["stage2_crash_gt"] / len(per_clip),
        synth_play_recovery=syn_rate, synth_false_plays=syn_false,
        form_stability_m=fs_pr[0], form_same_shape=fs_pr[1], form_pairs=fs_pr[2],
        form_stability_gt_m=fs_gt[0], form_same_shape_gt=fs_gt[1], form_pairs_gt=fs_gt[2], form_pairs_possible=fs_gt[3])

    pct = lambda v: "   n/a" if v != v else f"{100 * v:5.1f} %"
    num = lambda v, u="": "   n/a" if v != v else f"{v:6.2f}{u}"
    n_failed = sum(r["failed"] for r in per_clip)
    print(f"\nBenchmark  split={a.split}{f' game={a.game}' if a.game else ''}  clips={len(per_clip)}/{len(clips)}  stride={a.stride}  pipeline={key}  git={git_rev()}"
          + (f"  ({n_failed} clips crashed)" if n_failed else ""))
    print("Matching tolerance 5 m on the pitch (GS-HOTA tau). All numbers on every stride-th frame unless noted.\n")
    rows = [
        ("Homography", "Usable frames", pct(m["homo_usable"])),
        ("", "Position error mean / median / p90", f"{num(m['homo_err_mean'])} /{num(m['homo_err_median'])} /{num(m['homo_err_p90'])} m"),
        ("", "Foot points with error <= 5 m / <= 2 m (usable frames)", f"{pct(m['homo_within_5m'])} /{pct(m['homo_within_2m'])}"),
        ("", "  midfield frames only: median / p90", f"{num(m['homo_err_median_mid'])} /{num(m['homo_err_p90_mid'])} m"),
        ("Detection+tracking", "Player recall (all frames, <= 5 m)", pct(m["recall_players"])),
        ("", "Person precision", pct(m["precision_persons"])),
        ("", "Ball recall (<= 5 m)", pct(m["recall_ball"])),
        ("", "ID switches per minute", num(m["idsw_per_min"])),
        ("", "GS-HOTA (official: all frames, role+team+number)", pct(m["gs_hota"])),
        ("", "GS-HOTA, evaluated frames only", pct(m["gs_hota_eval_frames"])),
        ("", "  without jersey number / role only / location only", f"{pct(m['hota_no_jersey'])} /{pct(m['hota_role_only'])} /{pct(m['hota_loc_only'])}"),
        ("Teams", "Team accuracy (matched players)", pct(m["team_acc"])),
        ("", "  with left/right mapping", pct(m["team_acc_left_right"])),
        ("", "Goalkeepers: matched (<= 5 m) / role goalkeeper (of matched)", f"{pct(m['gk_matched_rate'])} /{pct(m['gk_role_rate'])}"),
        ("", "Goalkeeper team: all GT goalkeepers / matched only", f"{pct(m['team_acc_gk'])} /{pct(m['team_acc_gk_matched'])}"),
        ("", "Teams incl. goalkeepers (matched players + goalkeepers)", pct(m["team_acc_incl_gk"])),
        ("", "Referees: matched / role referee (of matched)", f"{pct(m['ref_matched_rate'])} /{pct(m['ref_role_rate'])}"),
        ("", "Referees with team 0/1 (of matched, lower = better)", pct(m["ref_in_team_rate"])),
        ("", "Cross-check: matched players/goalkeepers with role referee", pct(m["player_as_ref_rate"])),
        ("Events", "Stage 2 crashes: on pipeline tracks / on GT tracks", f"{pct(m['stage2_crash_pred'])} /{pct(m['stage2_crash_gt'])}"),
        ("", f"Pass precision / recall ({m['pass_clips']} clips; derived GT: {m['passes_gt']}, predicted: {m['passes_pred']})", f"{pct(prec)} /{pct(rec)}"),
        ("Playbook", f"Synthetic play recovery ({syn_n} plays, {syn_false} false)", pct(syn_rate)),
        ("", f"Formation half 1 vs 2: role distance ({m['form_pairs']}/{m['form_pairs_possible']} pairs)", num(m["form_stability_m"], " m")),
        ("", f"  same shape detected / GT reference ({m['form_pairs_gt']} pairs)", f"{pct(m['form_same_shape'])} /{num(m['form_stability_gt_m'], ' m')}"),
    ]
    for s, n, v in rows:
        print(f"{s:<20}{n:<62}{v}")
    print()

    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    # only a run over the whole split may write the plain per-clip file; partial runs (--clips, or --no-extract
    # with clips missing from the cache) get their own file, so they never overwrite the full one
    part = ("" if len(per_clip) == n_split else f"_{len(per_clip)}clips")
    part = (f"_game{a.game}" if a.game else "") + part
    pc_name = f"per_clip_{a.split}_{key}{part}.csv"
    pd.DataFrame(per_clip).sort_values("clip").to_csv(res / pc_name, index=False)
    if not a.no_log:
        row = dict(time=dt.datetime.now().isoformat(timespec="seconds"), git=git_rev(), pipeline=key, tag=a.tag, split=a.split + (f":game{a.game}" if a.game else ""),
                   clips=len(per_clip), stride=a.stride, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
        log = res / "log.csv"
        old = pd.read_csv(log, dtype=str, keep_default_na=False).to_dict("records") if log.exists() else []
        cols = list(dict.fromkeys([k for r in old for k in r] + list(row)))   # new metrics are appended as columns
        with log.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(old + [row])
        print(f"-> results/log.csv, results/{pc_name}")


if __name__ == "__main__":
    main()
