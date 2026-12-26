"""Demo video in 4:5 (1080 x 1350, 25 fps, H.264): only pipeline output, no ground truth in the picture.

    python render_demo.py --split valid --clips SNGS-085 SNGS-088 --out data/demo

Look: raw OpenCV debug output. Thin cv2.FONT_HERSHEY_SIMPLEX everywhere; pure blue (Team 1, the team with the
bluer shirts) and orange (Team 2, as in the earlier videos); persons with the pipeline role referee or goalkeeper in black.
Top:    TV picture with 1 px person boxes, a 2 px ellipse on the grass at each foot point (a circle around the foot
        point on the pitch, projected through the homography and scaled to the box width), and the pitch lines of the
        pipeline's camera model projected back into the picture. Pitch position in metres ("34.2 x 12.5", x then y)
        above the head in white on a black box at 55 % opacity (3 px padding): for every player and goalkeeper (--pos all)
        or only for the player on the ball (--pos ball); none for referees.
Both:   line of the last outfield player per team (goalkeepers excluded) across the pitch at the x of the
        rearmost outfield player, 1 px in team colour, no label, drawn only when at least 6 outfield players of that
        team are tracked in the frame. The goal a team defends follows bench.lr_mapping (the team further left on
        average in the clip defends x = 0).
Bottom: drawn pitch (105 x 68 m, dark green bands, white lines) with a thin 10 m grid and metre numbers along the
        left and bottom edges. One plain filled circle (1 px dark rim) per person with a white "P12" label (1 px dark outline); path of
        the last 3 s as a raw 2 px polyline through the tracks.csv positions in team colour; ball as a white dot with
        a dark rim and a white 1 s trail, cut where the ball is missing from tracks.csv or jumps more than 8 m per
        frame. Header, a light bar with black text: "Top-Down View: N Players" (players and goalkeepers), "Ball: Team X" while stage 2
        sees possession (team_shape.possession: last touch, held for 1 s), legend at the right.
File name: <clip>_demo_a / _b (--pos), plus --suffix; --name replaces the whole suffix (e.g. --name _v4).

What is drawn comes from a benchmark run (.cache/bench/<key>/<split>/<clip>.csv and .H.csv; --key, default the frozen
897cfdb4d6): positions, tracks, teams, ball and homographies are read from there unchanged. tracks.csv has no image
boxes, so the detector (same weights, same settings) runs once more and its boxes are attached to the
cached tracks through the foot point (<= 0.5 m on the pitch). The pipeline runs on every 2nd frame;
frames in between are interpolated linearly for the 25 fps video.
"""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import bench
import extract_tracks as et

ROOT = Path(__file__).resolve().parent
KEY = "897cfdb4d6"
L, W = et.L, et.W
OUT_W, OUT_H, TOP_H = 1080, 1350, 608
HEAD_H = 64                               # header bar of the top view (legend in three rows)
MX = 30                                   # left / right margin of the drawn pitch
PX = (OUT_W - 2 * MX) / L                 # pixels per metre
PY0 = TOP_H + HEAD_H + 12                 # top edge of the drawn pitch
FPS, STRIDE = 25, 2
TRAIL_S, BALL_TRAIL_S, CARRIER_M, MATCH_M = 3.0, 1.0, 2.5, 0.5
LAST_LINE_MIN = 6                         # outfield players of a team needed before its last-player line is drawn
BALL_JUMP_M = 8.0                         # m per frame; a larger step in the ball trail starts a new trail

# BGR. Raw debug look: pure blue / orange, black for referees and goalkeepers, thin Hershey font everywhere.
BLUE, ORANGE = (255, 0, 0), (48, 114, 244)   # Team 2: the orange of the earlier demo videos
TEAM = {0: BLUE, 1: ORANGE, -1: (150, 150, 150)}
REF = (0, 0, 0)            # pipeline role referee or goalkeeper: black box, ellipse and dot
EDGE = (20, 20, 20)        # 1 px dark rim of dots and outline of TV labels
GRASS, GRASS2, CHALK = (62, 104, 60), (58, 98, 56), (225, 232, 225)
GRID = (36, 66, 36)        # 10 m coordinate grid on the drawn pitch
HEAD_BG, INK, BLACK = (240, 240, 240), (255, 255, 255), (0, 0, 0)   # header: light bar, black text
FONT = cv2.FONT_HERSHEY_SIMPLEX
GRID_M = 10


# ------------------------------------------------------------------ inputs from the benchmark cache
def load_clip(split, clip):
    d = bench.CACHE / KEY / split
    tr = pd.read_csv(d / f"{clip}.csv")
    hd = pd.read_csv(d / f"{clip}.H.csv")
    H = {int(r[0]): np.asarray(r[1:10], float).reshape(3, 3) for r in hd[["frame"] + [f"h{i}" for i in range(9)]].to_numpy()}
    return tr, H


def camera_position(split, clip):
    """Camera position the registration found (logged by stage1/homography.register_video)."""
    log = (bench.CACHE / KEY / split / f"{clip}.log").read_text()
    for line in log.splitlines():
        if "camera [" in line:
            return np.array([float(v) for v in line.split("camera [")[1].split("]")[0].split(",")])
    return None


def detect(split, clip, frames):
    """Detector boxes on the processed frames, cached. Same weights and thresholds as extract_tracks (--tracker pitch)."""
    cache = bench.CACHE / "demo" / f"{split}_{clip}_boxes.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    import torch
    from ultralytics import YOLO
    from stage1 import ball as ballsel, tracking
    torch.manual_seed(bench.SEED)
    device = bench.auto_device()
    with bench.gpu_lock():
        det = YOLO(str(ROOT / bench.WEIGHTS["player"]))
        bm = YOLO(str(ROOT / bench.WEIGHTS["ball"]))
        roles = {i: et.ROLE_BY_NAME[n.lower()] for i, n in det.names.items() if n.lower() in et.ROLE_BY_NAME}
        out = {}
        img_dir = ROOT / "data" / "gsr" / split / clip / "img1"
        for f in frames:
            img = cv2.imread(str(img_dir / f"{f + 1:06d}.jpg"))
            r = det.predict(img, classes=list(roles), conf=tracking.PARAMS["lo"], imgsz=1280, device=device, verbose=False)[0]
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
            conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
            isball = np.array([roles[c] == "ball" for c in cls], bool)
            balls = [(xyxy[i], conf[i]) for i in np.where(isball)[0] if conf[i] >= 0.1]
            b = bm(img, conf=ballsel.PARAMS["min_conf"], imgsz=1280, device=device, verbose=False)[0].boxes
            if b is not None and len(b):
                balls += list(zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy()))
            out[f] = dict(people=xyxy[~isball], balls=np.array([q for q, _ in balls]).reshape(-1, 4))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def attach_boxes(tr, H, dets):
    """Box per cached track row: Hungarian on the foot point in pitch coordinates, <= MATCH_M."""
    boxes, n_rows, n_hit = {}, 0, 0
    for f, g in tr[tr.role != "ball"].groupby("frame"):
        if f not in H or f not in dets or len(dets[f]["people"]) == 0:
            n_rows += len(g)
            continue
        b = dets[f]["people"]
        feet = et.to_pitch(H[f], [((q[0] + q[2]) / 2, q[3]) for q in b])
        D = np.hypot(g.x.to_numpy()[:, None] - feet[:, 0][None], g.y.to_numpy()[:, None] - feet[:, 1][None])
        r, k = linear_sum_assignment(np.where(D <= MATCH_M, D, 1e6))
        n_rows += len(g)
        for i, j in zip(r, k):
            if D[i, j] <= MATCH_M:
                boxes[(f, g.track.iloc[i])] = b[j]
                n_hit += 1
    ball_boxes = {}
    for _, row in tr[tr.role == "ball"].iterrows():
        f = int(row.frame)
        if f in H and f in dets and len(dets[f]["balls"]):
            b = dets[f]["balls"]
            p = et.to_pitch(H[f], [((q[0] + q[2]) / 2, q[3]) for q in b])
            d = np.hypot(p[:, 0] - row.x, p[:, 1] - row.y)
            if d.min() <= 1.0:
                ball_boxes[f] = b[int(d.argmin())]
    return boxes, ball_boxes, n_hit / max(n_rows, 1)


# ------------------------------------------------------------------ geometry helpers
def to_image(H, pts):
    """pitch (m) -> image pixels through the inverse of the image -> pitch homography."""
    Hi = np.linalg.inv(H)
    q = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ Hi.T
    ok = q[:, 2] > 1e-9
    return q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], ok


def pitch_px(x, y):
    return int(round(MX + x * PX)), int(round(PY0 + y * PX))


def pitch_lines(step=0.5):
    from render_debug import pitch_polylines
    return pitch_polylines(step)


LINES = None


def draw_lines_image(img, H, scale, color=(255, 255, 255), thick=1):
    global LINES
    LINES = LINES or pitch_lines()
    h, w = img.shape[:2]
    for pl in LINES:
        p, ok = to_image(H, pl)
        p = p * scale
        inside = ok & (p[:, 0] > -w) & (p[:, 0] < 2 * w) & (p[:, 1] > -h) & (p[:, 1] < 2 * h)
        for a, b in zip(range(len(p) - 1), range(1, len(p))):
            if inside[a] and inside[b]:
                cv2.line(img, tuple(np.round(p[a]).astype(int)), tuple(np.round(p[b]).astype(int)), color, thick, cv2.LINE_AA)


def draw_pitch(canvas):
    """Drawn pitch 105 x 68 m with calm mowing bands."""
    x0, y0 = pitch_px(0, 0)
    x1, y1 = pitch_px(L, W)
    cv2.rectangle(canvas, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12), GRASS, -1)
    for i in range(10):
        if i % 2:
            a, _ = pitch_px(i * L / 10, 0)
            b, _ = pitch_px((i + 1) * L / 10, 0)
            cv2.rectangle(canvas, (a, y0), (b, y1), GRASS2, -1)
    global LINES
    LINES = LINES or pitch_lines()
    for pl in LINES:
        pts = np.array([pitch_px(x, y) for x, y in pl], np.int32)
        cv2.polylines(canvas, [pts], False, CHALK, 2, cv2.LINE_AA)
    for gx, d in ((0, -1), (L, 1)):           # goals
        a = pitch_px(gx, W / 2 - 3.66)
        b = pitch_px(gx + d * 1.5, W / 2 + 3.66)
        cv2.rectangle(canvas, (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1]), CHALK, 2, cv2.LINE_AA)
    cv2.circle(canvas, pitch_px(L / 2, W / 2), 3, CHALK, -1, cv2.LINE_AA)
    for gx in (11, L - 11):
        cv2.circle(canvas, pitch_px(gx, W / 2), 3, CHALK, -1, cv2.LINE_AA)


def label(img, text, org, scale=0.42, color=INK, thick=1, bg=None):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + 3), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def short_id(track):
    s = str(track)
    return s.split("_", 1)[1] if "_" in s else s


DISP = dict(TEAM)          # display colour per pipeline team id, set per clip by Clip.choose_palette()
NUM = {0: 1, 1: 2}         # display number per pipeline team id ("Team 1" is always the blue one)


def colour(role, team):
    return REF if role in ("referee", "goalkeeper") else DISP.get(int(team), TEAM[-1])


def possession_by_frame(tr):
    """Team on the ball per processed frame (-1 = none) with the possession rule of stage 2 (team_shape.possession on
    the smoothed tracks, pipeline team ids). Display only; nothing is recomputed in the pipeline."""
    import tempfile
    import build_playbook as bp
    import team_shape as ts
    with tempfile.NamedTemporaryFile("w", suffix=".csv", dir=bench.CACHE, delete=False) as fh:
        tr.to_csv(fh.name, index=False)
    try:
        d = bp.load(fh.name, 0)
    finally:
        Path(fh.name).unlink()
    frames = np.sort(d.frame.unique())
    times = d.drop_duplicates("frame").set_index("frame").t.reindex(frames).values
    return {int(k): int(v) for k, v in ts.possession(d, frames, times).items()}


# ------------------------------------------------------------------ per-frame state (interpolated)
class Clip:
    def __init__(self, split, clip):
        self.split, self.clip = split, clip
        self.tr, self.H = load_clip(split, clip)
        self.n = len(list((ROOT / "data" / "gsr" / split / clip / "img1").glob("*.jpg")))
        self.frames = sorted(self.H)
        dets = detect(split, clip, self.frames)
        self.box, self.ball_box, self.match_rate = attach_boxes(self.tr, self.H, dets)
        pe = self.tr[self.tr.role != "ball"]
        self.by_frame = {int(f): g for f, g in pe.groupby("frame")}
        b = self.tr[self.tr.role == "ball"]
        self.ball = {int(r.frame): (r.x, r.y) for r in b.itertuples()}
        self.pos = {(int(r.frame), r.track): (r.x, r.y) for r in pe.itertuples()}
        self.C = camera_position(split, clip)
        self.choose_palette()
        self.own = possession_by_frame(self.tr)
        self.lr = bench.lr_mapping(self.tr)          # pipeline team -> 0 defends x = 0, 1 defends x = L

    def choose_palette(self, n_frames=40):
        """Team ids are arbitrary. Give blue to the team whose shirts (pipeline boxes, torso) look bluer, so the dots match
        the picture. Uses only pipeline output."""
        img_dir = ROOT / "data" / "gsr" / self.split / self.clip / "img1"
        sums = {0: [], 1: []}
        for f in self.frames[:: max(1, len(self.frames) // n_frames)]:
            g = self.by_frame.get(f)
            if g is None:
                continue
            img = cv2.imread(str(img_dir / f"{f + 1:06d}.jpg"))
            for r in g.itertuples():
                b = self.box.get((f, r.track))
                if b is None or r.role != "player" or int(r.team) not in sums:
                    continue
                x0, y0, x1, y1 = b.astype(int)
                h, w = y1 - y0, x1 - x0
                t = img[y0 + int(0.15 * h):y0 + int(0.6 * h), x0 + int(0.2 * w):x0 + int(0.8 * w)]
                if t.size:
                    sums[int(r.team)].append(t.reshape(-1, 3).mean(0))
        DISP.clear(); DISP.update(TEAM)
        NUM.clear(); NUM.update({0: 1, 1: 2})
        if sums[0] and sums[1]:
            blu = {k: float(np.mean(v, 0)[0] - np.mean(v, 0)[2]) for k, v in sums.items()}   # B - R
            if blu[1] > blu[0]:                      # the bluer shirts are drawn blue and called Team 1
                DISP[0], DISP[1] = ORANGE, BLUE
                NUM[0], NUM[1] = 2, 1
        self.palette = {k: ("blue" if DISP[k] == BLUE else "orange") for k in (0, 1)}

    def H_at(self, f):
        if f in self.H:
            return self.H[f]
        for d in (1, -1, 2, -2):
            if f - d in self.H:
                return self.H[f - d]
        return None

    def people(self, f):
        """Rows for frame f; odd frames: tracks present in both neighbours, positions and boxes interpolated."""
        if f in self.by_frame:
            g = self.by_frame[f]
            return [(r.track, r.role, int(r.team), r.x, r.y, self.box.get((f, r.track))) for r in g.itertuples()]
        a, b = self.by_frame.get(f - 1), self.by_frame.get(f + 1)
        if a is None or b is None:
            src = a if a is not None else b
            ff = f - 1 if a is not None else f + 1
            return [] if src is None else [(r.track, r.role, int(r.team), r.x, r.y, self.box.get((ff, r.track))) for r in src.itertuples()]
        nb = {r.track: r for r in b.itertuples()}
        out = []
        for r in a.itertuples():
            s = nb.get(r.track)
            if s is None:
                continue
            b0, b1 = self.box.get((f - 1, r.track)), self.box.get((f + 1, r.track))
            bx = (b0 + b1) / 2 if b0 is not None and b1 is not None else (b0 if b0 is not None else b1)
            out.append((r.track, r.role, int(r.team), (r.x + s.x) / 2, (r.y + s.y) / 2, bx))
        return out

    def ball_at(self, f):
        if f in self.ball:
            return self.ball[f]
        a, b = self.ball.get(f - 1), self.ball.get(f + 1)
        if a is not None and b is not None:
            return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        return None

    def path(self, track, f, seconds):
        fs = [g for g in range(int(f - seconds * FPS), f + 1) if g % STRIDE == 0 and (g, track) in self.pos]
        return [self.pos[(g, track)] for g in fs]

    def carrier(self, people, ball):
        if ball is None:
            return None
        best, dmin = None, CARRIER_M
        for t, role, team, x, y, _ in people:
            if role == "referee":
                continue
            d = np.hypot(x - ball[0], y - ball[1])
            if d <= dmin:
                best, dmin = t, d
        return best


    def last_lines(self, people):
        """x of the rearmost outfield player per team, only for teams with >= LAST_LINE_MIN outfield players."""
        out = {}
        for team in (0, 1):
            xs = [x for t, role, tm, x, y, _ in people if role == "player" and tm == team]
            if len(xs) >= LAST_LINE_MIN:
                out[team] = min(xs) if self.lr.get(team, team) == 0 else max(xs)
        return out


# ------------------------------------------------------------------ drawing
def foot_ellipse(H, xy, box, s):
    """Ellipse at the foot point: a circle around the pitch position projected into the picture (perspective),
    scaled so that its width equals the box width. Returns (centre, axes, angle) in output pixels or None."""
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    q, ok = to_image(H, np.c_[xy[0] + np.cos(ang), xy[1] + np.sin(ang)])
    if not ok.all():
        return None
    q = (q * s).astype(np.float32)
    (_, _), (w0, h0), a = cv2.fitEllipse(q)
    wid = np.ptp(q[:, 0])
    if wid < 1:
        return None
    k = (box[2] - box[0]) * s / wid
    centre = (int(round((box[0] + box[2]) / 2 * s)), int(round(box[3] * s)))
    return centre, (max(1, int(round(w0 * k / 2))), max(1, int(round(h0 * k / 2)))), a


def outlined(img, text, org, scale):
    """White 1 px text with a 1 px dark outline: the same text shifted by 1 px in every direction
    (a thicker stroke would also widen OpenCV's glyph advance and split the characters)."""
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(img, text, (org[0] + dx, org[1] + dy), FONT, scale, EDGE, 1, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, INK, 1, cv2.LINE_AA)


LABEL_ALPHA, LABEL_PAD = 0.55, 3            # TV position labels: black box at 55 % opacity, 3 px around the text


def pos_label(img, text, cx, ybottom, scale=0.42):
    """White text centred at cx, bottom edge of its box at ybottom, on a semi-transparent black box. Returns the top edge."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    cx = int(np.clip(cx, tw // 2 + LABEL_PAD + 1, img.shape[1] - tw // 2 - LABEL_PAD - 2))   # keep it inside the picture
    x0, x1 = cx - tw // 2 - LABEL_PAD, cx + tw // 2 + (tw % 2) + LABEL_PAD
    y1 = ybottom
    y0 = y1 - th - base - 2 * LABEL_PAD
    h, w = img.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if xb > xa and yb > ya:
        img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - LABEL_ALPHA)).astype(np.uint8)   # black at LABEL_ALPHA
    cv2.putText(img, text, (cx - tw // 2, y1 - LABEL_PAD - base), FONT, scale, INK, 1, cv2.LINE_AA)
    return y0


def draw_top(img_full, c, f, people, carrier, lines=True, boxes=True, ids=False, pos="ball"):
    s = OUT_W / img_full.shape[1]
    top = cv2.resize(img_full, (OUT_W, int(round(img_full.shape[0] * s))), interpolation=cv2.INTER_AREA)
    H = c.H_at(f)
    if lines and H is not None:
        ov = top.copy()
        draw_lines_image(ov, H, s, (0, 225, 255), 2)        # pitch model of the pipeline: yellow
        top = cv2.addWeighted(ov, 0.7, top, 0.3, 0)
    if H is not None:                                   # last outfield player per team, across the pitch
        for team, xl in c.last_lines(people).items():
            q, ok = to_image(H, [(xl, y) for y in np.linspace(0, W, 69)])
            q = q * s
            for a in range(len(q) - 1):
                if ok[a] and ok[a + 1] and np.all(np.abs(q[a:a + 2]) < 4 * OUT_W):
                    cv2.line(top, tuple(np.round(q[a]).astype(int)), tuple(np.round(q[a + 1]).astype(int)),
                             DISP[team], 1, cv2.LINE_AA)
    if boxes:
        for t, role, team, x, y, bx in people:          # ellipses first, so boxes and labels lie on top
            if bx is None or H is None:
                continue
            e = foot_ellipse(H, (x, y), bx, s)
            if e is not None:
                cv2.ellipse(top, e[0], e[1], e[2], 0, 360, colour(role, team), 2, cv2.LINE_AA)
        for t, role, team, x, y, bx in people:
            if bx is None:
                continue
            col = colour(role, team)
            p = np.round(bx * s).astype(int)
            cv2.rectangle(top, (p[0], p[1]), (p[2], p[3]), col, 1, cv2.LINE_AA)
            if ids:
                label(top, short_id(t), (p[0], p[1] - 3), 0.36, (255, 255, 255), 1, bg=col)
        bb = c.ball_box.get(f) if f % STRIDE == 0 else None
        ball = c.ball_at(f)
        if bb is not None:
            p = np.round(bb * s).astype(int)
            cv2.rectangle(top, (p[0] - 2, p[1] - 2), (p[2] + 2, p[3] + 2), (255, 255, 255), 1, cv2.LINE_AA)
        elif ball is not None and H is not None:
            q, ok = to_image(H, [ball])
            if ok[0]:
                cv2.circle(top, tuple(np.round(q[0] * s).astype(int)), 7, (255, 255, 255), 1, cv2.LINE_AA)
        for t, role, team, x, y, bx in people:          # position labels last, so no box or ball marker crosses them
            if bx is None or role == "referee" or not (pos == "all" or t == carrier):
                continue
            p = np.round(bx * s).astype(int)
            pos_label(top, f"{x:.1f} x {y:.1f}", (p[0] + p[2]) // 2, p[1] - 3)
    return top


def draw_bottom(c, f, people, carrier):
    canvas = np.full((OUT_H - TOP_H, OUT_W, 3), 24, np.uint8)
    full = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    full[TOP_H:] = canvas
    # header, light bar with black thin text: tracked players (both teams), team on the ball, legend
    cv2.rectangle(full, (0, TOP_H), (OUT_W, TOP_H + HEAD_H), HEAD_BG, -1)
    yc = TOP_H + HEAD_H // 2
    n = sum(1 for t, role, *_ in people if role in ("player", "goalkeeper"))
    label(full, f"Top-Down View: {n} Players", (MX, yc + 7), 0.6, BLACK, 1)
    team = c.own.get(f - f % STRIDE, -1)
    if team in (0, 1):
        txt = f"Ball: Team {NUM[team]}"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.6, 1)
        label(full, txt, (OUT_W // 2 - tw // 2, yc + 7), 0.6, BLACK, 1)
    draw_legend(full)
    draw_topview(full, c, f, people, carrier)
    return full


def draw_legend(full, scale=0.57):
    """Legend at the top right of the header: units, grid, colour dots for the two teams and the ball."""
    x = OUT_W - MX - 290
    label(full, "Coordinates in metres", (x, TOP_H + 18), scale, BLACK, 1)
    label(full, f"Grid: {GRID_M} m", (x, TOP_H + 38), scale, BLACK, 1)
    y, xx = TOP_H + 58, x
    inv = {v: k for k, v in NUM.items()}
    for txt, col in (("Team 1", DISP[inv[1]]), ("Team 2", DISP[inv[2]]), ("Ball", (255, 255, 255))):
        cv2.circle(full, (xx + 6, y - 6), 6, col, -1, cv2.LINE_AA)
        cv2.circle(full, (xx + 6, y - 6), 6, EDGE, 1, cv2.LINE_AA)
        label(full, txt, (xx + 17, y), scale, BLACK, 1)
        xx += 17 + cv2.getTextSize(txt, FONT, scale, 1)[0][0] + 18


def draw_grid(canvas, scale=0.5):
    """Thin 10 m coordinate grid over the drawn pitch; small metre numbers along the left and bottom edges."""
    x0, y0 = pitch_px(0, 0)
    x1, y1 = pitch_px(L, W)
    for gx in range(GRID_M, int(L) + 1, GRID_M):
        cv2.line(canvas, (pitch_px(gx, 0)[0], y0), (pitch_px(gx, 0)[0], y1), GRID, 1, cv2.LINE_8)
    for gy in range(GRID_M, int(W) + 1, GRID_M):
        cv2.line(canvas, (x0, pitch_px(0, gy)[1]), (x1, pitch_px(0, gy)[1]), GRID, 1, cv2.LINE_8)
    for gy in range(0, int(W) + 1, GRID_M):                       # left edge: y in metres
        label(canvas, str(gy), (x0 + 3, pitch_px(0, gy)[1] + (16 if gy == 0 else -4)), scale, BLACK, 1)
    for gx in range(GRID_M, int(L) + 1, GRID_M):                  # bottom edge: x in metres
        label(canvas, str(gx), (pitch_px(gx, 0)[0] + 3, y1 - 5), scale, BLACK, 1)


def draw_topview(full, c, f, people, carrier, scale=1.0):
    """Drawn pitch with paths, people, track numbers, ball and ball carrier (uses MX, PX, PY0 of this module)."""
    draw_pitch(full)
    draw_grid(full)
    k = scale
    # paths of the last 3 s: raw polyline through the tracks.csv positions, 2 px, full team colour, no fading
    for t, role, team, *_ in people:
        pts = c.path(t, f, TRAIL_S)
        if len(pts) < 2:
            continue
        cv2.polylines(full, [np.array([pitch_px(*q) for q in pts], np.int32)], False, colour(role, team),
                      max(1, round(2 * k)), cv2.LINE_8)
    # ball trail, white: no line across a gap in tracks.csv or a jump of more than BALL_JUMP_M per frame
    bt = [(g, c.ball[g]) for g in range(int(f - BALL_TRAIL_S * FPS), f + 1) if g in c.ball]
    for (g0, a), (g1, b) in zip(bt[:-1], bt[1:]):
        if g1 - g0 > STRIDE or np.hypot(b[0] - a[0], b[1] - a[1]) > BALL_JUMP_M * (g1 - g0):
            continue
        cv2.line(full, pitch_px(*a), pitch_px(*b), (255, 255, 255), max(1, round(2 * k)), cv2.LINE_8)
    # last outfield player per team: thin line across the pitch, no label
    for team, xl in c.last_lines(people).items():
        cv2.line(full, pitch_px(xl, 0), pitch_px(xl, W), DISP[team], 1, cv2.LINE_8)
    # people: plain filled circles with a 1 px dark rim; referees and goalkeepers black
    for t, role, team, x_, y_, _ in sorted(people, key=lambda p: p[1] in ("referee", "goalkeeper")):
        col = colour(role, team)
        p = pitch_px(x_, y_)
        r_ = round(7 * k)
        cv2.circle(full, p, r_, col, -1, cv2.LINE_AA)
        cv2.circle(full, p, r_, EDGE, 1, cv2.LINE_AA)
        outlined(full, f"P{short_id(t)}", (p[0] + r_ + 3, p[1] - r_ + 3), 0.51 * k)
    ball = c.ball_at(f)
    if ball is not None:
        p = pitch_px(*ball)
        cv2.circle(full, p, round(5 * k), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(full, p, round(5 * k), EDGE, 1, cv2.LINE_AA)


def render_frame(c, f, img, pos="ball"):
    people = c.people(f)
    carrier = c.carrier(people, c.ball_at(f))
    full = draw_bottom(c, f, people, carrier)
    top = draw_top(img, c, f, people, carrier, pos=pos)
    full[:top.shape[0]] = top[:TOP_H]
    return full


def write_video(c, path, pos="ball"):
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (OUT_W, OUT_H))
    if not vw.isOpened():
        raise SystemExit("H.264 writer (avc1) not available in this OpenCV build")
    img_dir = ROOT / "data" / "gsr" / c.split / c.clip / "img1"
    for f in range(c.n):
        vw.write(render_frame(c, f, cv2.imread(str(img_dir / f"{f + 1:06d}.jpg")), pos))
    vw.release()


def main():
    global KEY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--frames", default="", help="only write these frames as PNG (comma separated), no video")
    ap.add_argument("--key", default=KEY, help="pipeline key of the cached benchmark output to draw (default: frozen 897cfdb4d6)")
    ap.add_argument("--suffix", default="", help="extra file-name suffix, e.g. _v2")
    ap.add_argument("--name", default="", help="replace the whole file-name suffix (e.g. _v4 -> <clip>_demo_v4.mp4)")
    ap.add_argument("--pos", choices=["all", "ball"], default="ball",
                    help="pitch position above the head: every person (suffix _a) or only the player on the ball (_b)")
    a = ap.parse_args()
    KEY = a.key
    suf = a.name or ("_a" if a.pos == "all" else "_b") + a.suffix
    for clip in a.clips:
        c = Clip(a.split, clip)
        print(f"{clip}: boxes attached to {c.match_rate:.1%} of track rows, camera {c.C}", flush=True)
        if a.frames:
            img_dir = ROOT / "data" / "gsr" / a.split / clip / "img1"
            for f in map(int, a.frames.split(",")):
                cv2.imwrite(str(Path(a.out) / f"{clip}_{f:04d}{suf}.png"),
                            render_frame(c, f, cv2.imread(str(img_dir / f"{f + 1:06d}.jpg")), a.pos))
            continue
        out = Path(a.out) / f"{clip}_demo{suf}.mp4"
        write_video(c, out, a.pos)
        print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
