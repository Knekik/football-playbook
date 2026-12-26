"""Debug video: what does stage 1 actually see?

    python render_debug.py --video clip.mp4 --out debug.mp4
    python render_debug.py --video data/gsr/valid/SNGS-021/img1/%06d.jpg \
        --gt data/gsr/valid/SNGS-021/Labels-GameState.json --out debug.mp4 --dump-frames 0,250,500

Top:    broadcast frame with player boxes in team colour, foot points, detected pitch landmarks
        and the pitch lines projected back into the image through the estimated homography.
Bottom: top view of the whole pitch with players as dots in team colour, the ball with its trail
        and the ball carrier marked. With --gt the annotated positions are drawn as hollow rings.

The per-frame logic mirrors extract_tracks.main() step by step and reuses its functions, so the
picture shows the same homography, detections, tracks and teams the pipeline writes to tracks.csv.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

import extract_tracks as et

L, W = et.L, et.W
BGR = {0: (60, 60, 230), 1: (230, 140, 40), -1: (160, 160, 160)}  # team 0 red, team 1 blue, unknown grey
REF, BALL, LINE, CARRIER, GT = (0, 220, 255), (255, 255, 255), (0, 255, 255), (0, 255, 0), (255, 255, 255)
PX = 11  # pixels per metre in the top view
MARGIN = 60


def auto_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Cached:
    """Runs the pitch model once per frame and keeps the result, so the landmarks drawn are exactly
    the ones extract_tracks.pitch_homography() used."""

    def __init__(self, model):
        self.model, self.last = model, None

    def __call__(self, frame, **kw):
        self.last = self.model(frame, **kw)
        return self.last


def pitch_polylines(step=1.0):
    """Pitch markings as lists of points in metres."""
    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        return np.linspace(a, b, n)
    out = [seg((0, 0), (L, 0)), seg((L, 0), (L, W)), seg((L, W), (0, W)), seg((0, W), (0, 0)), seg((L / 2, 0), (L / 2, W))]
    for gx, d in ((0, 1), (L, -1)):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            x = gx + d * depth
            out += [seg((gx, W / 2 - half), (x, W / 2 - half)), seg((x, W / 2 - half), (x, W / 2 + half)),
                    seg((x, W / 2 + half), (gx, W / 2 + half))]
        th = np.linspace(-0.93, 0.93, 30)  # penalty arc outside the box
        out.append(np.c_[gx + d * (11 + 9.15 * np.cos(th)), W / 2 + 9.15 * np.sin(th)])
    th = np.linspace(0, 2 * np.pi, 90)
    out.append(np.c_[L / 2 + 9.15 * np.cos(th), W / 2 + 9.15 * np.sin(th)])
    return out


def draw_projected_lines(img, H, lines, scale):
    """Project pitch markings into the image with the inverse homography."""
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return
    h, w = img.shape[:2]
    for pl in lines:
        hom = np.c_[pl, np.ones(len(pl))] @ Hinv.T
        ok = hom[:, 2] > 1e-6  # in front of the camera
        p = hom[:, :2] / np.where(ok, hom[:, 2], 1)[:, None] * scale
        ok &= (p[:, 0] > -w) & (p[:, 0] < 2 * w) & (p[:, 1] > -h) & (p[:, 1] < 2 * h)
        for i in range(len(p) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(img, tuple(int(v) for v in p[i]), tuple(int(v) for v in p[i + 1]), LINE, 1, cv2.LINE_AA)


def top_view_base(lines):
    h, w = int(W * PX) + 2 * MARGIN, int(L * PX) + 2 * MARGIN
    img = np.full((h + h % 2, w + w % 2, 3), (40, 90, 40), np.uint8)
    for pl in lines:
        cv2.polylines(img, [(pl * PX + MARGIN).astype(np.int32)], False, (200, 220, 200), 1, cv2.LINE_AA)
    return img


def tv(x, y):
    return int(round(x * PX + MARGIN)), int(round(y * PX + MARGIN))


def load_gt(path):
    """SoccerNet-GSR labels -> {frame index (0-based): [(x, y, role, team)]} in this project's pitch frame
    (origin top-left corner, GSR has the origin at the centre spot)."""
    d = json.loads(Path(path).read_text())
    idx = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
    out = {}
    for a in d["annotations"]:
        bp = a.get("bbox_pitch")
        if a.get("supercategory") != "object" or not bp or a["image_id"] not in idx:
            continue
        at = a.get("attributes") or {}
        out.setdefault(idx[a["image_id"]], []).append(
            (bp["x_bottom_middle"] + L / 2, bp["y_bottom_middle"] + W / 2, at.get("role"), at.get("team")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file or image pattern such as img1/%%06d.jpg")
    ap.add_argument("--player-model", default="data/weights/football-player-detection.pt")
    ap.add_argument("--pitch-model", default="data/weights/football-pitch-detection.pt")
    ap.add_argument("--ball-model", default="data/weights/football-ball-detection-gsr46.pt")
    ap.add_argument("--out", default="debug.mp4")
    ap.add_argument("--gt", help="Labels-GameState.json: draw annotated positions as rings in the top view")
    ap.add_argument("--dump-frames", default="", help="comma separated frame numbers to save as PNG next to --out")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many source frames (0 = all)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--kp-conf", type=float, default=0.5)
    ap.add_argument("--radius", type=float, default=2.5, help="max player-ball distance for the ball carrier (m)")
    ap.add_argument("--trail", type=float, default=2.0, help="length of the ball trail in seconds")
    ap.add_argument("--width", type=int, default=1280, help="output width in pixels")
    ap.add_argument("--fps", type=float, default=0, help="source fps (0 = ask the container, 25 for image sequences)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--registration", default="video", choices=["video", "frame"], help="as in extract_tracks.py")
    a = ap.parse_args()
    device = a.device or auto_device()
    torch.manual_seed(0); np.random.seed(0)

    det, pitch = YOLO(a.player_model), Cached(YOLO(a.pitch_model))
    ball_model = YOLO(a.ball_model) if a.ball_model else None
    roles = {i: et.ROLE_BY_NAME[n.lower()] for i, n in det.names.items() if n.lower() in et.ROLE_BY_NAME}
    gt = load_gt(a.gt) if a.gt else {}
    dump = {int(v) for v in a.dump_frames.split(",") if v.strip()}

    registered = None
    if a.registration == "video":   # same first pass as extract_tracks.main()
        from stage1 import homography as hg
        registered = hg.register_video(a.video, lambda fr: et.pitch_landmarks(pitch, fr, device), et.PITCH_VERTICES, a.stride,
                                       et.frame_hist, et.is_scene_cut, lambda xy, conf: et.homography_from_landmarks(xy, conf, a.kp_conf),
                                       max_frames=a.max_frames)

    # ---- pass 1: same per-frame steps as extract_tracks.main(), but keep what is needed for drawing
    cap = cv2.VideoCapture(a.video)
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows, feats, per_frame = [], {}, {}
    prev_hist, segment, f = None, 0, -1
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_frames and f + 1 >= a.max_frames):
            break
        f += 1
        if f % a.stride:
            continue
        hist = et.frame_hist(frame)
        if et.is_scene_cut(prev_hist, hist):
            segment += 1
        prev_hist = hist
        rec = per_frame[f] = dict(segment=segment, H=None, kp=None, boxes=[], ball=None)

        kp_now = et.pitch_landmarks(pitch, frame, device)      # also fills pitch.last for drawing
        if registered is not None:
            rec["H"] = H = registered.get(f)
        else:
            rec["H"] = H = None if kp_now is None else et.homography_from_landmarks(*kp_now, a.kp_conf)
        res = pitch.last[0]
        if res.keypoints is not None and res.keypoints.xy.shape[0] and res.keypoints.conf is not None:
            rec["kp"] = (res.keypoints.xy[0].cpu().numpy(), res.keypoints.conf[0].cpu().numpy())
        if H is None:
            continue
        r = det.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(roles),
                      conf=a.conf, imgsz=a.imgsz, device=device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(cls), -1)
        t = f / fps

        ball_box = None
        if ball_model is not None:
            b = ball_model(frame, conf=a.conf, imgsz=a.imgsz, device=device, verbose=False)[0].boxes
            if b is not None and len(b):
                ball_box = b.xyxy[int(b.conf.argmax())].cpu().numpy()
        else:
            cand = [i for i in range(len(cls)) if roles[cls[i]] == "ball"]
            if cand:
                ball_box = xyxy[max(cand, key=lambda i: conf[i])]
        if ball_box is not None:
            bx, by = et.to_pitch(H, [((ball_box[0] + ball_box[2]) / 2, ball_box[3])])[0]
            inside = -2 <= bx <= L + 2 and -2 <= by <= W + 2
            rec["ball"] = (ball_box, float(bx), float(by), inside)
            if inside:
                rows.append((f, t, segment, "ball", "ball", bx, by))

        people = [i for i in range(len(cls)) if roles[cls[i]] != "ball" and ids[i] >= 0]
        feet = et.to_pitch(H, [((xyxy[i, 0] + xyxy[i, 2]) / 2, xyxy[i, 3]) for i in people])
        for i, (x, y) in zip(people, feet):
            if not (-3 <= x <= L + 3 and -3 <= y <= W + 3):
                rec["boxes"].append((xyxy[i], None))  # detected but dropped by the pipeline
                continue
            if roles[cls[i]] == "player":
                ft = et.jersey_feature(frame, xyxy[i])
                if ft is not None:
                    feats[len(rows)] = ft
            rec["boxes"].append((xyxy[i], len(rows)))
            rows.append((f, t, segment, f"{segment}_{ids[i]}", roles[cls[i]], x, y))
        if len(per_frame) % 100 == 0:
            print(f"pass 1: frame {f}", flush=True)
    cap.release()
    n_src = f + 1

    df = pd.DataFrame(rows, columns=["frame", "t", "segment", "track", "role", "x", "y"])
    df = et.assign_teams(df, feats) if len(df) else df.assign(team=-1)

    # ---- pass 2: draw
    lines = pitch_polylines()
    base = top_view_base(lines)
    cap = cv2.VideoCapture(a.video)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {a.video}")
    s = a.width / frame.shape[1]
    th = int(round(frame.shape[0] * s)); th += th % 2
    bw = a.width
    bh = int(round(base.shape[0] * bw / base.shape[1])); bh += bh % 2
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (a.width, th + bh))
    trail_n = max(1, int(a.trail * fps / a.stride))
    trail, usable, f = [], 0, 0
    while ok and f < n_src:
        if f in per_frame:
            rec = per_frame[f]
            top = cv2.resize(frame, (a.width, th))
            bot = base.copy()
            if trail and trail[-1][0] != rec["segment"]:
                trail = []
            if rec["kp"] is not None:
                for (x, y), c in zip(*rec["kp"]):
                    if x > 1 and y > 1:
                        good = c > a.kp_conf
                        cv2.circle(top, (int(x * s), int(y * s)), 5 if good else 3, (255, 0, 255) if good else (120, 0, 120), -1 if good else 1, cv2.LINE_AA)
            if rec["H"] is not None:
                usable += 1
                draw_projected_lines(top, rec["H"], lines, s)
            # ball carrier: nearest team player within --radius, as in build_playbook.touches()
            carrier, ball = None, rec["ball"]
            if ball is not None and ball[3]:
                best = a.radius
                for _, ri in rec["boxes"]:
                    if ri is not None and df.at[ri, "team"] in (0, 1):
                        d = float(np.hypot(df.at[ri, "x"] - ball[1], df.at[ri, "y"] - ball[2]))
                        if d <= best:
                            best, carrier = d, ri
            for x, y, role, team in gt.get(f, []):
                if role == "ball":
                    cv2.drawMarker(bot, tv(x, y), GT, cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA)
                else:
                    cv2.circle(bot, tv(x, y), 10, GT, 1, cv2.LINE_AA)
            for box, ri in rec["boxes"]:
                x1, y1, x2, y2 = (int(v * s) for v in box)
                if ri is None:
                    cv2.rectangle(top, (x1, y1), (x2, y2), (90, 90, 90), 1)
                    continue
                role, team = df.at[ri, "role"], int(df.at[ri, "team"])
                col = REF if role == "referee" else BGR[team]
                cv2.rectangle(top, (x1, y1), (x2, y2), col, 2)
                cv2.circle(top, ((x1 + x2) // 2, y2), 4, col, -1, cv2.LINE_AA)
                cv2.putText(top, str(df.at[ri, "track"]).split("_")[-1] + ("T" if role == "goalkeeper" else ""),
                            (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                p = tv(df.at[ri, "x"], df.at[ri, "y"])
                cv2.circle(bot, p, 7, col, -1, cv2.LINE_AA)
                if role == "goalkeeper":
                    cv2.circle(bot, p, 10, col, 2, cv2.LINE_AA)
                if ri == carrier:
                    cv2.circle(bot, p, 14, CARRIER, 2, cv2.LINE_AA)
                    cv2.rectangle(top, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), CARRIER, 2)
            if ball is not None:
                bb = ball[0] * s
                c = (int((bb[0] + bb[2]) / 2), int((bb[1] + bb[3]) / 2))
                cv2.circle(top, c, 9, BALL if ball[3] else (90, 90, 90), 2, cv2.LINE_AA)
                if ball[3]:
                    trail.append((rec["segment"], ball[1], ball[2]))
            trail = trail[-trail_n:]
            for i in range(1, len(trail)):
                cv2.line(bot, tv(*trail[i - 1][1:]), tv(*trail[i][1:]), (0, 165, 255), 2, cv2.LINE_AA)
            if ball is not None and ball[3]:
                cv2.circle(bot, tv(ball[1], ball[2]), 5, BALL, -1, cv2.LINE_AA)
                cv2.circle(bot, tv(ball[1], ball[2]), 5, (0, 0, 0), 1, cv2.LINE_AA)
            label = f"frame {f}  t={f / fps:5.1f}s  seg {rec['segment']}"
            if rec["H"] is None:
                label += "  KEINE HOMOGRAPHIE (Frame verworfen)"
            cv2.putText(top, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(top, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255) if rec["H"] is not None else (0, 0, 255), 2, cv2.LINE_AA)
            canvas = np.vstack([top, cv2.resize(bot, (bw, bh), interpolation=cv2.INTER_AREA)])
            vw.write(canvas)
            if f in dump:
                cv2.imwrite(str(out.with_name(f"{out.stem}_f{f:06d}.png")), canvas)
        ok, frame = cap.read()
        f += 1
    vw.release(); cap.release()
    print(f"{usable}/{len(per_frame)} frames with homography, {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
