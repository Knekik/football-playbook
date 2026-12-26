"""Stage 1: broadcast video -> player/ball positions in pitch coordinates (metres).

    python extract_tracks.py --video match.mp4 \
        --player-model football-player-detection.pt \
        --pitch-model football-pitch-detection.pt --out tracks.csv

Models
  --player-model  YOLO detector. Either a football-specific model with classes
                  ball / goalkeeper / player / referee, or plain COCO weights
                  (e.g. yolo26m.pt: person + sports ball) as a rough fallback.
  --pitch-model   YOLO *pose* model predicting the 32 pitch landmarks defined in
                  PITCH_VERTICES below (the Roboflow "football-field-detection"
                  keypoint layout). Needed for the camera -> pitch homography.
  --ball-model    optional dedicated ball detector (the ball is small; a separate
                  model at higher resolution finds it far more often).
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ultralytics import YOLO

L, W = 105.0, 68.0  # pitch size in metres (assumed; real pitches vary a little)
_PB_W, _PB_L, _GB_W, _GB_L, _R, _SPOT = 40.32, 16.5, 18.32, 5.5, 9.15, 11.0

# 32 landmarks, same order as the Roboflow football-field-detection keypoints.
# Landmarks 10, 11, 18, 19 are where the penalty arc meets the penalty area line (7.31 m from the middle),
# not 9.16 m as in the Roboflow configuration: measured on GSR valid (error vectors pointed exactly there).
_ARC = float(np.sqrt(_R ** 2 - (_PB_L - _SPOT) ** 2))
PITCH_VERTICES = np.array([
    (0, 0), (0, (W - _PB_W) / 2), (0, (W - _GB_W) / 2), (0, (W + _GB_W) / 2),
    (0, (W + _PB_W) / 2), (0, W),
    (_GB_L, (W - _GB_W) / 2), (_GB_L, (W + _GB_W) / 2), (_SPOT, W / 2),
    (_PB_L, (W - _PB_W) / 2), (_PB_L, W / 2 - _ARC), (_PB_L, W / 2 + _ARC),
    (_PB_L, (W + _PB_W) / 2),
    (L / 2, 0), (L / 2, W / 2 - _R), (L / 2, W / 2 + _R), (L / 2, W),
    (L - _PB_L, (W - _PB_W) / 2), (L - _PB_L, W / 2 - _ARC),
    (L - _PB_L, W / 2 + _ARC), (L - _PB_L, (W + _PB_W) / 2),
    (L - _SPOT, W / 2),
    (L - _GB_L, (W - _GB_W) / 2), (L - _GB_L, (W + _GB_W) / 2),
    (L, 0), (L, (W - _PB_W) / 2), (L, (W - _GB_W) / 2), (L, (W + _GB_W) / 2),
    (L, (W + _PB_W) / 2), (L, W),
    (L / 2 - _R, W / 2), (L / 2 + _R, W / 2),
], dtype=np.float32)

ROLE_BY_NAME = {"ball": "ball", "sports ball": "ball", "player": "player",
                "person": "player", "goalkeeper": "goalkeeper", "referee": "referee"}


def is_scene_cut(prev_hist, hist, thresh=0.6):
    return prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < thresh


def frame_hist(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def pitch_landmarks(pitch_model, frame, device):
    """Detected pitch landmarks (xy in pixels, confidence) in PITCH_VERTICES order, or None."""
    res = pitch_model(frame, verbose=False, device=device)[0]
    if res.keypoints is None or res.keypoints.xy.shape[0] == 0 or res.keypoints.conf is None:
        return None
    xy = res.keypoints.xy[0].cpu().numpy()
    if len(xy) != len(PITCH_VERTICES):
        raise SystemExit(f"--pitch-model predicts {len(xy)} keypoints, expected {len(PITCH_VERTICES)} pitch "
                         "landmarks. It must be a pose model trained on the football-field-detection layout.")
    return xy, res.keypoints.conf[0].cpu().numpy()


def homography_from_landmarks(xy, conf, kp_conf=0.5):
    """Single-frame homography from the landmarks alone (RANSAC), or None."""
    ok = (conf > kp_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1)
    if ok.sum() < 4:
        return None
    H, inl = cv2.findHomography(xy[ok], PITCH_VERTICES[ok], cv2.RANSAC, 1.0)  # 1 m tolerance
    if H is None or inl is None or inl.sum() < 4:
        return None
    return H


def pitch_homography(pitch_model, frame, kp_conf, device):
    """Image -> pitch homography of one frame from detected landmarks, or None (close-up, replay, crowd).

    This is the single-frame estimate (--registration frame). The default pipeline registers the whole
    video with stage1/homography.py and uses the landmarks only as starting values.
    """
    kp = pitch_landmarks(pitch_model, frame, device)
    return None if kp is None else homography_from_landmarks(*kp, kp_conf)


def to_pitch(H, pts):
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


from stage1.teams import jersey_feature, assign_teams  # noqa: E402  (Paket C)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--player-model", default="yolo26m.pt")
    ap.add_argument("--pitch-model", required=True)
    ap.add_argument("--ball-model")
    ap.add_argument("--out", default="tracks.csv")
    ap.add_argument("--stride", type=int, default=2, help="process every n-th frame")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--kp-conf", type=float, default=0.5)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps")
    ap.add_argument("--registration", default="video", choices=["video", "frame"],
                    help="video: lines + camera model + frame-to-frame motion over the whole video (stage1/homography.py); "
                         "frame: landmarks of each frame on their own")
    ap.add_argument("--tracker", default="pitch", choices=["pitch", "bytetrack"],
                    help="pitch: tracking on the pitch plane + ball trajectory selection (stage1/tracking.py, stage1/ball.py); "
                         "bytetrack: image-space ByteTrack of ultralytics and the best ball box per frame")
    ap.add_argument("--homo-out", help="CSV frame,h0..h8 with the image -> pitch homography used for each processed frame")
    a = ap.parse_args()

    det, pitch = YOLO(a.player_model), YOLO(a.pitch_model)
    ball_model = YOLO(a.ball_model) if a.ball_model else None
    roles = {i: ROLE_BY_NAME[n.lower()] for i, n in det.names.items() if n.lower() in ROLE_BY_NAME}
    if "player" not in roles.values():
        raise SystemExit(f"{a.player_model} has no player/person class: {det.names}")

    registered = None
    if a.registration == "video":   # first pass: homographies for the whole video
        from stage1 import homography as hg
        registered = hg.register_video(a.video, lambda fr: pitch_landmarks(pitch, fr, a.device), PITCH_VERTICES, a.stride,
                                       frame_hist, is_scene_cut, lambda xy, conf: homography_from_landmarks(xy, conf, a.kp_conf))

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows, feats, prev_hist, segment, f, used, homo = [], {}, None, 0, -1, 0, []
    tracker, ball_cands = None, {}      # --tracker pitch: PitchTracker of the current segment, ball candidates per segment
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        if f % a.stride:
            continue
        hist = frame_hist(frame)
        if is_scene_cut(prev_hist, hist):
            segment += 1  # track ids are only meaningful within one camera shot
            tracker = None
        prev_hist = hist

        H = registered.get(f) if registered is not None else pitch_homography(pitch, frame, a.kp_conf, a.device)
        if H is None:
            continue
        used += 1
        homo.append((f, *(H / np.linalg.norm(H)).ravel()))
        if a.tracker == "pitch":
            from stage1 import ball as ballsel, tracking
            if tracker is None:
                tracker = tracking.PitchTracker(dt=a.stride / fps)
            entry = [f, f / fps, np.zeros((0, 3))]      # ball candidates of this frame, filled below
            ball_cands.setdefault(segment, []).append(entry)
            r = det.predict(frame, classes=list(roles), conf=tracking.PARAMS["lo"], imgsz=a.imgsz, device=a.device, verbose=False)[0]
        else:
            r = det.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(roles),
                          conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(cls), -1)
        t = f / fps

        ball_box, jf = None, {}
        if a.tracker == "pitch":
            # all ball candidates of the shot are kept; the trace is chosen after the loop (stage1/ball.py)
            bc = [(xyxy[i], conf[i]) for i in range(len(cls)) if roles[cls[i]] == "ball" and conf[i] >= 0.1]
            if ball_model is not None:
                b = ball_model(frame, conf=ballsel.PARAMS["min_conf"], imgsz=a.imgsz, device=a.device, verbose=False)[0].boxes
                if b is not None and len(b):
                    bc += list(zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy()))
            if bc:
                bp = to_pitch(H, [((q[0] + q[2]) / 2, q[3]) for q, _ in bc])
                entry[2] = np.c_[bp, [c for _, c in bc]]
            keep, feet = tracking.prepare(xyxy[[roles[c] != "ball" for c in cls]], conf[[roles[c] != "ball" for c in cls]], to_pitch, H)
            pidx = np.where([roles[c] != "ball" for c in cls])[0][keep]
            ids = np.full(len(cls), -1)
            jf = {int(i): jersey_feature(frame, xyxy[i]) for i in pidx}      # shirt colour also steers the association
            app = np.array([np.full(3, np.nan) if jf[int(i)] is None else jf[int(i)][:3] for i in pidx]).reshape(-1, 3)      # Torso-Lab (stage1/teams.py liefert Torso + Rasen)
            ids[pidx] = tracker.update(feet, conf[pidx], cls[pidx], app)
        elif ball_model is not None:
            b = ball_model(frame, conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0].boxes
            if b is not None and len(b):
                ball_box = b.xyxy[int(b.conf.argmax())].cpu().numpy()
        else:
            cand = [i for i in range(len(cls)) if roles[cls[i]] == "ball"]
            if cand:
                ball_box = xyxy[max(cand, key=lambda i: conf[i])]
        if ball_box is not None:
            bx, by = to_pitch(H, [((ball_box[0] + ball_box[2]) / 2, ball_box[3])])[0]
            if -2 <= bx <= L + 2 and -2 <= by <= W + 2:
                rows.append((f, t, segment, "ball", "ball", bx, by))

        people = [i for i in range(len(cls)) if roles[cls[i]] != "ball" and ids[i] >= 0]
        feet = to_pitch(H, [((xyxy[i, 0] + xyxy[i, 2]) / 2, xyxy[i, 3]) for i in people])
        for i, (x, y) in zip(people, feet):
            if not (-3 <= x <= L + 3 and -3 <= y <= W + 3):
                continue  # bench, coaches, crowd
            if roles[cls[i]] == "player" and (a.tracker != "pitch" or conf[i] >= tracking.PARAMS["feat_conf"]):
                ft = jf[int(i)] if a.tracker == "pitch" else jersey_feature(frame, xyxy[i])
                if ft is not None:
                    feats[len(rows)] = ft
            rows.append((f, t, segment, f"{segment}_{ids[i]}", roles[cls[i]], x, y))
        if used % 200 == 0:
            print(f"frame {f}: {used} usable frames, {len(rows)} rows", flush=True)

    if a.tracker == "pitch":
        from stage1 import ball as ballsel
        for seg, items in ball_cands.items():
            pos, _ = ballsel.select(np.array([it[1] for it in items]), [it[2] for it in items])
            for it, (x, y) in zip(items, pos):
                if not np.isnan(x) and -2 <= x <= L + 2 and -2 <= y <= W + 2:
                    rows.append((it[0], it[1], seg, "ball", "ball", x, y))
    df = pd.DataFrame(rows, columns=["frame", "t", "segment", "track", "role", "x", "y"])
    if a.tracker == "pitch":    # one role per track (the detector flips between player / goalkeeper / referee)
        from stage1 import tracking
        df = tracking.vote_roles(df)
    df = assign_teams(df, feats)
    df.round(3).to_csv(a.out, index=False)
    if a.homo_out:
        pd.DataFrame(homo, columns=["frame"] + [f"h{i}" for i in range(9)]).to_csv(a.homo_out, index=False, float_format="%.10g")
    print(f"{used} usable frames of {f + 1} -> {len(df)} rows in {a.out}")


if __name__ == "__main__":
    main()
