"""Stills for an explainer video, all from one frame of a demo clip, 1920 x 1080 PNG, into data/demo/stills/.

    python dev/demo_stills.py --clip SNGS-085 --frame 200

(a) raw TV frame
(b) person and ball boxes of the pipeline (detector boxes attached to the cached tracks)
(c) segmented pitch lines (stage1/homography.line_mask) and the pitch model projected with the pipeline homography
(d) shirt crops of six players: crop, grass mask (stage1/teams, GRASS_TAU), torso region, resulting colour
(e) top view of this frame
plus camera.txt: pan, tilt, focal length (stage1/homography.ptz_of with the camera position of the registration)
and the homography matrix of this frame.
Only pipeline output is drawn.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_demo as rd  # noqa: E402
from stage1 import homography as hg, teams  # noqa: E402

W_OUT, H_OUT = 1920, 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX


def caption(img, text):
    cv2.rectangle(img, (0, 0), (W_OUT, 54), (28, 28, 28), -1)
    cv2.putText(img, text, (28, 37), FONT, 0.95, (235, 235, 235), 2, cv2.LINE_AA)
    return img


def still_boxes(img, c, f, people):
    out = img.copy()
    for t, role, team, x, y, bx in people:
        if bx is None:
            continue
        p = np.round(bx).astype(int)
        cv2.rectangle(out, (p[0], p[1]), (p[2], p[3]), (0, 215, 255) if role != "referee" else (200, 200, 200), 2, cv2.LINE_AA)
    bb = c.ball_box.get(f)
    if bb is not None:
        p = np.round(bb).astype(int)
        cv2.rectangle(out, (p[0] - 4, p[1] - 4), (p[2] + 4, p[3] + 4), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "ball", (p[2] + 8, p[1] + 4), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def still_lines(img, c, f):
    mask, _ = hg.line_mask(img)
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = (img * 0.55).astype(np.uint8)
    out[mask] = (255, 0, 255)                                   # segmented lines: magenta
    ov = out.copy()
    rd.draw_lines_image(ov, c.H[f], 1.0, (0, 255, 255), 2)      # pitch model: yellow
    return cv2.addWeighted(ov, 0.85, out, 0.15, 0)


def crop_panel(img, people, n=6):
    """Three players per team, largest boxes first; for each the crop, the grass mask and the colour."""
    cand = [p for p in people if p[1] == "player" and p[2] in (0, 1) and p[5] is not None]
    pick = []
    for team in (0, 1):
        tp = sorted([p for p in cand if p[2] == team], key=lambda p: -(p[5][3] - p[5][1]))
        pick += tp[:n // 2]
    panel = np.full((H_OUT, W_OUT, 3), 30, np.uint8)
    cw, chh = 190, 380
    gap = (W_OUT - n * cw) // (n + 1)
    for i, (t, role, team, x, y, bx) in enumerate(pick):
        x0, y0, x1, y1 = np.round(bx).astype(int)
        crop = img[max(y0, 0):y1, max(x0, 0):x1]
        cr = cv2.resize(crop, teams.CROP, interpolation=cv2.INTER_AREA)
        h, w = cr.shape[:2]
        lab = cv2.cvtColor(cr, cv2.COLOR_BGR2LAB).astype(np.float64)
        gm = teams._grass(cv2.cvtColor(cr, cv2.COLOR_BGR2HSV))
        side = np.zeros_like(gm)
        s = max(1, int(teams.SIDE * w))
        side[:, :s] = side[:, -s:] = True
        ref = gm & side if (gm & side).sum() >= 10 else gm
        ty0, ty1, tx0, tx1 = int(teams.TORSO[0] * h), int(teams.TORSO[1] * h), int(teams.TORSO[2] * w), int(teams.TORSO[3] * w)
        grass_px = np.zeros((h, w), bool)
        if ref.sum() >= 10:
            grass = np.median(lab[ref], axis=0)
            grass_px = np.linalg.norm(lab - grass, axis=2) <= teams.GRASS_TAU
        torso_keep = np.zeros((h, w), bool)
        torso_keep[ty0:ty1, tx0:tx1] = ~grass_px[ty0:ty1, tx0:tx1]
        colour_lab = lab[torso_keep].mean(axis=0)
        colour_bgr = cv2.cvtColor(np.uint8([[np.clip(colour_lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
        X = gap + i * (cw + gap)
        big = cv2.resize(crop, (cw, chh), interpolation=cv2.INTER_CUBIC)
        panel[80:80 + chh, X:X + cw] = big
        m = cr.copy()
        m[grass_px] = (255, 0, 255)                              # grass, removed: magenta
        m = cv2.resize(m, (cw, chh), interpolation=cv2.INTER_NEAREST)
        sx, sy = cw / w, chh / h
        cv2.rectangle(m, (int(tx0 * sx), int(ty0 * sy)), (int(tx1 * sx), int(ty1 * sy)), (0, 255, 255), 2)
        panel[100 + chh:100 + 2 * chh, X:X + cw] = m
        yb = 120 + 2 * chh
        cv2.rectangle(panel, (X, yb), (X + cw, yb + 110), tuple(int(v) for v in colour_bgr), -1)
        cv2.rectangle(panel, (X, yb), (X + cw, yb + 110), rd.DISP[team], 5)
        cv2.putText(panel, f"track {rd.short_id(t)}", (X, 72), FONT, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
    return panel


def still_topview(c, f, people, carrier):
    img = np.full((H_OUT, W_OUT, 3), 24, np.uint8)
    rd.PX = (H_OUT - 2 * 70) / rd.W
    rd.MX = (W_OUT - rd.L * rd.PX) / 2
    rd.PY0 = 70 + 10
    rd.draw_topview(img, c, f, people, carrier, scale=1.5)
    n = {0: 0, 1: 0}
    for t, role, team, *_ in people:
        if role in ("player", "goalkeeper") and team in n:
            n[team] += 1
    x = 40
    for k, name in ((0, "Team 1"), (1, "Team 2")):
        cv2.circle(img, (x + 12, 34), 12, rd.DISP[k], -1, cv2.LINE_AA)
        cv2.putText(img, f"{name}: {n[k]} players", (x + 34, 44), FONT, 0.95, (235, 235, 235), 2, cv2.LINE_AA)
        x += 420
    return img


def camera_text(c, f):
    H = c.H[f]
    P = np.linalg.inv(H)                                        # pitch -> image (full resolution)
    pan, tilt, logf = hg.ptz_of(P, c.C, size=(1920, 1080))
    fpx = float(np.exp(logf))
    hfov = 2 * np.degrees(np.arctan(1920 / 2 / fpx))
    Hn = H / H[2, 2]
    lines = [
        f"clip {c.clip}, frame {f} (image {f + 1:06d}.jpg, t = {f / rd.FPS:.2f} s), pipeline {rd.KEY}",
        "camera model of stage 1: fixed position, pan / tilt / zoom, principal point = image centre, no lens distortion",
        f"camera position (m, pitch coordinates, z negative = above the pitch): {np.round(c.C, 1).tolist()}",
        f"pan  : {np.degrees(pan):8.2f} deg  (0 = looking straight across the pitch)",
        f"tilt : {np.degrees(tilt):8.2f} deg  (angle of the viewing direction against the pitch plane)",
        f"zoom : focal length {fpx:8.1f} px at 1920 x 1080, horizontal field of view {hfov:.1f} deg",
        "pan / tilt / zoom recovered in closed form from this frame's homography and the camera position (stage1/homography.ptz_of); roll is not included",
        "",
        "homography image (px, 1920 x 1080) -> pitch (m; origin top-left corner of the TV picture, x along 105 m, y along 68 m), scaled to H[2,2] = 1:",
    ]
    lines += ["  " + "  ".join(f"{v: .8e}" for v in row) for row in Hn]
    Pn = P / P[2, 2]
    lines += ["", "inverse, pitch (m) -> image (px), scaled to [2,2] = 1:"]
    lines += ["  " + "  ".join(f"{v: .8e}" for v in row) for row in Pn]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="SNGS-085")
    ap.add_argument("--frame", type=int, default=200)
    ap.add_argument("--out", default="data/demo/stills")
    a = ap.parse_args()
    out = rd.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    c = rd.Clip("valid", a.clip)
    f = a.frame
    assert f in c.H, "frame must be a processed (even) frame"
    img = cv2.imread(str(rd.ROOT / "data" / "gsr" / "valid" / a.clip / "img1" / f"{f + 1:06d}.jpg"))
    assert img.shape[:2] == (H_OUT, W_OUT)
    people = c.people(f)
    carrier = c.carrier(people, c.ball_at(f))
    cv2.imwrite(str(out / "a_tv_frame.png"), img)
    cv2.imwrite(str(out / "b_boxes.png"), still_boxes(img, c, f, people))
    cv2.imwrite(str(out / "c_lines_and_pitch_model.png"), still_lines(img, c, f))
    cv2.imwrite(str(out / "d_shirt_colours.png"), crop_panel(img, people))
    cv2.imwrite(str(out / "e_top_view.png"), still_topview(c, f, people, carrier))
    (out / "camera.txt").write_text(camera_text(c, f))
    print((out / "camera.txt").read_text())


if __name__ == "__main__":
    main()
