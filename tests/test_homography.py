"""stage1/homography.py on a rendered pitch with a known panning, zooming camera."""
import cv2
import numpy as np

import extract_tracks as et
from stage1 import homography as hg

SIZE = (1920, 1080)
C_TRUE, ROLL_TRUE = np.array([53.0, 91.0, -14.0]), 0.004


def render(p):
    H = hg.h_pitch_to_image(p, C_TRUE, ROLL_TRUE, SIZE)
    img = np.full((SIZE[1], SIZE[0], 3), (40, 150, 60), np.uint8)
    img[:200] = (90, 90, 90)                                     # stands
    pts, _, gid = hg.model_points(0.25)
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    for g in np.unique(gid):
        k = (gid == g) & (q[:, 2] > 1e-6)
        uv = q[k, :2] / q[k, 2:3]
        uv = uv[(np.abs(uv) < 6000).all(1)]
        if len(uv) > 1:
            cv2.polylines(img, [np.int32(uv)], False, (235, 235, 235), 5, cv2.LINE_AA)
    return img, H


def test_registration_recovers_known_camera():
    rng = np.random.default_rng(0)
    n = 30
    cams = [np.array([-0.35 + 0.025 * i, 0.20 - 0.001 * i, np.log(2400 + 30 * i)]) for i in range(n)]
    obs, Hs_true = hg.Observations(et.PITCH_VERTICES, SIZE), []
    for i, p in enumerate(cams):
        img, H = render(p)
        Hs_true.append(H)
        q = np.c_[et.PITCH_VERTICES, np.ones(32)] @ H.T
        xy = (q[:, :2] / q[:, 2:3] + rng.normal(0, 40, (32, 2))).astype(np.float32)      # landmarks are far off, as on real footage
        vis = (q[:, 2] > 0) & (xy[:, 0] > 1) & (xy[:, 0] < SIZE[0]) & (xy[:, 1] > 1) & (xy[:, 1] < SIZE[1])
        G = None if i == 0 else Hs_true[i] @ np.linalg.inv(Hs_true[i - 1])
        obs.add(2 * i, xy, vis.astype(np.float32), G, False, hg.line_mask(img) if obs.wants_mask() else None)
    info = {}
    Hs = hg.solve(obs, info=info)
    assert len(Hs) == n
    grid = np.array([(x, y) for x in (300, 960, 1600) for y in (450, 700, 1000)], np.float32)
    err = [np.hypot(*(et.to_pitch(Hs[2 * i], grid) - et.to_pitch(np.linalg.inv(Hs_true[i]), grid)).T).max() for i in range(n)]
    assert np.median(err) < 0.8 and max(err) < 1.5, (np.median(err), max(err), info["C"])      # landmarks alone: 3 m and more
    assert np.linalg.norm(info["C"] - C_TRUE) < 4.0


def test_landmark_homography_unchanged():
    H_true = np.linalg.inv(hg.h_pitch_to_image(np.array([0.1, 0.2, np.log(2500)]), C_TRUE, 0.0, SIZE))
    q = np.c_[et.PITCH_VERTICES, np.ones(32)] @ np.linalg.inv(H_true).T
    xy = (q[:, :2] / q[:, 2:3]).astype(np.float32)
    conf = ((xy[:, 0] > 1) & (xy[:, 0] < SIZE[0]) & (xy[:, 1] > 1) & (xy[:, 1] < SIZE[1])).astype(np.float32)
    H = et.homography_from_landmarks(xy, conf)
    assert np.abs(et.to_pitch(H, [(960, 700)]) - et.to_pitch(H_true, [(960, 700)])).max() < 0.05
