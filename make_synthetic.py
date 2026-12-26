"""Synthetic tracks.csv to try build_playbook.py without any video.

Team 0 plays 4-3-3 and repeats three scripted moves between random possessions,
team 1 defends in a 4-4-2. Halfway through, the camera "cuts" (new segment, new track ids).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
L, W, FPS = 105.0, 68.0, 12.5
F433 = np.array([(-18, -22), (-20, -8), (-20, 8), (-18, 22), (-3, -14), (-6, 0), (-3, 14), (14, -22), (17, 0), (14, 22)], float)
F442 = np.array([(-15, -21), (-16, -7), (-16, 7), (-15, 21), (0, -22), (-1, -7), (-1, 7), (0, 22), (14, -8), (14, 8)], float)
# scripted moves as role indices of team 0 (ball goes player to player)
MOVES = {"right overlap": [2, 5, 6, 3, 9], "left switch": [1, 4, 0, 7, 8], "through the middle": [5, 8, 5, 6, 8]}

rows, f, seg = [], 0, 0

def emit(cent0, cent1, ball, tag):
    global f
    p0 = cent0 + F433 + rng.normal(0, 1.0, F433.shape)
    p1 = cent1 + F442 * [-1, 1] + rng.normal(0, 1.0, F442.shape)  # team 1 faces the other way
    t = f / FPS
    for i, (x, y) in enumerate(p0):
        rows.append((f, t, seg, f"{seg}_a{i}", "player", 0, x, y))
    for i, (x, y) in enumerate(p1):
        rows.append((f, t, seg, f"{seg}_b{i}", "player", 1, x, y))
    if rng.random() > 0.1:  # ball detector misses 10 % of frames
        rows.append((f, t, seg, "ball", "ball", -1, *(ball + rng.normal(0, .3, 2))))
    f += 1
    return p0, p1

def possession(order, team=0):
    """Ball travels along `order` (role indices); 0.8 s hold, 0.8 s pass flight."""
    adv = rng.uniform(40, 50)
    c0, c1 = np.array([adv, W / 2]), np.array([adv + 12, W / 2])
    form, cent = (F433, c0) if team == 0 else (F442 * [-1, 1], c1)
    hold, fly = int(.8 * FPS), int(.8 * FPS)
    for a, b in zip(order, order[1:] + [None]):
        for _ in range(hold):
            emit(c0, c1, cent + form[a], "hold")
        if b is not None:
            for k in range(1, fly + 1):
                c0 = c0 + [0.15, 0]; c1 = c1 + [0.15, 0]; cent = c0 if team == 0 else c1
                emit(c0, c1, cent + form[a] + (form[b] - form[a]) * k / (fly + 1), "fly")

names = list(MOVES)
for n in range(60):
    if n == 30:
        seg += 1
    f += int(7 * FPS)  # ball out of play / replay shown
    r = rng.random()
    if r < 0.55:
        possession(MOVES[names[rng.choice(3, p=[.5, .3, .2])]])
    elif r < 0.8:
        possession(list(rng.choice(10, 4, replace=False)))
    else:
        possession(list(rng.choice(10, 3, replace=False)), team=1)

pd.DataFrame(rows, columns=["frame", "t", "segment", "track", "role", "team", "x", "y"]).round(2).to_csv("demo_tracks.csv", index=False)
print(len(rows), "rows -> demo_tracks.csv")
