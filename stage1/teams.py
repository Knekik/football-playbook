"""Team assignment from shirt colours.

Feature per detection: mean Lab of the torso without grass pixels MINUS mean Lab of the grass
in the same box crop (sun and shade act on both, the difference stays stable);
lightness L counts only with weight 0.35.
Clustering: k=2 once over all player detections of the video, then each detection is assigned
by its distance to the two centres, followed by a vote per track.
"""
import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

W_L = 0.35
MAX_OUT = 0.30   # share; smallest of 3 clusters below this AND far away -> outliers
FAR = 1.5        # distance to the other centres > FAR x distance between the other two
CROP = (24, 48)          # box crop is first resized to this size (less noise, fast)
TORSO = (0.15, 0.6, 0.2, 0.8)   # y0, y1, x0, x1 relative to the box


def _grass(hsv):
    return (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60)


GRASS_TAU = 25.0   # Lab distance to the crop's grass colour; below = grass
SIDE = 0.2         # grass colour from the outer 20 % of the box (left and right)


def feature_from_crop(crop):
    """crop: BGR crop of a person box -> raw feature (6,) = mean Lab of the torso
    (without grass) and Lab of the grass colour in the crop (NaN if too few grass pixels), or None.

    Grass in the torso = pixels with Lab distance < GRASS_TAU to the grass colour of this crop
    (median of the green pixels in the edge columns). The fixed hue range alone also removed green
    shirts (train game 4); it now only serves to find the grass colour.
    Without enough grass pixels the old hue mask applies."""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 2:
        return None
    cr = cv2.resize(crop, CROP, interpolation=cv2.INTER_AREA)
    h, w = cr.shape[:2]
    lab = cv2.cvtColor(cr, cv2.COLOR_BGR2LAB).astype(np.float64)
    gm = _grass(cv2.cvtColor(cr, cv2.COLOR_BGR2HSV))
    side = np.zeros_like(gm)
    s = max(1, int(SIDE * w))
    side[:, :s] = True
    side[:, -s:] = True
    ref = gm & side
    if ref.sum() < 10:
        ref = gm
    y0, y1, x0, x1 = int(TORSO[0] * h), int(TORSO[1] * h), int(TORSO[2] * w), int(TORSO[3] * w)
    t = lab[y0:y1, x0:x1].reshape(-1, 3)
    if ref.sum() >= 10:
        grass = np.median(lab[ref], axis=0)
        keep = np.linalg.norm(t - grass, axis=1) > GRASS_TAU
    else:
        grass = np.full(3, np.nan)
        keep = ~gm[y0:y1, x0:x1].reshape(-1)
    if keep.sum() < 5:
        return None
    return np.concatenate([t[keep].mean(axis=0), grass])


def normalise(raw):
    """Raw features (n, 6) -> (n, 3): shirt colour minus grass colour in the same crop.
    Sun and shade change shirt and grass alike, the difference stays stable (game 3).
    Without local grass, the median over all detections is used."""
    raw = np.asarray(raw, dtype=float)
    g = raw[:, 3:].copy()
    med = np.nanmedian(g, axis=0) if np.isfinite(g).any() else np.zeros(3)
    g[~np.isfinite(g).all(axis=1)] = med
    d = (raw[:, :3] - g)[:, [1, 2, 0]]            # a, b, L
    d[:, 2] *= W_L
    return d


def jersey_feature(frame, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(x1, 0), max(y1, 0)
    return feature_from_crop(frame[y1:y2, x1:x2])


def fit_centers(X, seed=0, max_out=MAX_OUT):
    """Two team centres. First k=3: if the smallest cluster is small (< MAX_OUT of the detections) and far from
    the others, it holds referees / linesmen the detector calls "player"; it is removed and k=2 is fitted again.
    (Plain k=2 makes them a cluster of their own, clip 033: 54 %; plain k=3 with the two largest clusters
    sometimes splits a team into sun and shade: game 3 98.6 -> 97.7 %.)"""
    X = np.asarray(X)
    if len(X) > 6000:
        X = X[np.random.default_rng(seed).choice(len(X), 6000, replace=False)]
    km = KMeans(3, n_init=10, random_state=seed).fit(X)
    cnt = np.bincount(km.labels_, minlength=3)
    small = int(cnt.argmin())
    oth = [i for i in range(3) if i != small]
    C = km.cluster_centers_
    far = min(np.linalg.norm(C[small] - C[i]) for i in oth) > FAR * np.linalg.norm(C[oth[0]] - C[oth[1]])
    if far and cnt[small] < max_out * len(X):
        X = X[km.labels_ != small]
    return KMeans(2, n_init=10, random_state=seed).fit(X).cluster_centers_


GK_RULE = "half"
L_HALF = 52.5
OUTLIER = 4.0   # distance to the nearest centre > 4 x median -> no team (measured: 0.1 % of players, 75 % of referees)
SMOOTH = 8   # frames; 0 = per detection, <0 = whole track


def smooth_margin(margin, tracks, frames, win=None):
    """Average the distance difference per track over +-win frames (tracks break up and switch ids,
    a track-wide majority vote makes it worse)."""
    win = SMOOTH if win is None else win
    if win == 0:
        return margin
    if win < 0:
        return pd.Series(margin).groupby(tracks).transform("mean").values
    out = margin.astype(float).copy()
    for tr in np.unique(tracks):
        ii = np.where(tracks == tr)[0]
        if len(ii) < 2:
            continue
        f, m = frames[ii], margin[ii]
        for k, i in enumerate(ii):
            w = np.abs(f - f[k]) <= win
            out[i] = m[w].mean()
    return out


def assign_teams(df, feats):
    """Players: clusters once over the whole video, assignment by distance, vote per track.
    Goalkeepers: see goalkeeper_teams. Referees stay -1."""
    df["team"] = -1
    idx = np.array([i for i in df.index[df.role == "player"] if i in feats])
    if len(idx) < 20:
        return df
    X = normalise([feats[i] for i in idx])
    C = fit_centers(X)
    d = np.linalg.norm(X[:, None, :] - C[None], axis=2)
    margin = d[:, 0] - d[:, 1]                       # >0: closer to centre 1
    order = np.argsort(C[:, 2])                       # team 0 = darker shirt (naming only)
    rank = {int(order[0]): 0, int(order[1]): 1}
    lab = np.where(smooth_margin(margin, df.loc[idx, "track"].values, df.loc[idx, "frame"].values) > 0, 1, 0)
    team = np.array([rank[int(l)] for l in lab])
    dmin = d.min(axis=1)
    team[dmin > OUTLIER * np.median(dmin)] = -1       # referees / goalkeepers the detector calls "player"
    df.loc[idx, "team"] = team
    # Players without a feature AND outlier features (mostly occluded crops in groups): track majority, else -1.
    # A track made only of outliers (referee) has no majority and stays -1.
    tv = df.loc[idx][df.loc[idx, "team"] >= 0].groupby("track")["team"].agg(lambda s: s.mode().iloc[0])
    pl = (df.role == "player") & (df.team < 0)
    df.loc[pl, "team"] = df.loc[pl, "track"].map(tv).fillna(-1).astype(int)
    return goalkeeper_teams(df, GK_RULE)


def goalkeeper_teams(df, rule="half"):
    """Team of the goalkeepers (role goalkeeper), one team per track.
    half:     the goalkeeper stands in his team's half: x < 52.5 -> the team whose outfield players stand further
              left on average (clip mean), otherwise the other one. Offline with GT positions: 96.5 % (57 clips)
    centroid: team with the nearest player centroid in the frame (old rule): 77.7 %, goalkeepers mostly stand
              closer to the opponents than to their own players."""
    gk = df.role == "goalkeeper"
    if not gk.any():
        return df
    pl = df[(df.role == "player") & (df.team >= 0)]
    if rule == "half" and pl.team.nunique() == 2:
        m = pl.groupby("team").x.mean()
        left, right = int(m.idxmin()), int(m.idxmax())
        df.loc[gk, "team"] = np.where(df.loc[gk, "x"] < L_HALF, left, right)
    else:
        cent = pl.groupby(["frame", "team"])[["x", "y"]].mean()
        for i, r in df[gk].iterrows():
            dd = {t: np.hypot(*(cent.loc[(r.frame, t)] - [r.x, r.y])) for t in (0, 1) if (r.frame, t) in cent.index}
            df.at[i, "team"] = min(dd, key=dd.get) if dd else -1
    df.loc[gk, "team"] = df[gk].groupby("track")["team"].transform(lambda s: s.mode().iloc[0])
    return df
