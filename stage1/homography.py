"""Pitch registration for a whole video instead of one frame at a time (Paket A).

The landmark model alone is several metres off on broadcast footage, so it only provides starting
values. The registration itself rests on three things that need no training:

  1. Camera model. The main camera stands still; only pan, tilt and zoom change. Its position C and
     roll are estimated once per video, each frame then has 3 degrees of freedom instead of 8.
  2. Pitch lines. White lines on the grass are segmented and the camera is fitted to the line model
     of the pitch (truncated chamfer cost for the search, point-to-line ICP for the polish).
  3. Frame-to-frame motion. A homography between consecutive processed frames (LK feature tracks,
     RANSAC) chains every frame to "anchor" frames. Anchors that do not agree with the others through
     this chain are outliers and are re-derived from their neighbours.

    obs = Observations(...)          # filled by collect(): landmarks, line masks, inter-frame motion
    Hs  = solve(obs)                 # {frame: 3x3 image -> pitch (metres)}

All thresholds here were chosen on GSR train/valid clips, never on test.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.sparse import lil_matrix

L, W = 105.0, 68.0
_PB_W, _PB_L, _GB_W, _GB_L, _R, _SPOT = 40.32, 16.5, 18.32, 5.5, 9.15, 11.0
# Camera position: nothing is assumed about distance and height. The estimate is started from each of these generic
# places (distance behind the near touchline in m, elevation above the pitch centre in degrees) and the one whose
# result fits the lines best is kept. The only prior is that the main camera stands on the halfway line.
C_DIST, C_ELEV = (8.0, 18.0, 30.0, 45.0), (12.0,)
ROUNDS = 2                                     # refinements of the camera position after the best start is chosen
C_SIGMA_X, C_WEIGHT = 1.5, 1.0                 # metres off the halfway line that cost as much as a line residual of 1 px per frame
MAX_COST = 1.0                                 # shots whose anchors fit the lines worse than this are not trusted (other camera, close-up)
SCALE = 0.5                                    # line masks are computed at half resolution

# Tunables of the registration (searched on train/valid).
MASK = dict(k=7, lo=4.0, r_thr=9.0, rel=0.08, near=25.0)   # line segmentation, see line_mask()
EVERY = 5                                      # every n-th processed frame is an anchor candidate
T_FINE = (12.0, 1.5)                           # caps of the chamfer cost: half-res px (model -> image), metres (image -> model)
TOL0, TOL_T = 1.0, 0.05                        # anchors agree if they differ by less than TOL0 + TOL_T * gap (m, gap in processed frames)
N_BUNDLE = 12                                  # anchors used to estimate the camera position
RELOCK = 0.8                                   # an anchor that fits the lines worse than this is searched again on a wide grid


# ------------------------------------------------------------------ pitch model
def _seg(a, b, step):
    a, b = np.array(a, float), np.array(b, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def _arc(c, r, a0, a1, step):
    t = np.linspace(a0, a1, max(2, int(abs(a1 - a0) * r / step) + 1))
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def model_points(step=0.5):
    """Points on all pitch lines (metres, tracks.csv convention), unit tangents and a line id per point."""
    y0, y1, g0, g1 = (W - _PB_W) / 2, (W + _PB_W) / 2, (W - _GB_W) / 2, (W + _GB_W) / 2
    segs = [((0, 0), (L, 0)), ((0, W), (L, W)), ((0, 0), (0, W)), ((L, 0), (L, W)), ((L / 2, 0), (L / 2, W)),
            ((0, y0), (_PB_L, y0)), ((0, y1), (_PB_L, y1)), ((_PB_L, y0), (_PB_L, y1)),
            ((L, y0), (L - _PB_L, y0)), ((L, y1), (L - _PB_L, y1)), ((L - _PB_L, y0), (L - _PB_L, y1)),
            ((0, g0), (_GB_L, g0)), ((0, g1), (_GB_L, g1)), ((_GB_L, g0), (_GB_L, g1)),
            ((L, g0), (L - _GB_L, g0)), ((L, g1), (L - _GB_L, g1)), ((L - _GB_L, g0), (L - _GB_L, g1))]
    S = [_seg(a, b, step) for a, b in segs]
    S.append(_arc((L / 2, W / 2), _R, 0, 2 * np.pi, step))
    al = np.arccos((_PB_L - _SPOT) / _R)
    S.append(_arc((_SPOT, W / 2), _R, -al, al, step))
    S.append(_arc((L - _SPOT, W / 2), _R, np.pi - al, np.pi + al, step))
    T = []
    for s in S:
        d = np.gradient(s, axis=0)
        T.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    return np.vstack(S), np.vstack(T), np.concatenate([np.full(len(s), i) for i, s in enumerate(S)])


_MP, _MT, _MG = model_points(0.5)
_MPh = np.c_[_MP, np.ones(len(_MP))]
_MP2h = np.c_[_MP + 0.3 * _MT, np.ones(len(_MP))]
_RES, _X0, _Y0 = 0.1, -8.0, -8.0


def _pitch_dt():
    """Distance (m) to the nearest pitch line on a 10 cm raster with an 8 m margin."""
    img = np.full((int((W + 16) / _RES), int((L + 16) / _RES)), 255, np.uint8)
    q = model_points(0.05)[0]
    img[((q[:, 1] - _Y0) / _RES).astype(int), ((q[:, 0] - _X0) / _RES).astype(int)] = 0
    return cv2.distanceTransform(img, cv2.DIST_L2, 3) * _RES


_PDT = _pitch_dt()
_GRIDS = {}


def _grid(size):
    """Image points in the lower part of the picture (where the pitch is) used to compare homographies."""
    if size not in _GRIDS:
        _GRIDS[size] = np.array([(x, y, 1.0) for x in np.linspace(0.05, 0.95, 6) * size[0] for y in np.linspace(0.28, 0.96, 4) * size[1]])
    return _GRIDS[size]


# ------------------------------------------------------------------ camera model (fixed position, pan / tilt / zoom)
def h_pitch_to_image(p, C, roll, size=(1920, 1080)):
    """p = (pan, tilt, log f). Principal point = image centre, square pixels, no lens distortion."""
    sp, cp, st, ct, sr, cr, f = np.sin(p[0]), np.cos(p[0]), np.sin(p[1]), np.cos(p[1]), np.sin(roll), np.cos(roll), np.exp(p[2])
    z = (sp * ct, -cp * ct, st)                       # viewing direction; pan 0 looks from the camera side across the pitch
    hx = (cp, sp, 0.0)                                # horizontal image axis
    up = (z[1] * hx[2] - z[2] * hx[1], z[2] * hx[0] - z[0] * hx[2], z[0] * hx[1] - z[1] * hx[0])
    x = (cr * hx[0] + sr * up[0], cr * hx[1] + sr * up[1], cr * hx[2] + sr * up[2])
    y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
    t = [-(r[0] * C[0] + r[1] * C[1] + r[2] * C[2]) for r in (x, y, z)]
    cx, cy = size[0] / 2, size[1] / 2
    return np.array([[f * x[0] + cx * z[0], f * x[1] + cx * z[1], f * t[0] + cx * t[2]],
                     [f * y[0] + cy * z[0], f * y[1] + cy * z[1], f * t[1] + cy * t[2]],
                     [z[0], z[1], t[2]]])


def ptz_of(H, C, size=(1920, 1080)):
    """Pan, tilt, log f of a pitch -> image homography for a camera at C (closed form; a roll in H is ignored)."""
    A = np.array([[1.0, 0, -C[0]], [0, 1.0, -C[1]], [0, 0, -C[2]]])
    M = H @ np.linalg.inv(A)                          # ~ K R
    M = M / np.linalg.norm(M[2])
    if M[2] @ (np.array([L / 2, W / 2, 0.0]) - C) < 0:
        M = -M
    z = M[2]
    f = 0.5 * (np.linalg.norm(M[0] - size[0] / 2 * z) + np.linalg.norm(M[1] - size[1] / 2 * z))
    return np.array([np.arctan2(z[0], -z[1]), np.arctan2(z[2], np.hypot(z[0], z[1])), np.log(max(f, 1.0))])


def _wrap(p):
    p = np.array(p, float)
    p[0] = (p[0] + np.pi) % (2 * np.pi) - np.pi
    return p


# ------------------------------------------------------------------ line segmentation
def grass_mask(small):
    """Playing surface: green hue, saturation relative to the typical grass saturation (lower image half), large and dense."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h > 28) & (h < 100) & (val > 20)
    lo = slice(small.shape[0] * 2 // 5, None)
    cand = green[lo] & (sat[lo] > 20)
    if cand.sum() < 500:
        return np.zeros(small.shape[:2], bool)
    s_med = float(np.median(sat[lo][cand]))
    g = (green & (sat >= max(20.0, 0.35 * s_med))).astype(np.uint8)
    g = (cv2.boxFilter(g.astype(np.float32), -1, (21, 21)) > 0.85).astype(np.uint8)   # the crowd is patchy
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n <= 1:
        return g.astype(bool)
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)


def _line_kernels(length=17, n=12):
    ks = []
    for a in np.arange(n) * np.pi / n:
        k, c = np.zeros((length, length), np.float32), length // 2
        cv2.line(k, (int(round(c - c * np.cos(a))), int(round(c - c * np.sin(a)))),
                 (int(round(c + c * np.cos(a))), int(round(c + c * np.sin(a)))), 1.0, 1)
        ks.append(k / k.sum())
    return ks


_KS = _line_kernels()


def line_mask(bgr, min_ext=20, **kw):
    """White, thin, long structures on grass at half resolution -> (mask uint8, grass bool).

    Top-hat on min(R,G,B) (whiteness; works on sunlit, saturated grass where luminance contrast is low),
    then the mean along 12 directions as a matched filter for faint far lines.
    """
    k, lo, r_thr, rel, near = ({**MASK, **kw}[n] for n in ("k", "lo", "r_thr", "rel", "near"))
    small = cv2.resize(bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    gm = grass_mask(small)
    wh = small.min(axis=2)
    bg = cv2.morphologyEx(wh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    th = cv2.subtract(wh, bg).astype(np.float32)
    th[~gm] = 0
    th = np.minimum(th, 60.0)                    # bright shirts must not dominate the directional filter
    R = np.zeros_like(th)
    for K in _KS:
        R = np.maximum(R, cv2.filter2D(th, -1, K))
    rows = np.nonzero(gm.any(axis=1))[0]
    top = rows[0] if len(rows) else 0
    t = np.clip((np.arange(gm.shape[0]) - top) / max(gm.shape[0] - top, 1), 0, 1)[:, None]
    thr_y = r_thr + near * t ** 1.5              # near lines are wide and strong, near grass is noisy
    m = ((th > lo) & (R > np.maximum(thr_y, rel * cv2.blur(bg, (15, 15)).astype(np.float32))) & gm).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ext = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    fill = st[:, cv2.CC_STAT_AREA] / np.maximum(st[:, cv2.CC_STAT_WIDTH] * st[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (ext >= min_ext) & ~((fill > 0.35) & (ext < 60))     # compact blobs are players
    keep[0] = False
    return keep[lab].astype(np.uint8), gm


# ------------------------------------------------------------------ frame-to-frame motion
def gray_small(bgr):
    return cv2.cvtColor(cv2.resize(bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def interframe(g0, g1, max_corners=600):
    """Homography image(t-1) -> image(t) in full-resolution pixels, or None.

    A panning, zooming camera at a fixed position maps *all* scene points by one homography, so
    features in the stands count as well; players are RANSAC outliers.
    """
    p0 = cv2.goodFeaturesToTrack(g0, max_corners, 0.01, 8, blockSize=5)
    if p0 is None or len(p0) < 12:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(p0 - pb).reshape(-1, 2).max(1) < 1.0)
    a, b = p0.reshape(-1, 2)[ok] / SCALE, p1.reshape(-1, 2)[ok] / SCALE
    if len(a) < 12:
        return None
    d = np.hypot(*(b - a).T)
    if np.median(d) > 1.5:                       # burnt-in graphics stand still: do not let them vote
        keep = d > 0.3
        if keep.sum() >= 12:
            a, b = a[keep], b[keep]
    G, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
    if G is None or inl is None or inl.sum() < 12:
        return None
    return G


# ------------------------------------------------------------------ observations of one video (or chunk)
class Observations:
    """Per processed frame: landmarks and motion to the previous frame; line masks only where anchors may sit."""

    def __init__(self, vertices, size=(1920, 1080), every=None):
        self.V, self.size, self.every = np.asarray(vertices, np.float64), size, every or EVERY
        self.frame, self.xy, self.conf, self.G, self.cut = [], [], [], [], []
        self._masks, self._prep = {}, {}

    @property
    def n(self):
        return len(self.frame)

    def wants_mask(self):
        """True if the next frame added is an anchor candidate."""
        return self.n % self.every == self.every // 2

    def add(self, frame, xy, conf, G, cut, masks=None):
        if masks is not None:
            self._masks[self.n] = (np.packbits(masks[0].astype(bool)), np.packbits(masks[1]), masks[0].shape)
        self.frame.append(int(frame))
        self.xy.append(np.zeros((len(self.V), 2), np.float32) if xy is None else xy)
        self.conf.append(np.zeros(len(self.V), np.float32) if conf is None else conf)
        self.G.append(G)
        self.cut.append(bool(cut))

    def has_mask(self, i):
        return i in self._masks

    def P(self, i, max_pix=1200):
        """Line evidence of frame i: distance transform, sampled line pixels, grass mask."""
        if i not in self._prep:
            mb, gb, (h, w) = self._masks[i]
            m = np.unpackbits(mb)[:h * w].reshape(h, w)
            gm = np.unpackbits(gb)[:h * w].reshape(h, w).astype(bool)
            ys, xs = np.nonzero(m)
            if len(xs) > max_pix:
                k = np.random.default_rng(i).choice(len(xs), max_pix, replace=False)
                xs, ys = xs[k], ys[k]
            if len(self._prep) > 300:
                self._prep.clear()
            self._prep[i] = dict(m=m, dt=cv2.distanceTransform(1 - m, cv2.DIST_L2, 3), gm=gm,
                                 pix=np.c_[(xs + .5) / SCALE, (ys + .5) / SCALE, np.ones(len(xs))])
        return self._prep[i]


class _Chain:
    """Cumulative inter-frame homographies; a cut or a failed motion estimate starts a new segment."""

    def __init__(self, obs):
        n = obs.n
        self.seg, self.cum = np.zeros(n, int), np.zeros((n, 3, 3))
        for i in range(n):
            if i == 0 or obs.cut[i] or obs.G[i] is None:
                self.cum[i] = np.eye(3)
                self.seg[i] = self.seg[i - 1] + 1 if i else 0
            else:
                c = obs.G[i] @ self.cum[i - 1]
                self.cum[i], self.seg[i] = c / c[2, 2], self.seg[i - 1]

    def rel(self, a, b):
        """Homography image a -> image b (same segment)."""
        return self.cum[b] @ np.linalg.inv(self.cum[a])


# ------------------------------------------------------------------ fitting
def line_cost(H, P, t1=None, t2=None):
    """Truncated two-way chamfer cost in [0, 2] of a pitch -> image homography against the line mask.

    model -> image: distance (half-res px, capped at t1) from projected model lines to the nearest line pixel;
    image -> model: distance (m, capped at t2) from line pixels, mapped onto the pitch, to the nearest model line.
    """
    t1, t2 = T_FINE[0] if t1 is None else t1, T_FINE[1] if t2 is None else t2
    q = _MPh @ H.T
    if np.median(q[:, 2]) < 0:
        q = -q
    front = q[:, 2] > 1e-6
    u, v = q[front, 0] / q[front, 2] * SCALE, q[front, 1] / q[front, 2] * SCALE
    h, w = P["dt"].shape
    ins = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    if ins.sum() < 40:
        return 2.0
    ui, vi = u[ins].astype(int), v[ins].astype(int)
    on = P["gm"][vi, ui]
    c1 = float(np.minimum(P["dt"][vi, ui], t1)[on].mean() / t1) if on.sum() >= 20 else 1.0
    c2 = 1.0
    if len(P["pix"]) >= 20:
        try:
            g = P["pix"] @ np.linalg.inv(H).T
        except np.linalg.LinAlgError:
            return 2.0
        ok = np.abs(g[:, 2]) > 1e-9
        z = np.where(ok, g[:, 2], 1.0)
        ix, iy = (g[:, 0] / z - _X0) / _RES, (g[:, 1] / z - _Y0) / _RES
        ok &= (ix >= 0) & (ix < _PDT.shape[1] - 1) & (iy >= 0) & (iy < _PDT.shape[0] - 1)
        d = np.full(len(ix), t2)
        d[ok] = np.minimum(_PDT[iy[ok].astype(int), ix[ok].astype(int)], t2)
        c2 = float(d.mean() / t2)
    return c1 + c2


def _refine(p0, C, roll, P, size, step=(0.01, 0.006, 0.04)):
    """Nelder-Mead over (pan, tilt, log f) on the chamfer cost, coarse -> fine: wide basin, no gradients needed."""
    p = np.asarray(p0, float)
    for t1, t2 in ((40.0, 4.0), T_FINE):
        sim = np.vstack([p, p + [step[0], 0, 0], p + [0, step[1], 0], p + [0, 0, step[2]]])
        p = minimize(lambda x: line_cost(h_pitch_to_image(x, C, roll, size), P, t1, t2), p, method="Nelder-Mead",
                     options=dict(initial_simplex=sim, xatol=1e-5, fatol=1e-5, maxiter=250)).x
    return p, line_cost(h_pitch_to_image(p, C, roll, size), P)


_RELOCK_GRID = np.array([(dp, dt, df) for dp in np.radians(np.arange(-6.0, 6.01, 0.5)) for dt in np.radians((-1.0, -0.5, 0.0, 0.5, 1.0))
                         for df in np.log((0.85, 0.92, 1.0, 1.08, 1.15))])


def _relock(p0, C, roll, P, size, n_best=3):
    """Wide search around a poor start: landmarks can be 10 m off, which is several degrees of pan.

    Coarse chamfer cost on a grid of +-6 deg pan, +-1 deg tilt, +-15 % zoom, then the usual refinement of the best few.
    """
    cand = np.asarray(p0, float) + _RELOCK_GRID
    cost = np.array([line_cost(h_pitch_to_image(p, C, roll, size), P, 40.0, 4.0) for p in cand])
    best = None
    for k in np.argsort(cost)[:n_best]:
        p, c = _refine(cand[k], C, roll, P, size)
        if best is None or c < best[1]:
            best = (p, c)
    return best


def ptz_from_landmarks(xy, conf, V, C, roll, size, thr=0.5):
    """Robust 3-parameter fit of the camera to the detected landmarks (starting value only), or None."""
    ok = (conf > thr) & (xy[:, 0] > 1) & (xy[:, 1] > 1)
    if ok.sum() < 2:
        return None
    Vh, tgt = np.c_[V[ok], np.ones(ok.sum())], xy[ok]

    def res(p):
        q = Vh @ h_pitch_to_image(p, C, roll, size).T
        z = np.where(np.abs(q[:, 2]) < 1e-6, 1e-6, q[:, 2])
        return (np.c_[q[:, 0] / z, q[:, 1] / z] - tgt).ravel()

    best = None
    for pan in (-0.5, 0.0, 0.5):
        r = least_squares(res, np.array([pan, 0.2, np.log(3000.0)]), loss="soft_l1", f_scale=30.0, x_scale=(0.01, 0.01, 0.03))
        if best is None or r.cost < best.cost:
            best = r
    p = _wrap(best.x)
    if abs(p[0]) > 1.4 or not 0.0 < p[1] < 1.0:      # looking away from the pitch
        return None
    return p


def _fit_ptz(H, C, roll, p0, size):
    """Camera parameters that reproduce a given pitch -> image homography best on an image grid.

    Used for chained homographies. Their projective part is noisy, so the closed form ptz_of() is not good enough here.
    """
    grid = _grid(size)
    w = grid @ np.linalg.inv(H).T
    w = w / w[:, 2:3]

    def res(p):
        q = w @ h_pitch_to_image(p, C, roll, size).T
        return (q[:, :2] / q[:, 2:3] - grid[:, :2]).ravel()

    return _wrap(least_squares(res, p0, x_scale=(0.01, 0.01, 0.03)).x)


def _nearest(P):
    if "near" not in P:
        m = P["m"] > 0
        _, lab = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(m)
        lut = np.zeros((lab.max() + 1, 2), np.float32)
        lut[lab[ys, xs]] = np.c_[xs, ys]
        P["near"] = lut[lab]
    return P["near"]


def _matches(H, P, thr):
    """Model point -> nearest line pixel within thr (half-res px). -> (model index, target px, line normal)"""
    q, q2 = _MPh @ H.T, _MP2h @ H.T
    ok = (q[:, 2] > 1e-6) & (q2[:, 2] > 1e-6)
    z, z2 = np.where(ok, q[:, 2], 1), np.where(ok, q2[:, 2], 1)
    u, v = q[:, 0] / z, q[:, 1] / z
    tu, tv = q2[:, 0] / z2 - u, q2[:, 1] / z2 - v
    h, w = P["dt"].shape
    ok &= (u >= 0) & (u * SCALE < w - 1) & (v >= 0) & (v * SCALE < h - 1)
    k = np.where(ok)[0]
    ui, vi = (u[k] * SCALE).astype(int), (v[k] * SCALE).astype(int)
    sel = P["dt"][vi, ui] <= thr
    k, ui, vi = k[sel], ui[sel], vi[sel]
    if len(k) == 0:
        return k, np.zeros((0, 2)), np.zeros((0, 2))
    nrm = np.c_[-tv[k], tu[k]]
    return k, (_nearest(P)[vi, ui] + 0.5) / SCALE, nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)


def _res_lines(p, C, roll, size, k, tgt, nrm):
    q = _MPh[k] @ h_pitch_to_image(p, C, roll, size).T
    return (q[:, 0] / q[:, 2] - tgt[:, 0]) * nrm[:, 0] + (q[:, 1] / q[:, 2] - tgt[:, 1]) * nrm[:, 1]


_PSIG = np.array([0.002, 0.002, 0.006])        # trust in a chained prediction (rad, rad, log f)


def _icp(p, C, roll, P, size, pred=None, thrs=(14.0, 8.0, 5.0)):
    """Point-to-line ICP over (pan, tilt, log f); `pred` keeps under-determined views near the prediction."""
    p = np.asarray(p, float)
    for thr in thrs:
        k, tgt, nrm = _matches(h_pitch_to_image(p, C, roll, size), P, thr)
        n = len(k)
        if n < 15 and pred is None:
            return p

        def res(x):
            r = _res_lines(x, C, roll, size, k, tgt, nrm) / np.sqrt(max(n, 1)) if n else np.zeros(0)
            return r if pred is None else np.r_[r, (x - pred) / _PSIG]

        p = least_squares(res, p, loss="soft_l1", f_scale=1.0, x_scale=(0.001, 0.001, 0.003)).x
    return p


def camera_starts():
    """Generic starting positions (z points down, so heights are negative)."""
    return [np.array([L / 2, W + d, -np.tan(np.radians(e)) * (d + W / 2)]) for d in C_DIST for e in C_ELEV]


def _bundle(C, roll, ps, Ps, size, thrs=(14.0, 10.0, 7.0, 5.0, 5.0)):
    """Camera position and roll together with the pan/tilt/zoom of some anchor frames (ICP on the lines).

    -> (C, roll, [ptz of each frame])
    """
    K = len(ps)
    x = np.r_[C, roll, np.concatenate(ps)]
    sc = np.r_[1.0, 1.0, 1.0, 0.005, np.tile([0.001, 0.001, 0.003], K)]
    for thr in thrs:
        M = [_matches(h_pitch_to_image(x[4 + 3 * j:7 + 3 * j], x[:3], x[3], size), Ps[j], thr) for j in range(K)]
        sizes = [len(m[0]) for m in M]
        tot = sum(sizes)
        if tot < 50:
            break
        S, o = lil_matrix((tot + 1, len(x)), dtype=int), 0
        for j, n in enumerate(sizes):
            S[o:o + n, :4] = 1
            S[o:o + n, 4 + 3 * j:7 + 3 * j] = 1
            o += n
        S[tot:, 0] = 1
        x0 = x.copy()

        def res(z):
            y = x0 + sc * z
            r = [_res_lines(y[4 + 3 * j:7 + 3 * j], y[:3], y[3], size, *M[j]) / np.sqrt(sizes[j]) for j in range(K) if sizes[j]]
            return np.r_[np.concatenate(r), C_WEIGHT * (y[0] - L / 2) / C_SIGMA_X]

        x = x0 + sc * least_squares(res, np.zeros(len(x)), jac_sparsity=S, loss="soft_l1", f_scale=1.0, max_nfev=30).x
    return x[:3], x[3], [x[4 + 3 * j:7 + 3 * j] for j in range(K)]


def _pitch_dist(Ha, Hb, size):
    """Median distance (m) between two image -> pitch homographies on a grid in the lower image part."""
    a, b = _grid(size) @ Ha.T, _grid(size) @ Hb.T
    return float(np.median(np.hypot(a[:, 0] / a[:, 2] - b[:, 0] / b[:, 2], a[:, 1] / a[:, 2] - b[:, 1] / b[:, 2])))


# ------------------------------------------------------------------ solver
def _anchors(obs, ch, C, roll, step, warm=None, kp_thr=0.5):
    """Independent single-frame estimates: landmark start (and neighbours' solutions) -> line refinement. [i, p, cost]"""
    out = []
    for i in range(obs.every // 2, obs.n, obs.every * step):
        if not obs.has_mask(i):
            continue
        P, cands = obs.P(i), []
        pk = ptz_from_landmarks(obs.xy[i], obs.conf[i], obs.V, C, roll, obs.size, kp_thr)
        if pk is not None:
            cands.append(pk)
        if warm is not None and warm[i] is not None:
            cands.append(warm[i])
        if out and ch.seg[out[-1][0]] == ch.seg[i]:
            cands.append(_fit_ptz(ch.rel(out[-1][0], i) @ h_pitch_to_image(out[-1][1], C, roll, obs.size), C, roll, out[-1][1], obs.size))
        best = None
        for p0 in cands:
            p, c = _refine(p0, C, roll, P, obs.size)
            if best is None or c < best[1]:
                best = (p, c)
        if best is None:
            continue
        if best[1] > RELOCK:
            alt = _relock(best[0], C, roll, P, obs.size)
            if alt[1] < best[1]:
                best = alt
        p = _icp(best[0], C, roll, P, obs.size)
        c = line_cost(h_pitch_to_image(p, C, roll, obs.size), P)
        if c > best[1]:
            p, c = best
        out.append([i, _wrap(p), c])
    return out


def _main_group(anc, ch, C, roll, size, T=150):
    """Per segment the largest set of anchors that agree with each other through the motion chain."""
    n = len(anc)
    Hs = [np.linalg.inv(h_pitch_to_image(a[1], C, roll, size)) for a in anc]
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for x in range(n):
        for y in range(x + 1, n):
            a, b = anc[x], anc[y]
            if ch.seg[a[0]] != ch.seg[b[0]] or abs(a[0] - b[0]) > T:
                continue
            if _pitch_dist(Hs[x], Hs[y] @ ch.rel(a[0], b[0]), size) <= TOL0 + TOL_T * abs(a[0] - b[0]):
                par[find(x)] = find(y)
    comp, segs, good = np.array([find(x) for x in range(n)]), np.array([ch.seg[a[0]] for a in anc]), np.zeros(n, bool)
    for s in np.unique(segs):
        k = np.where(segs == s)[0]
        ids, cnt = np.unique(comp[k], return_counts=True)
        good[k[comp[k] == ids[np.argmax(cnt)]]] = True
    return good


def _recover(obs, ch, anc, good, C, roll):
    """Re-derive deviating anchors from the nearest confirmed one (chained prediction as a prior), nearest first."""
    good = good.copy()

    def gap(a):
        return min([abs(a[0] - b[0]) for b, g in zip(anc, good) if g and ch.seg[b[0]] == ch.seg[a[0]]] + [10 ** 9])

    for x in np.argsort([gap(a) for a in anc]):
        a = anc[x]
        nb = [(abs(a[0] - b[0]), y) for y, (b, g) in enumerate(zip(anc, good)) if g and ch.seg[b[0]] == ch.seg[a[0]]]
        if good[x] or not nb:
            continue
        b, P = anc[min(nb)[1]], obs.P(a[0])
        pred = _fit_ptz(ch.rel(b[0], a[0]) @ h_pitch_to_image(b[1], C, roll, obs.size), C, roll, b[1], obs.size)
        p = _icp(pred, C, roll, P, obs.size, pred=pred, thrs=(8.0, 5.0))
        c_pred, c_new = line_cost(h_pitch_to_image(pred, C, roll, obs.size), P), line_cost(h_pitch_to_image(p, C, roll, obs.size), P)
        best = (_wrap(p), c_new) if c_new <= c_pred else (pred, c_pred)
        if best[1] > RELOCK:                     # the chain has drifted too far for the ICP: search wider, keep only a clear gain
            alt = _relock(pred, C, roll, P, obs.size)
            if alt[1] < best[1]:
                q = _icp(alt[0], C, roll, P, obs.size)
                cq = line_cost(h_pitch_to_image(q, C, roll, obs.size), P)
                best = (_wrap(q), cq) if cq <= alt[1] else (_wrap(alt[0]), alt[1])
        anc[x] = [a[0], best[0], best[1]]
        good[x] = True
    return good


def _fill(obs, ch, anc, good, C, roll):
    """Every frame from its confirmed neighbour anchors through the chain, blended by distance in time."""
    out = [None] * obs.n
    A = [a for a, g in zip(anc, good) if g]
    for s in np.unique(ch.seg):
        As = [a for a in A if ch.seg[a[0]] == s]
        if not As:
            continue
        for i in np.where(ch.seg == s)[0]:
            lo, hi = [a for a in As if a[0] <= i], [a for a in As if a[0] > i]
            est = []
            for a in ([lo[-1]] if lo else []) + ([hi[0]] if hi else []):
                p = a[1] if a[0] == i else _fit_ptz(ch.rel(a[0], i) @ h_pitch_to_image(a[1], C, roll, obs.size), C, roll, a[1], obs.size)
                est.append((p, abs(a[0] - i)))
            if len(est) == 2:
                w = est[1][1] / max(est[0][1] + est[1][1], 1)
                out[i] = w * est[0][0] + (1 - w) * est[1][0]
            else:
                out[i] = est[0][0]
    return out


def _bundle_anchors(obs, anc, good, C, roll):
    """Bundle over confirmed anchors spread over the pan range. -> (C, roll, median line cost of those frames) or None"""
    A = sorted([a for a, g in zip(anc, good) if g], key=lambda a: a[1][0])
    if len(A) < 3:
        return None
    sel = [A[k] for k in sorted(set(np.linspace(0, len(A) - 1, N_BUNDLE).astype(int)))]
    Ps = [obs.P(a[0]) for a in sel]
    C, roll, ps = _bundle(C, roll, [a[1] for a in sel], Ps, obs.size)
    return C, roll, float(np.median([line_cost(h_pitch_to_image(p, C, roll, obs.size), P) for p, P in zip(ps, Ps)]))


def _camera_start(obs, ch):
    """Try every generic starting position on a sparse set of anchors, keep the result that explains the lines best."""
    step = 6 if obs.n >= 60 * obs.every else (3 if obs.n >= 30 * obs.every else 1)
    best = None
    for C0 in camera_starts():
        anc = _anchors(obs, ch, C0, 0.0, step)
        b = _bundle_anchors(obs, anc, _main_group(anc, ch, C0, 0.0, obs.size), C0, 0.0) if len(anc) >= 3 else None
        if b is not None and (best is None or b[2] < best[2]):
            best = b
    return best


def solve(obs, camera=None, info=None):
    """-> {frame: 3x3 image -> pitch}. Frames without a solution are missing.

    The camera position is estimated from the lines of this video alone (see camera_starts()).
    camera = (C, roll) skips that estimate (later chunks of a long video reuse the result of the first).
    """
    if obs.n == 0:
        return {}
    ch = _Chain(obs)
    warm = None
    if camera is None:
        start = _camera_start(obs, ch)
        C, roll = (camera_starts()[len(C_ELEV)], 0.0) if start is None else start[:2]
        for it in range(ROUNDS if start is not None else 0):
            anc = _anchors(obs, ch, C, roll, 3 if obs.n >= 30 * obs.every else 1, warm)      # a third of the anchors is enough here
            good = _main_group(anc, ch, C, roll, obs.size)
            b = _bundle_anchors(obs, anc, good, C, roll)
            if b is None:
                break
            good = _recover(obs, ch, anc, good, C, roll)
            warm = [None if p is None else _fit_ptz(h_pitch_to_image(p, C, roll, obs.size), b[0], b[1], p, obs.size)
                    for p in _fill(obs, ch, anc, good, C, roll)]
            C, roll = b[:2]
    else:
        C, roll = camera
    anc = _anchors(obs, ch, C, roll, 1, warm)
    main = _main_group(anc, ch, C, roll, obs.size)
    segs = np.array([ch.seg[a[0]] for a in anc], int)
    for sg in np.unique(segs):                   # a shot the line model does not explain is left to the fallback
        k = main & (segs == sg)
        if k.any() and np.median([anc[x][2] for x in np.where(k)[0]]) > MAX_COST:
            for x in np.where(segs == sg)[0]:
                anc[x][0] = -1
    keep = [x for x in range(len(anc)) if anc[x][0] >= 0]
    anc, main = [anc[x] for x in keep], main[keep]
    good = _recover(obs, ch, anc, main, C, roll) if anc else main
    ps = _fill(obs, ch, anc, good, C, roll)
    if info is not None:
        info.update(C=C, roll=roll, anchors=anc, main=main, ptz=ps, seg=ch.seg)
    return {f: np.linalg.inv(h_pitch_to_image(p, C, roll, obs.size)) for f, p in zip(obs.frame, ps) if p is not None}


# ------------------------------------------------------------------ driver: first pass over the video
WIDTH = 1920            # all thresholds above assume this picture width; other sizes are resized for the analysis


def register_video(video, landmarks, vertices, stride=2, hist=None, is_cut=None, fallback=None, chunk=3000, log=print, max_frames=0):
    """First pass over the video -> {frame: 3x3 image -> pitch (metres)} for every processed frame that could be registered.

    landmarks(frame) -> (xy, conf) or None;  hist(frame), is_cut(prev_hist, hist) detect cuts;
    fallback(xy, conf) -> H or None is used for frames the line registration could not solve.
    Long videos are solved in chunks of `chunk` processed frames; the camera position found first is kept.
    """
    cv2.setRNGSeed(0)
    cap = cv2.VideoCapture(video)
    out, camera, obs, kps, f, prev_hist, prev_gray, S = {}, None, None, [], -1, None, None, None

    def flush():
        nonlocal camera
        if obs is None or obs.n == 0:
            return
        info = {}
        Hs = solve(obs, camera=camera, info=info)
        if camera is None and info.get("main") is not None and info["main"].sum() >= 10:
            camera = (info["C"], info["roll"])
        n_fb = 0
        for fr, kp in zip(obs.frame, kps):
            H = Hs.get(fr)
            if H is not None:
                out[fr] = H @ S
            elif fallback is not None and kp is not None:
                Hf = fallback(*kp)
                if Hf is not None:
                    out[fr], n_fb = Hf, n_fb + 1
        if log:
            c = [a[2] for a in info.get("anchors", [])]
            log(f"registration: frames {obs.frame[0]}-{obs.frame[-1]}: {len(Hs)} of {obs.n} by lines, {n_fb} by landmarks only; "
                f"camera {np.round(info['C'], 1).tolist() if 'C' in info else None}, {len(c)} anchors, median cost {np.median(c) if c else float('nan'):.2f}")

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and f + 1 >= max_frames):
            break
        f += 1
        if f % stride:
            continue
        if S is None:
            sc = WIDTH / frame.shape[1]
            S = np.diag([sc, sc, 1.0])
            size = (WIDTH, int(round(frame.shape[0] * sc)))
        if obs is None:
            obs, kps = Observations(vertices, size), []
        h = hist(frame) if hist else None
        cut = bool(is_cut(prev_hist, h)) if is_cut else False
        prev_hist = h
        kp = landmarks(frame)
        big = frame if frame.shape[1] == WIDTH else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = gray_small(big)
        G = None if (cut or prev_gray is None or obs.n == 0) else interframe(prev_gray, gray)
        prev_gray = gray
        masks = line_mask(big) if obs.wants_mask() else None
        obs.add(f, None if kp is None else kp[0] * S[0, 0], None if kp is None else kp[1], G, cut, masks)
        kps.append(kp)
        if obs.n >= chunk:
            flush()
            obs = None
    flush()
    cap.release()
    return out
