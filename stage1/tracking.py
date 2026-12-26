"""Tracking of persons on the pitch plane (metres) instead of in the image.

The camera pans and zooms, so boxes jump between processed frames and an image-space tracker (ByteTrack)
loses its tracks all the time. The registration (stage1/homography.py) gives every frame an image -> pitch
homography, so the foot points of all detections live in one fixed coordinate system and a constant-velocity
Kalman filter with distance gating follows the players there. Two-stage association as in ByteTrack
(confident detections first, then weak ones for the tracks that are still unmatched).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

PARAMS = dict(
    hi=0.50,          # confidence of "confident" detections (stage 1); also needed to start a track
    lo=0.10,          # weakest detection used at all (stage 2)
    gate=3.5,         # m, maximum distance detection <-> predicted position (stage 1)
    gate_lo=1.5,      # m, same for weak detections
    max_age=60,       # processed frames a track survives without detection
    min_hits=2,       # detections before a track is reported
    q_pos=0.05, q_vel=3.0, r=0.3,   # Kalman noise (m, m/s per step, m)
    app_w=0.06,       # weight of the shirt colour distance (Lab) in the association cost, m per unit; 0 = off
    nms_iou=0.6,      # box overlap above which the weaker of two detections (any class) is dropped
    feat_conf=0.25,   # only detections at least this confident feed the jersey colour clustering (weak boxes are partial / merged)
    dup=0.8,          # m, feet closer than this are one person (the weaker detection is dropped)
)


class _Track:
    __slots__ = ("id", "x", "P", "hits", "age", "last", "cls", "app", "n")  # noqa

    def __init__(self, tid, xy, cls, conf, app):
        self.id = tid
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([0.5, 0.5, 9.0, 9.0])
        self.hits, self.age, self.last = 1, 0, xy
        self.cls = {int(cls): float(conf)}
        self.app = None if app is None or np.isnan(app).any() else app
        self.n = 1

    def predict(self, dt, p):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = np.diag([p["q_pos"] ** 2, p["q_pos"] ** 2, (p["q_vel"] * dt) ** 2, (p["q_vel"] * dt) ** 2])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q
        self.age += 1

    def update(self, xy, cls, conf, app, p):
        Hm = np.zeros((2, 4)); Hm[0, 0] = Hm[1, 1] = 1
        S = Hm @ self.P @ Hm.T + np.eye(2) * p["r"] ** 2
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xy) - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P
        self.hits += 1
        self.age = 0
        self.cls[int(cls)] = self.cls.get(int(cls), 0.0) + float(conf)
        if app is not None and not np.isnan(app).any():
            self.app = app if self.app is None else 0.9 * self.app + 0.1 * app
        self.n += 1

    @property
    def role_cls(self):
        return max(self.cls, key=self.cls.get)


class PitchTracker:
    def __init__(self, dt=0.08, **kw):
        self.p = {**PARAMS, **kw}
        self.dt = dt
        self.tracks, self.next_id = [], 1

    def reset(self):
        self.tracks = []

    def _assoc(self, trs, xy, app, gate):
        if not trs or len(xy) == 0:
            return [], list(range(len(trs))), list(range(len(xy)))
        pred = np.array([t.x[:2] for t in trs])
        D = np.hypot(pred[:, None, 0] - xy[None, :, 0], pred[:, None, 1] - xy[None, :, 1])
        cost = D.copy()
        if self.p["app_w"] and app is not None:
            for i, t in enumerate(trs):
                if t.app is not None:
                    da = np.linalg.norm(app - t.app, axis=1)
                    cost[i] += self.p["app_w"] * np.where(np.isnan(da), 0.0, da)
        cost = np.where(D <= gate, cost, 1e6)
        r, k = linear_sum_assignment(cost)
        ok = cost[r, k] < 1e5
        m = list(zip(r[ok], k[ok]))
        ur = sorted(set(range(len(trs))) - {a for a, _ in m})
        uk = sorted(set(range(len(xy))) - {b for _, b in m})
        return m, ur, uk

    def update(self, xy, conf, cls, app=None):
        """xy (n,2) pitch coordinates of the feet, conf (n,), cls (n,) -> track id per detection (-1 = none)."""
        p = self.p
        xy, conf = np.asarray(xy, float).reshape(-1, 2), np.asarray(conf, float)
        ids = np.full(len(xy), -1, int)
        for t in self.tracks:
            t.predict(self.dt, p)
        hi = np.where(conf >= p["hi"])[0]
        lo = np.where((conf < p["hi"]) & (conf >= p["lo"]))[0]
        trs = list(self.tracks)
        sub = lambda idx: (xy[idx], None if app is None else app[idx])
        m, ur, uk = self._assoc(trs, xy[hi], None if app is None else app[hi], p["gate"])
        for a, b in m:
            j = hi[b]
            trs[a].update(xy[j], cls[j], conf[j], None if app is None else app[j], p)
            ids[j] = trs[a].id
        rest = [trs[i] for i in ur]
        m2, ur2, _ = self._assoc(rest, xy[lo], None if app is None else app[lo], p["gate_lo"])
        for a, b in m2:
            j = lo[b]
            rest[a].update(xy[j], cls[j], conf[j], None if app is None else app[j], p)
            ids[j] = rest[a].id
        for b in uk:
            j = hi[b]
            if conf[j] >= p["hi"]:
                t = _Track(self.next_id, xy[j], cls[j], conf[j], None if app is None else app[j])
                self.next_id += 1
                self.tracks.append(t)
                ids[j] = t.id
        self.tracks = [t for t in self.tracks if t.age <= p["max_age"]]
        return ids

    def role_of(self, tid):
        for t in self.tracks:
            if t.id == tid:
                return t.role_cls
        return None


def box_nms(xyxy, conf, thr):
    """Indices kept by class-agnostic non-maximum suppression."""
    order = np.argsort(-conf)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        o = order[1:]
        if not len(o):
            break
        w = np.clip(np.minimum(xyxy[i, 2], xyxy[o, 2]) - np.maximum(xyxy[i, 0], xyxy[o, 0]), 0, None)
        h = np.clip(np.minimum(xyxy[i, 3], xyxy[o, 3]) - np.maximum(xyxy[i, 1], xyxy[o, 1]), 0, None)
        inter = w * h
        a = (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1])
        b = (xyxy[o, 2] - xyxy[o, 0]) * (xyxy[o, 3] - xyxy[o, 1])
        order = o[inter / (a + b - inter + 1e-9) < thr]
    return np.array(sorted(keep), int)


def dedupe_feet(feet, conf, radius):
    """Indices kept after dropping, of every pair of feet closer than `radius`, the less confident one."""
    keep = []
    for i in np.argsort(-conf):
        if all(np.hypot(*(feet[i] - feet[j])) > radius for j in keep):
            keep.append(i)
    return np.array(sorted(keep), int)


def prepare(xyxy, conf, to_pitch, H, nms_iou=PARAMS["nms_iou"], dup=PARAMS["dup"]):
    """Person detections of one frame -> (kept indices, feet in pitch metres)."""
    if not len(xyxy):
        return np.zeros(0, int), np.zeros((0, 2))
    k = box_nms(xyxy, conf, nms_iou) if nms_iou else np.arange(len(xyxy))
    feet = to_pitch(H, np.c_[(xyxy[k, 0] + xyxy[k, 2]) / 2, xyxy[k, 3]])
    if dup:
        j = dedupe_feet(feet, conf[k], dup)
        k, feet = k[j], feet[j]
    return k, feet


def vote_roles(df, minority=0.15):
    """One role per track. The detector flips between player / goalkeeper / referee within a track and produces the two
    rare classes far less often than they occur, so a plain majority erases every goalkeeper and referee: a track
    becomes goalkeeper / referee as soon as that class makes up `minority` of its rows (the larger one if both do)."""
    m = df.role.isin(["player", "goalkeeper", "referee"])
    share = df[m].groupby(["track", "role"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0)
    rare = share.reindex(columns=["goalkeeper", "referee"], fill_value=0)
    pick = rare.idxmax(axis=1).where(rare.max(axis=1) >= minority, "player")
    df.loc[m, "role"] = df.loc[m, "track"].map(pick)
    return df
