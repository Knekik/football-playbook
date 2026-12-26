"""Ball trajectory from many noisy candidates per frame.

The ball detectors fire on socks, line marks, advertising and the like, usually with high confidence, and miss the
ball in flight or in a crowd. Taking the best box per frame therefore produces a trace with jumps across the pitch.
Here every candidate of a whole shot is considered at once: the trace is the path through the candidates with the
largest summed confidence in which consecutive picks are physically reachable (maximum ball speed) and which
prefers smooth steps. Short gaps are then bridged by linear interpolation.
"""
import numpy as np

PARAMS = dict(
    vmax=38.0,      # m/s, fastest plausible ball speed (a hard shot is ~35 m/s); candidates further apart are not linked
    slack=2.5,      # m, tolerance on top of vmax * dt for position noise (homography, box)
    look=12,        # processed frames a link may span (gaps are bridged by the path)
    smooth=0.02,    # score penalty per metre of step length (prefers the short step among equal candidates)
    restart=1.5,    # score cost of a jump to somewhere unreachable (a new trace after the ball was lost); about 2 sure detections
    min_conf=0.05,
    bridge=10,      # processed frames up to which gaps between picks are interpolated
)


def select(times, cands, **kw):
    """times: (n,) seconds of the processed frames; cands: list of n arrays (k,3) = x, y [m], confidence.

    Returns an (n,2) array of ball positions with NaN where no ball is reported, and an (n,) bool of
    "detected" (False for interpolated).
    """
    p = {**PARAMS, **kw}
    n = len(times)
    idx = []                 # flat candidate list: (frame, x, y, conf)
    for i, c in enumerate(cands):
        for x, y, s in np.asarray(c, float).reshape(-1, 3):
            if s >= p["min_conf"]:
                idx.append((i, x, y, s))
    out, det = np.full((n, 2), np.nan), np.zeros(n, bool)
    if not idx:
        return out, det
    A = np.array(idx)
    fi = A[:, 0].astype(int)
    first = np.searchsorted(fi, np.arange(n + 1))
    best = A[:, 3].copy()                  # best path score ending in candidate j
    prev = np.full(len(A), -1)
    pm_val, pm_idx = -np.inf, -1            # best path ending in any earlier frame (for restarts)
    done = 0
    for j in range(len(A)):
        i = fi[j]
        while done < first[i]:             # fold candidates of frames < i into the prefix maximum
            if best[done] > pm_val:
                pm_val, pm_idx = best[done], done
            done += 1
        if pm_idx >= 0 and pm_val - p["restart"] + A[j, 3] > best[j]:
            best[j], prev[j] = pm_val - p["restart"] + A[j, 3], pm_idx
        lo = first[max(i - p["look"], 0)]
        hi = first[i]                     # candidates of earlier frames only
        if hi <= lo:
            continue
        k = np.arange(lo, hi)
        dt = times[i] - times[fi[k]]
        d = np.hypot(A[k, 1] - A[j, 1], A[k, 2] - A[j, 2])
        ok = d <= p["vmax"] * dt + p["slack"]
        if not ok.any():
            continue
        cand = best[k] - p["smooth"] * d
        cand = np.where(ok, cand, -np.inf)
        m = int(np.argmax(cand))
        if cand[m] + A[j, 3] > best[j]:
            best[j] = cand[m] + A[j, 3]
            prev[j] = k[m]
    j = int(np.argmax(best))
    path = []
    while j >= 0:
        path.append(j)
        j = prev[j]
    path = path[::-1]
    for j in path:
        out[fi[j]] = A[j, 1:3]
        det[fi[j]] = True
    # bridge short gaps
    pf = fi[path]
    for a, b in zip(pf[:-1], pf[1:]):
        reach = np.hypot(*(out[b] - out[a])) <= p["vmax"] * (times[b] - times[a]) + p["slack"]
        if 1 < b - a <= p["bridge"] + 1 and reach:
            for t in range(a + 1, b):
                w = (times[t] - times[a]) / (times[b] - times[a])
                out[t] = (1 - w) * out[a] + w * out[b]
    return out, det
