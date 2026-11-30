"""Shortcut baselines S1-S7, S4-ideal, the ray gate, and its ablations.

Every wrapper starts from the frame-0 ground-truth box (OPE) and, for k >= 1,
outputs one box per frame. Configs of one family run in lockstep: W has shape
(C, K, 7). H_hold = the wrapper's previous output; H_cv = constant velocity from
the wrapper's last two outputs (time-scaled; previous yaw and size; = H_hold at
k = 1); H_trk = the tracker's box at k.
"""
from __future__ import annotations

import itertools

import numpy as np

from .geometry import in_box, iou3d
from .rays import HC, NC, OC, PC, HIT_INFL, occluded, pass_norm

# ---- tuning grids (split A only)
M_GRID = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50]
R_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
K_GRID = [1, 2, 3, 5, 8]
TAU_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
THETA_GRID = [round(x, 2) for x in np.arange(0.0, 0.951, 0.05)]
A_GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
B_GRID = A_GRID
M_IDEAL = 10

S4_CFGS = list(itertools.product(M_GRID, R_GRID))
S3_CFGS = list(itertools.product(K_GRID, TAU_GRID))
GATE_CFGS = list(itertools.product(A_GRID, B_GRID))


def h_cv(Wk1, Wk2, ts, k):
    """Constant-velocity hypothesis for frame k from outputs k-1, k-2 (arrays (...,7))."""
    out = Wk1.copy()
    if k >= 2:
        dt, dtp = ts[k] - ts[k - 1], max(ts[k - 1] - ts[k - 2], 1e-6)
        out[..., :3] = Wk1[..., :3] + (Wk1[..., :3] - Wk2[..., :3]) * (dt / dtp)
    return out


class FrameEvidence:
    """Memoised evidence for boxes at one frame."""

    def __init__(self, sweep, prev_sweeps=(), gt=None):
        self.sw = sweep
        self.prev = [s for s in prev_sweeps if s is not None]
        self.gt = gt
        self._ray, self._hit, self._within, self._acc, self._accw, self._id = {}, {}, {}, {}, {}, {}
        self._tgt = None

    @staticmethod
    def _k(b):
        return np.asarray(b, float).tobytes()

    def ray(self, b):
        k = self._k(b)
        if k not in self._ray:
            self._ray[k] = self.sw.ray_evidence(b)
        return self._ray[k]

    def hit(self, b):
        k = self._k(b)
        if k not in self._hit:
            self._hit[k] = self.sw.n_hit(b)
        return self._hit[k]

    def within(self, b):
        """Returns within r of b, for every r in R_GRID (inside b inflated by r)."""
        k = self._k(b)
        if k not in self._within:
            self._within[k] = self.sw.hash.counts(b, R_GRID)
        return self._within[k]

    def hit_acc(self, b):
        k = self._k(b)
        if k not in self._acc:
            self._acc[k] = self.hit(b) + sum(s.hash.count(b, HIT_INFL) for s in self.prev)
        return self._acc[k]

    def within_acc(self, b):
        k = self._k(b)
        if k not in self._accw:
            self._accw[k] = self.within(b) + sum((s.hash.counts(b, R_GRID) for s in self.prev),
                                                 np.zeros(len(R_GRID), int))
        return self._accw[k]

    def target_pts(self):
        if self._tgt is None:
            c = self.sw.hash.candidates(self.gt, 0.0)
            self._tgt = c[in_box(c, self.gt, 0.0)]
        return self._tgt

    def n_ideal(self, b):
        k = self._k(b)
        if k not in self._id:
            self._id[k] = int(in_box(self.target_pts(), b, 0.0).sum()) if len(self.target_pts()) else 0
        return self._id[k]


def _init(C, K, gt0):
    W = np.zeros((C, K, 7))
    W[:, 0] = gt0
    return W


# ---------------- standalone shortcuts (tracker-independent)
def run_s1(gt0, K):
    W = _init(1, K, gt0)
    W[0, :] = gt0
    return W


def run_cv(gt0, ts):
    K = len(ts)
    W = _init(1, K, gt0)
    for k in range(1, K):
        W[0, k] = h_cv(W[0, k - 1], W[0, k - 2] if k >= 2 else None, ts, k)
    return W


def run_cv_snap(gt0, ts, sweeps):
    """S2 motion floor: constant velocity + offset-preserving snap (ground
    clearance 0.25 m, BEV margin 0.5 m, >= 5 points; heading = previous yaw)."""
    K = len(ts)
    W = _init(1, K, gt0)
    off = None

    def ng(sw, b):
        c = sw.hash.candidates(b, 0.5)
        d = c - b[:3]
        cs, sn = np.cos(b[6]), np.sin(b[6])
        lx = cs * d[:, 0] + sn * d[:, 1]; ly = -sn * d[:, 0] + cs * d[:, 1]
        m = (np.abs(lx) <= b[4] / 2 + 0.5) & (np.abs(ly) <= b[3] / 2 + 0.5) & (np.abs(d[:, 2]) <= b[5] / 2)
        m &= c[:, 2] > b[2] - b[5] / 2 + 0.25
        return c[m]

    for k in range(1, K):
        prev = W[0, k - 1]
        pred = h_cv(prev, W[0, k - 2] if k >= 2 else None, ts, k)
        g_prev = ng(sweeps[k - 1], prev)
        if len(g_prev) >= 5:
            cs, sn = np.cos(prev[6]), np.sin(prev[6])
            Rm = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
            off = Rm.T @ (prev[:3] - g_prev.mean(0))
        g_now = ng(sweeps[k], pred)
        if len(g_now) >= 5 and off is not None:
            cs, sn = np.cos(pred[6]), np.sin(pred[6])
            Rm = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
            pred = pred.copy(); pred[:3] = g_now.mean(0) + Rm @ off
        W[0, k] = pred
    return W


# ---------------- wrappers over a tracker's boxes T (K,7)
def run_s3(T, gt0):
    K = len(T); C = len(S3_CFGS)
    W = _init(C, K, gt0)
    for k in range(1, K):
        for c, (Kw, tau) in enumerate(S3_CFGS):
            static = k >= Kw and np.hypot(*(T[k, :2] - T[k - Kw, :2])) < tau
            W[c, k] = W[c, k - 1] if static else T[k]
    return W


def run_s5(T, gt0, ts):
    K = len(T); C = len(THETA_GRID)
    th = np.array(THETA_GRID)
    W = _init(C, K, gt0)
    for k in range(1, K):
        cv = h_cv(W[:, k - 1], W[:, k - 2] if k >= 2 else None, ts, k)
        iou = iou3d(np.broadcast_to(T[k], cv.shape), cv)
        W[:, k] = np.where((iou < th)[:, None], cv, T[k])
    return W


def run_s4(T, gt0, evs, acc=False):
    """S4 (acc=False) or S7 (acc=True, points of the last 3 keyframes)."""
    K = len(T); C = len(S4_CFGS)
    W = _init(C, K, gt0)
    for k in range(1, K):
        ev = evs[k]
        hit = ev.hit_acc if acc else ev.hit
        wit = ev.within_acc if acc else ev.within
        nT = hit(T[k]); wT = wit(T[k])
        for c, (m, r) in enumerate(S4_CFGS):
            hold = W[c, k - 1]
            if nT >= m:
                W[c, k] = T[k]
            elif hit(hold) < m and wT[R_GRID.index(r)] >= m:
                W[c, k] = T[k]
            else:
                W[c, k] = hold
    return W


def run_s4_ideal(T, gt0, evs):
    K = len(T)
    W = _init(1, K, gt0)
    for k in range(1, K):
        ev = evs[k]; hold = W[0, k - 1]
        nT = ev.n_ideal(T[k])
        if nT >= M_IDEAL:
            W[0, k] = T[k]
        elif ev.n_ideal(hold) < M_IDEAL and nT >= M_IDEAL:  # r_id = 0
            W[0, k] = T[k]
        else:
            W[0, k] = hold
    return W


def run_s6(T, gt0, evs):
    K = len(T)
    W = _init(1, K, gt0)
    for k in range(1, K):
        ev = evs[k]; hold = W[0, k - 1]
        W[0, k] = hold if (ev.hit(T[k]) == 0 and ev.ray(hold)[OC] > 0) else T[k]
    return W


def gate_step(ev, Tk, hold, cv, a, b, m, variant="full"):
    """Ray hold/move gate (section 2.3).

    full: dense (n_hit(H_trk) >= m) -> H_trk; else H_hold occluded -> H_cv;
          else H_hold not refuted (pass_norm <= a) -> H_hold;
          else H_trk empty and visible (n_hit = 0, pass_norm > b) -> H_cv;
          else H_trk occluded -> H_cv; else H_trk.
    Ablations (reported only): 'hit', 'pass', 'occ' use one evidence type.
    """
    if variant == "full":
        if ev.hit(Tk) >= m:
            return Tk
        eh = ev.ray(hold)
        if occluded(eh):
            return cv
        if pass_norm(eh) <= a:
            return hold
        et = ev.ray(Tk)
        if ev.hit(Tk) == 0 and pass_norm(et) > b:
            return cv
        if occluded(et):
            return cv
        return Tk
    if variant == "hit":
        if ev.hit(Tk) >= m:
            return Tk
        if ev.hit(hold) > 0:
            return hold
        return cv if ev.hit(Tk) == 0 else Tk
    if variant == "pass":
        if pass_norm(ev.ray(hold)) <= a:
            return hold
        return cv if pass_norm(ev.ray(Tk)) > b else Tk
    if variant == "occ":
        return cv if (occluded(ev.ray(hold)) or occluded(ev.ray(Tk))) else Tk
    raise ValueError(variant)


def run_gate(T, gt0, ts, evs, cfgs, m, variant="full"):
    K = len(T); C = len(cfgs)
    W = _init(C, K, gt0)
    for k in range(1, K):
        cv = h_cv(W[:, k - 1], W[:, k - 2] if k >= 2 else None, ts, k)
        for c, (a, b) in enumerate(cfgs):
            W[c, k] = gate_step(evs[k], T[k], W[c, k - 1], cv[c], a, b, m, variant)
    return W
