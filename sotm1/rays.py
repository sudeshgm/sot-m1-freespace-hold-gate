"""Range-image ray evidence for box hypotheses (PREREG section 5, fixed tolerances).

Range image: ring 0-31 x azimuth bins of 0.4 deg (900 bins), in the LIDAR_TOP
sensor frame. A cell belongs to a box's footprint if a ray at the ring's
elevation and any of the bin's start / centre / end azimuths intersects the box
(exact slab test in the box frame; the box's azimuth interval at a fixed
elevation is convex, and car-size boxes span far more than half a bin).

Per footprint cell, with near / far = entry / exit range of the box along the
cell's intersecting rays (min entry, max exit):
  hit   if any return of the cell lies inside the box inflated by 0.3 m;
  pass  if the nearest return range > far + max(0.5, 0.02 * far);
  occ   if the nearest return range < near - 0.5;
  else  ignored. Cells with no return (no measured range) are ignored.
n_hit (point count) = number of returns inside the box inflated by 0.3 m.
Normalisation = number of footprint cells.
Returns closer than MIN_RANGE (no-return placeholders near the origin and the
ego body) are not measurements and are dropped.
"""
from __future__ import annotations

import numpy as np

from .geometry import corners3d, in_box

NRING = 32
AZ = np.deg2rad(0.4)
NAZ = 900
HIT_INFL = 0.3
PASS_ABS = 0.5
PASS_REL = 0.02
OCC_TOL = 0.5
MIN_RANGE = 2.5
EL_PAD = np.deg2rad(3.0)
GRID = 4.0  # BEV hash cell (m) for point-in-box queries
_KY = 1 << 20


def estimate_ring_elevations(raws):
    """Per-ring median elevation (rad) from valid returns of the given sweeps."""
    els = [[] for _ in range(NRING)]
    for p in raws:
        r = np.linalg.norm(p[:, :3], axis=1)
        k = r >= MIN_RANGE
        el = np.arctan2(p[k, 2], np.hypot(p[k, 0], p[k, 1]))
        ring = p[k, 4].astype(int)
        for i in range(NRING):
            els[i].append(el[ring == i])
    return np.array([np.median(np.concatenate(e)) for e in els])


class PointHash:
    """BEV hash of global points for fast box counts."""

    def __init__(self, pg):
        kx = np.floor(pg[:, 0] / GRID).astype(np.int64)
        ky = np.floor(pg[:, 1] / GRID).astype(np.int64)
        key = kx * _KY + (ky + _KY // 2)
        o = np.argsort(key, kind="stable")
        self.p = pg[o]
        self.key = key[o]

    def candidates(self, b, infl):
        rad = 0.5 * np.hypot(b[3], b[4]) + infl
        x0, x1 = int(np.floor((b[0] - rad) / GRID)), int(np.floor((b[0] + rad) / GRID))
        y0, y1 = int(np.floor((b[1] - rad) / GRID)), int(np.floor((b[1] + rad) / GRID))
        sl = []
        for kx in range(x0, x1 + 1):
            lo = np.searchsorted(self.key, kx * _KY + y0 + _KY // 2)
            hi = np.searchsorted(self.key, kx * _KY + y1 + _KY // 2 + 1)
            if hi > lo:
                sl.append(self.p[lo:hi])
        return np.concatenate(sl) if sl else np.zeros((0, 3))

    def count(self, b, infl=0.0):
        c = self.candidates(b, infl)
        return int(in_box(c, b, infl).sum())

    def counts(self, b, infls):
        c = self.candidates(b, max(infls))
        return np.array([int(in_box(c, b, r).sum()) for r in infls])


class Sweep:
    def __init__(self, raw, R, t, ring_el):
        r = np.linalg.norm(raw[:, :3], axis=1)
        keep = r >= MIN_RANGE
        ps = raw[keep, :3].astype(float)
        ring = raw[keep, 4].astype(np.int64)
        az = np.arctan2(ps[:, 1], ps[:, 0])
        azb = np.floor((az + np.pi) / AZ).astype(np.int64) % NAZ
        cell = ring * NAZ + azb
        o = np.argsort(cell, kind="stable")
        self.R, self.t, self.ring_el = R, t, ring_el
        self.pg = ps[o] @ R.T + t
        self.rng = r[keep][o]
        self.cell = cell[o]
        self.start = np.searchsorted(self.cell, np.arange(NRING * NAZ + 1))
        rmin = np.full(NRING * NAZ, np.inf)
        np.minimum.at(rmin, self.cell, self.rng)
        self.rmin = rmin
        self.hash = PointHash(self.pg)

    # ---- ray footprint and classification
    def footprint(self, b):
        """Footprint cells of box b with entry/exit ranges: (cells, near, far)."""
        cs = (corners3d(b) - self.t) @ self.R  # sensor frame
        rho = np.hypot(cs[:, 0], cs[:, 1])
        if np.min(np.linalg.norm(cs, axis=1)) < 1.0:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        az = np.arctan2(cs[:, 1], cs[:, 0])
        cen = np.arctan2(cs[:, 1].mean(), cs[:, 0].mean())
        daz = (az - cen + np.pi) % (2 * np.pi) - np.pi
        lo, hi = cen + daz.min(), cen + daz.max()
        b0 = int(np.floor((lo + np.pi) / AZ)) - 1
        b1 = int(np.floor((hi + np.pi) / AZ)) + 1
        bins = np.arange(b0, b1 + 1)
        el = np.arctan2(cs[:, 2], rho)
        rings = np.nonzero((self.ring_el >= el.min() - EL_PAD) & (self.ring_el <= el.max() + EL_PAD))[0]
        if len(rings) == 0 or len(bins) == 0:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        RI, BI = np.meshgrid(rings, bins, indexing="ij")
        RI, BI = RI.ravel(), BI.ravel()
        azs = (BI[:, None] + np.array([0.0, 0.5, 1.0])[None, :]) * AZ - np.pi  # (n,3)
        els = self.ring_el[RI][:, None] * np.ones((1, 3))
        ds = np.stack([np.cos(els) * np.cos(azs), np.cos(els) * np.sin(azs), np.sin(els)], -1)
        dg = ds @ self.R.T
        c, s = np.cos(b[6]), np.sin(b[6])
        M = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # global -> box
        ol = M @ (self.t - b[:3])
        dl = dg @ M.T
        half = np.array([b[4] / 2, b[3] / 2, b[5] / 2])
        dl = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
        t1 = (-half - ol) / dl
        t2 = (half - ol) / dl
        tmin = np.minimum(t1, t2).max(-1)
        tmax = np.maximum(t1, t2).min(-1)
        hit = tmax >= np.maximum(tmin, 0.0)
        anyh = hit.any(1)
        near = np.where(hit, np.maximum(tmin, 0.0), np.inf).min(1)[anyh]
        far = np.where(hit, tmax, -np.inf).max(1)[anyh]
        cells = RI[anyh] * NAZ + (BI[anyh] % NAZ)
        # merge duplicates (wrapped bins)
        if len(cells) != len(np.unique(cells)):
            u, inv = np.unique(cells, return_inverse=True)
            n2 = np.full(len(u), np.inf); f2 = np.full(len(u), -np.inf)
            np.minimum.at(n2, inv, near); np.maximum.at(f2, inv, far)
            cells, near, far = u, n2, f2
        return cells, near, far

    def ray_evidence(self, b):
        """dict: n_cells, hit_c, pass_c, occ_c, noret_c, vis_c (cells)."""
        cells, near, far = self.footprint(b)
        n = len(cells)
        if n == 0:
            return (0, 0, 0, 0, 0, 0)
        st, en = self.start[cells], self.start[cells + 1]
        lens = en - st
        hitc = np.zeros(n, bool)
        if lens.sum():
            idx = np.repeat(st - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
            owner = np.repeat(np.arange(n), lens)
            ins = in_box(self.pg[idx], b, HIT_INFL)
            hitc[owner[ins]] = True
        rm = self.rmin[cells]
        noret = ~np.isfinite(rm)
        passc = ~hitc & ~noret & (rm > far + np.maximum(PASS_ABS, PASS_REL * far))
        occc = ~hitc & ~noret & ~passc & (rm < near - OCC_TOL)
        nh, npas, nocc, nnr = int(hitc.sum()), int(passc.sum()), int(occc.sum()), int(noret.sum())
        return (n, nh, npas, nocc, nnr, n - nocc - nnr)

    def n_hit(self, b):
        return self.hash.count(b, HIT_INFL)


# evidence tuple indices
NC, HC, PC, OC, NR, VC = range(6)


def pass_norm(ev):
    return ev[PC] / ev[NC] if ev[NC] > 0 else 0.0


def occluded(ev):
    """n_occ-dominated: fewer than 25% of the footprint's cells visible (section 7)."""
    return ev[NC] > 0 and ev[VC] < 0.25 * ev[NC]
