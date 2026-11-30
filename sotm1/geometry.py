"""Upright boxes as arrays [cx, cy, cz, w, l, h, yaw] in the nuScenes global frame.

yaw rotates the box length axis (local +x) about +z; w is the local-y extent,
l the local-x extent, h the z extent (nuScenes / Open3DSOT convention).
"""
from __future__ import annotations

import numpy as np


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def quat_yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def bev_corners(b):
    """(..., 4, 2) BEV corners, counter-clockwise. b: (..., 7)."""
    b = np.asarray(b, float)
    hl, hw = b[..., 4] / 2, b[..., 3] / 2
    lx = np.stack([hl, -hl, -hl, hl], -1)
    ly = np.stack([hw, hw, -hw, -hw], -1)
    c, s = np.cos(b[..., 6])[..., None], np.sin(b[..., 6])[..., None]
    return np.stack([b[..., 0:1] + c * lx - s * ly, b[..., 1:2] + s * lx + c * ly], -1)


def corners3d(b):
    """(8, 3) corners of one box."""
    c2 = bev_corners(b)
    z0, z1 = b[2] - b[5] / 2, b[2] + b[5] / 2
    return np.concatenate([np.c_[c2, np.full(4, z0)], np.c_[c2, np.full(4, z1)]])


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def bev_intersection_area(A, B):
    """Intersection area of convex quads A, B: (N, 4, 2) CCW. Vectorised."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    N = A.shape[0]
    eps = 1e-9

    def inside(P, Q):  # P (N,k,2) points, Q (N,4,2) CCW quad -> (N,k)
        ok = np.ones(P.shape[:2], bool)
        for i in range(4):
            q0 = Q[:, i][:, None, :]; q1 = Q[:, (i + 1) % 4][:, None, :]
            ok &= _cross(q0, q1, P) >= -eps
        return ok

    pts = [A, B]
    msk = [inside(A, B), inside(B, A)]
    for i in range(4):
        a0 = A[:, i][:, None, :]; a1 = A[:, (i + 1) % 4][:, None, :]
        b0 = B; b1 = np.roll(B, -1, axis=1)
        r = a1 - a0; s = b1 - b0
        den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        qp = b0 - a0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / den
            u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
        ok = (np.abs(den) > 1e-12) & (t >= -eps) & (t <= 1 + eps) & (u >= -eps) & (u <= 1 + eps)
        P = a0 + np.where(ok, t, 0.0)[..., None] * r
        pts.append(P); msk.append(ok)
    P = np.concatenate(pts, 1); M = np.concatenate(msk, 1)
    cnt = M.sum(1)
    cen = (P * M[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
    ang = np.arctan2(P[..., 1] - cen[:, None, 1], P[..., 0] - cen[:, None, 0])
    ang = np.where(M, ang, np.inf)
    order = np.argsort(ang, 1)
    P = np.take_along_axis(P, order[..., None], 1)
    M = np.take_along_axis(M, order, 1)
    last = np.maximum(cnt - 1, 0)
    lastp = P[np.arange(N), last]
    P = np.where(M[..., None], P, lastp[:, None, :])
    Pn = np.roll(P, -1, axis=1)
    area = 0.5 * np.abs((P[..., 0] * Pn[..., 1] - Pn[..., 0] * P[..., 1]).sum(1))
    return np.where(cnt >= 3, area, 0.0)


def iou3d(a, b):
    """Open3DSOT-compatible upright 3D IoU (estimateOverlap dim=3, up=z), including
    its vertical-extent convention [cz - h, cz]. a, b: (N, 7) or (7,)."""
    a = np.atleast_2d(np.asarray(a, float)); b = np.atleast_2d(np.asarray(b, float))
    a, b = np.broadcast_arrays(a, b)
    inter_bev = bev_intersection_area(bev_corners(a), bev_corners(b))
    zmax = np.minimum(a[:, 2], b[:, 2])
    zmin = np.maximum(a[:, 2] - a[:, 5], b[:, 2] - b[:, 5])
    inter = inter_bev * np.maximum(0.0, zmax - zmin)
    va = a[:, 3] * a[:, 4] * a[:, 5]; vb = b[:, 3] * b[:, 4] * b[:, 5]
    union = va + vb - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def center_dist(a, b):
    a = np.atleast_2d(a); b = np.atleast_2d(b)
    return np.linalg.norm(a[:, :3] - b[:, :3], axis=1)


def in_box(pts, b, infl=0.0):
    """Mask of points (N,3) inside box b inflated by ``infl`` metres on every face."""
    if len(pts) == 0:
        return np.zeros(0, bool)
    d = pts[:, :3] - b[:3]
    c, s = np.cos(b[6]), np.sin(b[6])
    lx = c * d[:, 0] + s * d[:, 1]
    ly = -s * d[:, 0] + c * d[:, 1]
    return ((np.abs(lx) <= b[4] / 2 + infl) & (np.abs(ly) <= b[3] / 2 + infl)
            & (np.abs(d[:, 2]) <= b[5] / 2 + infl))
