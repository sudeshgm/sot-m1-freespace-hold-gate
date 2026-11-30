import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sotm1 import wrappers as Wr  # noqa: E402
from sotm1.data import split_of  # noqa: E402
from sotm1.geometry import in_box, iou3d  # noqa: E402
from sotm1.metrics import frame_success, success_auc  # noqa: E402
from sotm1.rays import AZ, NAZ, HC, NC, OC, PC, Sweep, occluded, pass_norm  # noqa: E402


# ---------------- IoU and Success
def test_iou_identity_and_disjoint():
    b = np.array([0, 0, 0, 2, 4, 1.5, 0.3])
    assert iou3d(b, b)[0] == pytest.approx(1.0)
    assert iou3d(b, b + [10, 0, 0, 0, 0, 0, 0])[0] == 0.0


def test_iou_hand_computed_shift():
    a = np.array([0, 0, 0, 2, 4, 1, 0.0])  # l=4 along x, w=2 along y
    b = np.array([1, 0, 0, 2, 4, 1, 0.0])  # shifted 1 m along x: overlap 3*2*1=6
    assert iou3d(a, b)[0] == pytest.approx(6 / (8 + 8 - 6))
    c = np.array([0, 0, 0.5, 2, 4, 1, 0.0])  # z-shift 0.5 (Open3DSOT extent [cz-h, cz])
    assert iou3d(a, c)[0] == pytest.approx(4 / (8 + 8 - 4))


def test_iou_rotated_square_and_mc():
    a = np.array([0, 0, 0, 2, 2, 1, 0.0])
    b = np.array([0, 0, 0, 2, 2, 1, np.pi / 4])
    inter = 8 * (np.sqrt(2) - 1)  # regular octagon of a unit-half-width square pair
    assert iou3d(a, b)[0] == pytest.approx(inter / (8 - inter), rel=1e-9)
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = np.r_[rng.normal(0, 1, 2), 0, rng.uniform(1, 3, 2), 1, rng.uniform(-3, 3)]
        q = np.r_[rng.normal(0, 1, 2), 0, rng.uniform(1, 3, 2), 1, rng.uniform(-3, 3)]
        pts = rng.uniform(-5, 5, (200000, 3)); pts[:, 2] = 0
        ia = in_box(pts, p) & in_box(pts, q)
        mc = ia.mean() * 100
        inter = iou3d(p, q)[0] * (p[3] * p[4] + q[3] * q[4]) / (1 + iou3d(p, q)[0])
        assert inter == pytest.approx(mc, abs=0.08)


def test_success_hand_computed():
    ious = np.array([1.0, 0.5, 0.0])
    # thresholds 0,0.05,...,1: frame 1 counts at all 21; frame 0.5 at th<=0.5 (11 of 21);
    # frame 0 only at th=0. Trapezoid AUC of each indicator x 100:
    hand = (100.0 + (0.5 * 100 + 2.5) + 2.5) / 3
    assert success_auc(ious) == pytest.approx(hand)
    assert frame_success(ious).mean() == pytest.approx(hand)
    # floating-point IoU of identical boxes counts at the 1.0 threshold
    b = np.array([[123.4, 987.6, 1.1, 1.9, 4.6, 1.7, 2.3]])
    assert frame_success(iou3d(b, b))[0] == pytest.approx(100.0)


# ---------------- ray classification
def _synthetic_sweep(range_fn, ring_el):
    """One return per (ring, azimuth-bin centre) at range range_fn(ring, az)."""
    pts = []
    for i, el in enumerate(ring_el):
        for j in range(NAZ):
            az = (j + 0.5) * AZ - np.pi
            r = range_fn(i, az, el) if np.cos(az) > 0.2 else 50.0  # boxes lie ahead (+x)
            pts.append([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el), 0, i])
    return Sweep(np.array(pts, np.float32), np.eye(3), np.zeros(3), np.asarray(ring_el))


RING_EL = np.deg2rad(np.linspace(-10, 5, 32))
BOX = np.array([10.0, 0.0, -0.5, 2.0, 4.0, 1.5, np.pi / 2])  # x in [9, 11], y in [-2, 2]


def test_ray_pass_through():
    sw = _synthetic_sweep(lambda i, az, el: 40.0, RING_EL)  # wall far behind
    ev = sw.ray_evidence(BOX)
    assert ev[NC] > 8 and ev[PC] == ev[NC] and ev[HC] == 0 and ev[OC] == 0
    assert pass_norm(ev) == 1.0 and sw.n_hit(BOX) == 0


def test_ray_occluded_and_hit():
    sw = _synthetic_sweep(lambda i, az, el: 5.0, RING_EL)  # occluder in front
    ev = sw.ray_evidence(BOX)
    assert ev[OC] == ev[NC] and occluded(ev)
    # returns on the box front face (x = 9): range = 9 / (cos el cos az)
    sw2 = _synthetic_sweep(lambda i, az, el: 9.05 / (np.cos(el) * np.cos(az)), RING_EL)
    ev2 = sw2.ray_evidence(BOX)
    assert ev2[HC] > 0 and ev2[PC] == 0 and sw2.n_hit(BOX) > 0


def test_ray_tolerances():
    # wide box (40 m across) and near-horizontal rings, so central rays exit the back face x=11
    wide = np.array([10.0, 0.0, -0.5, 2.0, 40.0, 1.5, np.pi / 2])
    el2 = np.deg2rad(np.linspace(-4, 0, 32))
    def rf(i, az, el):
        return 11.0 / (np.cos(el) * np.cos(az)) + 0.4  # 0.4 m past far face: < 0.5 m tolerance
    sw = _synthetic_sweep(rf, el2)
    ev = sw.ray_evidence(wide)
    cells, near, far = sw.footprint(wide)
    is_pass = sw.rmin[cells] > far + np.maximum(0.5, 0.02 * far)
    az = (cells % NAZ + 0.5) * AZ - np.pi
    back = 11.0 / (np.cos(el2[cells // NAZ]) * np.cos(az))
    # only cells whose rays leave through a side / bottom face (far < back-face range) can be pass
    assert ev[PC] <= is_pass.sum() and np.all(far[is_pass] < back[is_pass] - 0.05)
    def rf2(i, az, el):
        return 11.0 / (np.cos(el) * np.cos(az)) + 2.0  # 2 m past far face -> pass
    ev2 = _synthetic_sweep(rf2, el2).ray_evidence(wide)
    assert ev2[PC] > 0.9 * ev2[NC]
    assert ev[PC] < 0.1 * ev2[PC]
    def rf3(i, az, el):
        return 8.8 / (np.cos(el) * np.cos(az))  # 0.2 m in front of near face: hit (inflated)
    sw3 = _synthetic_sweep(rf3, RING_EL)
    assert sw3.ray_evidence(BOX)[OC] == 0 and sw3.n_hit(BOX) > 0
    def rf4(i, az, el):
        return 8.0 / (np.cos(el) * np.cos(az))  # 1 m in front: occluded
    assert _synthetic_sweep(rf4, RING_EL).ray_evidence(BOX)[OC] > 0


# ---------------- hold / release logic
class FakeEv:
    def __init__(self, hits, rays):
        self.h, self.r = hits, rays

    def hit(self, b):
        return self.h[tuple(np.round(b, 6))]

    def ray(self, b):
        return self.r[tuple(np.round(b, 6))]


def _ev(nc, hc, pc, oc, nr=0):
    return (nc, hc, pc, oc, nr, nc - oc - nr)


def test_gate_logic():
    T = np.array([1, 0, 0, 2, 4, 1.5, 0.0]); H = np.zeros(7); H[3:6] = [2, 4, 1.5]
    CV = np.array([2, 0, 0, 2, 4, 1.5, 0.0])
    k = lambda b: tuple(np.round(b, 6))  # noqa: E731
    # dense tracker -> follow tracker
    ev = FakeEv({k(T): 20, k(H): 0}, {k(T): _ev(20, 10, 0, 0), k(H): _ev(20, 0, 20, 0)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), T)
    # sparse tracker, hold not refuted -> hold
    ev = FakeEv({k(T): 2, k(H): 3}, {k(T): _ev(20, 2, 0, 0), k(H): _ev(20, 3, 2, 0)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), H)
    # hold refuted, tracker has hits -> tracker
    ev = FakeEv({k(T): 2, k(H): 0}, {k(T): _ev(20, 2, 0, 0), k(H): _ev(20, 0, 15, 0)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), T)
    # hold refuted, tracker empty and visible -> motion prior
    ev = FakeEv({k(T): 0, k(H): 0}, {k(T): _ev(20, 0, 15, 0), k(H): _ev(20, 0, 15, 0)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), CV)
    # hold occluded -> motion prior
    ev = FakeEv({k(T): 0, k(H): 0}, {k(T): _ev(20, 0, 0, 0), k(H): _ev(20, 0, 0, 18)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), CV)
    # hold refuted, tracker occluded -> motion prior
    ev = FakeEv({k(T): 1, k(H): 0}, {k(T): _ev(20, 1, 0, 17), k(H): _ev(20, 0, 15, 0)})
    assert np.array_equal(Wr.gate_step(ev, T, H, CV, 0.3, 0.3, 10), CV)


class FakeEv4:
    def __init__(self, hits, within):
        self.h, self.w = hits, within

    def hit(self, b):
        return self.h.get(tuple(np.round(b, 6)), 0)

    def within(self, b):
        return self.w[tuple(np.round(b, 6))]


def test_s4_hold_release():
    gt0 = np.array([0, 0, 0, 2, 4, 1.5, 0.0])
    T = np.stack([gt0, gt0 + [1, 0, 0, 0, 0, 0, 0], gt0 + [2, 0, 0, 0, 0, 0, 0]])
    k = lambda b: tuple(np.round(b, 6))  # noqa: E731
    nr = len(Wr.R_GRID)
    # frame 1: tracker sparse (2 hits), hold has 9 hits -> hold for m=5
    # frame 2: tracker sparse (1 hit) but >= m within r -> release when hold has < m
    e1 = FakeEv4({k(T[1]): 2, k(gt0): 9}, {k(T[1]): np.full(nr, 2)})
    e2 = FakeEv4({k(T[2]): 1, k(gt0): 0}, {k(T[2]): np.full(nr, 6)})
    W = Wr.run_s4(T, gt0, [None, e1, e2])
    c = Wr.S4_CFGS.index((5, 1.0))
    assert np.array_equal(W[c, 1], gt0) and np.array_equal(W[c, 2], T[2])
    c = Wr.S4_CFGS.index((1, 1.0))  # dense at m=1 -> follow tracker
    assert np.array_equal(W[c, 1], T[1])


def test_split_even_odd():
    names = [f"scene-{i:04d}" for i in (5, 3, 9, 1)]
    sp = split_of(sorted(names))
    assert [sp[s] for s in sorted(names)] == ["A", "B", "A", "B"]
