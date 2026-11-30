"""Per-scene evaluation worker and data loading."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import wrappers as Wr
from .data import load_sweep_raw
from .geometry import center_dist, iou3d
from .metrics import frame_precision, frame_success
from .rays import NC, VC, Sweep, pass_norm

from .config import TRACKER_CSV  # noqa: E402
TRACKERS = ("m2track", "mbptrack", "trackany3d")
SUBSETS = ("all", "OCC", "LOWRAY", "INFORM", "moved", "gtpt", "INFORM_x")
BOX = ["cx", "cy", "cz", "w", "l", "h", "yaw"]


def load_tracker(path):
    d = pd.read_csv(path)
    d = d[d.protocol == "ope"].sort_values(["tracklet_id", "frame_idx"])
    out = {}
    for tid, g in d.groupby("tracklet_id", sort=False):
        fi = g.frame_idx.to_numpy()
        assert np.array_equal(fi, np.arange(len(fi))), tid
        out[tid] = g[BOX].to_numpy(float)
    return out


G = {}  # set before fork: idx, split, ring_el, trk, stage, params


def gt_frame_stats(evs, tr):
    K = len(tr.gt)
    ev = [evs[k].ray(tr.gt[k]) for k in range(K)]
    ncell = np.array([e[NC] for e in ev]); vis = np.array([e[VC] for e in ev])
    pn = np.array([pass_norm(e) for e in ev])
    occ = (ncell > 0) & (vis < 0.25 * ncell)
    low = ncell < 8
    OCCm = occ & ~low  # LOWRAY takes precedence for empty footprints; INFORM is order-free
    LOWm = low
    INF = ~occ & ~low
    moved = np.r_[False, np.any(tr.gt[1:] != tr.gt[:-1], axis=1)]
    gtpt = tr.npts >= 1
    zero_inf = INF & (tr.npts == 0)
    flag = zero_inf & (pn >= 0.5)
    masks = np.stack([np.ones(K, bool), OCCm, LOWm, INF, moved, gtpt, INF & ~flag])
    masks[:, 0] = False  # non-first frames only
    return masks, dict(zero_inform=int(zero_inf[1:].sum()), zero_inform_pass05=int(flag[1:].sum()),
                       ncell=ncell, vis=vis, pn=pn)


def score(W, gt, masks):
    C, K, _ = W.shape
    g = np.broadcast_to(gt[1:], (C, K - 1, 7)).reshape(-1, 7)
    w = W[:, 1:].reshape(-1, 7)
    fs = frame_success(iou3d(w, g)).reshape(C, K - 1)
    fp = frame_precision(center_dist(w, g)).reshape(C, K - 1)
    m = masks[:, 1:].astype(float)
    return (fs @ m.T).astype(np.float64), (fp @ m.T).astype(np.float64)


def run_scene(scene):
    idx, stage, params = G["idx"], G["stage"], G["params"]
    metas = idx.sweeps[scene]
    sweeps = [Sweep(load_sweep_raw(sm.path), sm.R, sm.t, G["ring_el"]) for sm in metas]
    out = []
    for cat in G["cats"]:
        for tr in idx.tracklets[cat]:
            if tr.scene != scene:
                continue
            split = G["split"][scene]
            if stage in ("gateA",) and split != "A":
                continue
            if stage in ("gateB",) and split != "B" and cat == "car":
                continue
            K = len(tr.gt)
            sw = [sweeps[s] for s in tr.sidx]
            evs = [Wr.FrameEvidence(sweeps[s], [sweeps[j] for j in (s - 1, s - 2) if j >= 0], tr.gt[k])
                   for k, s in enumerate(tr.sidx)]
            masks, gstat = gt_frame_stats(evs, tr)
            rec = dict(tid=tr.tid, cat=cat, scene=scene, split=split, counts=masks[:, 1:].sum(1),
                       zero_inform=gstat["zero_inform"], zero_inform_pass05=gstat["zero_inform_pass05"],
                       res={})
            gt0, ts = tr.gt[0], tr.ts
            if stage == "short":
                rec["res"]["_"] = {"S1": score(Wr.run_s1(gt0, K), tr.gt, masks),
                                   "S2cv": score(Wr.run_cv(gt0, ts), tr.gt, masks),
                                   "S2snap": score(Wr.run_cv_snap(gt0, ts, sw), tr.gt, masks)}
            for trk in TRACKERS:
                if (trk, cat) not in G["trk"]:
                    continue
                T = G["trk"][(trk, cat)][tr.tid]
                assert len(T) == K
                r = {}
                if stage == "short":
                    r["RAW"] = score(T[None], tr.gt, masks)
                    r["S3"] = score(Wr.run_s3(T, gt0), tr.gt, masks)
                    r["S4"] = score(Wr.run_s4(T, gt0, evs), tr.gt, masks)
                    r["S4ideal"] = score(Wr.run_s4_ideal(T, gt0, evs), tr.gt, masks)
                    r["S5"] = score(Wr.run_s5(T, gt0, ts), tr.gt, masks)
                    r["S6"] = score(Wr.run_s6(T, gt0, evs), tr.gt, masks)
                    r["S7"] = score(Wr.run_s4(T, gt0, evs, acc=True), tr.gt, masks)
                elif stage == "gateA":
                    m = params[trk]["m"]
                    r["GATE"] = score(Wr.run_gate(T, gt0, ts, evs, Wr.GATE_CFGS, m), tr.gt, masks)
                elif stage == "gateB":
                    p = params[trk]
                    cfg = [(p["a"], p["b"])]
                    for v in ("full", "hit", "pass", "occ"):
                        r["GATE_" + v] = score(Wr.run_gate(T, gt0, ts, evs, cfg, p["m"], v), tr.gt, masks)
                rec["res"][trk] = r
            out.append(rec)
    return out
