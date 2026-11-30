"""nuScenes val keyframe LIDAR_TOP indexer (JSON tables read directly).

Tracklets follow the Open3DSOT nuScenes protocol: one tracklet per instance of
the category, kept if its first annotation has num_lidar_pts >= 1, frames are
the instance's keyframe annotations in order (frame_idx 0..K-1). Boxes and
points are in the global frame.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .geometry import quat_R, quat_yaw

CATS = {"car": ["vehicle.car"], "truck": ["vehicle.truck"], "trailer": ["vehicle.trailer"],
        "bus": ["vehicle.bus.bendy", "vehicle.bus.rigid"]}
from .config import NU_ROOT  # noqa: E402


@dataclass
class SweepMeta:
    path: str
    R: np.ndarray  # global <- sensor rotation
    t: np.ndarray  # sensor origin in global
    timestamp: float


@dataclass
class Tracklet:
    tid: str
    cat: str
    scene: str
    sidx: np.ndarray  # keyframe index within scene, per frame
    gt: np.ndarray  # (K, 7)
    npts: np.ndarray  # annotation num_lidar_pts
    ts: np.ndarray  # seconds


@dataclass
class Index:
    scenes: list  # sorted scene names
    sweeps: dict  # scene -> list[SweepMeta] in time order
    tracklets: dict = field(default_factory=dict)  # cat -> list[Tracklet]


def _load(root, name):
    with open(os.path.join(root, "v1.0-trainval", name + ".json")) as f:
        return json.load(f)


def build_index(root=NU_ROOT, cats=("car",), min_points=1) -> Index:
    sample = {r["token"]: r for r in _load(root, "sample")}
    scene_tab = _load(root, "scene")
    scene_by = {r["token"]: r for r in scene_tab}
    cs = {r["token"]: r for r in _load(root, "calibrated_sensor")}
    ep = {r["token"]: r for r in _load(root, "ego_pose")}
    lidar_sd = {}
    for sd in _load(root, "sample_data"):
        if sd.get("is_key_frame") and "LIDAR_TOP" in sd["filename"]:
            lidar_sd[sd["sample_token"]] = sd
    sweeps, sample_pos = {}, {}
    for sc in scene_tab:
        tok, lst = sc["first_sample_token"], []
        while tok:
            s = sample[tok]
            sd = lidar_sd[tok]
            c = cs[sd["calibrated_sensor_token"]]; e = ep[sd["ego_pose_token"]]
            Re, te = quat_R(e["rotation"]), np.array(e["translation"], float)
            Rc, tc = quat_R(c["rotation"]), np.array(c["translation"], float)
            sample_pos[tok] = (sc["name"], len(lst))
            lst.append(SweepMeta(os.path.join(root, sd["filename"]), Re @ Rc, Re @ tc + te,
                                 sd["timestamp"] * 1e-6))
            tok = s["next"]
        sweeps[sc["name"]] = lst
    idx = Index(sorted(sweeps), sweeps)
    del lidar_sd, cs, ep
    ann = {r["token"]: r for r in _load(root, "sample_annotation")}
    cat_name = {r["token"]: r["name"] for r in _load(root, "category")}
    inst = _load(root, "instance")
    for cat in cats:
        general = set(CATS[cat])
        out = []
        for ins in inst:
            if cat_name[ins["category_token"]] not in general:
                continue
            a0 = ann[ins["first_annotation_token"]]
            if a0["num_lidar_pts"] < min_points:
                continue
            tok, si, gt, npts, ts = ins["first_annotation_token"], [], [], [], []
            scn = sample_pos[a0["sample_token"]][0]
            while tok:
                a = ann[tok]; tok = a["next"]
                sname, k = sample_pos[a["sample_token"]]
                assert sname == scn
                w, l, h = a["size"]
                gt.append([*a["translation"], w, l, h, quat_yaw(a["rotation"])])
                si.append(k); npts.append(a["num_lidar_pts"])
                ts.append(sweeps[scn][k].timestamp)
            out.append(Tracklet(ins["token"], cat, scn, np.array(si), np.array(gt, float),
                                np.array(npts), np.array(ts)))
        idx.tracklets[cat] = out
    return idx


def split_of(scenes_sorted):
    """Section 6: scenes sorted by name; even index -> 'A', odd -> 'B'."""
    return {s: ("A" if i % 2 == 0 else "B") for i, s in enumerate(scenes_sorted)}


def load_sweep_raw(path):
    return np.fromfile(path, dtype=np.float32).reshape(-1, 5)
