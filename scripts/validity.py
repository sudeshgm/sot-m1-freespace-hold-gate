"""Section-8 validity checks (data side). Writes results/validity.json."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sotm1.config import NU_ROOT, PATHS, TRACKER_CSV  # noqa: E402
from sotm1.data import build_index, split_of  # noqa: E402

EXPECT_CSV = {
    ("m2track", "car"): "9bb3feb1409a9e6fcb04705852ed1843a78f957a380c86783230a67c48f7a680",
    ("mbptrack", "car"): "c9f0cddeb793033df85d750d7d30e6ee2e234f16bf51c2a22581d6a1699c7492",
    ("trackany3d", "car"): "010347cb0d074dd4c8103cd83f37d1df111d9c4929630821c0f8b1ceebe5935c",
}
LIDAR_MANIFEST_SHA = "acedf44a48d60ef46cd66bcd8110922caa091779f90577ff6a3525de12f9a317"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest_check(manifest):
    lines = [l for l in open(manifest) if l.strip() and not l.startswith("#")]
    r = subprocess.run(["sha256sum", "-c", "--quiet", "-"], input="".join(lines), text=True,
                       cwd=NU_ROOT, capture_output=True)
    return dict(lines=len(lines), rc=r.returncode, failures=r.stdout.strip().splitlines()[:5])


def main():
    out = {}
    out["lidar_manifest_sha256"] = sha(PATHS["lidar_manifest"])
    out["lidar_manifest_sha_ok"] = out["lidar_manifest_sha256"] == LIDAR_MANIFEST_SHA
    out["lidar_check"] = manifest_check(PATHS["lidar_manifest"])
    out["meta_check"] = manifest_check(PATHS["meta_manifest"])
    lidar_dir = os.path.join(NU_ROOT, "samples", "LIDAR_TOP")
    files = [f for f in os.listdir(lidar_dir) if f.endswith(".pcd.bin")]
    out["n_lidar_files"] = len(files)
    out["lidar_bytes"] = int(sum(os.path.getsize(os.path.join(lidar_dir, f)) for f in files))
    idx = build_index(cats=("car", "truck", "trailer", "bus"))
    out["n_scenes"] = len(idx.scenes)
    out["n_keyframe_sweeps"] = sum(len(v) for v in idx.sweeps.values())
    sp = split_of(idx.scenes)
    A = [s for s in idx.scenes if sp[s] == "A"]; B = [s for s in idx.scenes if sp[s] == "B"]
    out["split"] = dict(A=len(A), B=len(B), disjoint=not (set(A) & set(B)),
                        cover=set(A) | set(B) == set(idx.scenes),
                        even_odd=all(sp[s] == ("A" if i % 2 == 0 else "B") for i, s in enumerate(sorted(idx.scenes))))
    keys = {}
    out["dumps"] = {}
    for (trk, cat), p in TRACKER_CSV.items():
        d = pd.read_csv(p)
        o = d[d.protocol == "ope"]
        gt = {t.tid: t for t in idx.tracklets[cat]}
        k = set(zip(o.tracklet_id, o.frame_idx))
        f0 = o[o.frame_idx == 0].set_index("tracklet_id")
        err0 = max(np.abs(f0.loc[t, ["cx", "cy", "cz", "w", "l", "h", "yaw"]].to_numpy(float) - gt[t].gt[0]).max()
                   for t in f0.index)
        idx_keys = {(t.tid, i) for t in idx.tracklets[cat] for i in range(len(t.gt))}
        rec = dict(sha256=sha(p), ope_frames=len(o), tracklets=int(o.tracklet_id.nunique()),
                   missing_box_fields=int(o[["cx", "cy", "cz", "w", "l", "h", "yaw"]].isna().sum().sum()),
                   duplicate_keys=int(o.duplicated(["tracklet_id", "frame_idx"]).sum()),
                   keys_equal_index=k == idx_keys, frame0_max_abs_err_vs_gt=float(err0),
                   reinit_rows_ignored=int((d.protocol == "reinit").sum()))
        if (trk, cat) in EXPECT_CSV:
            rec["sha256_ok"] = rec["sha256"] == EXPECT_CSV[(trk, cat)]
        out["dumps"][f"{trk}/{cat}"] = rec
        if cat == "car":
            keys[trk] = k
    out["car_keys_identical"] = len({frozenset(v) for v in keys.values()}) == 1
    cars = [out["dumps"][f"{t}/car"] for t in ("m2track", "mbptrack", "trackany3d")]
    out["PASS"] = bool(
        out["lidar_manifest_sha_ok"] and out["lidar_check"]["rc"] == 0 and out["lidar_check"]["lines"] == 6019
        and out["meta_check"]["rc"] == 0 and out["n_lidar_files"] == 6019 and out["n_scenes"] == 150
        and out["n_keyframe_sweeps"] == 6019 and all(out["split"][k] for k in ("disjoint", "cover", "even_odd"))
        and out["car_keys_identical"]
        and all(c["ope_frames"] == 64159 and c["tracklets"] == 3660 and c["missing_box_fields"] == 0
                and c["duplicate_keys"] == 0 and c["keys_equal_index"] and c["sha256_ok"]
                and c["frame0_max_abs_err_vs_gt"] < 1e-6 for c in cars))
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/validity.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
