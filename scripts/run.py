"""Run one stage over all val scenes in parallel; writes a pickle to the work dir.

  python scripts/run.py short           # shortcuts (A and B), strata, GT control
  python scripts/run.py gateA PARAMS    # gate grid on split A (PARAMS: json with m per tracker)
  python scripts/run.py gateB PARAMS    # tuned gate + ablations on split B (+ other classes)
"""
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sotm1 import pipeline as P  # noqa: E402
from sotm1.data import build_index, load_sweep_raw, split_of  # noqa: E402
from sotm1.rays import estimate_ring_elevations  # noqa: E402

from sotm1.config import WORK  # noqa: E402


def main():
    stage = sys.argv[1]
    params = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    cats = ("car",) if stage == "gateA" else ("car", "truck", "trailer", "bus")
    idx = build_index(cats=cats)
    allsw = [s for sc in idx.scenes for s in idx.sweeps[sc]]
    ring_el = estimate_ring_elevations([load_sweep_raw(s.path) for s in allsw[::20]])
    np.save(os.path.join(WORK, "ring_el.npy"), ring_el)
    P.G.update(idx=idx, split=split_of(idx.scenes), ring_el=ring_el, stage=stage, params=params,
               cats=cats, trk={k: P.load_tracker(v) for k, v in P.TRACKER_CSV.items() if k[1] in cats})
    t0 = time.time()
    res = []
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 8))) as pool:
        for i, r in enumerate(pool.imap_unordered(P.run_scene, idx.scenes)):
            res.extend(r)
            print(f"{stage} {i + 1}/{len(idx.scenes)} scenes {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(WORK, f"{stage}.pkl"), "wb") as f:
        pickle.dump(dict(stage=stage, params=params, ring_el=ring_el, records=res), f)
    print("DONE", stage, len(res), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
