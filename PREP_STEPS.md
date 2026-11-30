# Run plan and environment pins

## Environment
Python 3.13, numpy 2.x, scipy 1.18, pandas 3.0 (pin exact versions in `requirements-lock.txt`). CPU only for this test.

## Data (local, uncommitted)
- nuScenes val keyframe LIDAR_TOP, 6019 sweeps, 5-float32 `.pcd.bin` with a ring channel. The 6019-line SHA-256 list is kept locally (not a raw sweep file). That list file itself has SHA-256 `acedf44a48d60ef46cd66bcd8110922caa091779f90577ff6a3525de12f9a317`. Total LiDAR size 4,179,568,000 bytes.
- Val-only metadata tables under a `v1.0-trainval/` directory name: 150 scenes, 6019 samples, plus `ego_pose.json` and `calibrated_sensor.json`. The metadata SHA-256 list is kept locally with the LiDAR list.
- Open-loop tracker dumps, OPE protocol, same 3660 Car tracklets and 64159 frames for M2-Track, MBPTrack, and TrackAny3D:
  - `m2track_nuscenes_car.csv` sha256 `9bb3feb1409a9e6fcb04705852ed1843a78f957a380c86783230a67c48f7a680`
  - `mbptrack_nuscenes_car.csv` sha256 `c9f0cddeb793033df85d750d7d30e6ee2e234f16bf51c2a22581d6a1699c7492`
  - `trackany3d_nuscenes_car.csv` sha256 `010347cb0d074dd4c8103cd83f37d1df111d9c4929630821c0f8b1ceebe5935c`
- MBPTrack Truck / Trailer / Bus dumps (reported, not decisive); SHA-256 recorded locally with the dumps.
Raw dataset files and tracker CSVs are not committed. Licence: nuScenes CC BY-NC-SA 4.0 plus Motional Dataset Terms.

## Order of work (all on branch `cpu-agent`; `main` is not pushed to)
1. Point the loader at the local uncommitted data and check every SHA-256 against the recorded manifests. Confirm 6019 LiDAR files, 150 scenes, and identical OPE (tracklet, frame) keys across the three Car trackers.
2. Code and unit tests, written from `PREREG.md` (or `PREREG_DRAFT.md` until the freeze): range-image ray counts, decision rule, shortcut baselines including the tuned and ideal point-count gates and the visibility-free occlusion proxy, scene split, Open3DSOT-compatible Success, tracklet bootstrap, GT pass-through control, component ablations. Tests cover the validity checks in section 8.
3. Freeze: commit `PREREG.md` and record the full hash of that commit in `PREREG.githash` before any Success or gate number is computed.
4. On the held-out half (split B), compute and record the tracklet-bootstrap SE for each tracker (2000 draws, seed 0) before the method arm is unblinded.
5. Tune S1-S7 thresholds on the train half (split A) only. Score split B once: tuned shortcuts and S4-ideal first, then the method. Apply section 10 as written. S4-ideal is reported and is not in the primary max.
6. Report GO / KILL / INCONCLUSIVE exactly as section 10 defines, with commit hashes. A validity failure is INVALID / INCONCLUSIVE, not KILL. Stop. Do not start a closed-loop study or a learned head from this test.

## Rules
- Pre-registration frozen before any real result.
- Kill rules applied as written; a KILL is reported plainly.
- Raw nuScenes files, official annotations, and tracker dumps are not committed.
