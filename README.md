# SOT-M1: a free-space ray hold/move gate for learned 3D single-object trackers

A training-free decision layer over learned 3D single-object trackers. Each LiDAR ray through a hypothesised box is classed as a hit, a pass-through (evidence the box is empty), or occluded. The layer chooses among hold, constant-velocity, and the tracker's box on the standard cropped SOT protocol, which otherwise discards the sensor origin.

The ray model itself is not claimed. It is a port of Petrovskaya and Thrun (RSS 2008; Autonomous Robots 2009) and Wyffels and Campbell (IEEE T-RO 2015). The named step under test is only the decision layer and its measured Success gain over the best tuned shortcut.

**Status:** `PREREG_DRAFT.md` on `main` is the draft. The frozen pre-registration, when present, is `PREREG.md` on branch `cpu-agent`, with that commit's hash in `PREREG.githash`. After a freeze, `PREREG.md` changes only through dated `PREREG_ADDENDA.md` entries for a real gap, not to fit a result.

## Files
- `PREREG_DRAFT.md`: pre-registration draft (method, baselines, split, gates, decision rules).
- `GATES.md`: prior-work position and feasibility checks, with sources.
- `PREP_STEPS.md`: ordered run plan and environment pins.
- `LAUNCH_PACKET.md`: one-page summary.

## Data and compute
The cheap CPU open-loop kill test uses nuScenes val keyframe LIDAR_TOP and existing OPE outputs of M2-Track, MBPTrack, and TrackAny3D. Raw dataset files and tracker dumps are not in this repository (CC BY-NC-SA 4.0 plus Motional Dataset Terms). The test is CPU-only; a closed-loop study is not started from it.
