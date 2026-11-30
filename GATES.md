# SOT-M1 prior-work and feasibility checks

| Check | Result |
|---|---|
| Prior work | Closest classical source: Petrovskaya and Thrun, RSS 2008 (and Autonomous Robots 2009), a per-ray hit / pass-through / occluded measurement model for vehicle boxes. Related: Wyffels and Campbell, IEEE T-RO 2015 (negative information for occlusion). Closest learned 3D SOT paper: TrajTrack, arXiv:2509.11453 (motion-prior fallback, not a ray free-space hold/move gate). The claim under test is only the decision layer on the cropped SOT protocol and its measured gain, not the ray model itself. |
| Data | nuScenes val, keyframe LIDAR_TOP, already available locally: 6019 sweeps (4,179,568,000 B), 150 scenes, 3660 Car tracklets / 64159 frames. LiDAR SHA-256 manifest hash `acedf44a48d60ef46cd66bcd8110922caa091779f90577ff6a3525de12f9a317` (6019/6019 files match). Open-loop OPE dumps for M2-Track, MBPTrack, and TrackAny3D share the same Car keys. Licence: CC BY-NC-SA 4.0 plus Motional Dataset Terms; raw files not redistributed. |
| Code | Written from the pre-registration. No third-party tracker training code is required for this open-loop test. |
| Compute | CPU only; this is the cheap open-loop kill test, run first, scoring existing outputs against raw keyframe sweeps. Expected wall time about 1-3 CPU hours on an 8-core machine. No GPU. |
| Disk | No extra download if the local val copy is used in place. Outputs of the test are small (scores, bootstrap draws, a decision file). |
| Known risk | A previous desk-ceiling analysis on ground-truth oracles predicted a primary contrast of only about +0.0 to +0.5 Success, i.e. a likely KILL or a mid-band INCONCLUSIVE. That analysis is a prediction, not this test. Thresholds are not changed because of it. |

Sources: https://www.nuscenes.org/terms-of-use; local LiDAR and metadata SHA-256 manifests; tracker dump SHA-256 list.
