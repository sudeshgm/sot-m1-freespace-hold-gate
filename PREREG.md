# SOT-M1 pre-registration: **FROZEN**

This file is frozen by this commit on branch `cpu-agent`. The full hash of this commit is recorded in `PREREG.githash` (added in the following commit). After this freeze the file changes only through dated entries in `PREREG_ADDENDA.md`, and only to close a real gap, not to fit a result. There are no open items.

This document is the cheap CPU open-loop kill test. It is run first. A closed-loop study and any learned head are not part of this test and are not started from it. No Success, gate, or contrast number from this test is recorded here.

Source: `PREREG_DRAFT.md`.

## 1. Question and claim under test
Port the classical LiDAR ray measurement model — each ray through a hypothesised box is a hit, a pass-through (evidence the box is empty), or stopped in front (occluded) — from model-based vehicle tracking (Petrovskaya and Thrun, RSS 2008; Autonomous Robots 2009) and negative-information occlusion reasoning (Wyffels and Campbell, IEEE T-RO 2015) into a training-free decision layer over modern learned 3D single-object trackers.

Learned SOT trackers (Open3DSOT protocol; M2-Track, arXiv:2203.01730; MBPTrack, arXiv:2303.05071; TrackAny3D, arXiv:2507.19908) crop a search region around the previous box and drop the sensor origin, so they do not see free-space evidence. The **named step under test** is only that decision layer — choosing among hold / constant-velocity / tracker boxes using ray evidence — and its measured gain on the standard SOT protocol. The ray model itself is not claimed.

## 2. Method
1. Hypotheses per frame: H_hold (held box), H_cv (constant velocity from the wrapper's last two outputs), H_trk (the tracker's final box).
2. For each hypothesis, from the raw keyframe sweep and the sensor origin (ego pose composed with the calibrated sensor): n_hit, n_pass, n_occ by range-image comparison with the fixed tolerances in section 5.
3. Rule: hold by default; release the hold when H_hold is refuted (normalised n_pass above a); reject H_trk when it is empty and visible (n_hit = 0 and normalised n_pass above b); occluded boxes (n_occ dominant) fall back to the motion prior. On dense frames (n_hit(H_trk) at or above the dense cutoff used by the tuned point-count gate), follow the tracker.
4. An optional learned head over per-face ray counts plus box history is out of scope for this test.

Normalisation: number of (ring, azimuth) cells covered by the box footprint.

## 3. How this differs from prior work
- Petrovskaya and Thrun, RSS 2008 / Autonomous Robots 2009: per-ray hit / pass-through / occluded likelihood for vehicle box hypotheses in model-based tracking, not a hold/move gate over cropped learned SOT trackers.
- Wyffels and Campbell, IEEE T-RO 2015: "occluded or gone" via negative information in LiDAR multi-object tracking.
- TrajTrack, arXiv:2509.11453: a motion-prior fallback when the learned box disagrees with constant velocity; no ray free-space evidence.
- Hold / freeze / point-count wrappers: use point evidence or motion state, not pass-through.

## 4. Shortcut baselines
All tunable thresholds of the non-oracle shortcuts are set on the train half (split A) only. The held-out half (split B) is scored once. No threshold is taken from B.

- **S1** reuse the first-frame box (last box).
- **S2** motion floor (constant-velocity with snap) and plain constant velocity.
- **S3** tuned freeze-if-static wrapper, parameters K and τ.
- **S4** tuned point-count gate: hold if n_hit(H_trk) < m; release the hold when n_hit(H_hold) < m and at least m returns lie within r of H_trk (m, r tuned on A).
- **S4-ideal** ideal point-count gate (oracle; reported; not included in the max over tuned shortcuts in section 9): the same hold / release / dense-follow-tracker rule as S4, but n_hit and the near-H_trk count are replaced by counts of ground-truth target points (LiDAR returns that fall inside the annotated target box, or that carry the target instance). The dense / evidence cutoff is fixed at m_id = 10 points and r_id = 0 (points must lie inside the relevant box), not taken from B. This is a ceiling for a point-count rule with perfect target-point identity, not a competitor in the GO / KILL contrast.
- **S5** TrajTrack-style fallback: if IoU(H_trk, H_cv) < θ, output H_cv (θ tuned on A).
- **S6** visibility-free occlusion proxy: hold if H_trk has zero hits and any return lies in front of H_hold within its angular footprint. Uses the sensor origin, not pass-through, and does not use a camera visibility token.
- **S7** temporal aggregation: S4 computed on ego-compensated points accumulated over the last 3 keyframes (parameters tuned on A).

Component ablations, reported only: n_hit only, n_pass only, n_occ only (hit / pass / occluded).

## 5. Ray-image tolerances (fixed)
nuScenes range image: ring index 0-31, azimuth bins of 0.4°. A ray traverses a box if its (ring, azimuth) cell intersects the box's projected footprint. Hit if the return lies inside the box inflated by 0.3 m. Pass-through if measured range > far-face range + max(0.5 m, 0.02 × range). Occluded if measured range < near-face range − 0.5 m. Otherwise ignored. nuScenes keyframe bins have no per-point timestamps (five columns: x, y, z, intensity, ring), so in-sweep ego motion is absorbed by the range tolerance.

## 6. Data, split, and noise
- Data: nuScenes val, keyframe LIDAR_TOP, Car tracklets, open-loop OPE outputs of M2-Track, MBPTrack, and TrackAny3D (3660 tracklets, 64159 frames each). Manifests and SHA-256 values are in `PREP_STEPS.md`. Non-first frames are scored.
- Split: val scenes sorted by `name`; even indices (0, 2, ...) are split A, the train half (tuning only); odd indices are split B, the held-out half (scored once). All thresholds (a, b, m, r, θ, K, τ, and S6 / S7 parameters) are tuned on A only.
- Protocol: OPE rows only. Reinit rows, if present in a dump, are ignored for the decision.
- Noise: tracklet bootstrap on split B, 2000 draws, seed 0. For each tracker, the SE and the percentile 95% confidence interval of the primary contrast are computed on B and recorded before the method arm is unblinded on B.
- Truck, Trailer, and Bus (MBPTrack only) are scored with the same frozen rule and reported; they are not decisive.

## 7. Strata (reported)
- OCC: n_occ-dominated, defined as fewer than 25% of the footprint's expected cells visible.
- LOWRAY: fewer than 8 expected rays through the footprint.
- INFORM: the rest.

The INFORM-stratum gain is the split-B Success of the method minus the best of the tuned shortcuts S1-S7 (not S4-ideal), computed only on INFORM frames.

## 8. Validity checks (failure means INVALID / INCONCLUSIVE, not KILL)
A failed check below makes the study INVALID / INCONCLUSIVE. It is not a KILL.

- Every LiDAR file and metadata table matches the recorded SHA-256 manifests; 6019 keyframe sweeps; 150 scenes.
- Each Car tracker dump has 64159 OPE frames and 3660 tracklets, identical (tracklet_id, frame_idx) keys, and no missing box fields.
- Split A and split B are disjoint, cover all 150 val scenes, and are exactly the even/odd assignment in section 6; no threshold is taken from B.
- The tracklet-bootstrap SE on B is recorded before the method arm is unblinded on B.
- Unit tests: ray classification at the fixed tolerances; hold/release logic; Success on a tiny synthetic sequence matches a hand-computed 3D IoU Success.

## 9. Primary metric
Primary contrast, per tracker, nuScenes Car, split B (held-out half):

Success(method) − max over the tuned shortcuts S1-S7 of Success(that shortcut).

S4-ideal is not included in that max. Success is the Open3DSOT-compatible mean 3D IoU (Overlap Success) on non-first frames. Precision (centre-distance) is reported and is not decisive.

Pre-registered secondary margins, not decisive: versus S5, at least +1.5; versus S6, at least +1.0; versus S7, at least +1.0. Versus S4-ideal is reported as an oracle ceiling, not a decision margin. Pooled Car+Truck+Trailer+Bus (MBPTrack) is reported and is not decisive.

Also reported, not decisive: GT pass-through control (n_pass of the ground-truth box on zero-point INFORM frames; if more than 10% of those boxes have normalised n_pass ≥ 0.5, the stratum is reported with and without those frames, and nothing is re-tuned); scores excluding frames whose ground-truth box equals the previous ground-truth box; scores on frames with at least one ground-truth point; component ablations (hit / pass / occluded).

## 10. Decision rules
Let C_t be the primary contrast on split B for tracker t, with tracklet-bootstrap SE and 95% CI as in section 6.

- **GO** if, for at least 2 of the 3 trackers, C_t ≥ +1.5 Success over the best tuned shortcut, the 95% lower bound is > 0, and C_t ≥ 2 × SE_t, and the INFORM-stratum gain (section 7) is positive.
- **KILL** if, for at least 2 of the 3 trackers, C_t < +0.5 or the 95% CI covers 0.
- **INCONCLUSIVE** if a section-8 validity check fails (INVALID / INCONCLUSIVE, not KILL), or if neither the GO rule nor the KILL rule is met (including the case where the numeric GO margins hold for at least two trackers but the INFORM-stratum gain is not positive).

An open-loop GO only licenses a later closed-loop study, which is not part of this test. If that later study is run under a separate freeze, an open-loop GO is overturned if, in closed loop, the primary contrast is < +0.5 or its 95% CI covers 0 for at least 2 of 3 trackers, or the closed-loop gain is less than half the open-loop gain.

## 11. Predicted outcome (not a result of this test)
Author's predicted primary contrast, written before this test is run: +0.0 to +0.5 Success for all three trackers, i.e. KILL or INCONCLUSIVE. This prediction does not change the rule in section 10.

## 12. Exploratory (not part of the rule)
Reinit-protocol rows; KITTI scenes, if later added; any learned head; closed-loop rollout.

## 13. Compute and reproducibility
CPU only, open-loop, no tracker retraining, no GPU. Python 3.13, numpy, scipy, pandas (versions pinned in `requirements-lock.txt` on `cpu-agent`). Expected runtime about 1-3 CPU hours. The hash of the freeze commit that first added `PREREG.md` is recorded in `PREREG.githash`.
