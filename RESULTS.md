# SOT-M1 open-loop CPU kill test: results

**Decision (PREREG.md section 10): KILL.** For all 3 trackers, C_t < +0.5 and the 95% CI lies entirely below 0. The ray hold/move gate scores below the best tuned shortcut, the S4 point-count gate, for every tracker.

Pre-registration: `PREREG.md` frozen at commit `0f228dd6095fa9e52e706623dfcaf7a8e2b7a6c1` (sha256 `50f08048aa4a23fff3e43a65a0c20954ab2a8f15062aa92f4e9cf0eb74148754`). How the rule is put into code: `IMPLEMENTATION.md`. Full numbers: `results/results.json`.

## Order of work (commits on `cpu-agent`)
1. `7611c9d`: code, unit tests, section-8 data checks (`results/validity.json`).
2. `4913d5e`: shortcuts S1-S7 tuned on split A (`results/tuning_shortcuts.json`).
3. `85533c0`: gate tuned on split A (`results/tuning_gate.json`), plus the split-B bootstrap plan and the shortcut-side SE (`results/bootstrap_plan.json`). Both committed before the gate was scored on split B.
4. This commit: the gate scored once on split B, and the decision.

## Primary contrast (nuScenes Car, split B: 75 scenes, 1896 tracklets, 30150 non-first frames)
| Tracker | Gate Success | Best tuned shortcut | Its Success | C_t | SE_t | 95% CI | INFORM gain |
|---|---|---|---|---|---|---|---|
| M2-Track | 61.91 | S4 (m=8, r=0.25) | 63.31 | -1.40 | 0.17 | [-1.77, -1.09] | -0.13 |
| MBPTrack | 63.16 | S4 (m=8, r=0.25) | 64.87 | -1.71 | 0.18 | [-2.05, -1.37] | -0.15 |
| TrackAny3D | 61.51 | S4 (m=8, r=0.25) | 63.12 | -1.61 | 0.18 | [-1.97, -1.26] | -0.15 |

Gate parameters tuned on split A: M2-Track a=0.7, b=0.05; MBPTrack and TrackAny3D a=0.6, b=0.05; dense cutoff m=8 (the S4 value tuned on A). Bootstrap: 2000 tracklet draws, seed 0, with the shortcut max recomputed in every draw.

## Split-B Success of every arm (Car)
| Arm | M2-Track | MBPTrack | TrackAny3D |
|---|---|---|---|
| Raw tracker | 54.38 | 60.07 | 56.65 |
| S1 / S2 plain CV | 54.87 | 54.87 | 54.87 |
| S2 motion floor (CV + snap) | 36.31 | 36.31 | 36.31 |
| S3 freeze-if-static | 57.58 | 60.18 | 57.22 |
| S4 point-count gate | **63.31** | **64.87** | **63.12** |
| S5 TrajTrack-style fallback | 54.38 | 60.07 | 56.65 |
| S6 occlusion proxy | 56.37 | 61.34 | 57.83 |
| S7 3-keyframe S4 | 63.19 | 64.53 | 62.76 |
| S4-ideal (oracle, not in the max) | 64.25 | 65.26 | 63.90 |
| **Ray gate** | 61.91 | 63.16 | 61.51 |
| Ablation: hit only | 62.26 | 64.43 | 62.27 |
| Ablation: pass only | 54.94 | 54.94 | 55.03 |
| Ablation: occluded only | 55.83 | 58.44 | 56.75 |

On split A, S5 picked theta = 0, so S5 equals the raw tracker. Precision for the gate vs S4 is 69.46 vs 71.00 (M2-Track), 70.51 vs 72.15 (MBPTrack), and 68.62 vs 70.11 (TrackAny3D).

Secondary margins (gate minus arm), not decisive. Pre-registered minimums: +1.5 vs S5, +1.0 vs S6, +1.0 vs S7.
- vs S5: +7.52 / +3.10 / +4.86, all above +1.5.
- vs S6: +5.54 / +1.82 / +3.68, all above +1.0.
- vs S7: -1.28 / -1.37 / -1.25, all below +1.0.
- vs S4-ideal (oracle): -2.34 / -2.10 / -2.39.

## Strata and controls (split B, Car)
- Frames: INFORM 15591, OCC 12416, LOWRAY 2143. Strata are taken from the ground-truth box's ray footprint.
- Gate vs S4 by stratum (M2-Track / MBPTrack / TrackAny3D):
  - INFORM: 64.90 vs 65.03 / 66.56 vs 66.72 / 64.37 vs 64.52.
  - OCC: 60.84 vs 64.01 / 61.65 vs 65.60 / 60.40 vs 64.09.
  - LOWRAY: 46.34 vs 46.70 / 47.17 vs 47.21 / 47.11 vs 47.29.
  - Most of the deficit is in the OCC stratum.
- GT pass-through control: 494 zero-point INFORM frames, of which 37 (7.5%) have normalised n_pass >= 0.5, below the 10% flag. With those frames dropped, the INFORM gain is still negative (-0.12 / -0.14 / -0.13).
- Frames whose ground-truth box moved (25461): gate 58.01 / 59.62 / 57.80 vs S4 59.17 / 61.09 / 59.16.
- Frames with at least one ground-truth point (23589): gate 63.23 / 64.53 / 62.65 vs S4 64.19 / 65.76 / 63.77.

## MBPTrack, other classes (Car-tuned parameters, reported only)
Gate minus best tuned shortcut on split B:
- Truck: -2.81 (vs S4).
- Trailer: -6.26 (vs S1).
- Bus: +0.15 (vs S4).
- Pooled Car+Truck+Trailer+Bus: -1.79 (vs S4).

## Validity (section 8): all passed
- 6019/6019 LiDAR files match the SHA-256 manifest (manifest sha256 `acedf44a…`), and all 13 metadata tables match theirs. There are 150 scenes and 6019 keyframe sweeps.
- Each Car dump has 64159 OPE frames and 3660 tracklets, with identical (tracklet, frame) keys across the three trackers and against the index. No box fields are missing, frame-0 boxes equal ground truth, and the dump SHA-256 values match `PREP_STEPS.md`.
- Splits A and B (75 scenes each) are disjoint, cover all 150 scenes, and follow the exact even/odd rule. All thresholds came from split A.
- The bootstrap plan and the shortcut-side SE on split B were committed (`85533c0`) before the gate was scored on split B.
- Unit tests (10) pass. They cover ray classification at the fixed tolerances, hold/release logic for the gate and S4, and hand-computed IoU and Success.
- Sanity check: the raw trackers' all-frame Success with floating-point IoU reproduces the Open3DSOT values (M2-Track 57.21, MBPTrack 62.46).

## Notes on interpretation
- Section 2 does not fix the order in which the occlusion fallback is applied relative to "hold by default". `IMPLEMENTATION.md` fixes it before any result: an occluded H_hold or H_trk falls back to H_cv.
- The pass-only and occluded-only ablations are far below the tuned point-count gate. The hit-only ablation is also below S4.
- Section 6 asks for the SE "of the primary contrast" before the method is unblinded on B, but that SE needs the method's B scores. So before unblinding, the fixed bootstrap draws (hashed) and the SE of the best tuned shortcut's Success were committed. The contrast SE was then computed with those same draws.

Following PREREG.md, no closed-loop study and no learned head are started from this result.
