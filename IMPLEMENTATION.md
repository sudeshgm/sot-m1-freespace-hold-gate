# Implementation notes for the open-loop test (written before any Success number)

These notes record how `PREREG.md` (frozen, see `PREREG.githash`) is operationalised in code. They do not change the pre-registration.

## Data and protocol
- Tracklets: one per `vehicle.car` instance in the 150 val scenes whose first annotation has `num_lidar_pts >= 1`; frames are the instance's keyframe annotations in order (Open3DSOT nuScenes protocol). This reproduces the 3660 tracklets / 64159 frames and the dump keys exactly (`results/validity.json`).
- Boxes and points are in the nuScenes global frame. Sensor origin and rotation = ego pose composed with the LIDAR_TOP calibrated sensor.
- OPE rows only; re-init rows are ignored. Frame 0 is the ground-truth box for every wrapper and is not scored.
- Success / Precision: Open3DSOT `TorchSuccess` / `TorchPrecision` (21 thresholds, trapezoid AUC, x100), frame-weighted over all non-first frames of a split. 3D IoU reproduces Open3DSOT `estimateOverlap(dim=3)` including its vertical extent convention.

## Ray evidence (section 5)
- Range image: ring 0-31 x 900 azimuth bins (0.4 deg), sensor frame. Ring elevations are the per-ring median elevation of valid returns over every 20th val keyframe sweep (data-derived constants, saved with the run).
- Returns closer than 2.5 m are dropped: in the keyframe files they are no-return placeholders (fixed position about 0.39 m from the sensor) or the ego body, not range measurements.
- Footprint: a cell belongs to a box's footprint if a ray at the ring's elevation and the bin's start, centre or end azimuth intersects the box (exact slab test in the box frame). Near / far face range of a cell = minimum entry / maximum exit range over those rays.
- Per footprint cell: hit if any return in the cell lies inside the box inflated by 0.3 m; otherwise, with the cell's nearest return range R: pass-through if R > far + max(0.5 m, 0.02 x far); occluded if R < near - 0.5 m; otherwise ignored. Cells without a return are ignored.
- n_hit = number of returns inside the box inflated by 0.3 m (a point count; the same quantity is used by S4, S6, S7 and the gate's dense cutoff). n_pass, n_occ = cell counts. Normalisation = number of footprint cells.
- Visible cells = footprint cells with a return that is not occluded. "n_occ dominant" = fewer than 25% of footprint cells visible (the section-7 OCC definition), for a non-empty footprint.

## Strata (section 7), per frame from the ground-truth box
LOWRAY: fewer than 8 footprint cells. OCC: not LOWRAY and fewer than 25% of cells visible. INFORM: neither (independent of the order of the first two).

## Hypotheses and the gate (section 2)
- H_hold = the wrapper's previous output; H_cv = constant velocity from the wrapper's last two output centres, scaled by the keyframe time ratio, with the previous yaw and size (= H_hold at frame 1); H_trk = the tracker's box.
- Gate, per frame: (1) dense: n_hit(H_trk) >= m -> H_trk, with m = the S4 dense cutoff tuned on split A for that tracker; (2) H_hold occluded -> H_cv (motion prior); (3) H_hold not refuted (normalised n_pass <= a) -> H_hold (hold by default); (4) H_trk empty and visible (n_hit = 0 and normalised n_pass > b) -> H_cv; (5) H_trk occluded -> H_cv; (6) otherwise H_trk.
- a, b tuned on split A over {0.05, 0.1, 0.15, 0.2, 0.3, ..., 0.9, 1.01}^2 (1.01 = never).

## Shortcuts (section 4); all grids searched on split A only, per tracker, by split-A Success
- S1: frame-0 box for every frame.
- S2: two variants, both in the max: the motion floor (constant velocity + offset-preserving snap: ground clearance 0.25 m, BEV margin 0.5 m, at least 5 points, heading = previous yaw) and plain constant velocity (which under OPE equals S1 by construction).
- S3: freeze-if-static: output H_hold if k >= K and the tracker's BEV centre moved less than tau between frames k-K and k, else H_trk. K in {1,2,3,5,8}, tau in {0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5} m.
- S4: H_trk if n_hit(H_trk) >= m; else H_trk if n_hit(H_hold) < m and at least m returns lie inside H_trk inflated by r; else H_hold. m in {1,2,3,5,8,10,15,20,30,50}, r in {0.25,0.5,1,1.5,2,3} m.
- S4-ideal (oracle, reported, not in the max): S4 with n_hit and the near count replaced by the number of returns inside the ground-truth box that also lie inside the hypothesis (m_id = 10, r_id = 0).
- S5: H_cv if IoU(H_trk, H_cv) < theta else H_trk; theta in {0, 0.05, ..., 0.95}.
- S6: H_hold if n_hit(H_trk) = 0 and n_occ(H_hold) > 0 (a return in front of H_hold within its footprint cells), else H_trk. No free parameter.
- S7: S4 with n_hit and the near count summed over the current and previous two keyframe sweeps of the scene (global frame, ego-compensated); same grid.
- Component ablations (reported only, tuned a, b, m reused): hit-only (refute / reject by n_hit = 0), pass-only (no dense or occlusion clause), occ-only (H_cv when H_hold or H_trk is occluded, else H_trk).

## Statistics (sections 6, 9, 10)
- Tracklet bootstrap on split B: 2000 draws, numpy `default_rng(0)` multinomial tracklet weights, fixed and hashed before the method is scored on B. Each draw recomputes every Success as a ratio of weighted per-tracklet sums; the contrast per draw is Success(method) minus the max over the tuned shortcuts in that draw. SE = standard deviation of the draws; 95% CI = 2.5 / 97.5 percentiles.
- INFORM-stratum gain = method INFORM Success minus the max over tuned shortcuts of their INFORM Success (split B).
- Truck / Trailer / Bus (MBPTrack): the Car-tuned MBPTrack parameters are applied unchanged; reported only.

## Success threshold tolerance
The IoU of two identical boxes evaluates to 1 - O(1e-10) in floating point for about half of the boxes, which drops them below the 1.0 threshold (a 2.5-point loss on that frame). Success therefore counts IoU >= threshold - 1e-9. Sanity check: with the tolerance set to 0, the raw tracker's all-frame Success (first frames included, Open3DSOT style) reproduces the Open3DSOT values of the dumps (M2-Track 57.21, MBPTrack 62.46); with the tolerance the first frames count exactly 100 each. Recorded in `results/tuning_shortcuts.json`.
