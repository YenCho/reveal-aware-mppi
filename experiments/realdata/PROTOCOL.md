# highD / exiD analysis protocol (Hypothesis A + traffic ranges)

Written 2026-11-17, **before any result was computed**. Changes after the first
run are recorded in the change log at the bottom, together with their reasons.

Scope follows the design doc (`design_doc/v1_submit/main.pdf`, "What data?"):
highD/exiD are used **only** to (1) test Hypothesis A on real trajectories and
(2) set adjacent-traffic speed and gap ranges. They are not used for avoidance.
Raw data stays in `data/` (git-ignored; the licence forbids redistribution). Only
aggregate statistics and figures are committed.

## 1. Hypothesis A: constant-velocity (CV) prediction error

Design doc rule: *"if the 95th-percentile error at 1 s exceeds 0.5 m in any
family, the checked footprint is enlarged by the measured error per step."*

- **Prediction**: centre position at t0 + h = centre(t0) + velocity(t0) * h,
  where velocity is the dataset's world-frame velocity vector. This matches what
  the planner gets in CARLA (actor velocity read from the simulator).
- **Error**: Euclidean distance between the predicted and recorded centre.
  Longitudinal and lateral components (relative to the velocity direction at t0)
  are reported alongside it but **do not** decide.
- **Decision statistic**: p95 of the Euclidean error at h = 1.0 s (25 frames),
  per family. **A fails for a family if p95 > 0.5 m.**
- **Origins**: every 25 frames (1 s) along each track, starting at its first
  frame; kept only if the track continues for at least the longest horizon and
  speed at the origin is >= 1 m/s. Pedestrians/bicycles (exiD) are excluded.
- **Uncertainty**: 95% CI by cluster bootstrap over *recordings* (1000 resamples),
  because origins within a track and within a recording are correlated. Origin
  and track counts are reported alongside it.
- **Per-step curve** (needed if A fails): p95 of the error at every horizon from
  0.04 s to 2.48 s (1..62 frames), interpolated to the planner's 50 ms steps up
  to the 2.5 s horizon (the 2.5 s value is extrapolated linearly from the last two points).

### Family mapping
| Family | Data | Tracks used |
|---|---|---|
| H1 mainline | highD (all 60 recordings) | all cars and trucks |
| H2a merge | exiD | tracks that enter from an on-ramp/acceleration lane and end on the mainline |
| H2b exit | exiD | tracks that start on the mainline and end on an off-ramp/deceleration lane |

All origins of the selected tracks are used (not only around the lane change),
because the planner predicts these actors over their whole visible life.
The exact exiD rule for "on-ramp", "mainline" and "off-ramp" depends on the
lane/lanelet fields in the files; it is fixed in section 3 after inspecting
**column names and map metadata only**, before computing any error.

### Descriptive breakdowns (do not decide)
- H1 split by lane-keeping vs lane-changing tracks (`numLaneChanges`).
- Cars vs trucks.
- Sensitivity: velocity estimated from past positions only (backward
  difference over 0.2 s) instead of the dataset's smoothed velocity.

## 2. Adjacent-traffic speed and gap ranges

For the scene generator's adjacent-lane vehicles.
- Samples: one per track per second (same 1 s stride), to avoid frame-weighting.
- **Speed**: per family, conditioned on the family's ego speed band
  (H1: lane flow 20-30 m/s; H2a/H2b: 10-25 m/s), using the median speed of
  vehicles in the same lane and second as the flow speed.
- **Gap**: distance headway to the preceding vehicle in the same lane (`dhw`,
  front bumper to rear bumper), and time headway (`thw`); 0 = no leader, excluded.
- **Proposed range** = 5th-95th percentile. Also reported: p1, p25, p50, p75, p99.

## 3. exiD family rule (filled in after inspecting columns, before errors)

Fixed 2026-11-29 after inspecting `recordingMeta.csv`, `tracksMeta.csv`, `tracks.csv`
column headers and `maps/lanelet2/*/location*.osm` relation tags across all 7 locations
(93 recordings, 25 Hz), before computing any trajectory error or headway statistic.

- **Vehicle classes**: keep motor vehicles (`car`, `van`, `truck`, `motorcycle`),
  excluding `pedestrian` and `bicycle`.
- **Position, velocity, headways**: `exiD` already records bounding-box centres
  (`xCenter`, `yCenter`), world-frame velocity (`xVelocity`, `yVelocity`), per-frame
  `laneChange` (summed per track for descriptive breakdown), and leader gaps
  (`leadDHW`, `leadTHW`; `-1` means no leader and is excluded by `dhw > 0`).
- **Lanelet classification** (from `type=lanelet` relations in each location's
  Lanelet2 `.osm`, linked via `recordingMeta.csv` `locationId`):
  - `on_ramp`: `subtype=highway` with `onramp=yes` or `interchange=yes`
    (locations 1 and 4 tag cloverleaf weaving/acceleration-deceleration lanes
    between an `onramp=yes` entry and `offramp=yes` exit as `interchange=yes`).
  - `off_ramp`: `subtype=highway` with `offramp=yes` or `interchange=yes`.
  - `mainline`: `subtype=highway` with none of `onramp=yes`, `offramp=yes`,
    or `interchange=yes`. (`subtype=emergency_lane` is shoulder and excluded.)
- **Hypothesis A track selection**:
  - **H2a merge**: first mapped `laneletId` in `on_ramp` and last mapped `laneletId`
    in `mainline` (frames outside the Lanelet2 polygon carry empty `laneletId`).
  - **H2b exit**: first mapped `laneletId` in `mainline` and last mapped `laneletId`
    in `off_ramp`.
  - Sensitivity (descriptive, does not decide): strict `onramp=yes` / `offramp=yes`
    excluding `interchange=yes`.
- **Adjacent-traffic samples (§2)**:
  - Highway lanelets of the same role connected 1-to-1 end-to-end form a longitudinal
    `lane_chain`; flow speed is the median vehicle speed in the same `(frame // 25, lane_chain)`.
  - **H2a**: motor-vehicle samples (1 s stride from each track's first frame) on
    `on_ramp` lanelets or rightmost `mainline` lanelets sharing their right boundary
    way with an `on_ramp` left boundary way, conditioned on flow speed in 10–25 m/s.
  - **H2b**: same on `off_ramp` lanelets or rightmost `mainline` lanelets sharing
    their right boundary way with an `off_ramp` left boundary way, conditioned on
    flow speed in 10–25 m/s.

## Change log

1. **2026-11-17, after the first H1 run. Added a sensitivity analysis; the decision statistic is unchanged.**
   The p95 curve rose to 0.24 m at 0.3 s, fell to 0.21 m at 0.6 s, then grew.
   Diagnosis (3 to 6 recordings): the bump is longitudinal only. In a track's first
   frames the position advances 1.48-1.58 m/frame while the recorded velocity
   implies 1.63 m/frame, i.e. positions are inaccurate where a vehicle enters or
   leaves the drone image. Dropping origins whose window comes within 1 s of either
   track end gives a monotone curve (0.016 m at 0.04 s) and moves the 1 s p95 from
   0.316 to 0.294 m. The primary statistic stays as pre-registered (all origins;
   conservative, since the artefact only adds error). The trimmed curve is reported
   as `sensitivity_trim_track_edges_1s` and is the better per-step estimate if a
   footprint enlargement is ever needed.
