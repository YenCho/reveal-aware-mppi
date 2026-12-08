# Stage 1 protocol: CARLA connection, map survey, actuator calibration

Written 2026-11-23, **before any CARLA run**. Changes after the first run go in
the change log at the bottom with their reasons.

Design doc (`design_doc/v1_submit/main.tex`), Stage 1: *connect CARLA, calibrate
steering, braking and input delay*; "What data?": *check lane counts and ramp
positions from each map's OpenDRIVE and use only segments that fit each family*.

## Files

| File | Runs where | What |
|---|---|---|
| `xodr.py` | anywhere | OpenDRIVE reader (line/arc geometry, cubic widths); raises on anything else |
| `map_survey.py` | local, no CARLA | highway lane counts, merge/diverge junctions, H1 stretches, calibration spawn |
| `carla_io.py` | run host | sync session (50 ms tick, 10 ms physics sub-steps), large-map spawn, cleanup |
| `calibrate.py` | run host | step tests, one CSV per trial |
| `analyze_calibration.py` | local | maps, delays, key-case recompute, plots |
| `run_stage1.sh` | run host | waits for an idle GPU, starts/stops CARLA, runs the two steps |

Raw `.xodr` copies live in `data/carla_maps/` (git-ignored, CARLA assets).

## 1. Map survey (done offline, no simulator)

- **Highway road** = signed >= 100 km/h, *or* built like a motorway: no
  sidewalk/parking/bike lane, has a shoulder, >= 3 driving lanes in one
  direction. Needed because Town13 signs most of its motorway 40 mph in the
  .xodr. On Town12 the two rules agree on 17.7 km; 1.3 km is signed-only
  (1–2-lane ramp pieces signed 120) and 0.7 km structure-only.
- **Merge** (H2a candidate): a junction where >= 2 roads feed one highway road.
  **Diverge** (H2b candidate): one highway road feeds >= 2 roads. Direction comes
  from lane sign (right lanes flow +s).
- **H1 stretch**: chain of highway roads joined 1-to-1 with a constant driving
  lane count; junction-internal length is not counted (conservative).
- Checked in CARLA by `calibrate.py`: the survey's spawn (road, lane, s) must
  land within 1 m of `Map.get_waypoint_xodr` on both maps. This validates the
  reader and the OpenDRIVE→CARLA y-flip.

## 2. Calibration trials (Town12, ego `vehicle.lincoln.mkz_2020`)

Each trial: teleport to the survey spawn (middle lane of a straight 3-lane
road, heading change <= 2 deg over 350 m, chosen
by the survey on the actual heading, not a radius bound), reach v0 under a speed PI +
pure-pursuit lane keeping for 4 s (*settle*), then hold one open-loop step
(*test*). Whole plan is run twice (determinism).

| Kind | v0 [m/s] | Step |
|---|---|---|
| standstill steer | 0 | steer 0, ±0.25 … ±1, 1 s each |
| coast | 10, 20, 25, 30 | throttle 0, brake 0, 4 s |
| brake | 20, 25, 30 | brake 0.2 … 1.0, until stopped or 6 s |
| throttle | 10, 20, 25 | throttle 0.3, 0.6, 1.0, 4 s |
| steer | 10, 20, 25, 30 | ±0.005, ±0.01, ±0.02, ±0.04 (+±0.1 at 10), 2.5 s, speed held |

Aborts (recorded, trial excluded): collision, fall through road, v > 40 m/s,
settle off by > 1 m/s. Steer trials also stop at |a_lat| > 8 m/s² or lateral offset > 5 m
("limit:" aborts); these are kept if >= 1.5 s of response was logged.

## 3. Definitions (fixed now)

- step tick k=0 = first logged tick with the new command; acceleration is a
  **backward** difference of forward speed (no look-ahead into the step).
- **delay** = first k where the response passes 10 % of its step change; **tau**
  = time from there to 63 %.
- brake steady decel = median over t >= 0.5 s while v > 2 m/s.
- **equivalent delay** = d_stop / v0 − v0 / (2 a_ss): the dead time under which
  the doc's constant-deceleration formula reproduces the measured stop distance.
- steer steady values = median over the last 1 s; κ = yaw rate / v;
  L_eff = tan(δ) / κ.

## 4. What Stage 1 must show, and what happens otherwise

| Check | Pass | If it fails |
|---|---|---|
| Connection | server 0.9.16, sync 0.05 s applied, both maps load | stop; fix before Stage 2 |
| Map reading | survey spawn within 1 m of CARLA waypoint on Town12 and Town13 | fix `xodr.py`, rerun survey |
| Determinism | repeat pairs: max \|Δv\| <= 0.01 m/s, max \|Δwheel\| <= 0.1 deg | report the spread; Stage 2 compares per seed, and the spread becomes the noise floor stated with results |
| Key-case assumption | full brake at 25 m/s: a_ss >= 8 m/s² and equivalent delay <= 0.1 s | recompute both key cases with measured values (doc: "recomputed after calibration") and record against the frozen text |

**Proposed for team confirmation (not in the doc):** if L_eff stays within 10 %
of the wheelbase for |a_lat| <= 4 m/s² at every v0, the planner uses a kinematic
bicycle with the measured speed-dependent steering gain and a first-order lag;
otherwise it adds a linear understeer term fitted here.

## Decisions the code makes that the design doc does not

Kept for the evidence list ("decisions the code makes that this document does not").

1. Ego blueprint `vehicle.lincoln.mkz_2020`.
2. One tick = 50 ms sim time = one planner cycle; physics sub-stepped at 10 ms.
3. Highway detection rule in §1 (Town13 speed tags are unusable).
4. Calibration on Town12 only (vehicle physics is map-independent); Town13 gets the connection/map check.
5. CARLA rendered off-screen (not `no_rendering_mode`) so large-map tiles and road collision load around the ego.
6. Lane keeping during settle is pure pursuit with look-ahead max(15 m, 1.5 v); it is not under test.

## Change log

- 2026-11-23, first run (connection + Town12 spawn only, no trials): server 0.9.16,
  survey spawn within 0.03 m of CARLA's waypoint. Calibration refused to start:
  the spawn road (Town12 road 713) turned 4.4 deg over 350 m (> 2). Cause: the
  survey picked by min radius >= 2000 m, which allows ~10 deg over 350 m. Fix:
  survey now picks the 350 m window with the smallest heading change (Town12
  road 53, Town13 road 186, both 0.0 deg). Also added the 5 m lateral-offset stop
  for steer trials (gain still unknown, the guardrail is ~9 m to the right).
  No trial data existed, so no result could influence these changes.
- 2026-11-23, second run (all 126 trials + Town13 check): determinism check
  failed as defined (max |Δv| 5.3 m/s). Not changed after the fact; recorded in
  RESULTS.md as confounded, because the repeats did not start the step from the
  same state (up to 1.1 m/s apart). A clean determinism test is moved to Stage 2.
- 2026-11-23, analysis fix (found while plotting): the equivalent delay and the
  25 m/s key-case distance used the nominal v0, but the settle phase ends
  0.3–1.0 m/s above it. Now computed from the actual speed at the step, and the
  key case is normalised to exactly 25 m/s with the measured a and t_d. Effect:
  equivalent delay 0.235 → 0.101 s, stop distance 46.3 → 43.0 m. No trial
  data was changed or re-run.
