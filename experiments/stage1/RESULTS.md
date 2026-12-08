# Stage 1 results (run 2026-11-23, run host, CARLA 0.9.16)

Protocol: `PROTOCOL.md` (written before the run; deviations in its change log).
Data: `results/calib/Town12/` (126 trials, per-tick CSV), aggregates in
`results/calibration_Town12.json`, plot `results/calibration_Town12.png`,
maps `results/map_survey_Town1{2,3}.{json,png}`.

## Checks against PROTOCOL §4

| Check | Result | Verdict |
|---|---|---|
| Connection | server 0.9.16, sync 0.05 s, 10 ms sub-steps; Town12 and Town13 load | pass |
| Map reading | survey spawn vs CARLA waypoint: 0.03 m (Town12), 0.04 m (Town13); both windows 0.0 deg over 350 m | pass |
| Determinism | repeat pairs differ up to 5.3 m/s (whole trial) | **fail as defined; test is confounded** (below) |
| Key-case assumption | full brake: a_ss 7.72 m/s² (< 8); equivalent delay 0.10 s at 25 m/s (= 0.1) | **decel slightly below 8 → key cases recomputed; delay holds** |

## Brake (ego `vehicle.lincoln.mkz_2020`, 1696 kg, wheelbase 2.86 m)

Steady deceleration is close to linear in the command, ≈ 2.9 + 4.8·brake m/s² at
20–25 m/s (includes drag and engine braking), slightly lower at 30 m/s.

| nominal v0 | actual speed at step [m/s] | full brake a_ss [m/s²] | stop distance [m] | equivalent delay [s] |
|---|---|---|---|---|
| 20 | 20.33 | 7.72 | 27.0 | 0.01 |
| 25 | 25.98 | 7.73 | 46.3 | 0.10 |
| 30 | 30.78 | 7.59 | 65.7 | 0.11 |

The settle phase overshoots the nominal speed (+0.3 to +1.0 m/s, inside its 1 m/s
tolerance), so the delay and the 25 m/s distance are computed from the actual
speed at the step. Response starts within the first tick (10 % point at
0–0.05 s); 10→63 % takes 0.10–0.15 s. Below ~7 m/s CARLA decelerates much harder
(the car stops abruptly), which shortens the stop slightly; the effect on
distance is small because little distance is covered at that speed.

## Key cases (design doc, "recomputed after calibration")

| Case | Doc (8 m/s², 0.1 s) | Measured | Conclusion |
|---|---|---|---|
| H1, 25 m/s, d_r = 75 m, both sides blocked | stop needs 41.6 m | stop needs **43.0 m** | still stops without collision |
| H1, 25 m/s, d_r = 37.5 m, left free | braking cannot avoid | 43.0 m > 37.5 m | still must swerve left |

43.0 m = 25·0.101 + 25²/(2·7.72), the measured values at exactly 25 m/s (the raw
trial, started at 25.98 m/s, needed 46.3 m). Both expected outcomes hold; the
braking-only boundary moves from TTC 1.66 s to 1.72 s at 25 m/s.
Summary figure: `results/stage1_conclusion.png`.
The design doc text is frozen, so this is to be recorded against it by the team.

## Steering

- Wheel angle per unit command falls with speed, as in the vehicle's
  steering curve: 60 deg (10 m/s), 54 (20), 52 (25), 50 (30); standstill
  58.7 deg at full lock (mean of front wheels).
- Effective wheelbase L_eff = tan(δ)/κ = 2.84–2.94 m vs 2.86 m geometric,
  i.e. within 3 % up to |a_lat| = 5.3 m/s² at all speeds. By the proposed rule
  (PROTOCOL §4, team to confirm) a **kinematic bicycle with the speed-dependent
  steering gain** is sufficient.
- Wheel angle follows the command within one tick (no measurable lag). Yaw
  rate reaches 63 % after 0.05 s at 10 m/s, 0.10 s at 20 m/s, 0.15 s at 30 m/s:
  the lag is in the tyres, growing with speed.
- Sign: positive command → positive yaw rate (right turn in CARLA) in every trial.
- 34 of 66 steer trials hit the 5 m lateral-offset stop (and 4 at 30 m/s, ±0.04,
  the 8 m/s² limit). All but ±0.04 at 25–30 m/s still had ≥ 1.5 s of response
  and are in the map.

## Throttle and coasting

- Coast deceleration 1.2 (10 m/s) to 2.0–2.7 m/s² (20–30 m/s).
- Throttle 0.3 does not hold speed at 10–25 m/s (−0.6 to −1.1 m/s²); full
  throttle gives 4.8 / 3.0 / 2.1 m/s² at 10 / 20 / 25 m/s.

## Determinism (why the check is confounded)

The two repeats of a trial do not start the step from the same state: speed at
the step differs by up to 1.1 m/s (brake 0.4 at 25 m/s), because the settle
phase (teleport + speed PI from whatever gear and wheel state the previous
trial left) is not reset exactly. Most pairs agree to < 0.7 m/s. This run
therefore cannot tell CARLA non-determinism from our settle variation. Stage 2
needs its own test: same saved initial state + same seed → identical commands
and trajectory.

One trial (brake 0.2 at 25 m/s, repeat 0) failed its settle check (26.0 vs 25 m/s)
and is excluded.

## Observation for Hypothesis D (not a decision)

Wall time of `world.tick()` alone, ego only, off-screen rendering:
p50 11.6 ms, p99 28.9 ms. If the 50 ms deadline includes the tick, the planner
has ~21 ms at p99 with no other traffic. M0 decides this with the full harness.
