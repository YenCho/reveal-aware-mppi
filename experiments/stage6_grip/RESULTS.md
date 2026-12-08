# Stage 6: combined braking + cornering grip (2026-12-08)

Question: L1 departures (fail1 = test-h2b-026) looked like a model/vehicle mismatch under hard braking while turning.
Stage 1 calibrated braking and steering only separately.

## Trials (Town12, Lincoln MKZ 2020) — `grip_trials.py`, `analyze_grip.py`
- 54 small-steer trials (v 15/20/25 m/s, ay 1.5–4.5, brake 0/0.5/1) + 32 large-steer trials (v 12/15, steer 0.06–0.22).
- Replay through the planner BicycleModel from the pre-brake CARLA state.
- Small steer: model is close (≤1.5 deg heading error at 1 s); friction barely matters.
- Large steer: the model under-predicts turning. RMS heading error at 0.5 s is 2.07 deg at mu 0.95 vs 0.88 deg at mu ≥ 1.7 (plateau).
  CARLA's grip is higher than the model's, not lower. fail1 ran at 10–15 m/s^2 lateral, while the model allows ~5 m/s^2 under full braking.
- The steering curve (gain vs speed) matches CARLA within 1 %, so it is not the cause.
- At 12 m/s, full brake gives 10–12 m/s^2 in CARLA (model cap 7.72). Not acted on.

## Closed-loop check, Town12 dev (80 scenes, seed 101) — `run_round3.sh`, `compare_round3.py`
| set | B1 contact/dep | L1 contact/dep |
|---|---|---|
| locked (0.95) | 6 / 18 | 4 / 14 |
| re-run (0.95) | 4 / 23 | 5 / 12 |
| mu 1.7 | 3 / 22 | 4 / 15 |

- The friction change is within the re-run spread (re-run vs locked differs by as much).
- 11 dev H2a departures are unchanged in every set. These are unresolved scenes.
- fail1 under mu 1.7 (mechanism check only, test scene): seed 303 no departure, seed 101 still departs.

Conclusion: the model's friction is wrong in the large-steer regime, but correcting it does not change dev outcomes beyond noise.
It is not the main cause of departures. Not adopted. Earlier rounds (`experiments/l1_safeguards`) found the same for dead-mode recovery and centre margin.
