# Stage 4 `Town13` Locked Test Results & Failure Review (`v1_submit`)

This report documents the final locked test outcome on `Town13` (`120` scenes × `3` seeds `101, 202, 303` = `1,080` runs across `B1`, frozen `L1`, and `L2` ablation; `CPU50`, `--max-steps 160`) and completes the mandatory per-run review of all `22` `newly_failing_runs` required by [`design_doc/v1_submit/main.tex`](../design_doc/v1_submit/main.tex).

## 1. Final Decision

- **Official Stage 4 Decision**: **`keep_b1`** (`adopt_candidate = false`) for both frozen `L1` (`outputs/stage2/stage4_gate_report.json`) and `L2` ablation (`outputs/stage2/stage4_l2_gate_report.json`).
- **Contact Improvement Claim**: Reported as **`not_shown`** in `H1` per the design document's review record (`3W / 2L / 32T`, one-sided exact sign test `p = 0.50 > 0.05`).
- **`L2` Ablation Confirmation**: `Town12`-trained `L2` (`outputs/stage2/l2_stage2_lincoln.npz`) also fails to beat `B1` on `Town13` (`2W / 2L / 33T`, `p = 1.00`, `H1` road departures `29 → 35`, `p99 = 59.82 ms`), confirming M0's decision to drop `L2` from primary candidacy.

## 2. Per-Family `Town13` Locked Test Summary

Avoidability labels (`outputs/stage2/test_labels.json`, frozen before any controller ran on `Town13`): `78/120 verified_avoidable` (`H1` `37/40`, `H2a` `13/40`, `H2b` `28/40`) and `42 unresolved`.

| Family (Avoidable) | Controller | Avoidable Contacts | Sign Test vs `B1` (W/L/T, `p`) | Road Departures | Completions | Latency `p50` / `p99` (Miss > 50 ms) | Gate Verdict |
|---|---|---:|---|---:|---:|---:|---|
| **H1** (37/40) | `B1` | 5 | — | 29 | 44 | 31.31 / 49.26 ms (0.95%) | Baseline |
| **H1** (37/40) | `L1` | 5 | 3 / 2 / 32 (`p = 0.50`) | **17** (-41%) | 15 | 37.52 / 69.29 ms (1.70%) | Fail |
| **H1** (37/40) | `L2` | 5 | 2 / 2 / 33 (`p = 1.00`) | 35 | 43 | 31.81 / 59.82 ms (1.68%) | Fail |
| **H2a** (13/40) | `B1` | 3 | — | 43 | 0 | 32.20 / 40.65 ms (0.03%) | Baseline |
| **H2a** (13/40) | `L1` | 3 | 0 / 0 / 13 (`p = 1.00`) | 43 | 0 | 32.48 / 42.43 ms (0.00%) | Contact/Lat Pass, Dep Fail |
| **H2a** (13/40) | `L2` | 3 | 0 / 0 / 13 (`p = 1.00`) | 42 | 0 | 32.46 / 41.51 ms (0.00%) | Contact/Lat Pass, Dep Fail |
| **H2b** (28/40) | `B1` | 0 | — | 5 | 3 | 33.27 / 42.48 ms (0.24%) | Baseline |
| **H2b** (28/40) | `L1` | 0 | 0 / 0 / 28 (`p = 1.00`) | 9 | 3 | 38.78 / 43.89 ms (0.21%) | Contact/Lat Pass, Dep Fail |
| **H2b** (28/40) | `L2` | 0 | 0 / 0 / 28 (`p = 1.00`) | 4 | 0 | 33.31 / 42.59 ms (0.16%) | Contact/Lat Pass, Dep Fail |

### `H1` Behavioral Profile (`120` runs per controller)

| Controller | Mean Distance | Mean Cycles | Escaped ≤ 3 Cycles | `OK` | `VERIFIED_STOP` | `INFEASIBLE` | Total Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1` | 63.7 m | 81.8 | 112 / 120 | 48.8% | **31.2%** | 20.0% | 9,821 |
| `L1` | 57.5 m | 71.1 | 113 / 120 | **77.6%** | **3.4%** | 19.0% | 8,537 |
| `L2` | 63.3 m | 79.9 | 111 / 120 | 48.3% | 28.4% | 23.3% | 9,589 |

## 3. Root-Cause Analysis of `L1` Gate Failures

### Root Cause A: `VERIFIED_STOP` Collapse → Consecutive `INFEASIBLE` Straight-Line Braking Departures (`17/22` runs)
Across all `17` non-tilt road-departure regressions (`9` in `H1`, `8` in `H2b`), the exact same failure pattern occurs:
- `B1` transitions smoothly into `VERIFIED_STOP` (`8–65` cycles in `H1`, `3–50` cycles in `H2b`), maintaining lane-following steering while braking to rest with zero departures.
- `L1` stays in `OK` (`77.6%` vs `48.8%`) and rarely activates `VERIFIED_STOP` (`3.4%` vs `31.2%`; `0–3` cycles in all 17 regressed runs), instead dropping directly into `20–49` consecutive `INFEASIBLE` cycles.
- Under the Stage 2 failure-ownership contract (`INFEASIBLE` → harness applies full brake + **zero steering rate**), 1.0–2.5 s of straight-line emergency braking on curved `Town13` highways and off-ramps (`road_id` 323, 855, 945, 1349, 1351, 1393, 1411) sends the vehicle off the road.

### Root Cause B: Single-Scene Deadline Cascade on `test-h1-011` (`road=1216`) (`3/22` runs + `H1` Latency Gate Failure)
- `79.2%` of all `L1` deadline misses in `H1` (`114/144`) occur on a single scene (`test-h1-011`, `road=1216`, `v0=26.89 m/s`, `ttc=1.83 s`, `left_blocked`); another `27` occur on `test-h1-030`, leaving only `3` misses across the remaining `38` `H1` scenes.
- **Excluding `test-h1-011`**: `L1` achieves `p99 = 44.30 ms` and `0.37%` deadline miss rate (passing the `50 ms` / `1%` gate), comparable to `B1` (`p99 = 42.80 ms`, `0.48%`).
- However, because `L1`'s baseline cycle cost (`p50 = 37.52 ms`) is **`+6.2 ms` heavier** than `B1` (`31.31 ms`), `L1` has a smaller latency margin (`12.5 ms` vs `18.7 ms`). Under the elevated simulation load on `road=1216`, `B1` survived with `0/3` contacts whereas `L1` hit `38–42` deadline misses per seed (`46–48/51` cycles `INFEASIBLE`) and collided at low speed (`2.29–2.75 m/s`) just before stopping.

### Root Cause C: Late `INFEASIBLE` Transition Contact (`1/22` run: `test-h1-029:101`)
- On `test-h1-029:101` (`both_free`, `v0=26.82 m/s`, `ttc=1.82 s`), `B1` completed cleanly (`OK=73, VS=19, INF=0`), whereas `L1` held `OK=50, VS=2` before hitting `18` `INFEASIBLE` cycles and colliding at `3.82 m/s`.

### Root Cause D: Planar Adapter Tilt Limit (`1/22` run: `test-h2a-026:202`)
- `test-h2a-026:202` triggered `Planar adapter requires pitch and roll within 10 degrees` (`bridge_error`) on an on-ramp grade during hard braking (`B1` hit the same bridge error on `test-h2a-026:303`; environmental/adapter limit rather than a planner-specific regression).

### `H1` Avoidable Contact Wins vs Losses (`B1` vs `L1`)
- **`L1` Wins (3 scenes)**: `test-h1-021` (`1/3 → 0/3`), `test-h1-033` (`3/3 → 1/3`, hard), `test-h1-040` (`1/3 → 0/3`, hard) — `L1` did reduce contacts on hard/boundary reveal scenes.
- **`L1` Losses (2 scenes)**: `test-h1-011` (`0/3 → 3/3`, Root Cause B), `test-h1-029` (`0/3 → 1/3`, Root Cause C).

## 4. Complete Review of All 22 `newly_failing_runs` (`B1` Passed, `L1` Failed)

| # | Run ID | Failure | `B1` (`OK / VS / INF`, miss) | `L1` (`OK / VS / INF`, miss) | Root Cause Category |
|---:|---|---|---|---|---|
| 1 | `test-h1-011:101` | Contact (`2.29 m/s`) | `45 / 32 / 19` (4) | `3 / 0 / 48` (38) | **B**: Deadline cascade on `road=1216` |
| 2 | `test-h1-011:202` | Contact (`2.41 m/s`) | `36 / 36 / 35` (25) | `3 / 0 / 48` (42) | **B**: Deadline cascade on `road=1216` |
| 3 | `test-h1-011:303` | Contact (`2.75 m/s`) | `34 / 35 / 33` (18) | `3 / 0 / 46` (34) | **B**: Deadline cascade on `road=1216` |
| 4 | `test-h1-017:303` | Departure | `46 / 24 / 10` (0) | `6 / 0 / 23` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 5 | `test-h1-020:303` | Departure | `18 / 44 / 3` (0) | `28 / 2 / 20` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 6 | `test-h1-024:101` | Departure | `18 / 48 / 0` (0) | `34 / 2 / 26` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 7 | `test-h1-025:101` | Departure | `58 / 23 / 11` (0) | `9 / 1 / 32` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 8 | `test-h1-029:101` | Contact (`3.82 m/s`) | `73 / 19 / 0` (0) | `50 / 2 / 18` (0) | **C**: Late `INFEASIBLE` transition |
| 9 | `test-h1-031:202` | Departure | `71 / 8 / 6` (0) | `9 / 1 / 26` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 10 | `test-h1-032:101` | Departure | `56 / 24 / 6` (0) | `11 / 1 / 29` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 11 | `test-h1-034:101` | Departure | `55 / 26 / 5` (0) | `9 / 1 / 24` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 12 | `test-h1-035:202` | Departure | `6 / 65 / 4` (1) | `11 / 0 / 24` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 13 | `test-h1-036:303` | Departure | `53 / 24 / 7` (0) | `8 / 0 / 27` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 14 | `test-h2a-026:202` | Departure (`bridge_error`) | `0 / 0 / 51` (0) | `0 / 0 / 44` (0) | **D**: Planar adapter `10°` tilt limit |
| 15 | `test-h2b-011:303` | Departure | `117 / 40 / 0` (0) | `15 / 0 / 27` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 16 | `test-h2b-015:101` | Departure | `37 / 50 / 17` (0) | `10 / 1 / 49` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 17 | `test-h2b-024:101` | Departure | `38 / 4 / 0` (0) | `12 / 0 / 22` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 18 | `test-h2b-026:101` | Departure | `19 / 20 / 0` (0) | `14 / 0 / 26` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 19 | `test-h2b-026:303` | Departure | `24 / 19 / 0` (0) | `16 / 0 / 23` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 20 | `test-h2b-029:101` | Departure | `28 / 17 / 1` (0) | `29 / 1 / 25` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |
| 21 | `test-h2b-031:202` | Departure | `26 / 3 / 2` (0) | `11 / 0 / 28` (0) | **A**: `VS=0` → consecutive `INFEASIBLE` |
| 22 | `test-h2b-039:303` | Departure | `28 / 20 / 15` (0) | `16 / 3 / 26` (0) | **A**: `VS` collapse → consecutive `INFEASIBLE` |

## 5. Implementation Decisions Beyond `design_doc/v1_submit`

Per `Evidence` in [`design_doc/v1_submit/main.tex`](../design_doc/v1_submit/main.tex), the following code-level decisions were made during execution and are recorded here:
1. **Planar Tilt Envelope (`max_tilt_deg = 10.0°`)**: Relaxed from `2.0°` in the Stage 2/4 CARLA runner (`scripts/stage2/run_stage2.py`, `src/highway_mppi/carla_adapter.py`) to accommodate `Town12`/`Town13` ramp grades and hard-braking pitch while preserving `2.0°` as the unit-test default.
2. **CARLA 0.9.16 PhysX Noise Floor**: Fresh spawns from standstill exhibit a simulator spread of `max |Δpos| = 0.13 m`, `max |Δv| = 0.46 m/s` despite bit-exact planner determinism; mitigated via paired 3-seed (`101, 202, 303`) scene evaluation.
3. **Avoidability Replay Labeller**: Upgraded to bounded feedback tracking of the offline CEM escape trajectory so CARLA replay verifies 100% of offline-found escapes on `Town12` dev and `Town13` test.
4. **Post-M0 `L2` Ablation**: Although M0 formally dropped `L2` (`next_action = "freeze_l1_drop_l2_proceed_stage4"`), `L2` was trained strictly on `Town12` and run as an ablation on `Town13` (`360` runs) to empirically verify the M0 drop decision without altering the primary `B1` vs `L1` locked test protocol.
