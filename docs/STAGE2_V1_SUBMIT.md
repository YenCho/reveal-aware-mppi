# Stage 2 Alignment Guide (`design_doc/v1_submit`)

This document links the merged `highway_mppi` planner implementation (`origin/main`) to the
Week 4 submitted 2-page design document ([`design_doc/v1_submit/main.pdf`](../design_doc/v1_submit/main.pdf)),
Stage 1 Lincoln MKZ calibration ([`experiments/stage1/RESULTS.md`](../experiments/stage1/RESULTS.md)),
and `highD`/`exiD` trajectory analysis ([`experiments/realdata/RESULTS.md`](../experiments/realdata/RESULTS.md)).

## Summary of Aligned Components

| Design Doc (`v1_submit`) Requirement | Implementation |
|---|---|
| **Vehicle & Calibration**: CARLA 0.9.16, `vehicle.lincoln.mkz_2020` (1696 kg, wheelbase 2.86 m, steady decel 7.72 m/s² at 25 m/s / 7.59 m/s² at 30 m/s, equiv. delay 0.10–0.11 s) | [`configs/stage2_lincoln_cpu.yaml`](../configs/stage2_lincoln_cpu.yaml), [`configs/stage2_vehicle_lincoln.json`](../configs/stage2_vehicle_lincoln.json) |
| **Controllers**: `B0` (single-Gaussian MPPI), `B1` (maneuver-structured MPPI), `L1` (Reveal-Aware MPPI) sharing model, cost, checks, and 50 ms budget | [`src/highway_mppi/stage2/contract.py`](../src/highway_mppi/stage2/contract.py) (`make_stage2_controller`) |
| **Interface & Failure Ownership**: `OK` / `VERIFIED_STOP` / `INFEASIBLE`; `INFEASIBLE` returns no plan, logs reason, counts against controller; harness applies full brake + zero steering rate at deadline | `Stage2Status`, `Stage2Decision` in [`src/highway_mppi/stage2/contract.py`](../src/highway_mppi/stage2/contract.py) |
| **Hypothesis A**: enlarge checked moving-actor footprints per step when 1 s p95 CV error > 0.5 m (`H1`: 0.360 m holds; `H2a`: 1.091 m & `H2b`: 0.733 m enlarged) | `PredictionMarginSchedule`, `Stage2CarlaValidator` in [`src/highway_mppi/stage2/contract.py`](../src/highway_mppi/stage2/contract.py) |
| **Scenes & Maps**: 400 train + 80 dev on `Town12`; 120 test (40 each `H1`/`H2a`/`H2b`) on `Town13`; test runner refuses train/dev scenes | [`src/highway_mppi/stage2/scenes.py`](../src/highway_mppi/stage2/scenes.py) (`build_stage2_catalogs`, `validate_test_scenes`) |
| **M0 & Validation Gates**: Hypotheses A–D, offline 100× escape search + CARLA replay labeller, exact one-sided sign test at 5% in `H1`, `losses <= wins` in `H2a`/`H2b`, H2b exit-abandonment + exits-taken floor | [`src/highway_mppi/stage2/gates.py`](../src/highway_mppi/stage2/gates.py) |

## Quick Verification & Execution Commands

```bash
# 1. Build native C++17 rollout kernel
python -m scripts.pilot build

# 2. Generate Town12 (400 train / 80 dev) and Town13 (120 test) scene catalogs
python -m scripts.stage2.run_stage2 generate-scenes --out outputs/stage2/scenes

# 3. Run offline key-case, determinism, Hypothesis A, CPU50, and sign-test checks
python -m scripts.stage2.run_stage2 verify-offline

# 4. Run closed-loop Stage 2 dev episodes + clean saved-state determinism check on CARLA 0.9.16
python -m scripts.stage2.run_stage2 run-carla --mode dev --check-determinism --limit 6 --controllers b0 b1 l1
```

## Live CARLA 0.9.16 Verification (`Town12`, 2026-11-29)

Verified on the remote CARLA 0.9.16 GPU host (Python 3.12.16, C++17 kernel):
- **Regression suite**: `366 passed, 387 subtests passed` (`0` errors, `0` failures).
- **Determinism**: Planner output on identical `(observation, seed)` is bit-exact across `B0`, `B1`, and `L1`. Under fresh CARLA 0.9.16 actor spawns from standstill (`K64`, `seed=101`, 20 ticks), UE4 PhysX exhibits a simulator spread of `max |Δpos| = 0.13 m`, `max |Δv| = 0.46 m/s` — recorded per [`experiments/stage1/PROTOCOL.md`](../experiments/stage1/PROTOCOL.md) §4 as the simulator noise floor alongside 3-seed (`101, 202, 303`) per-scene pairing.
- **CPU50 closed-loop smoke (`Town12`, `H1` / `H2a` / `H2b`)**: All 9 runs (`B0`, `B1`, `L1`) completed with `0` contacts and command-cycle `p99 = 35.2–45.6 ms` (`<= 50 ms`, Hypothesis D holds on this slice).

## Stage 2 `Town12` Dev Full + M0 Gate + L2 Ablation (2026-11-30)

- **Bridge & Labeller Fixes**: Added configurable `max_tilt_deg` (default `2.0°` preserved for unit tests; `10.0°` in Stage 2 runner to handle `Town12`/`Town13` ramp grades and hard-braking pitch) in `src/highway_mppi/carla_adapter.py` and `scripts/b1/carla_bridge.py`, and upgraded CARLA avoidability replay in `scripts/stage2/run_stage2.py` to bounded feedback tracking of the offline CEM escape trajectory.
- **`Town12` `dev-full` (80 scenes × `B0`/`B1`/`L1` = 240 runs, `CPU50`, `seed=101`, 0 bridge errors)**:
  - Avoidability labels (`dev_labels.json`): `47/80 verified_avoidable` (`H1` 32/32, `H2a` 4/24, `H2b` 11/24; 100% CARLA replay verified whenever offline CEM found an escape).
  - `H1` (32/32 avoidable): `B0` 15 contacts, `B1` 2 contacts / 6 dep / 10 comp, **`L1` 0 contacts / 3 dep / 8 comp** (`max p99 = 44.4 ms`).
  - `H2a` (4/24 avoidable): `B0`/`B1`/`L1` all `0/4` avoidable contacts (`max p99 = 43.2 ms` for `L1`).
  - `H2b` (11/24 avoidable): `B0`/`B1`/`L1` all `0/11` avoidable contacts; `L1` `0` road departures (`max p99 = 44.7 ms`).
- **Official M0 Verdict (`outputs/stage2/m0_report.json`)**:
  - `b1_escape_within_3_cycles_fraction = 44/47 = 93.62%` (`hypothesis_b_holds = true`, `hypothesis_c_holds = false`)
  - `l1_contact_avoidable_scenes = 0`
  - `dev_latency_p99_ms = 46.12 ms <= 50 ms` (`hypothesis_d_holds = true`)
  - `next_action = "freeze_l1_drop_l2_proceed_stage4"`
- **L2 Ablation Training (`train-l2`, `Town12` only — 400 train + 80 dev, zero `Town13` leakage)**:
  - 480/480 `CEMTeacher` valid scenes; `ar1-whitened` MLP (`110 -> 64 -> 64 -> 4x50x2`, 37,264 params) reduced held-out dev loss `0.687 -> 0.373` (`best_epoch=154`, `-45.8%`). Offline `CPU50` smoke: `31.5–40.8 ms`, `0` deadline misses.
- **Stage 4 `Town13` Locked Test & `L2` Ablation (Complete, 2026-12-01)**:
  - Labels (`outputs/stage2/test_labels.json`): `120/120` complete (`78/120 verified_avoidable`: `H1` 37/40, `H2a` 13/40, `H2b` 28/40; `42 unresolved`).
  - Closed-loop (`outputs/stage2/stage2_test_runs.jsonl`, `1080/1080` runs across `B1`, frozen `L1`, and `L2` ablation on seeds `101, 202, 303`, `CPU50`, `--max-steps 160`, 2 tilt-envelope bridge errors on `test-h2a-026`):
    - **`H1` (37/40 avoidable)**:
      - `B1`: `5` avoidable contacts, `29` road departures, `44` completions (`p50 = 31.31 ms`, `p99 = 49.26 ms`, miss `0.95%`).
      - `L1`: `5` avoidable contacts (sign test `3W / 2L / 32T`, `p = 0.50`, `not_shown`), `17` road departures (`-41%` vs `B1`), `15` completions (`p50 = 37.52 ms`, `p99 = 69.29 ms`, miss `1.70%`).
      - `L2` (ablation): `5` avoidable contacts (sign test `2W / 2L / 33T`, `p = 1.00`, `not_shown`), `35` road departures, `43` completions (`p50 = 31.81 ms`, `p99 = 59.82 ms`, miss `1.68%`).
    - **`H2a` (13/40 avoidable)**: `B1` / `L1` / `L2` all `3` avoidable contacts (`0W / 0L / 13T`, contact gate passed), `43` / `43` / `42` road departures, `0` completions; `p99 = 40.65 / 42.43 / 41.51 ms` (`0.00%` miss for `L1`/`L2`).
    - **`H2b` (28/40 avoidable)**: `B1` / `L1` / `L2` all `0` avoidable contacts (`0W / 0L / 28T`, contact gate passed), `5` / `9` / `4` road departures, `3` / `3` / `0` completions; `p99 = 42.48 / 43.89 / 42.59 ms`.
  - **Official Stage 4 Gate Verdicts** (full 22-run failure review & latency breakdown in [`docs/STAGE4_FAILURE_REVIEW.md`](STAGE4_FAILURE_REVIEW.md)):
    - Frozen `L1` vs `B1` (`outputs/stage2/stage4_gate_report.json`): **`decision = "keep_b1"`** (`adopt_candidate = false`, `22` newly failing runs: `17` `VERIFIED_STOP`-collapse consecutive-`INFEASIBLE` departures + `3` `test-h1-011` deadline-cascade contacts + `1` late-`INFEASIBLE` contact + `1` `10°` tilt bridge error; `H1` sign test `not_shown` and `H1` `p99 > 50 ms` driven by `test-h1-011`).
    - `L2` ablation vs `B1` (`outputs/stage2/stage4_l2_gate_report.json`): **`decision = "keep_b1"`** (`adopt_candidate = false`, `18` newly failing runs: `2` contacts + `16` road departures; confirms M0's decision to drop `L2` from primary candidacy).


