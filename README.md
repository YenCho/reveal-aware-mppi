# Reveal-Aware MPPI for Sudden Highway Hazards

Term project for *Smart Autonomous Driving System Control* (Fall 2026) by 조연우 and 권준형 (Team MPPIlot).

**Question.** On a highway, a stopped vehicle can suddenly become visible inside the planning horizon (a *reveal*). At 90 km/h the car travels 1.25 m per 50 ms control cycle. MPPI samples around its previous plan, so right after a reveal most samples collide, and averaging the few left and right survivors can point the car back at the hazard. Can a reveal-aware sampler (**L1**) replace the maneuver-structured MPPI baseline (**B1**, Bertipaglia et al., 2025)?

**Answer (fixed criteria, locked test): no, keep B1.** In the Town13 locked test, L1 reduced mainline road departures from 29 to 17 runs. It did not show fewer contacts (3 wins / 2 losses, one-sided sign test p = 0.50), and it failed the completion (44 → 15 runs) and latency (p99 69.3 ms > 50 ms) criteria. All 227 road departures happened after at least 1 s of `INFEASIBLE`, during the harness fallback that brakes fully while keeping the current steering. Two follow-up hypotheses about the cause were tested and rejected.

| | B1 (baseline) | L1 (ours) | L2 (learned) |
|---|---|---|---|
| H1 contact runs on verified-avoidable scenes | 5 | 5 | 5 |
| H1 contact sign test vs B1 (W/L/T, p) | – | 3/2/32, 0.50 | 2/2/33, 1.00 |
| H1 road departures (of 120 runs) | 29 | **17** | 35 |
| H1 completions (of 120 runs) | 44 | 15 | 43 |
| H1 latency p99 [ms] | 49.3 | 69.3 | 59.8 |

Town13 (unseen map): 120 scenes (40 each for mainline H1, merge H2a, exit H2b) × seeds 101/202/303. The criteria are per family, fixed in the week-4 design document before any result was seen. The full table is printed by `reproduce.sh` and is in the report.

## Reproduce everything with one command

```bash
git clone https://github.com/YenCho/reveal-aware-mppi.git
cd reveal-aware-mppi
bash reproduce.sh
```

Requirements: Linux, Python ≥ 3.10, a C++17 compiler, `ffmpeg`, and the DejaVu and Nanum fonts (`sudo apt install ffmpeg fonts-dejavu fonts-nanum`). CARLA is **not** needed. It takes about 10 minutes.

`reproduce.sh` does the following:

1. Creates `.venv` and installs `requirements.txt`.
2. Builds the C++ rollout kernel and runs the unit tests.
3. Recomputes the M0 decision and the per-family gate reports from the locked logs in `outputs/stage2/`, checks them against the locked copies (`MATCH`), and prints the quantitative table.
4. Downloads the recorded re-runs (`recorded_runs.tar.gz`, about 160 MB, from the v1.0.0 release; sha256 checked). These hold the per-cycle traces and the bird's-eye-view frames.
5. Re-runs the trace analysis and renders the closed-loop clips. The MP4s go to `presentation/final/media/` and the GIFs to `outputs/gifs/`.
6. Regenerates the report figures and numbers (`design_doc/final_report/fig/`, `numbers.tex`) and the follow-up summaries.
7. If `tectonic` is installed, builds the report PDFs (Korean and English). If `node` is installed, builds the slide decks (Korean and English).

`bash reproduce.sh --carla` also re-records the clip scenes in CARLA 0.9.16. This needs a GPU, the server at `$CARLA_DIR`, and `pip install -r requirements-carla.txt` on Python 3.12.

## Methods

Every controller returns one status every 50 ms:
- `OK`: the plan passed the collision, road, actuator and tyre checks, including braking to rest.
- `VERIFIED_STOP`: only the braking-to-rest plan passed.
- `INFEASIBLE`: nothing passed. The harness then brakes fully and keeps the current steering.

| | Proposal | Sample allocation |
|---|---|---|
| **B0** | previous plan only (pure MPPI) | – |
| **B1** | previous plan + keep / brake / left / right maneuvers | fixed per maneuver |
| **L1** | B1, plus a reveal detector: re-score the previous plan and trigger when its cost jumps ×2, it becomes invalid, < 10 % of samples survive, or ESS collapses. On a trigger, reset the centre and sample 2× wider for 3 cycles. | ESS-based, ≥ 8 per maneuver |
| **L2** | B1 with maneuver centres predicted by a 2-layer MLP trained offline on CEM teacher paths (Town12 only) | fixed per maneuver |

On Town12 dev, B0 had 15 contact runs and B1 had 2, so B1 is the baseline.

## Repository layout

| Path | Contents |
|---|---|
| `src/highway_mppi/` | Planner core: dynamics, costs, validation, anytime 4-maneuver MPPI (`anytime.py`), L1 (`reveal.py`), L2 (`learned.py`), CEM teacher, C++ kernel (`_native/`), Stage 2 contract, scenes and gates (`stage2/`) |
| `scripts/b1/`, `scripts/l1/`, `scripts/l2/` | CARLA bridge, actuation mapping, controller factories |
| `scripts/stage2/run_stage2.py` | CLI for closed-loop runs (`run-carla`, `record-scenes`) and decisions (`evaluate-m0`, `evaluate-gates`) |
| `experiments/stage1/` | CARLA connection, map survey and Lincoln MKZ actuator calibration |
| `experiments/realdata/` | Hypothesis A on highD / exiD (constant-velocity prediction error). Code and results only; raw data is not redistributed. |
| `experiments/stage2/` | CARLA launcher used by all closed-loop runs |
| `experiments/stage5/` | Per-cycle trace analysis, BEV clip renderer, report figures |
| `experiments/l1_safeguards/` | Follow-up hypothesis 1: dead-maneuver recovery and centre margin (`configs/l1_recover*.yaml`, off by default) |
| `experiments/stage6_grip/` | Follow-up hypothesis 2: combined braking + cornering grip trials and planner-model fit |
| `outputs/stage2/` | **Locked logs**: Town12 dev and Town13 test runs, avoidability labels, M0 and gate reports |
| `design_doc/v1_submit/` | Week-4 design document (criteria fixed before results) |
| `design_doc/final_report/` | Final report, 3 pages: `main_en.pdf` (English), `main_ko.pdf` (Korean) |
| `presentation/final/` | Slide-deck generators (`build_deck_en.js`, `build_deck.js`) and speaker scripts (`script_en.md`, `script_ko.md`) |
| `tools/` | `reproduce.sh` helpers: table printer, clip renderer |
| `tests/` | Unit tests (planner, L1, CEM teacher, learned proposal, Stage 2 contract, dataset importers) |
| `docs/` | Stage 2 alignment with the design document, Stage 4 failure review |

## Running closed-loop experiments in CARLA

```bash
pip install -r requirements-carla.txt          # Python 3.12
export CARLA_DIR=~/carla/0.9.16                # CARLA 0.9.16 server
# Town12 dev (B0, B1, L1), then the Town13 locked test
bash experiments/stage2/run_stage2_carla.sh run-carla --mode dev --resume --controllers b0 b1 l1
bash experiments/stage2/run_stage2_carla.sh run-carla --mode test --resume --controllers b1 l1 l2 --seeds 101 202 303
# Re-record scenes with per-cycle traces, a BEV camera and sampled rollouts
bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --camera --samples --runs test-h1-023:303
```

CARLA PhysX is not bit-deterministic. A re-run does not always reproduce the locked outcome, so every decision uses only the locked logs. The clips use only re-runs that match their locked outcome.

## Follow-up experiments (after the locked test; they do not change the decision)

- **Hypothesis 1: a maneuver whose samples all die never comes back, which leads to hard steering.** Dead-maneuver recovery and a lateral-acceleration clamp fired on every run, but failures stayed the same (8 → 7 → 8 of 22 re-run failure cases). Rejected.
- **Hypothesis 2: the planner's vehicle model does not match CARLA.** Braking-while-steering trials showed the real car has more grip than the model (best fit: friction 1.7 instead of 0.95). With the calibrated model, Town12 dev departures went B1 23 → 22 and L1 12 → 15, the same size as re-run noise. Rejected.

See `experiments/stage6_grip/RESULTS.md` and section 5 of the report.

## Report and slides

- Report: [`design_doc/final_report/main_en.pdf`](design_doc/final_report/main_en.pdf) (English), [`main_ko.pdf`](design_doc/final_report/main_ko.pdf) (Korean)
- Slides: `MPPIlot_final_en.pptx` and `MPPIlot_final_ko.pptx` are attached to the v1.0.0 release, with the clips embedded. `reproduce.sh` rebuilds both.

## Credits and data

- B1 re-implements the maneuver-structured MPPI of Bertipaglia et al. (2025).
- Simulator: CARLA 0.9.16 (Town12, Town13).
- highD and exiD (ika, RWTH Aachen University) were used only to test Hypothesis A. Their licence forbids redistribution, so only derived statistics (`experiments/realdata/results/`) are included.

## License

MIT (see `LICENSE`). Recorded CARLA runs in the release are derived from CARLA 0.9.16 (MIT code, CC-BY assets).
