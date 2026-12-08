"""M0 hypothesis decisions, offline escape search, and v1_submit per-family validation gates.

Implements ``design_doc/v1_submit/main.tex``:
- Exact one-sided binomial sign test at 5% on per-scene win/loss counts (ties excluded):
  5-0, 7-1, 8-1 pass; 4-0, 8-2 fail.
- H1 is the primary family (gain required in H1; losses <= wins in H2a and H2b).
- Sample-size check: >= 8 differing scenes in H1; if fewer and the gate fails,
  reported as ``"not_shown"`` rather than ``"no_effect"``.
- Unresolved scenes reported separately with speed at contact.
- Road departure = 0; completion non-inferior per family + H2b exit-taken floor;
  p99 latency <= 50 ms and deadline misses <= 1%; status on every call; INFEASIBLE counted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from highway_mppi.cem_teacher import CEMSettings, CEMTeacher
from highway_mppi.config import DevelopmentConfig
from highway_mppi.dynamics import BicycleModel
from highway_mppi.modes import MODES
from highway_mppi.stage2.contract import (
    DEFAULT_HYP_A_JSON,
    Stage2CarlaValidator,
    Stage2Status,
    enlarge_observation_obstacles,
    load_hyp_a_margin_schedule,
)
from highway_mppi.stage2.scenes import FAMILIES
from highway_mppi.types import Observation


SEEDS = (101, 202, 303)
MIN_DIFFERING_H1_SCENES = 8


@dataclass(frozen=True)
class ExactSignTestResult:
    wins: int
    losses: int
    ties: int
    differing: int
    p_value_one_sided: float
    alpha: float
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def exact_one_sided_sign_test(wins: int, losses: int, ties: int = 0, *, alpha: float = 0.05) -> ExactSignTestResult:
    """One-sided exact sign test H0: P(win) <= 0.5 vs H1: P(win) > 0.5."""
    if min(wins, losses, ties) < 0:
        raise ValueError("wins, losses, and ties must be nonnegative integers")
    n = wins + losses
    if n == 0 or wins <= losses:
        p_val = 1.0
    else:
        # P(Binomial(n, 0.5) <= losses) = sum_{k=0}^{losses} comb(n, k) * 0.5^n
        tail = sum(math.comb(n, k) for k in range(losses + 1))
        p_val = float(math.ldexp(tail, -n))
    return ExactSignTestResult(
        wins=int(wins),
        losses=int(losses),
        ties=int(ties),
        differing=int(n),
        p_value_one_sided=p_val,
        alpha=float(alpha),
        passed=bool(wins > losses and p_val <= alpha),
    )


@dataclass(frozen=True)
class SceneAvoidabilityLabel:
    scene_id: str
    family: str
    label: str  # "verified_avoidable" | "unresolved"
    offline_escape_found: bool
    carla_replay_verified: bool | None
    selected_mode: str | None
    controls: list[list[float]] | None

    def __post_init__(self) -> None:
        if self.label not in ("verified_avoidable", "unresolved"):
            raise ValueError(f"Invalid scene label {self.label!r}: must be verified_avoidable or unresolved")
        if self.label == "verified_avoidable" and not (self.offline_escape_found and self.carla_replay_verified):
            raise ValueError("verified_avoidable requires both offline escape and CARLA replay verification")

    def to_dict(self) -> dict:
        return asdict(self)


def offline_escape_search(
    observation: Observation,
    config: DevelopmentConfig,
    *,
    scene_id: str,
    family: str,
    budget_multiplier: int = 100,
    seed: int = 0,
    carla_replay_fn=None,
) -> SceneAvoidabilityLabel:
    """Search at 100x budget (no deadline) for a verified escape; confirm via CARLA replay if provided."""
    if budget_multiplier < 1:
        raise ValueError("budget_multiplier must be >= 1")
    obs = enlarge_observation_obstacles(observation)
    sched = load_hyp_a_margin_schedule(family)
    total_samples = max(256, int(config.planner.samples) * int(budget_multiplier))
    per_iter = min(2048, max(256, total_samples // 4))
    iters = max(4, min(12, total_samples // per_iter))

    model = BicycleModel(config.vehicle, cpu_kernel=config.runtime.cpu_kernel)
    validator = Stage2CarlaValidator(
        model, config.timing, config.validation,
        braking_response=config.carla_braking_response,
        margin_schedule=sched,
    )
    settings = CEMSettings(
        samples_per_mode=max(64, per_iter // 4),
        iterations=iters,
        seed=int(seed),
    )
    cem_result = CEMTeacher(config, settings=settings, validator=validator).label(obs)

    best_mode = None
    best_cost = math.inf
    best_controls = None

    for idx, mode_name in enumerate(MODES):
        if not bool(cem_result["valid"][idx]):
            continue
        cost = float(cem_result["costs"][idx])
        if cost < best_cost:
            best_cost = cost
            best_mode = mode_name
            best_controls = np.asarray(cem_result["targets"][idx], dtype=float)

    # Also check standalone braking-to-rest where stopping upstream IS avoiding contact
    if best_controls is None:
        braking = validator.braking_continuation(obs.state, obs.road, obs.obstacles)
        if braking.valid and braking.stopped:
            best_mode = "brake"
            best_controls = np.tile(
                validator.brake_control(obs.state), (config.timing.horizon_steps, 1)
            )

    if best_controls is None:
        return SceneAvoidabilityLabel(
            scene_id=scene_id,
            family=family,
            label="unresolved",
            offline_escape_found=False,
            carla_replay_verified=None,
            selected_mode=None,
            controls=None,
        )

    controls_list = best_controls.tolist()
    if carla_replay_fn is None:
        # Offline search found a candidate, but without CARLA replay it remains unresolved per Review #5!
        return SceneAvoidabilityLabel(
            scene_id=scene_id,
            family=family,
            label="unresolved",
            offline_escape_found=True,
            carla_replay_verified=False,
            selected_mode=best_mode,
            controls=controls_list,
        )

    replay_ok = bool(carla_replay_fn(best_controls))
    return SceneAvoidabilityLabel(
        scene_id=scene_id,
        family=family,
        label="verified_avoidable" if replay_ok else "unresolved",
        offline_escape_found=True,
        carla_replay_verified=replay_ok,
        selected_mode=best_mode,
        controls=controls_list,
    )


@dataclass(frozen=True)
class FamilyGateResult:
    family: str
    n_verified_avoidable_scenes: int
    n_unresolved_scenes: int
    contact_sign_test: ExactSignTestResult
    contact_runs_baseline: int
    contact_runs_candidate: int
    contact_gate_passed: bool
    contact_verdict: str  # "passed" | "failed" | "not_shown"
    road_departures_baseline: int
    road_departures_candidate: int
    road_departure_gate_passed: bool
    completion_wins_candidate: int
    completion_wins_baseline: int
    completion_ties: int
    exit_taken_runs_baseline: int | None
    exit_taken_runs_candidate: int | None
    completion_gate_passed: bool
    latency_p99_ms_candidate: float
    deadline_miss_rate_candidate: float
    status_on_every_call_candidate: bool
    infeasible_cycles_baseline: int
    infeasible_cycles_candidate: int
    latency_gate_passed: bool
    unresolved_contact_speeds_mps: dict[str, list[float]]
    all_gates_passed: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["contact_sign_test"] = self.contact_sign_test.to_dict()
        return d


@dataclass(frozen=True)
class Stage2GateReport:
    baseline: str
    candidate: str
    seeds: tuple[int, ...]
    families: dict[str, FamilyGateResult]
    newly_failing_runs: list[dict]
    all_new_failures_reviewed: bool
    adopt_candidate: bool
    decision: str  # "adopt_candidate" | "keep_b1"

    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "seeds": list(self.seeds),
            "families": {k: v.to_dict() for k, v in self.families.items()},
            "newly_failing_runs": self.newly_failing_runs,
            "all_new_failures_reviewed": self.all_new_failures_reviewed,
            "adopt_candidate": self.adopt_candidate,
            "decision": self.decision,
        }


def evaluate_v1_submit_gates(
    runs: list[dict],
    scene_labels: dict[str, str],
    *,
    candidate: str,
    baseline: str = "b1",
    seeds: tuple[int, ...] = SEEDS,
    reviewed_failure_ids: set[str] | None = None,
) -> Stage2GateReport:
    """Evaluate all v1_submit per-family gates over paired (scene_id, seed) runs.

    Each item in ``runs`` must provide:
    ``scene_id``, ``family``, ``controller``, ``seed``, ``contact`` (bool),
    ``road_departure`` (bool), ``completed`` (bool), ``exit_taken`` (bool, optional for H2b),
    ``cycle_latencies_ms`` (list[float]), ``deadline_misses`` (int), ``total_cycles`` (int),
    ``infeasible_cycles`` (int), ``all_statuses_valid`` (bool), ``speed_at_contact_mps`` (float | None).
    """
    reviewed = set() if reviewed_failure_ids is None else set(reviewed_failure_ids)
    by_key: dict[tuple[str, str, int], dict] = {}
    scenes_by_family: dict[str, set[str]] = {f: set() for f in FAMILIES}

    for row in runs:
        fam = row["family"]
        if fam not in FAMILIES:
            raise ValueError(f"Unknown family {fam!r}")
        sid = row["scene_id"]
        ctrl = row["controller"]
        seed = int(row["seed"])
        if ctrl in (baseline, candidate) and seed in seeds:
            by_key[(sid, ctrl, seed)] = row
            scenes_by_family[fam].add(sid)

    family_results: dict[str, FamilyGateResult] = {}
    newly_failing_runs: list[dict] = []

    for fam in FAMILIES:
        sids = sorted(scenes_by_family[fam])
        va_sids = [s for s in sids if scene_labels.get(s, "unresolved") == "verified_avoidable"]
        unres_sids = [s for s in sids if scene_labels.get(s, "unresolved") != "verified_avoidable"]

        c_wins = c_losses = c_ties = 0
        c_runs_base = c_runs_cand = 0
        comp_wins_cand = comp_wins_base = comp_ties = 0
        dep_base = dep_cand = 0
        exit_base = 0 if fam == "H2b" else None
        exit_cand = 0 if fam == "H2b" else None
        latencies_cand: list[float] = []
        misses_cand = total_cycles_cand = 0
        infeas_base = infeas_cand = 0
        statuses_ok_cand = True
        unres_speeds: dict[str, list[float]] = {baseline: [], candidate: []}

        for sid in sids:
            base_rows = [by_key[(sid, baseline, sd)] for sd in seeds if (sid, baseline, sd) in by_key]
            cand_rows = [by_key[(sid, candidate, sd)] for sd in seeds if (sid, candidate, sd) in by_key]
            if len(base_rows) != len(seeds) or len(cand_rows) != len(seeds):
                raise ValueError(f"Incomplete paired seed runs for scene {sid!r} in family {fam!r}")

            b_contacts = sum(int(bool(r["contact"])) for r in base_rows)
            c_contacts = sum(int(bool(r["contact"])) for r in cand_rows)
            b_comp = sum(int(bool(r["completed"])) for r in base_rows)
            c_comp = sum(int(bool(r["completed"])) for r in cand_rows)

            dep_base += sum(int(bool(r["road_departure"])) for r in base_rows)
            dep_cand += sum(int(bool(r["road_departure"])) for r in cand_rows)
            infeas_base += sum(int(r.get("infeasible_cycles", 0)) for r in base_rows)
            infeas_cand += sum(int(r.get("infeasible_cycles", 0)) for r in cand_rows)

            for r in cand_rows:
                latencies_cand.extend(float(x) for x in r.get("cycle_latencies_ms", ()))
                misses_cand += int(r.get("deadline_misses", 0))
                total_cycles_cand += int(r.get("total_cycles", 0))
                statuses_ok_cand &= bool(r.get("all_statuses_valid", True))

            for b_r, c_r in zip(base_rows, cand_rows):
                b_fail = bool(b_r["contact"] or b_r["road_departure"])
                c_fail = bool(c_r["contact"] or c_r["road_departure"])
                if c_fail and not b_fail:
                    fid = f"{sid}:{c_r['seed']}"
                    newly_failing_runs.append({
                        "id": fid,
                        "scene_id": sid,
                        "family": fam,
                        "seed": int(c_r["seed"]),
                        "contact": bool(c_r["contact"]),
                        "road_departure": bool(c_r["road_departure"]),
                        "reviewed": fid in reviewed,
                    })

            if fam == "H2b":
                exit_base += sum(int(bool(r.get("exit_taken", False))) for r in base_rows)
                exit_cand += sum(int(bool(r.get("exit_taken", False))) for r in cand_rows)

            # Completion gate applies across the family scenes
            if c_comp > b_comp:
                comp_wins_cand += 1
            elif b_comp > c_comp:
                comp_wins_base += 1
            else:
                comp_ties += 1

            label = scene_labels.get(sid, "unresolved")
            if label == "verified_avoidable":
                c_runs_base += b_contacts
                c_runs_cand += c_contacts
                if c_contacts < b_contacts:
                    c_wins += 1
                elif c_contacts > b_contacts:
                    c_losses += 1
                else:
                    c_ties += 1
            else:
                for ctrl_name, rows_list in ((baseline, base_rows), (candidate, cand_rows)):
                    for r in rows_list:
                        if r["contact"] and r.get("speed_at_contact_mps") is not None:
                            unres_speeds[ctrl_name].append(float(r["speed_at_contact_mps"]))

        sign = exact_one_sided_sign_test(c_wins, c_losses, c_ties, alpha=0.05)
        if fam == "H1":
            contact_ok = sign.passed
            if contact_ok:
                verdict = "passed"
            elif sign.differing < MIN_DIFFERING_H1_SCENES and c_losses <= c_wins:
                verdict = "not_shown"
            else:
                verdict = "failed"
        else:
            contact_ok = bool(c_losses <= c_wins)
            verdict = "passed" if contact_ok else "failed"

        dep_ok = dep_cand == 0
        comp_ok = comp_wins_base <= comp_wins_cand
        if fam == "H2b":
            comp_ok = comp_ok and (exit_cand >= exit_base)

        p99_ms = float(np.percentile(latencies_cand, 99)) if latencies_cand else 0.0
        miss_rate = (misses_cand / total_cycles_cand) if total_cycles_cand > 0 else 0.0
        lat_ok = bool(total_cycles_cand > 0 and p99_ms <= 50.0 and miss_rate <= 0.01 and statuses_ok_cand)

        family_results[fam] = FamilyGateResult(
            family=fam,
            n_verified_avoidable_scenes=len(va_sids),
            n_unresolved_scenes=len(unres_sids),
            contact_sign_test=sign,
            contact_runs_baseline=c_runs_base,
            contact_runs_candidate=c_runs_cand,
            contact_gate_passed=contact_ok,
            contact_verdict=verdict,
            road_departures_baseline=dep_base,
            road_departures_candidate=dep_cand,
            road_departure_gate_passed=dep_ok,
            completion_wins_candidate=comp_wins_cand,
            completion_wins_baseline=comp_wins_base,
            completion_ties=comp_ties,
            exit_taken_runs_baseline=exit_base,
            exit_taken_runs_candidate=exit_cand,
            completion_gate_passed=comp_ok,
            latency_p99_ms_candidate=p99_ms,
            deadline_miss_rate_candidate=miss_rate,
            status_on_every_call_candidate=statuses_ok_cand,
            infeasible_cycles_baseline=infeas_base,
            infeasible_cycles_candidate=infeas_cand,
            latency_gate_passed=lat_ok,
            unresolved_contact_speeds_mps=unres_speeds,
            all_gates_passed=bool(contact_ok and dep_ok and comp_ok and lat_ok),
        )

    all_reviewed = all(item["reviewed"] for item in newly_failing_runs)
    adopt = bool(all(res.all_gates_passed for res in family_results.values()) and all_reviewed)
    return Stage2GateReport(
        baseline=baseline,
        candidate=candidate,
        seeds=seeds,
        families=family_results,
        newly_failing_runs=newly_failing_runs,
        all_new_failures_reviewed=all_reviewed,
        adopt_candidate=adopt,
        decision="adopt_candidate" if adopt else "keep_b1",
    )


@dataclass(frozen=True)
class M0DecisionReport:
    hypothesis_a_holds_by_family: dict[str, bool]
    enlarge_footprint_families: tuple[str, ...]
    b1_escape_within_3_cycles_fraction: float
    hypothesis_b_holds: bool  # True -> B1 lacks escapes (<95%), proceed with L1
    l1_contact_avoidable_scenes: int
    hypothesis_c_holds: bool  # True -> L1 contacts >= 5 avoidable dev scenes, pursue L2
    dev_latency_p99_ms: float
    hypothesis_d_holds: bool  # True -> p99 <= 50 ms at current K
    recommended_samples: int
    next_action: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_m0(
    dev_runs: list[dict],
    scene_labels: dict[str, str],
    *,
    hyp_a_json_path: str | Path = DEFAULT_HYP_A_JSON,
    dev_cv_p95_1s_by_family: dict[str, float] | None = None,
    current_samples: int = 512,
) -> M0DecisionReport:
    """Evaluate Hypotheses A-D at milestone M0 on dev scenes + real trajectories."""
    hyp_a_data = json.loads(Path(hyp_a_json_path).read_text(encoding="utf-8"))
    a_holds: dict[str, bool] = {}
    for fam in FAMILIES:
        real_p95 = float(hyp_a_data[fam]["euclid_1s"]["p95"])
        dev_p95 = float((dev_cv_p95_1s_by_family or {}).get(fam, 0.0))
        a_holds[fam] = max(real_p95, dev_p95) <= 0.5
    enlarge_fams = tuple(f for f in FAMILIES if not a_holds[f])

    avoidable_sids = sorted(sid for sid, lbl in scene_labels.items() if lbl == "verified_avoidable")
    b1_rows_by_scene: dict[str, list[dict]] = {sid: [] for sid in avoidable_sids}
    l1_rows_by_scene: dict[str, list[dict]] = {sid: [] for sid in avoidable_sids}
    all_latencies: list[float] = []

    for r in dev_runs:
        all_latencies.extend(float(x) for x in r.get("cycle_latencies_ms", ()))
        sid = r["scene_id"]
        if sid not in b1_rows_by_scene:
            continue
        if r["controller"] == "b1":
            b1_rows_by_scene[sid].append(r)
        elif r["controller"] == "l1":
            l1_rows_by_scene[sid].append(r)

    # Hypothesis B: B1 reaches a verified escape within 3 cycles of t_r on >= 95% of avoidable dev scenes -> drop L1
    if avoidable_sids:
        b1_escaped_scenes = sum(
            1 for sid in avoidable_sids
            if b1_rows_by_scene[sid] and all(bool(r.get("escaped_within_3_cycles", False)) for r in b1_rows_by_scene[sid])
        )
        b1_frac = b1_escaped_scenes / len(avoidable_sids)
    else:
        b1_frac = 0.0
    hyp_b_holds = b1_frac < 0.95

    # Hypothesis C: L1 makes contact on >= 5 verified-avoidable dev scenes -> pursue L2
    l1_contact_scenes = sum(
        1 for sid in avoidable_sids
        if any(bool(r.get("contact", False)) for r in l1_rows_by_scene[sid])
    )
    hyp_c_holds = hyp_b_holds and (l1_contact_scenes >= 5)

    # Hypothesis D: 50 ms holds with CARLA I/O
    p99_ms = float(np.percentile(all_latencies, 99)) if all_latencies else 0.0
    hyp_d_holds = p99_ms <= 50.0
    if hyp_d_holds or p99_ms <= 0:
        rec_samples = int(current_samples)
    else:
        scale = min(0.9, 45.0 / p99_ms)
        rec_samples = max(64, int((current_samples * scale) // 32) * 32)

    if not hyp_b_holds:
        action = "drop_l1_keep_b1"
    elif hyp_c_holds:
        action = "freeze_l1_and_pursue_l2_stage3"
    else:
        action = "freeze_l1_drop_l2_proceed_stage4"

    return M0DecisionReport(
        hypothesis_a_holds_by_family=a_holds,
        enlarge_footprint_families=enlarge_fams,
        b1_escape_within_3_cycles_fraction=b1_frac,
        hypothesis_b_holds=hyp_b_holds,
        l1_contact_avoidable_scenes=l1_contact_scenes,
        hypothesis_c_holds=hyp_c_holds,
        dev_latency_p99_ms=p99_ms,
        hypothesis_d_holds=hyp_d_holds,
        recommended_samples=rec_samples,
        next_action=action,
    )
