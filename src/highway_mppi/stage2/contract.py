"""Committed Stage 2 planner contract, Lincoln MKZ calibration, and Hypothesis A margins.

Implements the exact interface, priority order, failure ownership, and per-step
footprint enlargement specified in ``design_doc/v1_submit/main.tex``:
- Controllers: ``b0`` (GaussianMPPI), ``b1`` (AnytimeFourModeMPPI), ``l1`` (RevealAwareMPPI),
  plus ``l2`` for Stage 3 if Hypothesis C holds at M0.
- Statuses: ``OK``, ``VERIFIED_STOP``, ``INFEASIBLE``.
- Priorities: weighted plan -> lowest-cost valid sample (tie-broken by lower sample index)
  -> certified braking-to-rest plan (``VERIFIED_STOP``) -> ``INFEASIBLE`` (no plan returned;
  reason logged; harness applies full braking with zero steering rate and discards late commands).
- Hypothesis A: when a family's 1 s p95 CV prediction error exceeds 0.5 m, moving obstacle
  footprints are enlarged at each prediction step by the measured error curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np

from scripts.b1.planner import B1_CONDITIONS, make_b1_planner, resolve_planner_condition
from scripts.b1.validation import CarlaReferenceValidator, CarlaValidator
from scripts.l1.planner import DEFAULT_L1_CONFIG, make_l1_planner

from highway_mppi.budget import WorkBudget, WorkBudgetExceeded
from highway_mppi.config import DevelopmentConfig, load_config
from highway_mppi.dynamics import BicycleModel
from highway_mppi.planner import GaussianMPPI
from highway_mppi.modes import active_modes
from highway_mppi.reveal import MODES, RevealConfig, load_reveal_config
from highway_mppi.types import Observation, Obstacle, PlannerOutput, PlannerStatus, StrEnum


PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_STAGE2_CONFIG = PROJECT / "configs" / "stage2_lincoln_cpu.yaml"
DEFAULT_STAGE2_VEHICLE = PROJECT / "configs" / "stage2_vehicle_lincoln.json"
DEFAULT_HYP_A_JSON = PROJECT / "experiments" / "realdata" / "results" / "hyp_a.json"
STAGE2_CONTROLLERS = ("b0", "b1", "l1", "l2")
DEADLINE_S = 0.05


class Stage2Status(StrEnum):
    OK = "OK"
    VERIFIED_STOP = "VERIFIED_STOP"
    INFEASIBLE = "INFEASIBLE"


@dataclass(frozen=True)
class Stage2Obstacle(Obstacle):
    """Obstacle tracking cumulative prediction horizon offset for Hypothesis A enlargement."""

    time_offset_s: float = 0.0

    def at_offset(self, seconds: float) -> "Stage2Obstacle":
        return replace(
            self,
            x=self.x + self.vx * seconds,
            y=self.y + self.vy * seconds,
            time_offset_s=self.time_offset_s + float(seconds),
        )


@dataclass(frozen=True)
class PredictionMarginSchedule:
    """Per-step obstacle footprint radial enlargement [m] when Hypothesis A fails."""

    family: str
    p95_1s_m: float
    threshold_m: float
    hypothesis_a_holds: bool
    step_times_s: tuple[float, ...]
    step_margins_m: tuple[float, ...]
    moving_speed_floor_mps: float = 0.1

    def __post_init__(self) -> None:
        if len(self.step_times_s) != len(self.step_margins_m):
            raise ValueError("step_times_s and step_margins_m must have matching length")
        if any(t <= 0 or not math.isfinite(t) for t in self.step_times_s):
            raise ValueError("step_times_s must be finite and positive")
        if any(m < 0 or not math.isfinite(m) for m in self.step_margins_m):
            raise ValueError("step_margins_m must be finite and nonnegative")

    @property
    def active(self) -> bool:
        return not self.hypothesis_a_holds and len(self.step_times_s) > 0

    def margin_at(self, seconds: float | np.ndarray):
        """Return radial footprint enlargement [m] at look-ahead ``seconds``."""
        arr = np.asarray(seconds, dtype=float)
        if not self.active:
            out = np.zeros_like(arr, dtype=float)
            return float(out) if arr.ndim == 0 else out
        ts = np.r_[0.0, np.asarray(self.step_times_s, dtype=float)]
        ms = np.r_[0.0, np.asarray(self.step_margins_m, dtype=float)]
        # Clamp beyond the 2.5 s planner horizon so braking-to-rest holds remain bounded.
        clamped = np.clip(arr, 0.0, ts[-1])
        out = np.interp(clamped, ts, ms)
        return float(out) if arr.ndim == 0 else out


def load_hyp_a_margin_schedule(
    family: str,
    path: str | Path = DEFAULT_HYP_A_JSON,
    *,
    force_enable: bool | None = None,
) -> PredictionMarginSchedule:
    """Load the pre-registered Hypothesis A schedule for ``family`` ('H1', 'H2a', 'H2b')."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if family not in data:
        raise ValueError(f"Family {family!r} not found in {path}")
    entry = data[family]
    p95_1s = float(entry["euclid_1s"]["p95"])
    thresh = float(entry["decision"]["threshold_m"])
    holds = bool(entry["decision"]["hypothesis_A_holds"])
    if force_enable is True:
        holds = False
    elif force_enable is False:
        holds = True
    step_map = entry["p95_euclid_per_planner_step"]
    items = sorted((float(k), float(v)) for k, v in step_map.items())
    return PredictionMarginSchedule(
        family=family,
        p95_1s_m=p95_1s,
        threshold_m=thresh,
        hypothesis_a_holds=holds,
        step_times_s=tuple(k for k, _ in items),
        step_margins_m=tuple(v for _, v in items),
    )


def enlarge_observation_obstacles(observation: Observation) -> Observation:
    """Upgrade obstacles to ``Stage2Obstacle`` so ``at_offset`` preserves look-ahead time."""
    converted = tuple(
        obs if isinstance(obs, Stage2Obstacle) else Stage2Obstacle(
            x=obs.x, y=obs.y, length=obs.length, width=obs.width,
            yaw=obs.yaw, vx=obs.vx, vy=obs.vy, actor_id=obs.actor_id, time_offset_s=0.0,
        )
        for obs in observation.obstacles
    )
    return replace(observation, obstacles=converted)


class _MarginGeometryMixin:
    """Vectorized swept-SAT obstacle check with optional Hypothesis A per-step enlargement."""

    margin_schedule: PredictionMarginSchedule | None = None

    def _geometry_impl(self, states, road, obstacles, dt):
        if self.margin_schedule is None or not self.margin_schedule.active or not obstacles:
            return super()._geometry_impl(states, road, obstacles, dt)

        first = states[:, :-1] if states.shape[1] > 1 else states
        last = states[:, 1:] if states.shape[1] > 1 else states
        center = (first[..., :2] + last[..., :2]) / 2.0
        travel = (last[..., :2] - first[..., :2]) / 2.0
        yaw = (first[..., 2] + last[..., 2]) / 2.0
        delta_yaw = last[..., 2] - first[..., 2]
        half_length = self.vehicle.length_m / 2.0
        half_width = self.vehicle.width_m / 2.0
        radius = np.hypot(half_length, half_width)
        rotation = radius * np.minimum(np.abs(delta_yaw) / 2.0, 2.0)
        forward = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
        left = np.stack((-np.sin(yaw), np.cos(yaw)), axis=-1)

        extent_y = (
            half_length * np.abs(forward[..., 1])
            + half_width * np.abs(left[..., 1])
            + np.abs(travel[..., 1])
            + rotation
        )
        if road.boundaries:
            extent_x = (
                half_length * np.abs(forward[..., 0])
                + half_width * np.abs(left[..., 0])
                + np.abs(travel[..., 0])
                + rotation
            )
            lower, upper = self.swept_road_bounds(center[..., 0], extent_x, road)
        else:
            lower, upper = road.y_min, road.y_max
        road_departure = np.any(
            (center[..., 1] - extent_y < lower + self.config.road_margin_m)
            | (center[..., 1] + extent_y > upper - self.config.road_margin_m),
            axis=1,
        )

        half_interval = dt / 2.0 if states.shape[1] > 1 else 0.0
        base_elapsed = np.arange(center.shape[1], dtype=float) * dt + half_interval
        collision = np.zeros(states.shape[0], dtype=bool)
        sched = self.margin_schedule

        for obstacle in obstacles:
            values = [obstacle.x, obstacle.y, obstacle.length, obstacle.width, obstacle.yaw]
            if not np.isfinite(values).all() or min(obstacle.length, obstacle.width) <= 0:
                raise ValueError("obstacle geometry must be finite with positive dimensions")
            obs_forward = np.array([np.cos(obstacle.yaw), np.sin(obstacle.yaw)])
            obs_left = np.array([-np.sin(obstacle.yaw), np.cos(obstacle.yaw)])
            difference = center - np.array([obstacle.x, obstacle.y])
            relative_travel = travel
            speed = math.hypot(obstacle.vx, obstacle.vy)
            if obstacle.vx != 0.0 or obstacle.vy != 0.0:
                velocity = np.array([obstacle.vx, obstacle.vy])
                difference = difference - base_elapsed[None, :, None] * velocity
                relative_travel = travel - half_interval * velocity

            t0 = getattr(obstacle, "time_offset_s", 0.0)
            if speed >= sched.moving_speed_floor_mps:
                step_margin = sched.margin_at(t0 + base_elapsed)[None, :]
            else:
                step_margin = 0.0

            overlaps = np.ones(center.shape[:-1], dtype=bool)
            for axis in (forward, left, obs_forward, obs_left):
                ego_extent = half_length * np.abs(
                    np.sum(forward * axis, axis=-1)
                ) + half_width * np.abs(np.sum(left * axis, axis=-1))
                obs_extent = (obstacle.length / 2.0 + step_margin) * np.abs(
                    np.sum(obs_forward * axis, axis=-1)
                ) + (obstacle.width / 2.0 + step_margin) * np.abs(
                    np.sum(obs_left * axis, axis=-1)
                )
                separation = np.abs(np.sum(difference * axis, axis=-1))
                swept_extent = np.abs(np.sum(relative_travel * axis, axis=-1)) + rotation
                overlaps &= separation <= (
                    ego_extent + obs_extent + swept_extent + self.config.collision_margin_m
                )
            collision |= np.any(overlaps, axis=1)
        return collision, road_departure


class _Stage2SlowRoadValidator(_MarginGeometryMixin, CarlaReferenceValidator._slow_validator_type):
    pass


class Stage2CarlaValidator(_MarginGeometryMixin, CarlaValidator):
    """CARLA validator with Lincoln MKZ braking response + Hypothesis A step margins."""

    def __init__(self, model, timing, validation, *, braking_response=None, margin_schedule=None):
        super().__init__(model, timing, validation, braking_response=braking_response)
        self.margin_schedule = margin_schedule
        weak_limit = max(self.vehicle.ax_min_m_s2, -self.response.deceleration_m_s2)
        weak_vehicle = replace(self.vehicle, ax_min_m_s2=weak_limit)
        weak_model = BicycleModel(weak_vehicle, cpu_kernel=model.kernel_name)
        self._slow = _Stage2SlowRoadValidator(weak_model, timing, validation)
        self._slow.margin_schedule = margin_schedule


def stage2_vehicle_profile(path: str | Path = DEFAULT_STAGE2_VEHICLE, braking_profile: str | None = None) -> dict:
    definition = json.loads(Path(path).read_text(encoding="utf-8"))
    if definition["blueprint"] != "vehicle.lincoln.mkz_2020":
        raise ValueError(f"Stage 2 requires vehicle.lincoln.mkz_2020 in {path}")
    profiles = {"measured_envelope": definition["braking_response"], **definition.get("alternative_braking_profiles", {})}
    if braking_profile is not None:
        if braking_profile not in profiles:
            raise ValueError(f"Unknown Stage 2 braking profile: {braking_profile!r}")
        definition["braking_profile"] = braking_profile
        definition["braking_response"] = profiles[braking_profile]
    else:
        definition["braking_profile"] = "measured_envelope"
    return definition


def apply_stage2_vehicle(
    config: DevelopmentConfig,
    *,
    vehicle_path: str | Path = DEFAULT_STAGE2_VEHICLE,
    braking_profile: str | None = None,
) -> DevelopmentConfig:
    profile = stage2_vehicle_profile(vehicle_path, braking_profile=braking_profile)
    half_wb = profile["wheelbase_m"] / 2.0
    br = profile["braking_response"]
    return replace(
        config,
        vehicle=replace(
            config.vehicle,
            mass_kg=float(profile["mass_kg"]),
            lf_m=half_wb,
            lr_m=half_wb,
            length_m=float(profile["footprint_m"]["length_m"]),
            width_m=float(profile["footprint_m"]["width_m"]),
            ax_min_m_s2=-float(profile["actuation"]["brake_acceleration_m_s2"]),
        ),
        carla_mapping=replace(
            config.carla_mapping,
            blueprint=profile["blueprint"],
            brake_ax_full_m_s2=float(profile["actuation"]["brake_acceleration_m_s2"]),
            max_steer_rad=float(profile["front_max_steer_rad"]),
        ),
        carla_braking_response=replace(
            config.carla_braking_response,
            delay_s=float(br["delay_s"]),
            deceleration_m_s2=float(br["deceleration_m_s2"]),
        ),
    )


def load_stage2_config(
    path: str | Path | None = None,
    *,
    seed: int = 101,
    cpu_kernel: str = "cpp",
    braking_profile: str | None = None,
) -> DevelopmentConfig:
    cfg = load_config(DEFAULT_STAGE2_CONFIG if path is None else path)
    cfg = replace(cfg, runtime=replace(cfg.runtime, seed=seed, cpu_kernel=cpu_kernel))
    if braking_profile is not None:
        cfg = apply_stage2_vehicle(cfg, braking_profile=braking_profile)
    return cfg


@dataclass(frozen=True)
class Stage2Decision:
    """Committed v1_submit controller output + harness emergency action on INFEASIBLE."""

    controller: str
    status: Stage2Status
    command: np.ndarray | None
    harness_command: np.ndarray
    infeasible_reason: str | None
    selected_source: str
    selected_sample_index: int | None
    compute_time_s: float
    deadline_missed: bool
    planner_output: PlannerOutput | None
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        hc = np.asarray(self.harness_command, dtype=float)
        if hc.shape != (2,) or not np.isfinite(hc).all():
            raise ValueError("harness_command must be a finite (2,) array")
        if self.status == Stage2Status.INFEASIBLE:
            if self.command is not None:
                raise ValueError("INFEASIBLE must not return a planner command")
            if not self.infeasible_reason:
                raise ValueError("INFEASIBLE must record a nonempty reason")
            if abs(float(hc[1])) > 1e-12:
                raise ValueError("Harness emergency brake at INFEASIBLE must have zero steering rate")
        else:
            if self.command is None:
                raise ValueError(f"{self.status} requires a finite planner command")
            cmd = np.asarray(self.command, dtype=float)
            if cmd.shape != (2,) or not np.isfinite(cmd).all():
                raise ValueError(f"{self.status} command must be a finite (2,) array")
            if self.infeasible_reason is not None:
                raise ValueError(f"{self.status} must not carry an infeasible_reason")


def _harness_emergency_brake(vehicle) -> np.ndarray:
    """At the deadline or on INFEASIBLE: full braking with zero steering rate."""
    return np.array([float(vehicle.ax_min_m_s2), 0.0], dtype=float)


class Stage2B0Controller:
    """Single-Gaussian MPPI (B0) sharing Stage 2 model, costs, validator, and 50 ms contract."""

    controller_name = "b0"

    def __init__(
        self,
        config: DevelopmentConfig,
        *,
        condition: str = "CPU50",
        clock=monotonic,
        margin_schedule: PredictionMarginSchedule | None = None,
    ) -> None:
        if condition not in B1_CONDITIONS:
            raise ValueError(f"condition must be one of {B1_CONDITIONS}")
        self.condition = condition
        self.clock = clock
        self.config = resolve_planner_condition(config, condition)
        self.planner = GaussianMPPI(self.config, clock=clock)
        self.validator = Stage2CarlaValidator(
            self.planner.model,
            self.config.timing,
            self.config.validation,
            braking_response=self.config.carla_braking_response,
            margin_schedule=margin_schedule,
        )
        self.planner.validator = self.validator
        self.work_budget = (
            WorkBudget(seconds=DEADLINE_S, reserved_stop_validations=1)
            if condition == "CPU50"
            else None
        )
        self._cycle_started_at: float | None = None

    def begin_cycle(self, started_at: float | None = None, deadline_s: float | None = DEADLINE_S) -> float:
        now = float(self.clock() if started_at is None else started_at)
        self._cycle_started_at = now
        if self.work_budget is not None:
            self.work_budget.begin(now, self.clock)
        return now

    def notify_applied(self, command, start_time_s: float, duration_s: float) -> None:
        cmd = np.asarray(command, dtype=float)
        self.planner.previous_control = cmd.copy()
        self.validator.notify_applied(cmd, start_time_s, duration_s)

    def notify_discarded(self, reason: str, sim_time_s: float) -> None:
        self.planner.nominal[:] = 0.0

    def plan_step(self, observation: Observation, *, deadline_s: float | None = DEADLINE_S) -> Stage2Decision:
        started = self._cycle_started_at if self._cycle_started_at is not None else self.begin_cycle(deadline_s=deadline_s)
        self._cycle_started_at = None
        obs = enlarge_observation_obstacles(observation)
        cfg = self.config
        p = cfg.planner
        emergency = _harness_emergency_brake(cfg.vehicle)
        active_deadline = deadline_s if self.condition == "CPU50" else None

        def elapsed() -> float:
            return float(self.clock() - started)

        def is_late() -> bool:
            return active_deadline is not None and elapsed() > active_deadline

        if np.asarray(obs.state).shape != (7,) or not np.isfinite(obs.state).all():
            return Stage2Decision(
                controller="b0",
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=emergency,
                infeasible_reason="numerical_error_nonfinite_observation",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=elapsed(),
                deadline_missed=False,
                planner_output=None,
                diagnostics={"reason": "numerical_error_nonfinite_observation"},
            )

        mean = self.planner.nominal.copy()
        if self.planner.calls:
            mean[:-1] = mean[1:]
            mean[-1] = 0.0
        self.planner.calls += 1

        try:
            batch = self.planner.evaluate_chunked(
                obs,
                mean,
                None,
                self.planner.previous_control,
                work_budget=self.work_budget,
                chunk_size=32,
            )
        except WorkBudgetExceeded:
            batch = None

        if is_late():
            self.planner.nominal[:] = 0.0
            return Stage2Decision(
                controller="b0",
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=emergency,
                infeasible_reason="deadline_missed",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=elapsed(),
                deadline_missed=True,
                planner_output=None,
                diagnostics={"reason": "deadline_missed"},
            )

        diag: dict = {
            "controller": "b0",
            "condition": self.condition,
            "rollouts_executed": 0 if batch is None else int(batch["rollouts_executed"]),
            "valid_sample_count": 0 if batch is None else int(batch["valid"].sum()),
            "numerical_failure": False if batch is None else bool(batch["numerical_failure"]),
        }

        if batch is not None and batch["numerical_failure"] and batch["rollouts_executed"] == 0:
            self.planner.nominal[:] = 0.0
            return Stage2Decision(
                controller="b0",
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=emergency,
                infeasible_reason="numerical_error_rollout",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=elapsed(),
                deadline_missed=False,
                planner_output=None,
                diagnostics=diag,
            )

        # Priority 1: MPPI weighted plan if it passes dense checks;
        # Priority 2: lowest-cost sample that passes dense checks (ties -> lower sample index).
        if batch is not None and batch["valid"].any():
            valid_mask = np.asarray(batch["valid"], dtype=bool)
            raw = batch["raw"]
            costs = batch["costs"]
            sample_indices = batch["sample_indices"]
            updated_mean = batch["updated_mean"]

            # 1) Weighted plan
            if self.work_budget is None or self.work_budget.permit_validation("new"):
                t_val = self.clock()
                bounded_mean = self.planner.bounded_sequence(updated_mean)
                checked_mean = self.validator.validate_plan(obs.state, bounded_mean, obs.road, obs.obstacles)
                if self.work_budget is not None:
                    self.work_budget.after_validation("new", self.clock() - t_val)
                if is_late():
                    self.planner.nominal[:] = 0.0
                    return Stage2Decision(
                        controller="b0",
                        status=Stage2Status.INFEASIBLE,
                        command=None,
                        harness_command=emergency,
                        infeasible_reason="deadline_missed",
                        selected_source="harness_emergency_brake",
                        selected_sample_index=None,
                        compute_time_s=elapsed(),
                        deadline_missed=True,
                        planner_output=None,
                        diagnostics=diag,
                    )
                if checked_mean.valid:
                    self.planner.nominal = updated_mean.copy()
                    cmd = bounded_mean[0].copy()
                    self.planner.previous_control = cmd.copy()
                    return Stage2Decision(
                        controller="b0",
                        status=Stage2Status.OK,
                        command=cmd,
                        harness_command=cmd,
                        infeasible_reason=None,
                        selected_source="weighted_plan",
                        selected_sample_index=None,
                        compute_time_s=elapsed(),
                        deadline_missed=False,
                        planner_output=None,
                        diagnostics={**diag, "selected_source": "weighted_plan"},
                    )

            # 2) Lowest-cost valid sample; ties broken by lower original sample index
            valid_positions = np.flatnonzero(valid_mask)
            # Sort by original sample_indices first, then stable-sort by cost so equal costs pick lower sample index
            by_sample_id = valid_positions[np.argsort(sample_indices[valid_positions], kind="stable")]
            ordered_positions = by_sample_id[np.argsort(costs[by_sample_id], kind="stable")]
            for pos in ordered_positions[: max(1, p.final_candidates - 1)]:
                if self.work_budget is not None and not self.work_budget.permit_validation("new"):
                    break
                t_val = self.clock()
                cand_raw = raw[pos]
                bounded = self.planner.bounded_sequence(cand_raw)
                checked = self.validator.validate_plan(obs.state, bounded, obs.road, obs.obstacles)
                if self.work_budget is not None:
                    self.work_budget.after_validation("new", self.clock() - t_val)
                if is_late():
                    self.planner.nominal[:] = 0.0
                    return Stage2Decision(
                        controller="b0",
                        status=Stage2Status.INFEASIBLE,
                        command=None,
                        harness_command=emergency,
                        infeasible_reason="deadline_missed",
                        selected_source="harness_emergency_brake",
                        selected_sample_index=None,
                        compute_time_s=elapsed(),
                        deadline_missed=True,
                        planner_output=None,
                        diagnostics=diag,
                    )
                if checked.valid:
                    orig_idx = int(sample_indices[pos])
                    self.planner.nominal = cand_raw.copy()
                    cmd = bounded[0].copy()
                    self.planner.previous_control = cmd.copy()
                    return Stage2Decision(
                        controller="b0",
                        status=Stage2Status.OK,
                        command=cmd,
                        harness_command=cmd,
                        infeasible_reason=None,
                        selected_source="lowest_cost_sample",
                        selected_sample_index=orig_idx,
                        compute_time_s=elapsed(),
                        deadline_missed=False,
                        planner_output=None,
                        diagnostics={**diag, "selected_source": "lowest_cost_sample", "selected_sample_index": orig_idx},
                    )

        # Priority 3: Certified braking-to-rest plan (straight-line, then route-following on curves)
        permitted_stop = True if self.work_budget is None else self.work_budget.permit_validation("fallback")
        stop_verified = False
        brake_cmd = self.validator.brake_control(obs.state)
        if permitted_stop:
            t_val = self.clock()
            braking = self.validator.braking_continuation(obs.state, obs.road, obs.obstacles)
            if not (braking.valid and braking.stopped) and obs.route is not None and not is_late():
                dl = (started + active_deadline) if active_deadline is not None else None
                braking = self.validator.route_braking_continuation(obs, deadline_at_s=dl, clock=self.clock)
                if braking.valid and braking.stopped and len(braking.controls):
                    brake_cmd = np.asarray(braking.controls[0], dtype=float).copy()
            if self.work_budget is not None:
                self.work_budget.after_validation("fallback", self.clock() - t_val)
            stop_verified = bool(braking.valid and braking.stopped)

        if is_late():
            self.planner.nominal[:] = 0.0
            return Stage2Decision(
                controller="b0",
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=emergency,
                infeasible_reason="deadline_missed",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=elapsed(),
                deadline_missed=True,
                planner_output=None,
                diagnostics=diag,
            )

        self.planner.nominal[:] = 0.0
        if stop_verified:
            self.planner.previous_control = brake_cmd.copy()
            return Stage2Decision(
                controller="b0",
                status=Stage2Status.VERIFIED_STOP,
                command=brake_cmd,
                harness_command=brake_cmd,
                infeasible_reason=None,
                selected_source="certified_braking",
                selected_sample_index=None,
                compute_time_s=elapsed(),
                deadline_missed=False,
                planner_output=None,
                diagnostics={**diag, "selected_source": "certified_braking"},
            )

        reason = "no_verified_candidate" if permitted_stop else "validation_budget_exhausted"
        return Stage2Decision(
            controller="b0",
            status=Stage2Status.INFEASIBLE,
            command=None,
            harness_command=emergency,
            infeasible_reason=reason,
            selected_source="harness_emergency_brake",
            selected_sample_index=None,
            compute_time_s=elapsed(),
            deadline_missed=False,
            planner_output=None,
            diagnostics={**diag, "reason": reason},
        )


class Stage2ModeController:
    """Adapter around B1 / L1 / L2 enforcing the committed v1_submit Stage 2 interface."""

    def __init__(
        self,
        controller: str,
        config: DevelopmentConfig,
        *,
        condition: str = "CPU50",
        clock=monotonic,
        carla_recovery: bool = True,
        l1_config: RevealConfig | str | Path | None = None,
        l2_checkpoint: str | Path | None = None,
        margin_schedule: PredictionMarginSchedule | None = None,
    ) -> None:
        if controller not in ("b1", "l1", "l2"):
            raise ValueError(f"Unsupported mode controller: {controller!r}")
        self.controller_name = controller
        self.condition = condition
        self.clock = clock
        self.config = resolve_planner_condition(config, condition)

        if controller == "b1":
            self.planner = make_b1_planner(
                self.config, condition=condition, clock=clock,
                carla_recovery=carla_recovery, carla_validation=True,
            )
        elif controller == "l1":
            self.planner = make_l1_planner(
                self.config, condition=condition, clock=clock,
                carla_recovery=carla_recovery, carla_validation=True, l1_config=l1_config,
            )
        else:
            from scripts.l2.planner import make_l2_planner
            if l2_checkpoint is None:
                raise ValueError("l2 requires an explicit l2_checkpoint")
            self.planner = make_l2_planner(
                self.config, condition=condition, clock=clock,
                carla_recovery=carla_recovery, carla_validation=True, l2_checkpoint=l2_checkpoint,
            )

        if carla_recovery and hasattr(self.planner, "h1_curve_stop"):
            self.planner.h1_curve_stop = True
            self.planner.h1_curve_keep = True

        self.validator = Stage2CarlaValidator(
            self.planner.model,
            self.config.timing,
            self.config.validation,
            braking_response=self.config.carla_braking_response,
            margin_schedule=margin_schedule,
        )
        self.planner.validator = self.validator
        self._cycle_started_at: float | None = None

    def begin_cycle(self, started_at: float | None = None, deadline_s: float | None = DEADLINE_S) -> float:
        now = float(self.clock() if started_at is None else started_at)
        self._cycle_started_at = now
        active_deadline = (now + deadline_s) if (self.condition == "CPU50" and deadline_s is not None) else None
        self.planner.begin_cycle(started_at_s=now, deadline_at_s=active_deadline)
        return now

    def notify_applied(self, command, start_time_s: float, duration_s: float, output: PlannerOutput | None = None) -> None:
        cmd = np.asarray(command, dtype=float)
        self.planner.notify_applied(cmd, start_time_s, duration_s, output=output)

    def notify_discarded(self, output: PlannerOutput | None, reason: str, sim_time_s: float) -> None:
        if output is not None:
            self.planner.notify_discarded(output, reason, sim_time_s)

    def plan_step(self, observation: Observation, *, deadline_s: float | None = DEADLINE_S) -> Stage2Decision:
        started = self._cycle_started_at if self._cycle_started_at is not None else self.begin_cycle(deadline_s=deadline_s)
        self._cycle_started_at = None
        obs = enlarge_observation_obstacles(observation)
        emergency = _harness_emergency_brake(self.config.vehicle)
        active_deadline = deadline_s if self.condition == "CPU50" else None

        output = self.planner.plan(obs)
        total_elapsed = float(self.clock() - started)
        late = bool(
            output.status == PlannerStatus.DEADLINE_EXCEEDED
            or (active_deadline is not None and total_elapsed > active_deadline)
        )

        # Verify L1 quota invariants whenever L1 executes
        quota_check = None
        if self.controller_name == "l1" and "l1" in output.diagnostics:
            l1_diag = output.diagnostics["l1"]
            alloc = l1_diag.get("quotas")
            if alloc is not None:
                n_min = int(self.planner.reveal_config.min_mode_samples)
                quotas = [int(alloc[m]) for m in MODES]
                active_flags = [bool(x) for x in active_modes(obs, self.config)]
                sum_ok = sum(quotas) == int(self.config.planner.samples)
                floor_ok = all(q >= n_min for q, act in zip(quotas, active_flags) if act)
                quota_check = {
                    "quotas": dict(zip(MODES, quotas)),
                    "active": dict(zip(MODES, active_flags)),
                    "budget_samples": int(self.config.planner.samples),
                    "n_min": n_min,
                    "sum_equals_budget": sum_ok,
                    "active_above_floor": floor_ok,
                }
                if not (sum_ok and floor_ok):
                    raise AssertionError(f"L1 quota invariant violated: {quota_check}")

        diag = dict(output.diagnostics)
        if quota_check is not None:
            diag["stage2_l1_quota_check"] = quota_check

        if late:
            self.planner.notify_discarded(output, "stage2_deadline_missed", obs.sim_time_s)
            return Stage2Decision(
                controller=self.controller_name,
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=emergency,
                infeasible_reason="deadline_missed",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=total_elapsed,
                deadline_missed=True,
                planner_output=output,
                diagnostics=diag,
            )

        if output.status == PlannerStatus.VALID:
            cmd = np.asarray(output.command, dtype=float)
            if cmd.shape != (2,) or not np.isfinite(cmd).all():
                return Stage2Decision(
                    controller=self.controller_name,
                    status=Stage2Status.INFEASIBLE,
                    command=None,
                    harness_command=emergency,
                    infeasible_reason="numerical_error_nonfinite_command",
                    selected_source="harness_emergency_brake",
                    selected_sample_index=None,
                    compute_time_s=total_elapsed,
                    deadline_missed=False,
                    planner_output=output,
                    diagnostics=diag,
                )
            sel = str(diag.get("selected", "weighted_plan"))
            source = (
                "weighted_plan" if "mean" in sel
                else "retained_plan" if "retained" in sel
                else "lowest_cost_sample"
            )
            return Stage2Decision(
                controller=self.controller_name,
                status=Stage2Status.OK,
                command=cmd,
                harness_command=cmd,
                infeasible_reason=None,
                selected_source=source,
                selected_sample_index=diag.get("selected_proposal_slot"),
                compute_time_s=total_elapsed,
                deadline_missed=False,
                planner_output=output,
                diagnostics=diag,
            )

        if output.status == PlannerStatus.VERIFIED_STOP:
            cmd = np.asarray(output.command, dtype=float)
            return Stage2Decision(
                controller=self.controller_name,
                status=Stage2Status.VERIFIED_STOP,
                command=cmd,
                harness_command=cmd,
                infeasible_reason=None,
                selected_source="certified_braking",
                selected_sample_index=None,
                compute_time_s=total_elapsed,
                deadline_missed=False,
                planner_output=output,
                diagnostics=diag,
            )

        raw_reason = str(diag.get("reason") or output.status.value.lower())
        return Stage2Decision(
            controller=self.controller_name,
            status=Stage2Status.INFEASIBLE,
            command=None,
            harness_command=emergency,
            infeasible_reason=raw_reason,
            selected_source="harness_emergency_brake",
            selected_sample_index=None,
            compute_time_s=total_elapsed,
            deadline_missed=False,
            planner_output=output,
            diagnostics=diag,
        )


def make_stage2_controller(
    controller: str,
    config: DevelopmentConfig | None = None,
    *,
    condition: str = "CPU50",
    seed: int = 101,
    cpu_kernel: str = "cpp",
    clock=monotonic,
    carla_recovery: bool = True,
    family: str | None = None,
    use_hyp_a_margins: bool = True,
    margin_schedule: PredictionMarginSchedule | None = None,
    l1_config: RevealConfig | str | Path | None = None,
    l2_checkpoint: str | Path | None = None,
):
    """Construct B0, B1, L1 (or L2) under the shared Stage 2 Lincoln MKZ configuration."""
    name = controller.lower()
    if name not in STAGE2_CONTROLLERS:
        raise ValueError(f"controller must be one of {STAGE2_CONTROLLERS}, got {controller!r}")
    cfg = load_stage2_config(seed=seed, cpu_kernel=cpu_kernel) if config is None else config
    sched = margin_schedule
    if sched is None and use_hyp_a_margins and family is not None:
        sched = load_hyp_a_margin_schedule(family)
    if name == "b0":
        return Stage2B0Controller(cfg, condition=condition, clock=clock, margin_schedule=sched)
    return Stage2ModeController(
        name,
        cfg,
        condition=condition,
        clock=clock,
        carla_recovery=carla_recovery,
        l1_config=l1_config,
        l2_checkpoint=l2_checkpoint,
        margin_schedule=sched,
    )
