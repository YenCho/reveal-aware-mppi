"""Construct the preserved B1 CPU planner for the CARLA control loop.

The ``local`` plant setting in b1_cpu.yaml describes the preserved CPU model
contract. The CARLA runner owns the actual vehicle and simulation clock; it
does not execute the reference local-plant episode runner. No learning assets
or proposal network are needed by B1.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from time import monotonic


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "src"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from highway_mppi.anytime import (
    AnytimeFourModeMPPI, DEFAULT_UPDATED_MEAN_RANKING, UPDATED_MEAN_RANKINGS,
)
from highway_mppi.budget import WorkBudget
from highway_mppi.config import DevelopmentConfig, load_config


DEFAULT_B1_CONFIG = PROJECT / "configs" / "b1_cpu.yaml"
B1_CONDITIONS = ("CPU50", "K64", "K128")


def install_carla_validation(planner, *, carla_recovery):
    """Apply the same response proof while keeping the profile's road geometry."""
    from scripts.b1.validation import CarlaReferenceValidator, CarlaValidator
    config = planner.config
    validator = CarlaValidator if carla_recovery else CarlaReferenceValidator
    planner.validator = validator(planner.model, config.timing, config.validation,
                                  braking_response=config.carla_braking_response)


def load_b1_config(
    path: str | Path | None = None,
    *,
    seed: int = 101,
    cpu_kernel: str = "cpp",
) -> DevelopmentConfig:
    """Load original model/cost settings with explicit seed/kernel overrides."""
    config = load_config(DEFAULT_B1_CONFIG if path is None else path)
    return replace(
        config,
        runtime=replace(config.runtime, seed=seed, cpu_kernel=cpu_kernel),
    )


def resolve_planner_condition(config, condition):
    fixed_k = {"K64": 64, "K128": 128}.get(condition)
    return replace(config, planner=replace(config.planner, samples=fixed_k or config.planner.samples,
                                           iterations=1, deadline_s=None))


def make_b1_planner(
    config: DevelopmentConfig | None = None,
    *,
    condition: str = "CPU50",
    clock=monotonic,
    carla_recovery: bool = False,
    carla_validation: bool = False,
) -> AnytimeFourModeMPPI:
    """Use exactly the B1 options from the reference make_cpu_v1_planner.

    CPU50 admits work against a measured 50 ms budget. K64 and K128 execute
    fixed proposal counts, which do not imply completion within 50 ms. The
    runner must enforce its publication deadline separately, call begin_cycle
    before planning, and report the input actually applied through
    notify_applied. These requirements also cover substituted brake commands.
    """
    if condition not in B1_CONDITIONS:
        raise ValueError(f"condition must be one of {', '.join(B1_CONDITIONS)}")
    config = load_b1_config() if config is None else config
    if config.runtime.device != "cpu" or config.runtime.plant != "local":
        raise ValueError("B1 requires the preserved local CPU model configuration")
    fixed_k = {"K64": 64, "K128": 128}.get(condition)
    config = resolve_planner_condition(config, condition)
    budget = (
        WorkBudget(seconds=0.05, reserved_stop_validations=1)
        if fixed_k is None
        else None
    )
    options = {
        "clock": clock,
        "strategy": "chunked",
        "chunk_size": 32,
        "strong_brake_seeds": True,
        "work_budget": budget,
        "max_final_validations": 4,
        "reserved_stop_validations": 1,
        "host_stage_clock": "planner",
        "inclusive_deadline": True,
    }
    if fixed_k is not None:
        options.update(admission_mode="fixed_rollouts", executed_rollout_limit=fixed_k)
    planner_type = AnytimeFourModeMPPI
    if carla_recovery:
        from scripts.b1.recovery import CarlaB1Planner
        planner_type = CarlaB1Planner
    planner = planner_type(config, **options)
    if carla_recovery or carla_validation:
        install_carla_validation(planner, carla_recovery=carla_recovery)
    planner.cpu_v1_condition = condition
    planner.execution_history.explicit_feedback = True
    return planner
