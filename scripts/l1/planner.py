"""Build L1 with the same prediction model and work policy as the B1 factory."""

from pathlib import Path
from time import monotonic

from scripts.b1.planner import install_carla_validation, load_b1_config, make_b1_planner

from highway_mppi.reveal import RevealAwareMPPI, RevealConfig, load_reveal_config
from highway_mppi.types import PlannerStatus


DEFAULT_L1_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "l1.yaml"


def load_l1_config(path=None, *, seed=101, cpu_kernel="cpp"):
    """Shared vehicle, model, cost and budget configuration; no learned assets."""
    return load_b1_config(path, seed=seed, cpu_kernel=cpu_kernel)


def make_l1_planner(config=None, *, condition="CPU50", clock=monotonic,
                    carla_recovery=False, carla_validation=False, l1_config=None):
    settings = (l1_config if isinstance(l1_config, RevealConfig)
                else load_reveal_config(DEFAULT_L1_CONFIG if l1_config is None else l1_config))
    # The B1 factory is the source of truth for common admission options.
    reference = make_b1_planner(config, condition=condition, clock=clock)
    planner_type = RevealAwareMPPI
    if carla_recovery:
        from scripts.b1.recovery import CarlaB1Planner

        class CarlaL1Planner(RevealAwareMPPI, CarlaB1Planner):
            """L1 sampling with the same CARLA seed and validator adaptations."""

            def schedule_direct_proofs(self, proposals, validations_used):
                ordered = super().schedule_direct_proofs(proposals, validations_used)
                if self._carla_closed_section is not None:
                    # Offer the retained braking backup first. At a closed
                    # road the stationary hold can use the next normal proof
                    # slot before optional search; duplicate inputs are free.
                    hold = next(row for row in proposals if row["label"] == "carla_blocked_hold")
                    if all(row is not hold for row in ordered):
                        ordered.append(hold)
                return ordered

            def plan(self, observation):
                output = super().plan(observation)
                if output.status != PlannerStatus.VALID:
                    output.diagnostics["carla_blocked_hold"]["verified_hold_selected"] = False
                return output

        planner_type = CarlaL1Planner
    planner = planner_type(
        reference.config, reveal_config=settings, clock=clock,
        strategy=reference.strategy, chunk_size=reference.chunk_size,
        strong_brake_seeds=reference.strong_brake_seeds, work_budget=reference.work_budget,
        max_final_validations=reference.max_final_validations,
        reserved_stop_validations=reference.reserved_stop_validations,
        executed_rollout_limit=reference.executed_rollout_limit,
        admission_mode=reference.admission_mode, host_stage_clock=reference.host_stage_clock,
        inclusive_deadline=reference.inclusive_deadline,
    )
    if carla_recovery or carla_validation:
        install_carla_validation(planner, carla_recovery=carla_recovery)
    planner.cpu_v1_condition = condition
    planner.execution_history.explicit_feedback = True
    return planner
