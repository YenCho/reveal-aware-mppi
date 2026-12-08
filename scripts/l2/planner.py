"""Attach a learned proposal to B1's unchanged model, quotas and proof path."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from scripts.b1.planner import install_carla_validation, make_b1_planner

from highway_mppi.anytime import AnytimeFourModeMPPI
from highway_mppi.learned import LearnedProposal


class LearnedProposalMPPI(AnytimeFourModeMPPI):
    """Change only the stochastic proposal mean and scale through the B1 hook."""

    def __init__(self, config, *, proposal, checkpoint_provenance, **kwargs):
        super().__init__(config, **kwargs)
        self.proposal = proposal
        self.checkpoint_provenance = checkpoint_provenance
        self.uses_learned_proposal = True
        self._last_proposal_diagnostics = {}

    def proposal_parameters(self, observation, centers):
        means, sigma = self.proposal.predict(observation, centers)
        self._last_proposal_diagnostics = dict(getattr(self.proposal, "last_diagnostics", {}))
        means, sigma = np.asarray(means), np.asarray(sigma)
        if means.shape != centers.shape or sigma.shape != centers.shape:
            raise ValueError("L2 proposal must return means and sigma with shape [4,N,2]")
        if not np.isfinite(means).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("L2 proposal must return finite means and positive finite sigma")
        return means, sigma

    def plan(self, observation):
        self._last_proposal_diagnostics = {}
        output = super().plan(observation)
        output.diagnostics.update(planner_variant="L2", l2=self.checkpoint_provenance,
                                  l2_prediction=self._last_proposal_diagnostics)
        return output


def make_l2_planner(config=None, *, condition="CPU50", clock=monotonic,
                    carla_recovery=False, carla_validation=False, l2_checkpoint=None):
    """Use B1 admission and validation settings with an explicit compatible model."""
    if l2_checkpoint is None:
        raise ValueError("--planner l2 requires --l2-checkpoint")
    reference = make_b1_planner(config, condition=condition, clock=clock)
    checkpoint = Path(l2_checkpoint).expanduser().resolve()
    proposal = LearnedProposal.load(checkpoint, reference.config)
    provenance = {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "metadata": proposal.metadata,
    }
    planner_type = LearnedProposalMPPI
    if carla_recovery:
        from scripts.b1.recovery import CarlaB1Planner

        class CarlaL2Planner(LearnedProposalMPPI, CarlaB1Planner):
            """Learned proposals with B1's physical CARLA seed adaptations."""

        planner_type = CarlaL2Planner
    planner = planner_type(
        reference.config, proposal=proposal, checkpoint_provenance=provenance, clock=clock,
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
