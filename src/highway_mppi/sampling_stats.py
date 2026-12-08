"""Shared diagnostics over the proposal rows B1 and L1 actually executed."""

import numpy as np

from highway_mppi.modes import MODES


def sample_statistics(batches):
    """ESS over all executed chunks, excluding deterministic proposal rows.

    Weights are normalized separately in each mode, as in the B1 update. The
    detector uses sum(mode ESS) / executed stochastic samples. A mode's
    normalized ESS counts invalid stochastic rows in its denominator. Missing
    work is represented by None, so a dense-only cycle cannot signal collapse.
    """
    modes = {mode: {"executed": 0, "valid": 0, "ess": 0.0, "normalized_ess": None}
             for mode in MODES}
    if batches:
        ids = np.concatenate([batch["ids"] for batch in batches])
        random = ~np.concatenate([batch["deterministic"] for batch in batches])
        logs = np.concatenate([batch["log_weights"] for batch in batches])
        valid = np.concatenate([batch["valid"] for batch in batches]) & np.isfinite(logs)
        for index, mode in enumerate(MODES):
            members = random & (ids == index)
            eligible = members & valid
            row = modes[mode]
            row.update(executed=int(members.sum()), valid=int(eligible.sum()))
            if eligible.any():
                weights = np.exp(logs[eligible] - logs[eligible].max())
                row["ess"] = float(weights.sum() ** 2 / np.square(weights).sum())
            if row["executed"]:
                row["normalized_ess"] = row["ess"] / row["executed"]
    executed = sum(row["executed"] for row in modes.values())
    valid = sum(row["valid"] for row in modes.values())
    return {
        "executed_stochastic": executed,
        "valid_stochastic": valid,
        "valid_fraction": valid / executed if executed else None,
        "normalized_ess": sum(row["ess"] for row in modes.values()) / executed if executed else None,
        "modes": modes,
    }
