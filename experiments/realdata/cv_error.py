"""Constant-velocity (CV) prediction error on recorded trajectories.

For one track sampled at `fps`, a prediction origin at frame i predicts the
centre at i+k as p_i + v_i * (k / fps). The error vector is actual - predicted,
split into longitudinal / lateral components along the velocity direction at
the origin, plus its Euclidean norm.
"""
from __future__ import annotations

import numpy as np


def cv_errors(pos: np.ndarray, vel: np.ndarray, fps: float, horizons: np.ndarray,
              stride: int, min_speed: float = 1.0):
    """Return (origin_idx, err) for one track.

    pos, vel: (T, 2) centre position [m] and velocity [m/s].
    horizons: 1-D int array of look-ahead frames (k >= 1).
    stride: frames between successive origins.
    err: (n_origins, n_horizons, 3) float32 with [lon, lat, euclid].
    Origins are only kept where every horizon fits inside the track and the
    speed at the origin is >= min_speed (direction is undefined below it).
    """
    T = len(pos)
    kmax = int(horizons.max())
    origins = np.arange(0, T - kmax, stride)
    if origins.size == 0:
        return origins, np.empty((0, len(horizons), 3), np.float32)
    v0 = vel[origins]
    speed = np.linalg.norm(v0, axis=1)
    keep = speed >= min_speed
    origins, v0, speed = origins[keep], v0[keep], speed[keep]
    if origins.size == 0:
        return origins, np.empty((0, len(horizons), 3), np.float32)
    u = v0 / speed[:, None]                       # unit heading
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)     # left normal
    dt = horizons / fps                           # (H,)
    pred = pos[origins][:, None, :] + v0[:, None, :] * dt[None, :, None]
    act = pos[origins[:, None] + horizons[None, :]]
    e = act - pred                                # (N, H, 2)
    lon = np.einsum("nhd,nd->nh", e, u)
    lat = np.einsum("nhd,nd->nh", e, n)
    euc = np.linalg.norm(e, axis=2)
    return origins, np.stack([lon, lat, euc], axis=2).astype(np.float32)


def cluster_bootstrap_quantile(values: np.ndarray, clusters: np.ndarray, q: float,
                               n_boot: int = 1000, seed: int = 0):
    """Percentile CI of the q-quantile, resampling whole clusters with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [values[inv == g] for g in range(len(uniq))]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        stats[b] = np.quantile(np.concatenate([groups[i] for i in pick]), q)
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))
