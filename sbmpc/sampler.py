"""Gaussian perturbations at each step or on a sparse natural cubic spline grid."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from .config import _unit_interval


def _decay(count, strength):
    return jnp.linspace(1.0, 1.0 - strength, count, dtype=jnp.float32)


def horizon_annealing(horizon: int, strength: float = 1.0) -> jax.Array:
    """Linearly ramp noise from 1 - strength to full scale across knots or actions."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return _decay(horizon, _unit_interval("horizon_annealing", strength))[::-1]


def iteration_annealing(num_iterations: int, strength: float = 1.0) -> jax.Array:
    """Linearly reduce noise from full scale to 1 - strength within each solve."""
    if type(num_iterations) is not int or num_iterations < 1:
        raise ValueError("num_iterations must be a positive integer")
    return _decay(num_iterations, _unit_interval("iteration_annealing", strength))


class GaussianSampler:
    def __init__(self, config):
        h = config.horizon
        k = config.num_control_points or h
        n = config.num_samples - 1
        # Round the requested fraction of perturbed plans down to complete pairs.
        self.pairs = int(n * config.antithetic / 2)
        self.shape = (n - self.pairs, k, len(config.std_dev))
        self.knot_scale = (
            horizon_annealing(k, config.horizon_annealing)[:, None]
            if config.horizon_annealing
            else None
        )
        self.iteration_scale = (
            iteration_annealing(config.num_iterations, config.iteration_annealing)
            if config.iteration_annealing and config.num_iterations > 1
            else None
        )
        self.grid = None
        if k < h:
            grid = np.rint(np.linspace(0, h - 1, k)).astype(int)
            self.grid = jnp.asarray(grid)
            # The spline is linear in knot values. Factor it once outside the solve.
            basis = CubicSpline(grid, np.eye(k), bc_type="natural")(np.arange(h))
            self.basis = jnp.asarray(basis, dtype=jnp.float32)

    def sample(self, key, mean, std, lower, upper, *, iteration=0):
        if self.knot_scale is not None:
            std = std * self.knot_scale
        if self.iteration_scale is not None:
            std = std * self.iteration_scale[iteration]
        noise = jax.random.normal(key, self.shape, dtype=mean.dtype) * std
        if self.grid is not None:
            noise = self.basis @ noise
        if self.pairs:
            noise = jnp.concatenate([noise, -noise[: self.pairs]])
        # Perturb the full warm start so even a shifted plan is sampled exactly.
        return jnp.concatenate([mean[None], jnp.clip(mean + noise, lower, upper)])
