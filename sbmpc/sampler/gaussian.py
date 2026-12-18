"""Gaussian perturbations at each step or on a sparse natural cubic spline grid."""

import jax
import jax.numpy as jnp
from jax import Array

from ..config import ControllerConfig, _unit_interval
from .interpolation import spline_basis


def _decay(count: int, strength: float) -> Array:
    return jnp.linspace(1.0, 1.0 - strength, count, dtype=jnp.float32)


def horizon_annealing(horizon: int, strength: float = 1.0) -> Array:
    """Linearly ramp noise from 1 - strength to full scale across knots or actions."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return _decay(horizon, _unit_interval("horizon_annealing", strength))[::-1]


def iteration_annealing(num_iterations: int, strength: float = 1.0) -> Array:
    """Linearly reduce noise from full scale to 1 - strength within each solve."""
    if type(num_iterations) is not int or num_iterations < 1:
        raise ValueError("num_iterations must be a positive integer")
    return _decay(num_iterations, _unit_interval("iteration_annealing", strength))


class GaussianSampler:
    def __init__(self, config: ControllerConfig) -> None:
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
        self.grid, self.basis = spline_basis(h, k)

    def sample(
        self,
        key: Array,
        mean: Array,
        std: Array,
        lower: Array,
        upper: Array,
        *,
        iteration: int | Array = 0,
    ) -> Array:
        """Add (M, nu) knot noise to an (H, nu) plan, returning (N, H, nu)."""
        if self.knot_scale is not None:
            std = std * self.knot_scale
        if self.iteration_scale is not None:
            std = std * self.iteration_scale[iteration]
        noise = jax.random.normal(key, self.shape, dtype=mean.dtype) * std
        if self.basis is not None:
            noise = self.basis @ noise
        if self.pairs:
            noise = jnp.concatenate([noise, -noise[: self.pairs]])
        # Perturb the full warm start so even a shifted plan is sampled exactly.
        return jnp.concatenate([mean[None], jnp.clip(mean + noise, lower, upper)])
