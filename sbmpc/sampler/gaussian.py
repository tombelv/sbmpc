"""Gaussian perturbations at each step or on a sparse cubic Hermite grid."""

import jax
import jax.numpy as jnp
from jax import Array

from ..config import ControllerConfig, _nonnegative
from .interpolation import spline_basis


def _scale(distance: Array, beta: float) -> Array:
    # Eq. (8) of arXiv:2511.19204 scales covariance. We sample with std_dev.
    if not beta:
        return jnp.ones_like(distance)
    return jnp.exp(-0.5 * (distance / distance.size) / beta)


def horizon_annealing(horizon: int, strength: float = 1.0) -> Array:
    """Standard deviation multipliers at knots 0 to K-1. strength is beta_2."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    beta = _nonnegative("horizon_annealing", strength)
    return _scale(jnp.arange(horizon, 0, -1, dtype=jnp.float32), beta)


def iteration_annealing(num_iterations: int, strength: float = 1.0) -> Array:
    """Standard deviation multipliers in solve order. strength is beta_1."""
    if type(num_iterations) is not int or num_iterations < 1:
        raise ValueError("num_iterations must be a positive integer")
    beta = _nonnegative("iteration_annealing", strength)
    return _scale(jnp.arange(num_iterations, dtype=jnp.float32), beta)


class GaussianSampler:
    def __init__(self, config: ControllerConfig) -> None:
        h = config.horizon
        k = config.num_control_points or h
        n = config.num_samples - 1
        # Round the requested fraction of perturbed plans down to complete pairs.
        self.pairs = int(n * config.antithetic / 2)
        draws, inputs = n - self.pairs, len(config.std_dev)
        self.shape = (draws, k, inputs)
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
        self.slope_scale = config.spline_slope_scale
        self.draw_shape = (draws, k if self.basis is None else 2 * k, inputs)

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
        """Perturb an (H, nu) plan at K knots and return (N, H, nu) commands."""
        if self.knot_scale is not None:
            std = std * self.knot_scale
        if self.iteration_scale is not None:
            std = std * self.iteration_scale[iteration]
        noise = jax.random.normal(key, self.draw_shape, dtype=mean.dtype)
        if self.pairs:
            noise = jnp.concatenate([noise, -noise[: self.pairs]])
        if self.basis is None:
            noise = noise * std
        else:
            values, tangents = jnp.split(noise, 2, axis=1)
            nominal = mean[self.grid]
            values = jnp.clip(values * std, lower - nominal, upper - nominal)
            # Eq. (5) in input units, with the knot interval absorbed into the tangent.
            commands = nominal + values
            limit = 2 * jnp.maximum(0, jnp.minimum(upper - commands, commands - lower))
            tangents = jnp.clip(tangents * std * self.slope_scale, -limit, limit)
            noise = self.basis @ jnp.concatenate([values, tangents], axis=1)
        # Perturb the full warm start so even a shifted plan is sampled exactly.
        return jnp.concatenate([mean[None], jnp.clip(mean + noise, lower, upper)])
