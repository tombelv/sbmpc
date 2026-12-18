from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class SolverDiagnostics(NamedTuple):
    """Scalar statistics for the last iteration. All counts are zero on failure."""

    valid_samples: Array
    best_cost: Array
    effective_sample_size: Array
    max_weight: Array

    @classmethod
    def from_weights(cls, costs: Array, weights: Array) -> "SolverDiagnostics":
        """Weights sum to one when any trajectory succeeds, zero otherwise."""
        valid = jnp.isfinite(costs)
        best = jnp.min(jnp.where(valid, costs, jnp.inf))
        squared = jnp.sum(weights**2)
        ess = 1.0 / jnp.where(squared > 0, squared, jnp.inf)
        return cls(valid.sum(), best, ess, weights.max())
