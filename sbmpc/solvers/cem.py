from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from .diagnostics import SolverDiagnostics


def cem(
    mean: Array,
    std: Array,
    samples: Array,
    costs: Array,
    num_elites: int,
    grid: Array | None,
) -> tuple[Array, Array]:
    """Return the (H, nu) elite mean and (M, nu) noise scale at M knots."""
    valid = jnp.isfinite(costs)
    _, indices = jax.lax.top_k(jnp.where(valid, -costs, -jnp.inf), num_elites)
    elite = samples[indices]
    keep = valid[indices, None, None]
    num_kept = keep.sum()
    count = jnp.maximum(1, num_kept)
    plan = jnp.where(keep, elite, 0.0).sum(0) / count
    residual = elite - plan
    if grid is not None:
        residual = residual[:, grid]
    variance = jnp.where(keep, residual**2, 0.0).sum(0) / count
    # One elite provides a direction but no estimate of the spread.
    return jnp.where(num_kept > 0, plan, mean), jnp.where(
        num_kept > 1, jnp.sqrt(variance), std
    )


@dataclass(frozen=True)
class CEM:
    num_elites: int
    grid: Array | None

    def update(
        self,
        mean: Array,
        std: Array,
        samples: Array,
        costs: Array,
        gradients: Array | None,
    ) -> tuple[Array, Array, None]:
        plan, scale = cem(mean, std, samples, costs, self.num_elites, self.grid)
        return plan, scale, None

    def diagnostics(self, costs: Array) -> SolverDiagnostics:
        # Valid elites have equal weight, even if fewer than requested survived.
        valid = jnp.isfinite(costs)
        count = valid.sum()
        kept = jnp.minimum(count, self.num_elites)
        best = jnp.min(jnp.where(valid, costs, jnp.inf))
        largest = jnp.where(kept > 0, 1.0 / jnp.maximum(kept, 1), 0.0)
        return SolverDiagnostics(count, best, kept.astype(costs.dtype), largest)
