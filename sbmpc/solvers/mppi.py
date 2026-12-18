from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from .diagnostics import SolverDiagnostics


def _weights(costs: Array, inverse_temperature: float) -> Array:
    """Give failed trajectories zero weight, including when all fail."""
    valid = jnp.isfinite(costs)
    finite_costs = jnp.where(valid, costs, jnp.inf)
    # A finite baseline avoids inf - inf and a zero denominator on total failure.
    safe = jnp.where(valid.any(), finite_costs, 0.0)
    logits = -inverse_temperature * (safe - safe.min())
    return jnp.where(valid, jax.nn.softmax(logits), 0.0)


def mppi(
    mean: Array,
    samples: Array,
    costs: Array,
    gradients: Array | None,
    temperature: float,
) -> tuple[Array, Array | None]:
    """Update an (H, nu) plan from (N, H, nu) samples and (N,) costs.

    Optional (N, nx) initial-state cost gradients give an (nu, nx) gain.
    """
    return _mppi(mean, samples, costs, gradients, 1.0 / temperature)


def _mppi(
    mean: Array,
    samples: Array,
    costs: Array,
    gradients: Array | None,
    inverse_temperature: float,
) -> tuple[Array, Array | None]:
    valid = jnp.isfinite(costs)
    weights = _weights(costs, inverse_temperature)
    delta = jnp.where(valid[:, None, None], samples - mean, 0.0)
    plan = mean + jnp.sum(weights[:, None, None] * delta, axis=0)
    gains = None
    if gradients is not None:
        gradients = jnp.where(valid[:, None] & jnp.isfinite(gradients), gradients, 0.0)
        # Feedback-MPPI: contract only first-action perturbations with d(weight)/dx.
        average = jnp.sum(weights[:, None] * gradients, axis=0)
        dw = -inverse_temperature * weights[:, None] * (gradients - average)
        gains = jnp.sum(delta[:, 0, :, None] * dw[:, None, :], axis=0)
    return plan, gains


@dataclass(frozen=True)
class MPPI:
    inverse_temperature: float

    def update(
        self,
        mean: Array,
        std: Array,
        samples: Array,
        costs: Array,
        gradients: Array | None,
    ) -> tuple[Array, Array, Array | None]:
        plan, gains = _mppi(mean, samples, costs, gradients, self.inverse_temperature)
        return plan, std, gains

    def diagnostics(self, costs: Array) -> SolverDiagnostics:
        return SolverDiagnostics.from_weights(
            costs, _weights(costs, self.inverse_temperature)
        )
