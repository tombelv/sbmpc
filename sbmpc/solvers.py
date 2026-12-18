"""Distribution updates on already bounded control trajectories."""

import jax
import jax.numpy as jnp


def mppi(mean, samples, costs, gradients, temperature):
    """One standalone MPPI update at the specified temperature."""
    return _mppi(mean, samples, costs, gradients, 1.0 / temperature)


def _mppi(mean, samples, costs, gradients, inverse_temperature):
    valid = jnp.isfinite(costs)
    costs = jnp.where(valid, costs, jnp.inf)
    # If every candidate failed, keep the nominal sample and return zero gains.
    costs = costs.at[0].set(jnp.where(valid.any(), costs[0], 0.0))
    weights = jax.nn.softmax(-inverse_temperature * (costs - costs.min()))
    delta = samples - mean
    plan = mean + jnp.sum(weights[:, None, None] * delta, axis=0)
    gains = None
    if gradients is not None:
        gradients = jnp.where(valid[:, None] & jnp.isfinite(gradients), gradients, 0.0)
        # Feedback-MPPI: contract only first-action perturbations with d(weight)/dx.
        average = jnp.sum(weights[:, None] * gradients, axis=0)
        dw = -inverse_temperature * weights[:, None] * (gradients - average)
        gains = jnp.sum(delta[:, 0, :, None] * dw[:, None, :], axis=0)
    return plan, gains


def cem(mean, std, samples, costs, num_elites, grid):
    valid = jnp.isfinite(costs)
    _, indices = jax.lax.top_k(jnp.where(valid, -costs, -jnp.inf), num_elites)
    elite = samples[indices]
    keep = valid[indices, None, None]
    count = jnp.maximum(1, keep.sum())
    plan = jnp.where(keep, elite, 0.0).sum(0) / count
    residual = elite - plan
    if grid is not None:
        residual = residual[:, grid]
    variance = jnp.where(keep, residual**2, 0.0).sum(0) / count
    return jnp.where(valid.any(), plan, mean), jnp.where(
        valid.sum() > 1, jnp.sqrt(variance), std
    )
