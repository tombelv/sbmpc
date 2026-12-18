import math
from typing import Protocol

import jax
from jax import Array

from .objective import BaseObjective


class DiscreteModel(Protocol):
    """A JAX-compatible state transition over one control interval."""

    def __call__(self, state: Array, control: Array, dt: float, /) -> Array:
        """Return the next state with the same shape and dtype as the input state."""
        ...


class Rollout(Protocol):
    """Evaluate N plans (N,H,nu) from a common state (nx,) and reference (H+1,nr)."""

    def evaluate(
        self, state: Array, controls: Array, reference: Array, *, gradients: bool
    ) -> tuple[Array, Array | None]:
        """Return (N,) costs and optionally (N,nx) derivatives w.r.t. the initial state."""
        ...


class JaxRollout:
    """Roll out a discrete model and scale both running and terminal costs by dt."""

    def __init__(
        self, step: DiscreteModel, objective: BaseObjective, dt: float
    ) -> None:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        self.step, self.objective, self.dt = step, objective, dt
        self._costs = jax.vmap(self.single, in_axes=(None, 0, None))
        # Differentiate one scalar trajectory cost, then parallelize independent samples.
        self._gradients = jax.vmap(
            jax.value_and_grad(self.single), in_axes=(None, 0, None)
        )

    def single(self, state: Array, controls: Array, reference: Array) -> Array:
        def advance(x, pair):
            u, r = pair
            return self.step(x, u, self.dt), self.objective.cost_and_constraints(
                x, u, r
            )

        final, costs = jax.lax.scan(advance, state, (controls, reference[:-1]))
        return self.dt * (
            costs.sum()
            + self.objective.final_cost_and_constraints(final, reference[-1])
        )

    def evaluate(
        self, state: Array, controls: Array, reference: Array, *, gradients: bool
    ) -> tuple[Array, Array | None]:
        if gradients:
            return self._gradients(state, controls, reference)
        return self._costs(state, controls, reference), None
