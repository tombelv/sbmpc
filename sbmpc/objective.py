from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike


class QuadraticCost:
    """A scalar rᵀWr with a differentiable residual and fixed, symmetric weight.

    The residual takes the same arguments as the cost and returns a scalar
    or vector. A scalar weight scales the identity, a vector gives the diagonal.
    """

    def __init__(
        self, residual: Callable[..., Array | float], weight: ArrayLike = 1.0
    ) -> None:
        w = np.asarray(weight)
        if not callable(residual):
            raise TypeError("residual must be callable")
        if w.dtype.kind not in "iuf" or not np.isfinite(w).all():
            raise ValueError("Quadratic weights must be finite real numbers")
        if w.ndim > 2 or w.size == 0:
            raise ValueError("Expected a scalar, diagonal vector or square matrix")
        if w.ndim == 2:
            if w.shape[0] != w.shape[1] or not np.allclose(w, w.T):
                raise ValueError("A quadratic weight matrix must be symmetric")
            w = 0.5 * w + 0.5 * w.T
        self.residual = residual
        weight = jnp.asarray(w)
        self._weight = weight

        @jax.custom_jvp
        def quadratic(r):
            if weight.ndim == 0:
                return weight * jnp.sum(r**2)
            if weight.ndim == 1:
                return weight @ (r**2)
            return r @ (weight @ r)

        @quadratic.defjvp
        def derivative(primals, tangents):
            (r,), (dr,) = primals, tangents
            # Reverse mode transposes this linear map into a 2Wr seed for
            # the residual pullback. Reuse the dense product for the value.
            if weight.ndim == 2:
                wr = weight @ r
                return r @ wr, (2 * wr) @ dr
            return quadratic(r), jnp.sum((2 * weight * r) * dr)

        self._quadratic = quadratic

    @property
    def weight(self) -> Array:
        """The fixed weight used by both the cost and its derivative."""
        return self._weight

    def __call__(self, *args: Array) -> Array:
        r = jnp.atleast_1d(self.residual(*args))
        if r.ndim != 1 or (self.weight.ndim and r.size != self.weight.shape[0]):
            raise ValueError(
                f"Residual shape {r.shape} is incompatible with weight shape {self.weight.shape}"
            )
        return self._quadratic(r)


class BaseObjective(ABC):
    """Override costs and optionally supply constraints g(x,u) <= 0."""

    @abstractmethod
    def running_cost(
        self, state: Array, inputs: Array, reference: Array
    ) -> Array | float:
        pass

    def final_cost(self, state: Array, reference: Array) -> Array | float:
        return 0.0

    def cost_and_constraints(
        self, state: Array, inputs: Array, reference: Array
    ) -> Array | float:
        return self.running_cost(state, inputs, reference) + jnp.sum(
            self.make_barrier(self.constraints(state, inputs, reference))
        )

    def final_cost_and_constraints(
        self, state: Array, reference: Array
    ) -> Array | float:
        return self.final_cost(state, reference) + jnp.sum(
            self.make_barrier(self.terminal_constraints(state, reference))
        )

    def make_barrier(self, constraint_array: Array | float) -> Array:
        return jnp.where(constraint_array > 0, 1e3, 0.0)

    def constraints(
        self, state: Array, inputs: Array, reference: Array
    ) -> Array | float:
        return 0.0

    def terminal_constraints(self, state: Array, reference: Array) -> Array | float:
        return 0.0


class QuadraticObjective(BaseObjective):
    """Sum quadratic costs at each running step and optionally at the terminal state."""

    def __init__(
        self,
        running: QuadraticCost | Sequence[QuadraticCost],
        terminal: QuadraticCost | Sequence[QuadraticCost] = (),
    ) -> None:
        self.running = (
            (running,) if isinstance(running, QuadraticCost) else tuple(running)
        )
        self.terminal = (
            (terminal,) if isinstance(terminal, QuadraticCost) else tuple(terminal)
        )

    def running_cost(
        self, state: Array, inputs: Array, reference: Array
    ) -> Array | float:
        return sum((term(state, inputs, reference) for term in self.running), 0.0)

    def final_cost(self, state: Array, reference: Array) -> Array | float:
        return sum((term(state, reference) for term in self.terminal), 0.0)
