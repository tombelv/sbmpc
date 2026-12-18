from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import ControllerConfig
from .rollout import Rollout
from .sampler import GaussianSampler
from .solvers import _mppi, cem


class SolverState(NamedTuple):
    key: jax.Array
    mean: jax.Array


class Solution(NamedTuple):
    controls: jax.Array
    gains: jax.Array | None
    costs: jax.Array


class MPCController:
    """Stateful wrapper over a compiled update with explicit warm start and PRNG state."""

    def __init__(
        self, config: ControllerConfig, rollout: Rollout, input_bounds=(-np.inf, np.inf)
    ):
        self.config = config
        self.rollout = rollout
        self.sampler = GaussianSampler(config)
        self.shape = (config.horizon, len(config.std_dev))
        lo, hi = (
            np.broadcast_to(np.asarray(a, dtype=np.float32), self.shape[1:])
            for a in input_bounds
        )
        if not np.all((lo <= hi) & (lo < np.inf) & (hi > -np.inf)):
            raise ValueError("Invalid input bounds")
        self.lower, self.upper = jnp.asarray(lo), jnp.asarray(hi)
        self.update = jax.jit(self._update)
        self.reset()

    def reset(self, guess=None):
        """Reset the random stream and initialize with one action or an entire plan."""
        if guess is None:
            guess = self.config.initial_guess or 0.0
        mean = jnp.broadcast_to(jnp.asarray(guess, dtype=jnp.float32), self.shape)
        self.state = SolverState(
            jax.random.key(self.config.seed), jnp.clip(mean, self.lower, self.upper)
        )

    def _update(self, solver_state, state, reference):
        cfg = self.config
        key, mean = solver_state
        std = jnp.broadcast_to(
            jnp.asarray(cfg.std_dev, dtype=mean.dtype), self.sampler.shape[1:]
        )

        # Refit the distribution within a solve. Restore exploration at the next MPC tick.
        def iteration(index, carry, feedback):
            key, mean, std = carry
            key, subkey = jax.random.split(key)
            samples = self.sampler.sample(
                subkey, mean, std, self.lower, self.upper, iteration=index
            )
            costs, gradients = self.rollout.evaluate(
                state, samples, reference, gradients=feedback
            )
            if costs.shape != (cfg.num_samples,):
                raise ValueError("Expected one scalar cost per sample")
            if feedback and (
                gradients is None or gradients.shape != (cfg.num_samples, state.size)
            ):
                raise ValueError("Expected one initial-state gradient per sample")
            if not feedback:
                gradients = None
            gains = None
            if cfg.solver == "mppi":
                mean, gains = _mppi(
                    mean, samples, costs, gradients, cfg._inverse_temperature
                )
            else:
                mean, std = cem(
                    mean, std, samples, costs, cfg.num_elites, self.sampler.grid
                )
            mean = jnp.clip(mean, self.lower, self.upper)
            return (key, mean, std), gains, costs

        # Compile the cost-only loop once regardless of iteration count.
        carry = (key, mean, std)
        if cfg.num_iterations > 1:
            carry = jax.lax.fori_loop(
                0, cfg.num_iterations - 1, lambda i, s: iteration(i, s, False)[0], carry
            )
        (key, mean, _), gains, costs = iteration(
            cfg.num_iterations - 1, carry, cfg.use_gains
        )
        shifted = jnp.concatenate([mean[1:], mean[-1:]])
        return SolverState(key, shifted), Solution(mean, gains, costs)

    def solve(self, state, reference, *, shift_guess=True):
        state = jnp.asarray(state, dtype=jnp.float32)
        ref = jnp.asarray(reference, dtype=jnp.float32)
        if state.ndim != 1:
            raise ValueError("state must be a vector")
        if ref.ndim == 1:
            ref = jnp.broadcast_to(ref, (self.config.horizon + 1, ref.size))
        if ref.ndim != 2 or ref.shape[0] != self.config.horizon + 1:
            raise ValueError("Expected a reference vector or H+1 reference rows")
        next_state, solution = self.update(self.state, state, ref)
        self.state = (
            next_state
            if shift_guess
            else SolverState(next_state.key, solution.controls)
        )
        return solution
