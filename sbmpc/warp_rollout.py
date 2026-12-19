"""Evaluate sampled control sequences with MuJoCo Warp dynamics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from .objective import BaseObjective

if TYPE_CHECKING:
    import mujoco as mj


class WarpRollout:
    """Run one plan per world in Warp, then evaluate the objective in JAX.

    Graphs are captured on first use for each horizon and gradient mode.
    The physics workspace belongs to one controller.
    """

    def __init__(
        self,
        model: mj.MjModel,
        objective: BaseObjective,
        num_samples: int,
        substeps: int,
        use_gains: bool = False,
    ) -> None:
        if type(num_samples) is not int or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if use_gains and (model.opt.density or model.opt.viscosity):
            raise ValueError(
                "The Warp fork does not support fluid adjoints. Disable use_gains."
            )
        try:
            from ._warp import make_operators
        except ModuleNotFoundError as exc:
            if exc.name not in {"mujoco", "mujoco_warp", "warp"}:
                raise
            raise ModuleNotFoundError(
                "WarpRollout requires MuJoCo, Warp and the differentiable MuJoCo Warp fork. "
                "In the sbmpc checkout, run with pixi run -e warp or -e warp-cuda."
            ) from exc

        self._operators, self._buffers = make_operators(
            model, num_samples, substeps, use_gains
        )
        self.substeps = substeps
        self.backward = self._backward_interval if use_gains else None
        self.nq = model.nq
        self.nx = model.nq + model.nv
        self.nu = model.nu
        self.n = num_samples
        self.dt = model.opt.timestep * substeps
        self.stage = jax.vmap(objective.cost_and_constraints, in_axes=(0, 0, None))
        self.terminal = jax.vmap(
            objective.final_cost_and_constraints, in_axes=(0, None)
        )
        self._stage_and_grad = jax.vmap(
            jax.value_and_grad(objective.cost_and_constraints), in_axes=(0, 0, None)
        )
        self._terminal_and_grad = jax.vmap(
            jax.value_and_grad(objective.final_cost_and_constraints), in_axes=(0, None)
        )

    def forward(self, q, v, u):
        """Advance one command per world, including substep history for feedback."""
        history = self.backward is not None
        forward, _ = self._operators(1, history)
        (xs,) = forward(jnp.concatenate([q, v], axis=1), u[:, None, :])
        rows = xs.reshape(-1, self.nx) if history else xs[-1]
        return rows[:, : self.nq], rows[:, self.nq :]

    def _backward_interval(self, q, v, u, dy, dz):
        """Propagate one terminal cotangent per world over one command."""
        _, backward = self._operators(1, True)
        xs = jnp.concatenate([q, v], axis=1).reshape(-1, self.n, self.nx)
        g = jnp.concatenate([dy, dz], axis=1)
        return backward(xs, u[:, None, :], jnp.stack([jnp.zeros_like(g), g]))

    def evaluate(
        self,
        state: jax.Array,
        controls: jax.Array,
        reference: jax.Array,
        *,
        gradients: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Return (N,) costs and optional (N,nq+nv) gradients for a shared [q, v]."""
        if state.shape != (self.nx,):
            raise ValueError(f"Expected state [qpos, qvel] of length {self.nx}")
        if (
            controls.ndim != 3
            or controls.shape[0] != self.n
            or controls.shape[1] < 1
            or controls.shape[2] != self.nu
        ):
            raise ValueError(f"Expected controls of shape ({self.n}, H, {self.nu})")
        if reference.ndim != 2 or reference.shape[0] != controls.shape[1] + 1:
            raise ValueError("Expected H+1 reference rows")
        if gradients and self.backward is None:
            raise ValueError("Construct WarpRollout with use_gains=True")

        forward, backward = self._operators(controls.shape[1], gradients)
        initial = jnp.broadcast_to(state, (self.n, self.nx))
        (history,) = forward(initial, controls)
        # Costs see only the H+1 command boundaries, in time-major order.
        states = history[:: self.substeps] if gradients else history
        args = states[:-1], controls.swapaxes(0, 1), reference[:-1]

        if not gradients:
            stages = jax.vmap(self.stage)(*args)
            terminal = self.terminal(states[-1], reference[-1])
            return self.dt * (jnp.sum(stages, axis=0) + terminal), None

        stages, running_grad = jax.vmap(self._stage_and_grad)(*args)
        terminal, final_grad = self._terminal_and_grad(states[-1], reference[-1])
        seeds = jnp.concatenate([running_grad, final_grad[None]])
        dq, dv = backward(history, controls, seeds)
        # The reverse sweep stops at x0, before its direct running cost.
        g0 = running_grad[0] + jnp.concatenate([dq, dv], axis=1)
        return self.dt * (jnp.sum(stages, axis=0) + terminal), self.dt * g0
