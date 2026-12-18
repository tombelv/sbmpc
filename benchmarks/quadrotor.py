"""Time MPPI and Feedback-MPPI updates for a fixed Crazyflie regulation problem."""

import argparse
import tomllib
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from sbmpc import (
    ControllerConfig,
    JaxRollout,
    MPCController,
    QuadraticCost,
    QuadraticObjective,
)

MASS = 0.027
GRAVITY = 9.81
INERTIA = jnp.array([2.3951e-5, 2.3951e-5, 3.2347e-5])
BOUNDS = ([0, -1, -1, -1], [1, 1, 1, 1])
CONFIG = Path(__file__).with_suffix(".toml")


def step(x, u, dt):
    """Semi-implicit Euler with a scalar-first quaternion and body-frame moments."""
    s, v = x[3], x[4:7]
    omega = x[10:]
    a, b, c = v
    skew = jnp.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    rotation = (2 * s * s - 1) * jnp.eye(3) + 2 * (jnp.outer(v, v) + s * skew)
    force = jnp.array([0.0, 0.0, u[0]]) - MASS * GRAVITY * rotation[2]
    torque = 1e-3 * u[1:] - jnp.cross(omega, INERTIA * omega)
    velocity = x[7:10] + dt * (rotation @ (force / MASS))
    omega = omega + dt * torque / INERTIA
    q_dot = 0.5 * jnp.concatenate([jnp.array([-v @ omega]), s * omega + skew @ omega])
    quat = x[3:7] + dt * q_dot
    return jnp.concatenate(
        [x[:3] + dt * velocity, quat / jnp.linalg.norm(quat), velocity, omega]
    )


class Regulation(QuadraticObjective):
    def __init__(self, velocity, angular_velocity, effort, terminal):
        position, attitude, speed, spin = terminal
        super().__init__(
            running=[
                QuadraticCost(lambda x, u, r: x[7:10] + (x[:3] - r[:3]), velocity),
                QuadraticCost(lambda x, u, r: x[10:], angular_velocity),
                QuadraticCost(lambda x, u, r: u - r[3:], effort),
            ],
            terminal=[
                QuadraticCost(lambda x, r: x[:3] - r[:3], position),
                # The target quaternion is identity.
                QuadraticCost(lambda x, r: x[4:7], attitude),
                QuadraticCost(lambda x, r: x[7:10], speed),
                QuadraticCost(lambda x, r: x[10:], spin),
            ],
        )


def benchmark(config, task, *, warmup, updates):
    if min(warmup, updates) < 1:
        raise ValueError("warmup and updates must be positive")
    if config.solver != "mppi" or len(config.std_dev) != 4:
        raise ValueError("Expected MPPI with four quadrotor inputs")
    x = jnp.array([*task["initial"], 1.0, *([0.0] * 9)], dtype=jnp.float32)
    goal = jnp.array(
        [*task["target"], MASS * GRAVITY, 0.0, 0.0, 0.0], dtype=jnp.float32
    )
    ref = jnp.broadcast_to(goal, (config.horizon + 1, goal.size))
    rollout = JaxRollout(step, Regulation(**task["weights"]), task["dt"])
    controllers = [
        MPCController(replace(config, use_gains=gains), rollout, BOUNDS)
        for gains in (False, True)
    ]
    states = [ctrl.state for ctrl in controllers]
    times = np.empty((updates, 2))
    # Pair the two modes on each iteration and alternate which one goes first.
    for i in range(-warmup, updates):
        for j in (i % 2, 1 - i % 2):
            ctrl = controllers[j]
            start = perf_counter()
            states[j], solution = jax.block_until_ready(ctrl.update(states[j], x, ref))
            elapsed = perf_counter() - start
            if i >= 0:
                times[i, j] = 1000 * elapsed
            if i not in (-1, updates - 1):
                continue
            if not np.isfinite(solution.costs).all():
                raise FloatingPointError("Nonfinite quadrotor costs")
            if ctrl.config.use_gains and (
                solution.gains.shape != (4, 13) or not np.isfinite(solution.gains).all()
            ):
                raise FloatingPointError("Invalid quadrotor gains")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=CONFIG)
    parser.add_argument(
        "--output", type=Path, help="Save per-update timings in milliseconds as CSV"
    )
    args = parser.parse_args()
    with args.config.open("rb") as file:
        spec = tomllib.load(file)
    config = ControllerConfig.from_mapping(spec["controller"])
    print(
        f"Quadrotor on {jax.devices()[0]} (JAX {jax.__version__}), {config.num_samples} samples, horizon {config.horizon}, {spec['benchmark']['updates']} timed updates per mode"
    )
    times = benchmark(config, spec["task"], **spec["benchmark"])
    median, p95 = np.percentile(times, [50, 95], axis=0)
    for i, label in enumerate(("MPPI", "Feedback-MPPI")):
        print(f"{label:<15} median {median[i]:8.3f} ms    p95 {p95[i]:8.3f} ms")
    print(
        f"Feedback overhead at the median {median[1] - median[0]:+.3f} ms ({median[1] / median[0]:.2f}x)"
    )
    if args.output:
        np.savetxt(
            args.output,
            times,
            delimiter=",",
            header="mppi_ms,feedback_mppi_ms",
            comments="",
        )


if __name__ == "__main__":
    main()
