"""Compare Feedback-MPPI and LQR gains for the inverted pendulum."""

import argparse
import tomllib
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_discrete_are

from sbmpc import ControllerConfig, JaxRollout, QuadraticCost, QuadraticObjective
from sbmpc.solvers import mppi

CONFIG = Path(__file__).with_suffix(".toml")


def _lqr(dt, initial, horizon):
    a = np.array([[1.0, dt], [dt, 1.0]])
    b = np.array([[0.0], [dt]])
    p = solve_discrete_are(a, b, np.eye(2), np.eye(1))
    k = -np.linalg.solve(1 + b.T @ p @ b, b.T @ p @ a)
    x = jnp.asarray(initial, dtype=jnp.float32)
    plan = []
    for _ in range(horizon):
        u = k @ x
        plan.append(u)
        x = a @ x + b @ u

    # Cancel the rollout's dt scaling. The proposal supplies the input penalty.
    objective = QuadraticObjective(
        running=QuadraticCost(lambda x, u, ref: x - ref, 1 / dt),
        terminal=QuadraticCost(lambda x, ref: x - ref, p / dt),
    )
    return k, jnp.stack(plan), objective


class Sweep(NamedTuple):
    sample_counts: np.ndarray
    cases: np.ndarray
    lqr: np.ndarray
    gains: np.ndarray  # (sample count, case, trial, state component)


def pendulum_sweep(
    config, *, dt, initial, input_limit, trials, sample_counts, progress=None
):
    """Compare gains across sample counts."""
    if (
        not config.use_gains
        or config.num_iterations != 1
        or len(config.std_dev) != 1
        or config.num_control_points is not None
        or config.initial_guess is not None
    ):
        raise ValueError(
            "Figure 2 requires one Feedback-MPPI update with direct single-input sampling and an LQR warm start"
        )
    if (
        type(trials) is not int
        or trials < 1
        or not sample_counts
        or any(type(k) is not int or k < 2 for k in sample_counts)
    ):
        raise ValueError("Supply positive trials and sample counts of at least two")
    if not np.isfinite(input_limit) or input_limit <= 0:
        raise ValueError("input_limit must be positive and finite")

    x0 = jnp.asarray(initial, dtype=jnp.float32)
    k, plan, objective = _lqr(dt, x0, config.horizon)
    ref = jnp.zeros((config.horizon + 1, 2))
    cases = np.array(["linear", "nonlinear", "saturated"])
    gains = np.empty((len(sample_counts), len(cases), trials, 2))
    key = jax.random.key(config.seed)
    keys = []
    for _ in range(trials):
        key = jax.random.split(key)[0]
        keys.append(key)

    def linear(x, u, h):
        v = x[1] + h * (x[0] + u[0])
        return jnp.array([x[0] + h * v, v])

    def nonlinear(x, u, h):
        v = x[1] + h * (jnp.sin(x[0]) + u[0])
        return jnp.array([x[0] + h * v, v])

    linear_rollout = JaxRollout(linear, objective, dt)
    nonlinear_rollout = JaxRollout(nonlinear, objective, dt)

    def gain(rollout, controls):
        costs, gradients = rollout.evaluate(x0, controls, ref, gradients=True)
        return mppi(plan, controls, costs, gradients, config.temperature)[1][0]

    @partial(jax.jit, static_argnums=1)
    def trial(key, count):
        noise = (
            jax.random.normal(key, (count - 1, config.horizon, 1)) * config.std_dev[0]
        )
        controls = plan + noise
        return jnp.stack(
            [
                gain(linear_rollout, controls),
                gain(nonlinear_rollout, controls),
                gain(nonlinear_rollout, jnp.clip(controls, -input_limit, input_limit)),
            ]
        )

    for i, count in enumerate(sample_counts):
        for t, key in enumerate(keys):
            gains[i, :, t, :] = np.asarray(trial(key, count))
        if progress:
            progress(count, np.median(gains[i], axis=1))
    return Sweep(np.array(sample_counts), cases, k[0], gains)


def plot_sweep(result, path):
    """Save the measured gain distributions and signed Riccati reference."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = Figure(figsize=(9, 6.6), facecolor="white")
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.97, top=0.79, bottom=0.12, hspace=0.19)
    ink = "#172d45"
    colors = ("#2073ab", "#e08a14", "#c9384e")
    labels = ("Linear", "Nonlinear", "Nonlinear with saturation")
    fig.text(
        0.115,
        0.936,
        "Feedback-MPPI gains for the inverted pendulum",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.115,
        0.892,
        f"{result.gains.shape[2]} trials per case   ·   Horizontal bars show medians   ·   Vertical lines show ranges",
        color="#45576b",
        fontsize=10,
    )
    legend = [Line2D([], [], color="#596675", ls="--", label="LQR")]
    legend.extend(Patch(color=c, alpha=0.8, label=s) for c, s in zip(colors, labels))
    fig.legend(
        handles=legend,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.105, 0.796),
        frameon=False,
        fontsize=10,
    )
    ticks = np.arange(len(result.sample_counts))
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.axhline(result.lqr[i], linestyle="--", lw=1.4, color="#596675")
        ax.set_ylabel(
            (
                r"Angle  $\partial u / \partial x_1$",
                r"Velocity  $\partial u / \partial x_2$",
            )[i],
            labelpad=10,
            color=ink,
            fontsize=11,
        )
        for j, color in enumerate(colors):
            values = result.gains[:, j, :, i]
            positions = ticks + (j - 1) * 0.24
            parts = ax.violinplot(
                values.T, positions=positions, widths=0.21, showextrema=False
            )
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.55)
            ax.vlines(positions, values.min(1), values.max(1), color=color, lw=1.1)
            ax.hlines(
                np.median(values, axis=1),
                positions - 0.075,
                positions + 0.075,
                color=color,
                lw=2.4,
            )
    axes[1].set_xticks(ticks, [f"{n:,}" for n in result.sample_counts])
    axes[1].set_xlabel("Number of samples (K)", labelpad=10, color=ink, fontsize=11)
    fig.savefig(path, dpi=170)


def load_config(path=CONFIG):
    with Path(path).open("rb") as file:
        spec = tomllib.load(file)
    return ControllerConfig.from_mapping(spec["controller"]), spec["task"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=CONFIG,
        help="Path to the inverted pendulum TOML config",
    )
    parser.add_argument("--output", type=Path, help="Save the gains in a NumPy archive")
    parser.add_argument(
        "--plot",
        type=Path,
        help="Save the pendulum gain distributions (PNG, PDF or SVG)",
    )
    args = parser.parse_args()
    cfg, task = load_config(args.config)

    def report(count, medians):
        print(
            f"{count:>10,}" + "".join(f"  ({a:8.5f}, {b:8.5f})" for a, b in medians),
            flush=True,
        )

    print(f"{'Samples':>10}{'Linear':>22}{'Nonlinear':>22}{'Saturated':>22}")
    result = pendulum_sweep(cfg, **task, progress=report)
    print(f"LQR (angle, velocity)  {result.lqr.round(5)}")
    if args.output:
        np.savez(args.output, **result._asdict())
    if args.plot:
        plot_sweep(result, args.plot)


if __name__ == "__main__":
    main()
