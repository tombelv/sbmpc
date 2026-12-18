from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sbmpc import (
    BaseObjective,
    ControllerConfig,
    DiscreteModel,
    JaxRollout,
    MPCController,
    horizon_annealing,
    iteration_annealing,
)
from sbmpc.sampler import GaussianSampler
from sbmpc.solvers import cem, mppi


class Tracking(BaseObjective):
    def running_cost(self, x, u, r):
        return ((x - r) ** 2).sum() + 0.01 * (u @ u)

    def final_cost(self, x, r):
        return 20 * ((x - r) ** 2).sum()


def controller(**options):
    config = replace(ControllerConfig(8, [1.0], num_samples=64), **options)
    return MPCController(
        config, JaxRollout(lambda x, u, dt: x + dt * u, Tracking(), 0.1), (-1.0, 1.0)
    )


@pytest.mark.parametrize("beta", [0.1, 0.6, 1.0, 2.5])
def test_exponential_annealing(beta):
    # Equation (8) specifies variance. The sampler returns standard deviation.
    np.testing.assert_allclose(
        horizon_annealing(4, beta) ** 2,
        np.exp(-np.arange(4, 0, -1) / (4 * beta)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        iteration_annealing(3, beta) ** 2, np.exp(-np.arange(3) / (3 * beta)), rtol=1e-6
    )
    np.testing.assert_allclose(
        horizon_annealing(1, beta), [np.exp(-0.5 / beta)], rtol=1e-6
    )
    np.testing.assert_array_equal(iteration_annealing(1, beta), [1.0])
    for schedule in (horizon_annealing, iteration_annealing):
        np.testing.assert_array_equal(schedule(4, 0), np.ones(4))
        with pytest.raises(ValueError):
            schedule(0, beta)


@pytest.mark.parametrize("value", [-0.1, True, np.inf, np.nan, "linear"])
@pytest.mark.parametrize("schedule", [horizon_annealing, iteration_annealing])
def test_invalid_annealing(schedule, value):
    with pytest.raises(ValueError, match=schedule.__name__):
        schedule(4, value)
    with pytest.raises(ValueError, match=schedule.__name__):
        ControllerConfig(4, [0.3], **{schedule.__name__: value})


@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf, np.nan, "0.5"])
def test_invalid_antithetic_fraction(value):
    with pytest.raises(ValueError, match="antithetic"):
        ControllerConfig(4, [0.3], antithetic=value)


@pytest.mark.parametrize(
    "n,fraction,pairs",
    [
        (2, 1.0, 0),
        (8, True, 3),
        (9, False, 0),
        (9, 0.0, 0),
        (9, 0.5, 2),
        (9, 1.0, 4),
        (128, 0.75, 47),
        (129, 0.75, 48),
    ],
)
@pytest.mark.parametrize("knots", [None, 2])
def test_paired_annealed_perturbations(n, fraction, pairs, knots):
    config = ControllerConfig(
        6,
        [0.3],
        num_samples=n,
        num_control_points=knots,
        antithetic=fraction,
        num_iterations=3,
        horizon_annealing=0.25,
        iteration_annealing=0.5,
    )
    key = jax.random.key(10)
    mean = jnp.zeros((6, 1))
    sampler = GaussianSampler(config)
    samples = sampler.sample(
        key, mean, jnp.array(config.std_dev), -jnp.inf, jnp.inf, iteration=2
    )
    assert samples.shape == (n, 6, 1)
    np.testing.assert_array_equal(samples[0], mean)
    assert sampler.shape[0] == n - 1 - pairs
    if pairs:
        positive, negative = samples[1 : pairs + 1], samples[-pairs:]
        if knots:
            # Batched matrix products can round the interior points differently.
            np.testing.assert_array_equal(positive[:, [0, -1]], -negative[:, [0, -1]])
            np.testing.assert_allclose(positive, -negative, rtol=1e-6, atol=1e-8)
        else:
            np.testing.assert_array_equal(positive, -negative)

    k = knots or config.horizon
    scale = 0.3 * np.exp(-np.arange(k, 0, -1) / (2 * 0.25 * k) - 2 / (2 * 0.5 * 3))
    draws = sampler.shape[0]
    raw = np.asarray(jax.random.normal(key, (draws, 2 * k if knots else k, 1)))
    expected = raw[:, :k] * scale[:, None]
    actual = samples[1 : 1 + draws]
    if knots:
        actual = actual[:, [0, -1]]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("slope_scale", [0.0, 1.5])
@pytest.mark.parametrize("bound", [0.4, np.inf])
def test_hermite_values_and_tangents(slope_scale, bound):
    cfg = ControllerConfig(
        9,
        [0.5],
        num_samples=17,
        num_control_points=2,
        spline_slope_scale=slope_scale,
        horizon_annealing=1,
    )
    key = jax.random.key(42)
    mean = jnp.full((9, 1), 0.1)
    samples = GaussianSampler(cfg).sample(
        key, mean, jnp.array(cfg.std_dev), -bound, bound
    )
    z = np.asarray(jax.random.normal(key, (16, 4, 1)))[:, :, 0]
    std = 0.5 * np.exp([-0.5, -0.25])
    q = np.clip(0.1 + z[:, :2] * std, -bound, bound)
    limit = 2 * (bound - np.abs(q))
    m = np.clip(z[:, 2:] * std * slope_scale, -limit, limit)
    t = np.linspace(0, 1, 9)
    expected = (
        (2 * t**3 - 3 * t**2 + 1) * q[:, :1]
        + (t**3 - 2 * t**2 + t) * m[:, :1]
        + (-2 * t**3 + 3 * t**2) * q[:, 1:]
        + (t**3 - t**2) * m[:, 1:]
    )
    np.testing.assert_allclose(samples[1:, :, 0], expected, atol=2e-7)


def test_uneven_intervals_share_one_knot_derivative():
    # The middle knot is four steps from the left and three from the right.
    sampler = GaussianSampler(ControllerConfig(8, [1.0], num_control_points=3))
    np.testing.assert_array_equal(sampler.grid, [0, 4, 7])
    # A tangent of 4 at that knot gives a derivative of 1 per step on both sides.
    perturbation = sampler.basis @ jnp.array([0, 0, 0, 0, 4, 0])
    t = np.arange(4) / 4
    s = np.arange(4) / 3
    expected = np.r_[4 * (t**3 - t**2), 3 * (s**3 - 2 * s**2 + s)]
    np.testing.assert_allclose(perturbation, expected, atol=1e-7)


def test_spline_preserves_shifted_plan_and_inactive_input():
    cfg = ControllerConfig(
        8, [0.0, 0.5], num_samples=3, num_control_points=3, antithetic=1
    )
    mean = jnp.sin(jnp.arange(16, dtype=jnp.float32)).reshape(8, 2)
    samples = GaussianSampler(cfg).sample(
        jax.random.key(3), mean, jnp.array(cfg.std_dev), -5, 5
    )
    np.testing.assert_array_equal(samples[0], mean)
    np.testing.assert_array_equal(
        samples[:, :, 0], jnp.broadcast_to(mean[:, 0], (3, 8))
    )
    np.testing.assert_allclose(samples[1] + samples[2], 2 * mean, atol=2e-7)


def test_full_grid_disables_interpolation():
    full = controller(num_control_points=8, spline_slope_scale=2)
    np.testing.assert_array_equal(
        full.solve([0.0], [0.5]).controls, controller().solve([0.0], [0.5]).controls
    )


def test_single_iteration_default_ignores_iteration_annealing():
    base = controller(use_gains=True)
    assert base.config.num_iterations == 1
    annealed = controller(use_gains=True, iteration_annealing=0.01)
    for actual, expected in zip(annealed.solve([0.0], [0.5]), base.solve([0.0], [0.5])):
        np.testing.assert_array_equal(actual, expected)


def test_iteration_annealing_restarts_and_scales_final_feedback():
    # Replay each iteration with its own fixed standard deviation.
    multi = controller(num_iterations=3, iteration_annealing=0.5, use_gains=True)
    singles = [
        controller(std_dev=[std], use_gains=i == 2)
        for i, std in enumerate(np.exp(-np.arange(3) / 3))
    ]
    state = multi.state
    for x in (0.0, 0.1):
        for i, single in enumerate(singles):
            single.state = state
            expected = single.solve([x], [0.5], shift_guess=i == 2)
            state = single.state
        actual = multi.solve([x], [0.5])
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("knots", [None, 3])
def test_single_input_feedback(knots):
    c = controller(use_gains=True, num_control_points=knots, temperature=0.5)

    def command(x):
        c.reset()
        return c.solve([x], [0.6])

    gain = command(0.0).gains
    fd = (command(0.001).controls[0] - command(-0.001).controls[0]) / 0.002
    np.testing.assert_allclose(gain[:, 0], fd, rtol=0.002, atol=0.0001)


@pytest.mark.parametrize(
    "options", [{}, {"solver": "cem", "num_elites": 8, "num_iterations": 4}]
)
def test_bounds_reset_warm_start_and_reference(options):
    c = controller(num_control_points=4, **options)
    sol = c.solve([0.0], [1.0])
    assert sol.costs.shape == (64,) and sol.gains is None
    assert sol.controls.mean() > 0 and jnp.max(jnp.abs(sol.controls)) <= 1
    np.testing.assert_array_equal(c.state.mean[:-1], sol.controls[1:])
    np.testing.assert_array_equal(c.state.mean[-1], sol.controls[-1])
    c.reset()
    np.testing.assert_array_equal(
        sol.controls, c.solve([0.0], jnp.ones((9, 1))).controls
    )
    with pytest.raises(ValueError):
        c.solve([0.0], jnp.ones((8, 1)))


def test_exact_nominal_and_timestep():
    c = controller(horizon=1, initial_guess=[0.5])
    sol = c.solve([0.0], [[1.0], [2.0]])
    np.testing.assert_allclose(
        sol.costs[0], 0.1 * (1 + 0.01 * 0.25 + 20 * 1.95**2), rtol=1e-6
    )
    np.testing.assert_array_equal(c.state.mean, sol.controls)


def test_discrete_model_uses_next_state_directly():
    # The discrete-time linear system already includes the sampling period.
    def recurrence(x, u, dt):
        return 0.5 * x + u

    model: DiscreteModel = recurrence
    rollout = JaxRollout(model, Tracking(), dt=0.1)
    plans = jnp.array([[[1.0], [0.0]], [[-1.0], [2.0]]])
    costs, gradients = rollout.evaluate(
        jnp.array([2.0]), plans, jnp.zeros((3, 1)), gradients=True
    )
    # State sequences are (2, 2, 1) and (2, 0, 2). Sensitivities are (1, 1/2, 1/4).
    np.testing.assert_allclose(costs, [0.1 * 28.01, 0.1 * 84.05], rtol=1e-6)
    np.testing.assert_allclose(gradients, [[1.6], [2.4]], rtol=1e-6)


def test_distribution_updates():
    plans = jnp.array([[[0.0]], [[1.0]], [[3.0]]])
    costs = jnp.array([jnp.nan, 2.0, 1.0])
    plan, std = cem(plans[0], jnp.ones((1, 1)), plans, costs, 2, None)
    np.testing.assert_allclose(plan, 2.0)
    np.testing.assert_allclose(std, 1.0)
    mean, _ = mppi(plans[0], plans, costs, None, temperature=0.5)
    np.testing.assert_allclose(mean, (3 + np.exp(-2)) / (1 + np.exp(-2)))
    mean, gain = mppi(plans[0], plans, jnp.full((3,), jnp.nan), jnp.ones((3, 1)), 1.0)
    np.testing.assert_allclose(mean, 0.0)
    np.testing.assert_allclose(gain, 0.0)


def test_antithetic_from_toml(tmp_path):
    p = tmp_path / "task.toml"
    p.write_text("[controller]\nhorizon=8\nstd_dev=[0.1]\nantithetic=0.75\n")
    assert ControllerConfig.from_toml(p).antithetic == 0.75


def test_config(tmp_path):
    p = tmp_path / "task.toml"
    p.write_text("[controller]\nhorizon=8\nstd_dev=[0.1]\ntemperature=0.02\n")
    config = ControllerConfig.from_toml(p)
    assert config == ControllerConfig(8, [0.1], temperature=0.02)
    assert config._inverse_temperature == 50.0
    assert replace(config, temperature=0.5)._inverse_temperature == 2.0
    for opts in [
        {"num_samples": 1},
        {"num_control_points": 9},
        {"solver": "cem", "use_gains": True},
        {"solver": "cem", "num_elites": 2, "antithetic": 0.5},
        {"solver": "cem", "num_elites": 2, "iteration_annealing": 0.5},
        {"solver": "cem", "num_elites": 2, "horizon_annealing": 0.5},
        {"std_dev": [-1.0]},
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"temperature": np.inf},
        {"temperature": np.nan},
        {"temperature": True},
    ]:
        with pytest.raises(ValueError):
            replace(config, **opts)


def test_functional_update_is_replayable():
    c = controller()
    initial = c.state
    args = (initial, jnp.zeros(1), jnp.ones((9, 1)))
    a = c.update(*args)
    b = c.update(*args)
    assert c.state is initial
    assert jax.tree.all(jax.tree.map(jnp.array_equal, a, b))


def test_feedback_matches_fixed_final_proposal():
    c = controller(use_gains=True, num_iterations=3)
    first = controller(num_iterations=2)
    first.solve([0.0], [0.5], shift_guess=False)
    last = controller(use_gains=True)
    last.state = first.state
    expected = last.solve([0.0], [0.5])
    actual = c.solve([0.0], [0.5])
    np.testing.assert_allclose(actual.controls, expected.controls, atol=1e-6)
    np.testing.assert_allclose(actual.gains, expected.gains, atol=1e-6)


def test_large_sample_feedback_matches_float64_reduction():
    # When a bounded actuator saturates, many controls and cost sensitivities
    # are nearly identical. The gain depends on small deviations from the mean.
    n = 250_000
    i = np.arange(n)
    actions = np.where(i % 17 == 0, -0.42, -0.5).astype(np.float32)
    gradients = np.stack([115.0 + (i % 17) / 20, 97.0 + (i % 13) / 40], axis=1).astype(
        np.float32
    )
    costs = np.asarray((i % 21) * 0.2, np.float32)
    weights = np.exp(-2 * costs.astype(np.float64))
    weights /= weights.sum()
    expected = -2 * (weights * (actions - weights @ actions)) @ gradients
    plan, gain = jax.jit(mppi)(
        jnp.array([[-0.9]]),
        jnp.asarray(actions[:, None, None]),
        jnp.asarray(costs),
        jnp.asarray(gradients),
        temperature=0.5,
    )
    np.testing.assert_allclose(plan[0, 0], weights @ actions, atol=2e-6)
    np.testing.assert_allclose(gain[0], expected, atol=5e-5)


def test_annealing_cannot_freeze_active_updates():
    with pytest.raises(ValueError, match="float32"):
        controller(horizon_annealing=0.005)
    with pytest.raises(ValueError, match="float32"):
        controller(num_iterations=2, iteration_annealing=0.005, horizon_annealing=0.01)
    controller(num_iterations=1, iteration_annealing=0.001)


@pytest.mark.parametrize("scale", [-1, np.inf, np.nan, True])
def test_invalid_spline_slope_scale(scale):
    with pytest.raises(ValueError, match="spline_slope_scale"):
        controller(spline_slope_scale=scale)


def test_single_elite_keeps_exploring():
    c = controller(solver="cem", num_elites=1, num_iterations=4, num_control_points=3)
    solution = c.solve([0.0], [0.5])
    assert np.ptp(solution.costs) > 0
    stats = c.diagnostics(solution)
    assert stats.effective_sample_size == 1
    assert stats.max_weight == 1


@pytest.mark.parametrize("solver, elites", [("mppi", None), ("cem", 3)])
def test_diagnostics_and_failed_samples(solver, elites):
    c = controller(solver=solver, num_elites=elites, num_samples=4, temperature=0.5)
    sol = c.solve([0.0], [0.5])
    state = c.state
    stats = jax.jit(c.diagnostics)
    uniform = stats(sol._replace(costs=jnp.ones(4)))
    assert uniform.effective_sample_size == (elites or 4)
    assert uniform.valid_samples == 4
    invalid = stats(sol._replace(costs=jnp.full(4, jnp.nan)))
    assert (
        invalid.valid_samples
        == invalid.effective_sample_size
        == invalid.max_weight
        == 0
    )
    assert jnp.isposinf(invalid.best_cost)
    partial = stats(
        sol._replace(costs=jnp.array([0.0, 0.5 * jnp.log(3.0), jnp.inf, jnp.nan]))
    )
    assert partial.valid_samples == 2 and partial.best_cost == 0
    np.testing.assert_allclose(partial.max_weight, 0.75 if solver == "mppi" else 0.5)
    np.testing.assert_allclose(
        partial.effective_sample_size, 1.6 if solver == "mppi" else 2.0, rtol=1e-6
    )
    assert c.state is state


def test_failed_rollouts_do_not_corrupt_controls_or_gains():
    mean = jnp.array([[0.25]])
    samples = jnp.array([[[jnp.nan]], [[0.5]]])
    costs = jnp.array([jnp.inf, 1.0])
    gradients = jnp.array([[jnp.nan], [1.0]])
    plan, gain = mppi(mean, samples, costs, gradients, 1.0)
    np.testing.assert_array_equal(plan, [[0.5]])
    np.testing.assert_array_equal(gain, [[0.0]])
    plan, gain = mppi(mean, samples, jnp.full(2, jnp.inf), gradients, 1.0)
    np.testing.assert_array_equal(plan, mean)
    np.testing.assert_array_equal(gain, [[0.0]])
    std = jnp.ones_like(mean)
    plan, scale = cem(mean, std, samples, costs, 2, None)
    np.testing.assert_array_equal(plan, [[0.5]])
    np.testing.assert_array_equal(scale, std)
