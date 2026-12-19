import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sbmpc import (
    ControllerConfig,
    JaxRollout,
    MPCController,
    QuadraticCost,
    QuadraticObjective,
    WarpRollout,
)

mj = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytest.importorskip("warp")


@pytest.fixture(scope="module")
def system():
    m = mj.MjModel.from_xml_string("""<mujoco><option timestep=".02" gravity="0 0 0"/>
    <worldbody><body><joint name="x" type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/></body></worldbody>
    <actuator><motor joint="x"/></actuator></mujoco>""")

    objective = QuadraticObjective(
        running=[QuadraticCost(lambda x, u, r: x), QuadraticCost(lambda x, u, r: u)],
        terminal=QuadraticCost(lambda x, r: x, 5.0),
    )
    w = WarpRollout(m, objective, 3, 3, True)
    return m, w


def test_warp_rejects_mismatched_buffers(system):
    _, w = system
    x, u, r = jnp.zeros(2), jnp.zeros((3, 4, 1)), jnp.zeros((5, 1))
    with pytest.raises(ValueError, match="state"):
        w.evaluate(x[:1], u, r, gradients=False)
    with pytest.raises(ValueError, match="controls"):
        w.evaluate(x, u[:2], r, gradients=False)
    with pytest.raises(ValueError, match="controls"):
        w.evaluate(x, u[:, :, :0], r, gradients=False)
    with pytest.raises(ValueError, match="controls"):
        w.evaluate(x, u[:, :0], r[:1], gradients=False)
    with pytest.raises(ValueError, match="reference"):
        w.evaluate(x, u, r[:-1], gradients=False)


def test_single_interval_with_independent_initial_states(system):
    _, rollout = system
    q = jnp.array([[0.1], [0.2], [-0.3]])
    v = jnp.array([[-0.4], [0.5], [0.6]])
    u = jnp.array([[0.7], [-0.8], [0.9]])
    qs, vs = jax.jit(rollout.forward)(q, v, u)
    np.testing.assert_array_equal(qs[:3], q)
    np.testing.assert_array_equal(vs[:3], v)
    np.testing.assert_allclose(vs[-3:], v + rollout.dt * u / 2, atol=1e-6)
    dq, dv = jax.jit(rollout.backward)(qs, vs, u, q, v)
    np.testing.assert_allclose(dq, q, atol=1e-6)
    np.testing.assert_allclose(dv, v + rollout.dt * q, atol=1e-6)


@pytest.mark.parametrize("substeps", [1, 3])
def test_horizon_replay_with_changing_references_and_controls(system, substeps):
    m, _ = system
    objective = QuadraticObjective(
        running=QuadraticCost(lambda x, u, r: x - r + 0.3 * u),
        terminal=QuadraticCost(lambda x, r: x - r, 2.0),
    )
    warp = WarpRollout(m, objective, 3, substeps, use_gains=True)

    def step(x, u, dt):
        # Semi-implicit Euler for the 2 kg sliding mass.
        q, v = x
        for _ in range(substeps):
            v += (dt / substeps) * u[0] / 2
            q += (dt / substeps) * v
        return jnp.stack([q, v])

    exact = JaxRollout(step, objective, warp.dt)

    @jax.jit
    def evaluate(x, u, r):
        cost_only, _ = warp.evaluate(x, u, r, gradients=False)
        cost, grad = warp.evaluate(x, u, r, gradients=True)
        return cost_only, cost, grad

    for h, scale in [(4, 1.0), (1, 0.5), (4, -0.75)]:
        x = jnp.array([0.3, -0.2]) * scale
        u = jnp.linspace(-1.0, 1.0, 3 * h).reshape(3, h, 1) * scale
        r = jnp.linspace(-0.2, 0.3, (h + 1) * 2).reshape(h + 1, 2) + scale
        cost_only, cost, grad = evaluate(x, u, r)
        expected, derivative = exact.evaluate(x, u, r, gradients=True)
        np.testing.assert_allclose(cost_only, expected, atol=1e-6)
        np.testing.assert_allclose(cost, expected, atol=1e-6)
        np.testing.assert_allclose(grad, derivative, atol=1e-6)

    # A single solve runs cost-only iterations before the final feedback pass.
    cfg = ControllerConfig(
        r.shape[0] - 1, [0.2], num_samples=3, num_iterations=3, use_gains=True
    )
    actual = MPCController(cfg, warp).solve(x, r)
    expected = MPCController(cfg, exact).solve(x, r)
    np.testing.assert_allclose(actual.costs, expected.costs, atol=1e-6)
    np.testing.assert_allclose(actual.controls, expected.controls, atol=1e-6)
    np.testing.assert_allclose(actual.gains, expected.gains, atol=1e-6)


def test_warp_independent_costs_and_adjoints(system):
    m, w = system
    u = jnp.arange(12, dtype=jnp.float32).reshape(3, 4, 1) / 5
    f = jax.jit(lambda x: w.evaluate(x, u, jnp.zeros((5, 1)), gradients=True))
    x = jnp.array([0.2, -0.5])
    cost, grad = f(x)
    expected = []
    for plan in np.asarray(u):
        d = mj.MjData(m)
        d.qpos[0], d.qvel[0] = x
        c = 0
        for action in plan:
            c += d.qpos @ d.qpos + d.qvel @ d.qvel + action @ action
            d.ctrl[:] = action
            mj.mj_step(m, d, nstep=3)
        expected.append(0.06 * (c + 5 * (d.qpos @ d.qpos + d.qvel @ d.qvel)))
    np.testing.assert_allclose(cost, expected, rtol=1e-5)
    for i in range(2):
        delta = jnp.eye(2)[i] * 0.001
        fd = (f(x + delta)[0] - f(x - delta)[0]) / 0.002
        np.testing.assert_allclose(grad[:, i], fd, atol=1e-4, rtol=0.001)
    np.testing.assert_array_equal(cost, f(x)[0])

    # Keep proposals fixed when checking the analytic MPPI contraction.
    controller = MPCController(
        ControllerConfig(4, [1.0], num_samples=3, use_gains=True), w
    )

    def solve(state):
        controller.reset()
        return controller.solve(state, [0.0])

    gain = solve(x).gains
    for i in range(2):
        delta = jnp.eye(2)[i] * 0.001
        fd = (solve(x + delta).controls[0] - solve(x - delta).controls[0]) / 0.002
        np.testing.assert_allclose(gain[:, i], fd, atol=1e-4, rtol=0.003)
