import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sbmpc import BaseObjective, JaxRollout, QuadraticCost, QuadraticObjective


@pytest.mark.parametrize("weight", [2.5, [0.7, 2.0], [[2.0, -0.5], [-0.5, 1.0]]])
def test_nonlinear_residual_derivatives(weight):
    def residual(x, u, target):
        return jnp.array([jnp.sin(x[0]) + u[0], x[0] * x[1] - u[0] ** 2]) - target

    cost = QuadraticCost(residual, weight)
    x, u, target = jnp.array([0.3, -1.2]), jnp.array([0.4]), jnp.array([0.9, 0.3])
    matrix = (
        jnp.asarray(weight) * jnp.eye(2) if np.ndim(weight) < 2 else jnp.asarray(weight)
    )
    r = residual(x, u, target)
    seed = 2 * matrix @ r
    jac_x = jnp.array([[jnp.cos(x[0]), 0.0], [x[1], x[0]]])
    jac_u = jnp.array([[1.0], [-2 * u[0]]])
    value, grads = jax.jit(jax.value_and_grad(cost, argnums=(0, 1, 2)))(x, u, target)
    np.testing.assert_allclose(value, r @ matrix @ r, rtol=1e-6)
    for actual, expected in zip(grads, (jac_x.T @ seed, jac_u.T @ seed, -seed)):
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_allclose(jax.jacfwd(cost)(x, u, target), grads[0], atol=1e-6)


def test_rollout_matches_direct_cost_and_gradient():
    class Barrier(QuadraticObjective):
        def constraints(self, x, u, r):
            return x[0] - 0.1

        def make_barrier(self, g):
            return 3 * jnp.maximum(g, 0.0) ** 2

    class Direct(BaseObjective):
        def running_cost(self, x, u, r):
            return (
                2 * (jnp.sin(x[0]) - r[0]) ** 2
                + 0.1 * (u @ u)
                + 3 * jnp.maximum(x[0] - 0.1, 0.0) ** 2
            )

        def final_cost(self, x, r):
            return (x - r) @ jnp.array([[3.0, 1.0], [1.0, 2.0]]) @ (x - r)

    def step(x, u, dt):
        return x + dt * jnp.array([x[1] + u[0], jnp.sin(x[0])])

    objective = Barrier(
        running=[
            QuadraticCost(lambda x, u, r: jnp.sin(x[0]) - r[0], 2.0),
            QuadraticCost(lambda x, u, r: u, 0.1),
        ],
        terminal=QuadraticCost(lambda x, r: x - r, [[3.0, 1.0], [1.0, 2.0]]),
    )
    x = jnp.array([0.25, -0.5])
    controls = jnp.linspace(-1.0, 1.0, 12).reshape(3, 4, 1)
    reference = jnp.linspace(0.1, 0.3, 10).reshape(5, 2)
    args = (x, controls, reference)
    rollout = JaxRollout(step, objective, 0.1)
    actual = jax.jit(lambda *args: rollout.evaluate(*args, gradients=True))(*args)
    expected = JaxRollout(step, Direct(), 0.1).evaluate(*args, gradients=True)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        rollout.evaluate(*args, gradients=False)[0], actual[0], rtol=1e-6
    )


@pytest.mark.parametrize(
    "weight", [np.nan, [1.0, np.inf], [], [[1.0, 2.0]], [[1.0, 2.0], [3.0, 4.0]]]
)
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        QuadraticCost(lambda x: x, weight)


def test_single_term_and_shapes():
    objective = QuadraticObjective(QuadraticCost(lambda x, u, r: x - r, [2.0, 0.5]))
    x, r = jnp.ones(2), jnp.zeros(2)
    assert objective.running_cost(x, None, r) == 2.5
    assert objective.final_cost(x, r) == 0
    with pytest.raises(ValueError, match="Residual shape"):
        objective.running_cost(x[:1], None, r[:1])
