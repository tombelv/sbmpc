# Models, costs and feedback

[Quick start](../README.md) · [Controller settings](controller.md)

## Discrete-time models

A model predicts the next state $x_{k+1}$ from the current state $x_k$
and the control input $u_k$ held for one sampling period $T$. Pass a
JAX-compatible function `step(x, u, dt)` to `JaxRollout`, with `dt` set
to $T$ in seconds. Return a state with the same shape and data type as `x`.

In the [quick start](../README.md#solve-a-tracking-problem), the input
is a velocity command, so the position evolves as $x_{k+1} = x_k + T u_k$.

For a **discrete-time linear system**, the state update is

$$
x_{k+1} = A x_k + B u_k.
$$

For example, a double integrator has position $p_k$, velocity $v_k$ and
acceleration input $u_k$. Holding the acceleration constant over one
sampling period gives

$$
x_k = \begin{bmatrix} p_k \\ v_k \end{bmatrix},
\qquad
A = \begin{bmatrix} 1 & T \\ 0 & 1 \end{bmatrix},
\qquad
B = \begin{bmatrix} T^2/2 \\ T \end{bmatrix}.
$$

The following function constructs both matrices from the sampling period
passed by `JaxRollout`.

```python
import jax.numpy as jnp


def step(x, u, dt):
    A = jnp.array([[1.0, dt], [0.0, 1.0]])
    B = jnp.array([[0.5 * dt**2], [dt]])
    return A @ x + B @ u
```

For a 50 ms sampling period, use `JaxRollout(step, objective, dt=0.05)`.
For nonlinear dynamics, `step` can integrate the equations of motion over
the same interval.

## Quadratic costs

For a position target, the tracking error is $r = p - p_{\mathrm{ref}}$.
The function `residual` can also compute a nonlinear error, such as the
distance between a robot's end effector and a target. For a residual $r$
and weight $W$, `QuadraticCost(residual, weight)` evaluates

$$
\ell = r^\top W r.
$$

Choose $W$ according to the error you want to penalize.

- A scalar gives every component the same weight.
- A vector sets the diagonal of $W$. For example, `[10, 10, 1]` penalizes
  a 1 cm error in $x$ or $y$ ten times as much as a 1 cm error in $z$.
- A symmetric matrix lets you include cross terms.

For Feedback-MPPI, JAX computes the cost gradient without forming the
full Jacobian $J_r$.

$$
\nabla_x \ell = 2 J_r^\top W r,
\qquad J_r = \frac{\partial r}{\partial x}.
$$

`QuadraticObjective` accepts one or more terms for the running cost and
an optional terminal cost. To mix quadratic and other costs, call
`QuadraticCost` inside your own `BaseObjective`.

## Constraints and time scaling

For custom costs, subclass `BaseObjective` and implement
`running_cost(x, u, ref)`. The optional `final_cost(x, ref)` defaults to zero.
Write each inequality as $g \le 0$. Return its value from
`constraints(x, u, ref)` or `terminal_constraints(x, ref)`.
For example, a joint angle limit $q \le q_{\max}$ gives $g = q - q_{\max}$.
By default, `make_barrier` adds 1,000 to the cost for each violated
constraint. This penalty allows violations. Use `input_bounds` to enforce
hard limits on control inputs.

`JaxRollout` evaluates the running cost $\ell$ before each state update.
For a horizon of $H$ steps, it scales both the running costs and the
terminal cost $\ell_f$ by the sampling period $T$, including any penalties.

$$
J = T \left(\sum_{k=0}^{H-1} \ell(x_k, u_k) + \ell_f(x_H)\right).
$$

Changing `dt` therefore affects the MPPI weights at a fixed temperature.

## Custom rollouts

A rollout simulates a sequence of control inputs and computes its cost.
To use your own simulator, implement
`rollout.evaluate(state, controls, reference, gradients=...)`. The controller
calls this function from JAX-compiled code. Start all $N$ trajectories
from the same state and simulate $H$ control intervals for each one.

Here `nx`, `nu` and `nr` are the dimensions of the state, input and
reference vectors.

| Argument or result | Shape | Meaning |
| --- | --- | --- |
| `state` | `(nx,)` | Initial state |
| `controls` | `(N, H, nu)` | Control sequences after applying input limits |
| `reference` | `(H + 1, nr)` | Running and terminal targets |
| `costs` | `(N,)` | Total cost of each trajectory |
| Cost gradients | `(N, nx)` | Derivative of each cost with respect to the initial state |

Return `(costs, None)` when `gradients=False` and `(costs, cost_gradients)`
when `gradients=True`. See the [Python interface](../sbmpc/rollout.py).

## Feedback gains

Set `use_gains=True` to compute the feedback gain $K$ for the first
command. Between MPC updates, use the difference between the measured
and nominal states to correct the command.

$$
u = u_{\mathrm{nom}} + K \left(x_{\mathrm{meas}} - x_{\mathrm{nom}}\right).
$$

Apply the input limits to the corrected command. For trajectory $i$, let $J_i$ be its total cost and $w_i$ its
[MPPI weight](controller.md#mppi-weights). Let $\delta u_{i,0}$ be the
difference between its first command and the nominal first command after
applying input limits.

With temperature $\lambda$, the gradient of each weight with respect to
the initial state $x_0$ is

$$
g_i = \nabla_{x_0} J_i,
\qquad
\nabla_{x_0} w_i =
-\frac{w_i}{\lambda}
\left(g_i - \sum_{j=1}^{N} w_j g_j\right).
$$

Feedback-MPPI combines these gradients to compute the gain for the first
command.

$$
K = \sum_{i=1}^{N} \delta u_{i,0} \left(\nabla_{x_0} w_i\right)^\top.
$$

Each row of $K$ corresponds to a control input and each column to a state
variable. With multiple iterations, the controller computes this gain only
on the last iteration. It holds the sampled control sequences fixed when
differentiating their costs and weights.
