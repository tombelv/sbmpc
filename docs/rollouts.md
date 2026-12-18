# Models, costs and feedback

[Quick start](../README.md) · [Controller settings](controller.md)

## Discrete-time models

`JaxRollout(step, objective, dt)` calls `step(x, u, dt)` once per control
interval. The JAX function must preserve the state shape and dtype.
For models with internal integration steps, pass the **control period**
as `dt` and subdivide it inside `step`.

For a discrete-time linear system with fixed matrices, `step` can
return `A @ x + B @ u`. Set `dt` to the discretization period for cost scaling.

## Quadratic costs

`QuadraticCost(residual, weight)` evaluates $r^\top W r$. The residual
returns a scalar or 1D array. Weights can be scalar, diagonal (1D) or
symmetric (2D). The [implementation](../sbmpc/objective.py) computes the gradient with
a vector–Jacobian product using $2Wr$.

`QuadraticObjective(running=..., terminal=...)` accepts one term or a
sequence for each argument. Running residuals take `(x, u, ref)` and
terminal residuals take `(x, ref)`. The terminal cost defaults to zero.

## Constraints and time scaling

For custom objectives, implement `BaseObjective.running_cost(x, u, ref)`
and optionally `final_cost(x, ref)`. Return inequalities $g\le0$ from
`constraints(x, u, ref)` and `terminal_constraints(x, ref)`.
The default `make_barrier` adds 1,000 per positive component, independent
of violation magnitude. Use `input_bounds` for hard command limits.

`JaxRollout` evaluates each running cost **before** advancing the state.
The control period $T$ multiplies the terminal cost and constraint
penalties as well as the running costs.

$$
J = T\left(\sum_{k=0}^{H-1}\ell(x_k,u_k,r_k)+\ell_f(x_H,r_H)\right).
$$

Changing `dt` changes the cost scale relative to MPPI `temperature`.

## Custom rollouts

Implement [`Rollout.evaluate(state, controls, reference, *, gradients)`](../sbmpc/rollout.py)
inside JAX-compiled code. All $N$ sequences share the same initial state
and reference window.

| Array | Shape | Convention |
| --- | --- | --- |
| `state` | `(nx,)` | Initial state |
| `controls` | `(N, H, nu)` | Bounded sequences, sample axis first |
| `reference` | `(H + 1, nr)` | Terminal reference at index `H` |
| `costs` | `(N,)` | One scalar per sequence, including time scaling |
| `cost_gradients` | `(N, nx)` | Derivatives with respect to the initial state |

Return `(costs, None)` for `gradients=False` and
`(costs, cost_gradients)` for `gradients=True`. The controller applies
no additional time scaling.

## Feedback gains

`use_gains=True` requests cost gradients only on the last MPPI iteration.
The [solver](../sbmpc/solvers/mppi.py) holds the sampled sequences fixed
and differentiates their [weights](controller.md#mppi-weights).
Here $g_i=\nabla_{x_0}J_i$ and $\delta u_{i,0}$ is the first-command
perturbation after clipping.

$$
\nabla_{x_0}w_i = -\frac{w_i}{\lambda}
\left(g_i-\sum_j w_j g_j\right),
\qquad
K = \sum_i \delta u_{i,0}\left(\nabla_{x_0} w_i\right)^\top.
$$

`solution.gains` is a single matrix for the first command. Its sign
convention is $u=u_{\mathrm{nom}}+K(x_{\mathrm{meas}}-x_{\mathrm{nom}})$.
The caller propagates the nominal state and clips the corrected command.
See the [playground simulation loop](https://github.com/tombelv/playground/blob/main/simulation/runner.py).
