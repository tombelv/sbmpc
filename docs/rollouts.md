# Models, costs and feedback

## Discrete-time models

In `JaxRollout(step, objective, dt)`, `dt` is the control period.
One call to `step(x, u, dt)` must advance the model by that amount and
return a state with the same shape and dtype as `x`. If the integrator
needs a smaller timestep, take several steps inside `step`.

For a discrete-time linear system with fixed matrices, `step` can
return `A @ x + B @ u`. The rollout still needs `dt` to scale the cost.

## Quadratic costs

`QuadraticCost(residual, weight)` evaluates $r^\top W r$. The residual
returns a scalar or 1D array. Weights can be scalar, diagonal (1D) or
symmetric (2D). For feedback, the [cost derivative](../sbmpc/objective.py) propagates
$2Wr$ through the residual.

`QuadraticObjective(running=..., terminal=...)` accepts one term or a
sequence for each argument. Running residuals take `(x, u, ref)` and
terminal residuals take `(x, ref)`. The terminal cost defaults to zero.

## Constraints and time scaling

For custom objectives, implement `BaseObjective.running_cost(x, u, ref)`
and optionally `final_cost(x, ref)`. Return inequalities $g\le0$ from
`constraints(x, u, ref)` and `terminal_constraints(x, ref)`.
By default, `make_barrier` adds 1,000 for each violated inequality,
regardless of the size of the violation. For hard input limits, set
`input_bounds` on the controller.

`JaxRollout` evaluates the running cost at the start of each interval.
The factor $T$ applies to the entire cost, including the terminal term
and constraint penalties.

$$
J = T\left(\sum_{k=0}^{H-1}\ell(x_k,u_k,r_k)+\ell_f(x_H,r_H)\right).
$$

Changing `dt` changes the cost scale relative to MPPI `temperature`.

## Custom rollouts

The controller calls [`rollout.evaluate(state, controls, reference, gradients=...)`](../sbmpc/rollout.py)
from within `jax.jit`. All $N$ samples start from the same state and
use the same reference.

| Array | Shape | Contents |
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
Here $g_i=\nabla_{x_0}J_i$ and $\delta u_{i,0}$ is the perturbation of
the first input after clipping.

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
