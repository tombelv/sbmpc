# Controller settings

[Quick start](../README.md) · [Models and feedback](rollouts.md) · [Benchmark](experiments.md)

## Load a configuration

[`ControllerConfig`](../sbmpc/config.py) accepts the same fields in Python
and in a TOML `[controller]` table.

```toml
[controller]
horizon = 25
std_dev = [0.5]
temperature = 0.5
use_gains = true
```

```python
from sbmpc import ControllerConfig

config = ControllerConfig.from_toml("controller.toml")
```

For parsed TOML, pass the inner table to `ControllerConfig.from_mapping(spec["controller"])`.

## Shared parameters

| Field | Default | Convention |
| --- | --- | --- |
| `horizon` | Required | $H$ control intervals. The reference window has $H+1$ rows. |
| `std_dev` | Required | One finite, nonnegative standard deviation per input, in command units. |
| `solver` | `"mppi"` | `"mppi"` or `"cem"` |
| `num_samples` | `1000` | $N\ge 2$ per iteration, including one nominal sequence. |
| `num_iterations` | `1` | Optimization iterations per solve. |
| `num_control_points` | Omitted | $M$ spline knots, $2\le M\le H$. Omit for independent time steps. |
| `initial_guess` | Zeros | One command repeated across the horizon at reset. |
| `seed` | `420` | Nonnegative integer. `reset()` restarts the random stream. |

### Spline interpolation

The [sampler](../sbmpc/sampler/gaussian.py) interpolates **perturbations**
with a natural cubic spline, adds them to the full nominal plan and clips
each input. The shifted plan need not lie on the spline. Two knots give
linear interpolation. Omit `num_control_points` or set it to `horizon`
to disable interpolation.

## MPPI parameters

| Field | Default | Convention |
| --- | --- | --- |
| `temperature` | `1.0` | Finite, positive cost scale $\lambda$. |
| `use_gains` | `false` | Compute the [first-command gain](rollouts.md#feedback-gains) on the final iteration. |
| `antithetic` | `0.0` | Fraction of perturbations to pair, $0\le p\le1$. |
| `horizon_annealing` | `0.0` | Fractional noise reduction at the first knot, $0\le a<1$. |
| `iteration_annealing` | `0.0` | Fractional noise reduction on the final iteration, $0\le b<1$. |

### MPPI weights

The [MPPI update](../sbmpc/solvers/mppi.py) uses the bounded sequences
$U_i$ and [time-scaled costs](rollouts.md#constraints-and-time-scaling) $J_i$.

$$
w_i = \frac{\exp(-J_i/\lambda)}{\sum_j \exp(-J_j/\lambda)},
\qquad U_{\mathrm{new}} = \sum_i w_i U_i.
$$

### Antithetic sampling

The sampler forms $\lfloor p(N-1)/2\rfloor$ pairs with opposite
perturbations before clipping. At $N=128$ and $p=1$, the batch contains
63 pairs, one independent perturbation and the nominal plan.
Input saturation can break pair symmetry.

### Linear annealing

The sampler scales `std_dev` before interpolation. With $M$ knots and
$I$ iterations, knot $k$ and iteration $j$ are indexed from zero.

$$
\sigma_{k,j}=\sigma
\left(1-a+a\frac{k}{M-1}\right)
\left(1-b\frac{j}{I-1}\right).
$$

Without interpolation, $M=H$. For a single knot the first factor is 1.
For a single iteration the second is 1. Each solve restarts the schedule.
`sbmpc.horizon_annealing(M, a)` and `sbmpc.iteration_annealing(I, b)`
return the multipliers.

## Cross-entropy method

With `solver = "cem"`, set `num_elites` between 1 and $N-1$. The
[CEM update](../sbmpc/solvers/cem.py) fits the mean over the full control
sequence and the standard deviations at the sampling knots. One finite
elite updates the mean and preserves the current spread. Each solve starts
with `std_dev`. CEM ignores `temperature` and requires gains, pairing and
annealing to be disabled.

## Solve and reset

`MPCController(config, rollout, input_bounds=(lower, upper))` accepts
scalar or per-input bounds. The default is unbounded.
`solve(state, reference)` casts both inputs to `float32` and broadcasts a
constant reference vector to $H+1$ rows.

| Result | Shape | Convention |
| --- | --- | --- |
| `solution.controls` | `(H, nu)` | Bounded plan, first command at index 0 |
| `solution.gains` | `(nu, nx)` or `None` | First-command gain |
| `solution.costs` | `(N,)` | Sample costs from the last iteration |

`solve` shifts the warm start by one interval and repeats the last command.
Use `shift_guess=False` to retain the full plan. `reset(guess)` accepts
one command or a full plan. `reset()` uses `initial_guess`.

For explicit solver state, call the compiled
`next_state, solution = controller.update(controller.state, x, references)`
with `float32` arrays and the full reference window. This leaves
`controller.state` unchanged.

## Solver diagnostics

With the [tracking example](../README.md#solve-a-tracking-problem), request
statistics for the last iteration with `controller.diagnostics(solution)`.

| Field | Meaning |
| --- | --- |
| `valid_samples` | Number of finite costs |
| `best_cost` | Minimum finite cost |
| `effective_sample_size` | $1/\sum_i w_i^2$ for MPPI, number of valid elites for CEM |
| `max_weight` | Largest normalized weight |

Both solvers exclude nonfinite costs. If every sample fails, the solver
retains the plan from the start of that iteration and returns zero gains
when enabled. `best_cost` is $+\infty$ and all other statistics are zero.
