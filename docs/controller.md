# Controller settings

The `[controller]` table takes the same arguments as
[`ControllerConfig`](../sbmpc/config.py). The settings below reproduce
the [Feedback-MPPI example](../README.md#feedback-mppi-example).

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

If the application already reads the file, use
`ControllerConfig.from_mapping(spec["controller"])`.

## Shared parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `horizon` | Required | $H$ control intervals. The reference window has $H+1$ rows. |
| `std_dev` | Required | Noise standard deviation in the units of each input. Zero disables noise on that input. |
| `solver` | `"mppi"` | `"mppi"` or `"cem"` |
| `num_samples` | `1000` | $N\ge 2$ per iteration, including one nominal sequence. |
| `num_iterations` | `1` | Optimization iterations per solve. |
| `num_control_points` | Omitted | $M$ spline knots, $2\le M\le H$. Omit for independent time steps. |
| `initial_guess` | Zeros | One command repeated across the horizon at reset. |
| `seed` | `420` | Random seed. Calling `reset()` restarts the random number generator. |

### Spline interpolation

The [sampler](../sbmpc/sampler/gaussian.py) fits a natural cubic spline to
the noise at the knots. It then adds the interpolated noise to the nominal
input sequence and clips the result. This lets us shift the full solution
between MPC updates without fitting a spline to it.

Two knots give linear interpolation. To sample independently at each
time step, omit `num_control_points` or set it equal to `horizon`.

## MPPI parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `temperature` | `1.0` | Finite, positive cost scale $\lambda$. |
| `use_gains` | `false` | Compute the [feedback gain](rollouts.md#feedback-gains) for the first input. |
| `antithetic` | `0.0` | Fraction of paired perturbations, $0\le p\le1$. |
| `horizon_annealing` | `0.0` | Relative reduction in `std_dev` at the first knot, $0\le a<1$. |
| `iteration_annealing` | `0.0` | Relative reduction in `std_dev` on the last iteration, $0\le b<1$. |

### MPPI weights

In the [MPPI update](../sbmpc/solvers/mppi.py), $U_i$ is the input
sequence after clipping and $J_i$ is the cost returned by the rollout.
For `JaxRollout`, $J_i$ [includes the sampling period](rollouts.md#constraints-and-time-scaling).

$$
w_i = \frac{\exp(-J_i/\lambda)}{\sum_j \exp(-J_j/\lambda)},
\qquad U_{\mathrm{new}} = \sum_i w_i U_i.
$$

### Antithetic sampling

One of the $N$ samples is always the nominal sequence. The sampler
draws $\lfloor p(N-1)/2\rfloor$ perturbations and includes each with
both signs. Clipping can break the symmetry.

For example, `num_samples = 128` and `antithetic = 1.0` leave room for
63 pairs and one unpaired sample in addition to the nominal sequence.

### Linear annealing

The two coefficients act on `std_dev` before interpolation.
For $M$ knots and $I$ iterations, the standard deviation at knot $k$
and iteration $j$ (both starting at zero) is

$$
\sigma_{k,j}=\sigma
\left(1-a+a\frac{k}{M-1}\right)
\left(1-b\frac{j}{I-1}\right).
$$

Without interpolation, $M=H$. A single knot or a single iteration gives
a factor of 1 in the corresponding term. The iteration index resets at
each MPC update.

The two factors are available separately as `sbmpc.horizon_annealing(M, a)`
and `sbmpc.iteration_annealing(I, b)`.

## Cross-entropy method

With `solver = "cem"`, set `num_elites` between 1 and $N-1$. The
[CEM solver](../sbmpc/solvers/cem.py) updates the mean at every time step
and estimates the standard deviation at the knots. If only one elite has
a finite cost, its input sequence becomes the mean and the standard
deviation stays unchanged.

Only the mean carries over to the next MPC update. The standard deviation
starts from `std_dev` each time. CEM ignores `temperature`. Feedback,
antithetic sampling and annealing are specific to MPPI.

## Solve and reset

`MPCController(config, rollout, input_bounds=(lower, upper))` accepts
scalar or per-input bounds. The default is unbounded.
`solve(state, reference)` casts both inputs to `float32` and broadcasts a
constant reference vector to $H+1$ rows.

| Result | Shape | Contents |
| --- | --- | --- |
| `solution.controls` | `(H, nu)` | Input sequence after the final update |
| `solution.gains` | `(nu, nx)` or `None` | Feedback gain for `controls[0]` |
| `solution.costs` | `(N,)` | Sample costs from the last iteration |

By default, the controller shifts the solution by one step and repeats
the last input to initialize the next solve.
Pass `shift_guess=False` when solving again at the same time step.
`reset()` restores `initial_guess`. To supply a different guess, pass
one input vector or a full sequence to `reset(guess)`.

If you manage the solver state yourself, call the compiled update directly.

```python
next_state, solution = controller.update(controller.state, x, references)
```

This leaves `controller.state` unchanged. Both arrays must be `float32`
and `references` must contain all $H+1$ rows.

## Solver diagnostics

`controller.diagnostics(solution)` uses the sample costs from the last
iteration. Calling `solve` alone skips this computation.

| Field | Meaning |
| --- | --- |
| `valid_samples` | Number of finite costs |
| `best_cost` | Minimum finite cost |
| `effective_sample_size` | $1/\sum_i w_i^2$ for MPPI, number of valid elites for CEM |
| `max_weight` | Largest normalized weight |

Both solvers discard samples with nonfinite costs. If all samples fail,
the input sequence stays unchanged for that iteration and the feedback
gain is zero when requested. In this case `best_cost` is $+\infty$ and
the other statistics are zero.
