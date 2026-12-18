# Controller settings

[Quick start](../README.md) · [Models and feedback](rollouts.md) · [Quadrotor benchmark](experiments.md)

## Load a configuration

`ControllerConfig` requires a prediction horizon and a noise standard
deviation for each control input. For a single input, start with
`ControllerConfig(horizon=25, std_dev=[0.5])`.

Python and TOML use the same field names. To configure Feedback-MPPI,
save this example as `controller.toml`.

```toml
[controller]
solver = "mppi"
horizon = 25
num_samples = 1000
num_iterations = 1
std_dev = [0.5]
temperature = 0.5
use_gains = true
seed = 420
```

```python
from sbmpc import ControllerConfig

config = ControllerConfig.from_toml("controller.toml")
```

For a TOML file parsed into a dictionary `spec`, use
`ControllerConfig.from_mapping(spec["controller"])`.

## Shared parameters

At each update, the controller samples control sequences around a
**nominal sequence**, predicts the resulting motion and evaluates the
cost of each trajectory. The first solve starts from `initial_guess`.
Subsequent solves use a [warm start](#solve-and-reset).

| Field | Default | Meaning |
| --- | --- | --- |
| `horizon` | Required | Number of control intervals $H$. For sampling period $T$, the controller predicts $HT$ seconds ahead. |
| `std_dev` | Required | Standard deviation of the noise added to each control input. Give one finite, nonnegative value per input in its own units. |
| `solver` | `"mppi"` | Choose `"mppi"` or `"cem"`. |
| `num_samples` | `1000` | Trajectories per iteration, including the nominal trajectory. Minimum 2. |
| `num_iterations` | `1` | Number of optimization iterations per control update. |
| `num_control_points` | Omitted | Number of spline knots, from 2 through `horizon`. Omit to sample each time step independently. |
| `initial_guess` | Zeros | One command vector repeated over the horizon at reset. |
| `seed` | `420` | Nonnegative integer seed for repeatable sampling. |

### Spline interpolation

With fewer control points than time steps, the controller samples noise at
the control points and interpolates it with a natural cubic spline. Two
points give a straight line. The controller adds this noise to the nominal
control sequence and applies the input limits before simulating the robot.

**To disable interpolation**, remove `num_control_points` or set it equal to
`horizon`. Pairing and annealing also apply to independently sampled time steps.

## MPPI parameters

| Field | Default | Meaning |
| --- | --- | --- |
| `temperature` | `1.0` | Positive, finite cost scale $\lambda$. Lower values give more weight to trajectories with lower cost. |
| `use_gains` | `false` | Compute the [feedback gain](rollouts.md#feedback-gains) for the first command. Requires cost gradients with respect to the initial state. |
| `antithetic` | `0.0` | Fraction of sampled perturbations to pair, from 0 to 1. |
| `horizon_annealing` | `0.0` | Fraction by which to reduce `std_dev` at the first knot. Use $0 \le a < 1$. |
| `iteration_annealing` | `0.0` | Fraction by which to reduce `std_dev` on the last iteration. Use $0 \le b < 1$. |

### MPPI weights

MPPI evaluates $N$ control sequences, including the nominal sequence.
Each sequence $U_i$ has a trajectory cost $J_i$. The temperature $\lambda$
determines how strongly cost differences affect the updated sequence.

$$
w_i = \frac{\exp(-J_i/\lambda)}{\sum_{j=1}^{N} \exp(-J_j/\lambda)},
\qquad
U_{\mathrm{new}} = \sum_{i=1}^{N} w_i U_i.
$$

### Antithetic sampling

For each pair, the controller adds and subtracts the same perturbation
$\epsilon_i$ around the nominal control sequence $U$.

$$
U_i^+ = U + \epsilon_i,
\qquad
U_i^- = U - \epsilon_i.
$$

For example, a joint target of 1 rad and a perturbation of 0.02 rad give
targets of 1.02 rad and 0.98 rad. The controller then applies input limits,
which can break the symmetry.

Set `antithetic = 0.0` to sample all perturbations independently or `1.0`
to form as many pairs as possible.

The sampler reserves one nominal plan and rounds down to complete pairs.
For example, `num_samples = 129` and `antithetic = 0.75` give 48 pairs
and 32 unpaired perturbations, plus the nominal plan. The rollout count
stays fixed.

### Linear annealing

Annealing scales the noise standard deviation $\sigma$ (`std_dev`)
before spline interpolation and input clipping. Two coefficients control
how the noise varies within a solve.

- `horizon_annealing` ($a$) increases the noise from $(1-a)\sigma$ at the
  first knot to $\sigma$ at the last. Without splines, the same rule applies
  across time steps.
- `iteration_annealing` ($b$) reduces the noise from $\sigma$ on the first
  iteration to $(1-b)\sigma$ on the last. It resets at every control update.

For knot $k$ out of $M$ and iteration $j$ out of $I$, counting both from
zero, the two factors multiply.

$$
\sigma_{k,j} = \sigma
\left(1-a + a\frac{k}{M-1}\right)
\left(1-b\frac{j}{I-1}\right).
$$

If $M=1$, the first factor is 1. If $I=1$, the second factor is 1.
With multiple steps, `horizon_annealing` must be below 1 so the first
command can change. With multiple iterations, `iteration_annealing` must
be below 1 to preserve exploration in the last iteration.

For example, these settings under `[controller]` give 5% of `std_dev` at the
first knot and 100% at the last.

```toml
num_control_points = 2
horizon_annealing = 0.95
```

Adding `num_iterations = 3` and `iteration_annealing = 0.5` scales both knots
by 1, 0.75 and 0.5 in successive iterations. Inspect the multipliers with
`sbmpc.horizon_annealing(knot_count, strength)` and
`sbmpc.iteration_annealing(num_iterations, strength)`.

## Cross-entropy method

At each iteration, CEM selects the `num_elites` trajectories with the
lowest finite costs. For $N$ samples, choose between 1 and $N-1$ elites.
The solver uses their mean control sequence and the standard deviation
of each input at each knot to sample the next set of trajectories.

With one valid elite, CEM uses its control sequence and retains the
current standard deviation. Each control update starts with `std_dev`.
Leave feedback, pairing and annealing disabled. CEM ignores `temperature`.

```toml
[controller]
solver = "cem"
horizon = 25
std_dev = [0.5]
num_samples = 512
num_elites = 32
num_iterations = 4
```

## Solve and reset

Pass a rollout and optional `(lower, upper)` input bounds to
`MPCController(config, rollout, input_bounds=...)`. Each bound can be a
scalar or a vector with one element per input. The default is
unbounded.

Call `controller.solve(state, reference)` with a state vector and a constant
target vector or $H+1$ rows of targets, including the terminal row.
The controller converts both inputs to `float32`. In the table, `nu` is
the number of control inputs and `nx` is the number of state variables.

| Output | Shape | Meaning |
| --- | --- | --- |
| `solution.controls` | `(horizon, nu)` | Control sequence for this update. Apply `solution.controls[0]` first. |
| `solution.gains` | `(nu, nx)` or `None` | Feedback gain for the first command. |
| `solution.costs` | `(num_samples,)` | Trajectory costs from the last iteration. |

By default, the controller **warm starts** the next solve by dropping the
first command and repeating the last one. For example, `[u0, u1, u2]` becomes
`[u1, u2, u2]`. Use `shift_guess=False` to keep the full sequence.
`controller.reset()` restores the seed and initial guess.
`controller.reset(guess)` accepts one command or a full plan.

To keep track of the controller state yourself, call
`next_state, solution = controller.update(controller.state, x, references)`
with float32 arrays and the full reference window. This compiled function
leaves `controller.state` unchanged. Run one update before measuring solve
time so that compilation finishes first. Use `jax.block_until_ready` to
wait for the computation to finish before stopping the timer.

## Solver diagnostics

Use `controller.diagnostics(solution)` to inspect the final iteration.
The controller computes these statistics on request. Add these lines to
the [tracking example](../README.md#solve-a-tracking-problem) to print them.

```python
stats = controller.diagnostics(solution)
print(stats.valid_samples, stats.best_cost)
print(stats.effective_sample_size, stats.max_weight)
```

`valid_samples` counts trajectories with finite cost. `best_cost` is the
lowest of these costs. `max_weight` is the largest normalized weight.
The effective sample size measures how many trajectories contribute to
the new plan.

$$
N_{\mathrm{eff}} = \frac{1}{\sum_{i=1}^{N} w_i^2}.
$$

With equal weights, $N_{\mathrm{eff}} = N$. A value near 1 means that
one trajectory dominates the command. For MPPI, increasing `temperature`
spreads the weight over more trajectories. For CEM, the effective sample
size equals the number of elites with finite cost.

Both solvers ignore nonfinite costs. If every trajectory fails, the
controller keeps the plan it started that iteration with and returns
zero gains when feedback is enabled. In this case `best_cost` is positive
infinity and all three other statistics are zero.
