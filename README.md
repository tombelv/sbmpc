# Sampling-based model predictive control

`sbmpc` is a JAX library for model predictive control (MPC). It implements
model predictive path integral control (MPPI), [Feedback-MPPI](docs/references.md#citing-feedback-mppi)
and the cross-entropy method (CEM).

## Quick start

Install [Pixi](https://pixi.sh/) and Git, then choose an environment
from the `sbmpc` directory. **The default environment uses the CPU,
even on a machine with an NVIDIA GPU.**

### NVIDIA GPU on Linux x86-64

Use `-e cuda` for both installation and execution. Installing the CUDA
environment leaves the default environment unchanged.

```bash
nvidia-smi
pixi install --locked -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda benchmark
```

The Python command should print `gpu` and the NVIDIA device name.
See [CUDA setup and troubleshooting](docs/experiments.md#cuda-setup-and-troubleshooting)
for driver requirements and device checks.

### CPU on Linux x86-64 or Apple silicon

```bash
pixi install --locked
pixi run benchmark
```

The benchmark reports the median and 95th percentile solve times for MPPI
and Feedback-MPPI. Append `--output timings.csv` to save the measurements.

## Solve a tracking problem

This example controls a point moving along a line. The target is 1 m from
the starting position. The controller chooses a velocity every 50 ms,
subject to a speed limit of 2 m/s.

Save the example as `track.py`. Run `pixi run python track.py` on the CPU
or `pixi run -e cuda python track.py` on the GPU.

```python
from sbmpc import ControllerConfig, JaxRollout, MPCController
from sbmpc import QuadraticCost, QuadraticObjective


def step(x, u, dt):
    return x + dt * u


objective = QuadraticObjective(
    running=[
        QuadraticCost(lambda x, u, ref: x - ref),
        QuadraticCost(lambda x, u, ref: u, weight=0.01),
    ],
    terminal=QuadraticCost(lambda x, ref: x - ref, weight=20.0),
)
config = ControllerConfig(horizon=25, std_dev=[0.5], temperature=0.5, use_gains=True)
rollout = JaxRollout(step, objective, dt=0.05)
controller = MPCController(config, rollout, input_bounds=(-2.0, 2.0))

state = [0.0]
reference = [1.0]
solution = controller.solve(state, reference)
print(solution.controls[0], solution.gains)
```

The first output is the velocity command in m/s. The second is the feedback
gain for that command. In a control loop, call `solve` with the measured
state at each update.

## Robot examples

The [playground repository](https://github.com/tombelv/playground) provides
MuJoCo simulations for the Franka Panda, Crazyflie, HalfCheetah and a
unicycle. To run a four-second reaching task from the `playground` directory,
use the Franka preset.

```bash
pixi run mppi franka --steps 200
```

For GPU execution, follow the [playground CUDA setup](https://github.com/tombelv/playground/blob/main/docs/running.md#cuda-setup-and-troubleshooting).

## Documentation

- [Controller settings](docs/controller.md) — sampling, solver parameters, warm starts and diagnostics
- [Models, costs and feedback](docs/rollouts.md) — discrete dynamics, objectives and custom rollouts
- [Quadrotor benchmark and development](docs/experiments.md) — timing, tests and packaging
- [Contributors and publications](docs/references.md) — research papers and BibTeX
- [Release notes](CHANGELOG.md) — public API and compatibility policy
