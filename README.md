# Sampling-based model predictive control

`sbmpc` is a JAX library for model predictive control (MPC). It implements
model predictive path integral control (MPPI), [Feedback-MPPI](docs/references.md#citing-feedback-mppi)
and the cross-entropy method (CEM).

## Quick start

Run from the repository root with [Pixi](https://pixi.sh/) and Git.
**The default environment uses the CPU.** For GPU execution, select
`-e cuda` on both `install` and `run`.

### NVIDIA GPU on Linux x86-64

```bash
nvidia-smi
pixi install -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda benchmark
```

Expect `gpu` and the NVIDIA device name. See [CUDA troubleshooting](docs/experiments.md#cuda-setup-and-troubleshooting).

### CPU on Linux x86-64 or Apple silicon

```bash
pixi install
pixi run benchmark
```

The benchmark reports the median and 95th percentile solve times for MPPI
and Feedback-MPPI. Append `--output timings.csv` to save the measurements.

## Solve a tracking problem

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

## Robot examples

The [playground repository](https://github.com/tombelv/playground) contains
[MuJoCo tasks](https://github.com/tombelv/playground/blob/main/docs/tasks.md)
for the Franka Panda, Crazyflie, HalfCheetah and a unicycle.
From the `playground` directory, run

```bash
pixi run mppi franka --steps 200
```

## Documentation

- [Controller settings](docs/controller.md) — sampling, solver parameters, warm starts and diagnostics
- [Models, costs and feedback](docs/rollouts.md) — discrete dynamics, objectives and custom rollouts
- [Quadrotor benchmark and development](docs/experiments.md) — timing, tests and packaging
- [Contributors and publications](docs/references.md) — research papers and BibTeX
- [Release notes](CHANGELOG.md) — public API and compatibility policy
