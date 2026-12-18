# Sampling-Based MPC

`sbmpc` is a JAX library for model predictive control. It supports
model predictive path integral control (MPPI), [Feedback-MPPI](https://arxiv.org/abs/2506.14855)
and the cross-entropy method (CEM). Supply a discrete-time model, a cost
function and input limits to compute a sequence of control commands.

## Robot examples

The [playground repository](https://github.com/tombelv/playground) contains
MuJoCo examples for the Franka Panda, Crazyflie, HalfCheetah and a unicycle.
To run the Franka reaching example from the `playground` directory, use

```bash
pixi run mppi franka --steps 200
```

## Run the quadrotor benchmark

From the repository root, install the environment with [Pixi](https://pixi.sh/)
and compare MPPI with Feedback-MPPI on the same tracking problem.

```bash
pixi install
pixi run benchmark
```

The benchmark prints median and 95th percentile solve times. To save the
individual measurements, run `pixi run benchmark --output timings.csv`.

## Solve a tracking problem

Save this example as `track.py` and run `pixi run python track.py`.
The controller plans a motion toward a target 1 m away, with a speed
limit of 2 m/s and a sampling period of 50 ms. The example prints the
first velocity command and its feedback gain.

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
solution = controller.solve([0.0], [1.0])
print(solution.controls[0], solution.gains)
```

## Documentation

- [Controller settings](docs/controller.md) covers TOML, sampling, solver options and warm starts.
- [Models, costs and feedback](docs/rollouts.md) explains how to predict robot motion and compute feedback gains.
- [Quadrotor benchmark](docs/experiments.md) covers the timing setup and test commands.
- [Contributors and publications](docs/references.md) includes the Feedback-MPPI citation.
- [Changelog](CHANGELOG.md) covers upgrades and compatibility.
