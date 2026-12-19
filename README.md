# Sampling-based MPC

`sbmpc` implements MPPI and the cross-entropy method in JAX.
With [Feedback-MPPI](https://arxiv.org/abs/2506.14855), the controller
also returns the derivative of the first command with respect to the
initial state. We use this gain to correct the command between MPC updates.

The [MuJoCo examples](https://github.com/tombelv/playground) live in
the playground repository.

## Installation

From the `sbmpc` directory, use [Pixi](https://pixi.sh/) to install the
dependencies and run the [quadrotor benchmark](docs/experiments.md).

### CPU (Linux x86-64 or Apple silicon)

```bash
pixi install
pixi run benchmark
```

### CUDA (Linux x86-64)

```bash
pixi install -e cuda
pixi run -e cuda benchmark
```

The benchmark prints the JAX device on the first line. If you see a CPU,
check that you included `-e cuda` in the run command as well as the
install command. See [CUDA setup](docs/experiments.md#cuda-setup-and-troubleshooting).

### MuJoCo Warp

For `sbmpc.WarpRollout`, use `pixi install -e warp` on CPU or
`pixi install -e warp-cuda` on Linux x86-64 with CUDA. Use the same
environment with `pixi run`. Both include the differentiable MuJoCo Warp fork.

## Feedback-MPPI example

For a single integrator, we command velocity every 50 ms. The target
position is 1 m and the speed limit is 2 m/s.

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

solution = controller.solve(state=[0.0], reference=[1.0])
u = solution.controls[0]
K = solution.gains
print(u, K)
```

Save this as `track.py` and run `pixi run python track.py` or
`pixi run -e cuda python track.py`.

## Documentation

- [Controller parameters and solver diagnostics](docs/controller.md)
- [Dynamics, costs and feedback gains](docs/rollouts.md)
- [Benchmark, tests and packaging](docs/experiments.md)
- [Contributors and publications](docs/references.md)
- [Release notes](CHANGELOG.md)
