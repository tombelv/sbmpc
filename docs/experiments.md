# Quadrotor benchmark and development

## Measure controller solve time

```bash
pixi run benchmark --output timings.csv
pixi run -e cuda benchmark benchmarks/quadrotor.toml
```

We keep the Crazyflie state and reference fixed throughout the
[benchmark](../benchmarks/quadrotor.py). MPPI and Feedback-MPPI start
from the same hover command and random seed. Each controller uses its
own solution to warm start the next update. We alternate which runs first.

The [preset](../benchmarks/quadrotor.toml) uses 1,000 samples, 25 intervals
of 20 ms and five spline knots. The CSV contains 100 pairs of timings
(`mppi_ms`, `feedback_mppi_ms`) after five warm-up updates per controller.
We time `controller.update` until `jax.block_until_ready` returns.
This includes the rollouts and feedback computation. Compilation happens
during warm-up. The benchmark runs entirely in JAX.

## CUDA setup and troubleshooting

The Linux x86-64 `cuda` environment includes the [JAX CUDA 12 plugin](https://docs.jax.dev/en/latest/installation.html)
and runtime libraries. Check the driver and device from the same
container or compute job as the benchmark.

```bash
nvidia-smi
pixi install -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
```

If JAX reports `cpu`, verify the `-e cuda` flag or select
`.pixi/envs/cuda/bin/python` in the IDE. Check `CUDA_VISIBLE_DEVICES`
and conflicting CUDA libraries on `LD_LIBRARY_PATH`. To see why CUDA initialization failed, run

```bash
JAX_PLATFORMS=cuda pixi run -e cuda python -c "import jax; print(jax.devices())"
```

For a standalone pip installation on Linux, run
`python -m pip install -e '.[cuda12]'` from the repository root.

## Development

| Task | Command |
| --- | --- |
| Check formatting, lint, types and tests | `pixi run check` |
| Run the tests | `pixi run test` |
| Run the tests with CUDA on Linux | `pixi run -e cuda test` |
| Build the wheel and source archive | `pixi run build` |
| Install the library for CPU use in Python 3.11+ | `python -m pip install -e .` |

## Releases

Update the [release notes](../CHANGELOG.md), run `pixi run check`
and tag the tested commit `vMAJOR.MINOR.PATCH`. Hatch reads the package
version from Git. On a tag push, GitHub Actions checks the wheel version
and saves the wheel and source archive in the `sbmpc-dist` artifact.
