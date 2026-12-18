# Quadrotor benchmark and development

[Quick start](../README.md) · [Controller settings](controller.md) · [Release notes](../CHANGELOG.md)

## Measure controller solve time

Run the [Crazyflie benchmark](../benchmarks/quadrotor.py) from the repository root.

```bash
pixi install --locked
pixi run benchmark --output timings.csv
```

The terminal reports the median and 95th percentile solve times for each
controller and the difference between their medians. Each CSV row contains
one timing per controller, in milliseconds (`mppi_ms` and `feedback_mppi_ms`).

The benchmark holds the quadrotor state and position target fixed. Both
controllers start from the hover command with the same random seed. Each
uses its own shifted solution to initialize the next update. The execution
order alternates between updates.

The timer starts before sampling and stops when JAX finishes computing the
control sequence and any feedback gains. This includes trajectory prediction
and cost evaluation. Compilation takes place during warm-up. The benchmark
runs entirely in JAX, without MuJoCo or rendering.

### Benchmark settings

The [configuration](../benchmarks/quadrotor.toml) sets the following defaults.

| Setting | Value |
| --- | --- |
| Warm-up updates per controller | 5 |
| Timed updates per controller | 100 |
| Samples per update | 1,000 |
| Prediction horizon | 25 intervals of 20 ms (0.5 s) |
| Spline control points | 5 |

To adjust the workload, edit a copy of the configuration and pass its path
as the first argument.

```bash
cp benchmarks/quadrotor.toml tracking.toml
pixi run benchmark tracking.toml
```

## Development

| Task | Command |
| --- | --- |
| Check formatting, lint, types and tests | `pixi run check` |
| Run the tests | `pixi run test` |
| Run the tests with CUDA on Linux | `pixi run -e cuda test` |
| Build the wheel and source archive | `pixi run build` |
| Install the library in an existing Python 3.11+ environment | `python -m pip install -e .` |

## Releases

Update the [release notes](../CHANGELOG.md), run `pixi run --locked check`
and tag the tested commit `vMAJOR.MINOR.PATCH`. Hatch reads the package
version from Git. On a tag push, GitHub Actions checks the wheel version
and saves the wheel and source archive in the `sbmpc-dist` artifact.
