# Quadrotor benchmark and development

[Quick start](../README.md) · [Controller settings](controller.md) · [Release notes](../CHANGELOG.md)

## Measure controller solve time

Run the [Crazyflie benchmark](../benchmarks/quadrotor.py) from the repository
root. Choose the [CUDA environment](#cuda-setup-and-troubleshooting) for
an NVIDIA GPU or the default environment for the CPU.

| Device | Command |
| --- | --- |
| NVIDIA GPU | `pixi run -e cuda benchmark --output timings.csv` |
| CPU | `pixi run benchmark --output timings.csv` |

The first line of the benchmark output identifies the JAX device.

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

## CUDA setup and troubleshooting

The `cuda` environment targets Linux x86-64 and includes the JAX CUDA 12
plugin and its runtime libraries. The host must provide a compatible NVIDIA
driver. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for GPU and driver requirements.

From the `sbmpc` directory, check driver access, install the environment
and verify the device selected by JAX.

```bash
nvidia-smi
pixi install --locked -e cuda
pixi run -e cuda python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
pixi run -e cuda benchmark
```

The device check should print `gpu` and the NVIDIA device name.

### If the benchmark uses the CPU

1. Confirm that `nvidia-smi` lists the GPU in the same terminal, container
   or compute job that runs the benchmark.
2. Use `-e cuda` with each [`pixi run`](https://pixi.prefix.dev/latest/reference/cli/pixi/run/) command.
   For an IDE or notebook, select `.pixi/envs/cuda/bin/python`.
3. Check that `CUDA_VISIBLE_DEVICES` exposes the GPU and `JAX_PLATFORMS`
   allows CUDA. To see CUDA initialization errors, run
   `JAX_PLATFORMS=cuda pixi run -e cuda python -c "import jax; print(jax.devices())"`.
   Check for conflicting CUDA libraries on `LD_LIBRARY_PATH`.

### Install with pip

To use the library in an existing Python environment on Linux, run
`python -m pip install -e '.[cuda12]'` from the repository root.
Verify the device with the same Python interpreter.

```bash
python -c "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"
```

## Development

| Task | Command |
| --- | --- |
| Check formatting, lint, types and tests | `pixi run check` |
| Run the tests | `pixi run test` |
| Run the tests with CUDA on Linux | `pixi run -e cuda test` |
| Build the wheel and source archive | `pixi run build` |
| Install the library for CPU use in Python 3.11+ | `python -m pip install -e .` |

## Releases

Update the [release notes](../CHANGELOG.md), run `pixi run --locked check`
and tag the tested commit `vMAJOR.MINOR.PATCH`. Hatch reads the package
version from Git. On a tag push, GitHub Actions checks the wheel version
and saves the wheel and source archive in the `sbmpc-dist` artifact.
