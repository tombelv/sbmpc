# Quadrotor benchmark and development setup

[Quick start](../README.md) · [Controller settings](controller.md)

Run these commands from the `sbmpc` repository root. The benchmark uses
JAX and runs without MuJoCo.

## Environment and tests

Run `pixi install --locked` and `pixi run check` to run Ruff, type checking
and the tests. Use `pixi run test` for the tests alone. On Linux with CUDA, use
`pixi install -e cuda` and `pixi run -e cuda test`. To build the package,
run `pixi run build`. For the library alone, `python -m pip install -e .`
installs the checkout in an existing Python 3.11+ environment.

## Quadrotor timing benchmark

Run `pixi run benchmark` for median and 95th percentile controller update times
with and without feedback. Use `pixi run benchmark --output timings.csv` to
save the paired measurements. Pass a path to a copy of
[`benchmarks/quadrotor.toml`](../benchmarks/quadrotor.toml) to change the workload.

The [benchmark](../benchmarks/quadrotor.py) uses the Crazyflie position
controller. Both controllers start with the same random seed and hover
command. The quadrotor state and target stay fixed. Each controller reuses
its previous solution and samples new perturbations at every update.
By default, each update evaluates 1,000 trajectories over 25 control
intervals with five spline control points.

Each controller runs five times before timing starts, then 100 times
for measurement. The controllers take turns running first. Timing starts
before sampling and stops when the CPU or GPU has finished computing the
control sequence and any feedback gains. It includes trajectory prediction
and excludes compilation, MuJoCo simulation and rendering.
