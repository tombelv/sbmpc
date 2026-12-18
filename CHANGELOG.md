# Release notes

## 0.2.0 — 2026-12-18

- `MPCController` supports MPPI, Feedback-MPPI and CEM. Configure the
  controller in Python or TOML with [`ControllerConfig`](docs/controller.md).
- [`JaxRollout`](docs/rollouts.md) evaluates a discrete-time model and
  an objective. The `Rollout` interface supports custom simulators.
- MPPI supports paired perturbations and linear annealing across the
  prediction horizon and solver iterations. The default is one iteration.
- [Solver diagnostics](docs/controller.md#solver-diagnostics) report the
  number of valid trajectories, best cost, effective sample size and
  largest weight.
- Both solvers exclude trajectories with nonfinite costs. CEM retains the
  sampling variance when only one elite has a finite cost.

## Compatibility

The public API consists of the names exported by `sbmpc` and the
[documented controller settings](docs/controller.md). During 0.x, patch
releases preserve this interface. Minor releases may introduce breaking
changes. From 1.0, breaking changes require a new major version.
