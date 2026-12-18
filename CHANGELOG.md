# Changelog

## 0.2.0 — 2026-12-18

### Upgrading from 0.1.5

- Construct `ControllerConfig` and `MPCController` directly. These replace
  `settings.Config`, the model factories and `build_all`. Pass a discrete
  model `step(x, u, dt)` to `JaxRollout` or implement the
  [rollout interface](docs/rollouts.md).
- MPPI now takes `temperature`. Take the reciprocal of the old inverse
  temperature, so 50 becomes `temperature = 0.02`.
- The robot examples and MuJoCo simulations live in
  [playground](https://github.com/tombelv/playground).

### Controller changes

- MPPI supports paired perturbations and linear annealing across the
  horizon and solver iterations. The default is one iteration.
- `controller.diagnostics(solution)` reports the best cost, number of
  valid samples, effective sample size and largest weight.
- Both solvers ignore failed trajectories. CEM keeps exploring with one
  elite. MPPI rejects settings that remove all noise from the first
  command or final iteration.

## Compatibility and releases

The public interface covers the names exported by `sbmpc` and the
[documented controller settings](docs/controller.md). During 0.x, patch
releases preserve this interface. A minor release can introduce breaking
changes, with migration instructions here. From 1.0, breaking changes
require a new major version.

For a release, update this file, run `pixi run --locked check` and tag the
tested commit `vMAJOR.MINOR.PATCH`. Hatch reads the version from Git.
Pushing the tag runs CI, verifies the wheel version and saves the wheel
and source archive in the `sbmpc-dist` artifact.
