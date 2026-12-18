"""Controller parameters shared by Python callers and TOML experiments."""

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any, Self

import numpy as np


def _nonnegative(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


@dataclass(frozen=True)
class ControllerConfig:
    horizon: int
    std_dev: Sequence[float]
    num_samples: int = 1000
    solver: str = "mppi"
    num_iterations: int = 1
    temperature: float = 1.0
    _inverse_temperature: float = field(init=False, repr=False, compare=False)
    use_gains: bool = False
    num_control_points: int | None = None
    initial_guess: Sequence[float] | None = None
    num_elites: int | None = None
    seed: int = 420
    antithetic: float = 0.0
    horizon_annealing: float = 0.0
    iteration_annealing: float = 0.0
    spline_slope_scale: float = 1.0

    def __post_init__(self) -> None:
        for key in (
            "horizon",
            "num_samples",
            "num_iterations",
            "seed",
            "num_control_points",
            "num_elites",
        ):
            value = getattr(self, key)
            if value is None and key in ("num_control_points", "num_elites"):
                continue
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid {key}: {value}")
        if type(self.use_gains) is not bool:
            raise ValueError("use_gains must be a boolean")
        if not isinstance(self.antithetic, Real) or not 0 <= self.antithetic <= 1:
            raise ValueError("antithetic must be between 0 and 1")
        for key in ("horizon_annealing", "iteration_annealing", "spline_slope_scale"):
            object.__setattr__(self, key, _nonnegative(key, getattr(self, key)))
        # The smallest scale occurs at the first knot of the last iteration.
        decay = 0.5 / self.horizon_annealing if self.horizon_annealing else 0.0
        if self.iteration_annealing:
            decay += (1 - 1 / self.num_iterations) * 0.5 / self.iteration_annealing
        if decay > -np.log(np.finfo(np.float32).tiny):
            raise ValueError(
                "Annealing would reduce the noise scale to zero in float32"
            )
        if self.num_samples < 2:
            raise ValueError("Need at least two samples including the nominal plan")
        if (
            self.num_control_points is not None
            and not 2 <= self.num_control_points <= self.horizon
        ):
            raise ValueError("num_control_points must be between 2 and horizon")
        if self.solver not in ("mppi", "cem"):
            raise ValueError("solver must be mppi or cem")
        if self.solver == "cem":
            if self.antithetic or self.horizon_annealing or self.iteration_annealing:
                raise ValueError("Antithetic sampling and annealing require MPPI")
            if self.use_gains:
                raise ValueError("Feedback gains require MPPI")
            if self.num_elites is None or not 1 <= self.num_elites < self.num_samples:
                raise ValueError("CEM requires 1 <= num_elites < num_samples")
        elif self.num_elites is not None:
            raise ValueError("num_elites requires CEM")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, Real)
            or not np.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive")
        # Cache once, including when dataclasses.replace changes the temperature.
        inverse = 1.0 / float(self.temperature)
        if (
            not float(np.finfo(np.float32).tiny)
            <= inverse
            <= float(np.finfo(np.float32).max)
        ):
            raise ValueError("1 / temperature must be in the normal float32 range")
        object.__setattr__(self, "_inverse_temperature", inverse)
        std = np.asarray(self.std_dev)
        if std.ndim != 1 or not std.size or not np.all(np.isfinite(std) & (std >= 0)):
            raise ValueError(
                "std_dev must be a nonempty vector of finite nonnegative values"
            )
        object.__setattr__(self, "std_dev", tuple(map(float, std)))
        if self.initial_guess is not None:
            if np.shape(self.initial_guess) != std.shape or not np.all(
                np.isfinite(self.initial_guess)
            ):
                raise ValueError("initial_guess must match std_dev")
            object.__setattr__(
                self, "initial_guess", tuple(map(float, self.initial_guess))
            )

    @classmethod
    def from_mapping(cls, parameters: Mapping[str, Any]) -> Self:
        """Construct a configuration from an already parsed controller table."""
        return cls(**parameters)

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        with open(path, "rb") as file:
            return cls.from_mapping(tomllib.load(file)["controller"])
