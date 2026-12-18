"""Cubic Hermite interpolation of input perturbations."""

import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicHermiteSpline


def spline_basis(horizon: int, knots: int) -> tuple[Array | None, Array | None]:
    """Return knot indices and a matrix mapping [values, tangents] to H samples."""
    if knots == horizon:
        return None, None
    grid = np.rint(np.linspace(0, horizon - 1, knots)).astype(int)
    # Rounding can give unequal intervals. Normalize each tangent by the longer
    # adjacent interval so the same derivative and bound apply on both sides.
    gaps = np.diff(grid)
    width = np.maximum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
    values, tangents = np.split(np.eye(2 * knots), 2)
    spline = CubicHermiteSpline(grid, values, tangents / width[:, None])
    return jnp.asarray(grid), jnp.asarray(spline(np.arange(horizon)), dtype=jnp.float32)
