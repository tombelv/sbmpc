"""Natural cubic splines for control sequences."""

import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicSpline


def spline_basis(horizon: int, knots: int) -> tuple[Array | None, Array | None]:
    """Return M knot indices and the (H, M) interpolation matrix, or skip both."""
    if knots == horizon:
        return None, None
    grid = np.rint(np.linspace(0, horizon - 1, knots)).astype(int)
    # Interpolation is linear in the knot values. Compute the matrix once.
    basis = CubicSpline(grid, np.eye(knots), bc_type="natural")(np.arange(horizon))
    return jnp.asarray(grid), jnp.asarray(basis, dtype=jnp.float32)
