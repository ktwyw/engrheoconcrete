"""Strict scalar, integer, array-domain, and NumPy 1.26-2.x compatibility helpers."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid as _scipy_trapezoid


def as_real_float(
    val: object,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
) -> float:
    """Validate and convert ``val`` to a finite Python ``float``, rejecting ``bool`` and ``NaN``/``Inf``."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real scalar, got {type(val).__name__}.")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {fval}.")
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {fval}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}.")
    if exclusive_min is not None and fval <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {fval}.")
    if exclusive_max is not None and fval >= exclusive_max:
        raise ValueError(f"{name} must be < {exclusive_max}, got {fval}.")
    return fval


def as_int_param(
    val: object,
    name: str,
    *,
    min_value: int | None = None,
) -> int:
    """Validate and convert ``val`` to an ``int``, rejecting ``bool`` and non-integer floats."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    if not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    ival = int(val)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    return ival


def as_float_array(
    val: object,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> np.ndarray:
    """Convert ``val`` to a finite ``float64`` NumPy array, rejecting boolean inputs and ``NaN``/``Inf``."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be numeric, not bool.")
    arr = np.asarray(val)
    if arr.dtype.kind == "b":
        raise TypeError(f"{name} must be numeric, not boolean array.")
    farr = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(farr)):
        raise ValueError(f"{name} must contain only finite values.")
    if positive and np.any(farr <= 0.0):
        raise ValueError(f"{name} must contain strictly positive values.")
    if non_negative and np.any(farr < 0.0):
        raise ValueError(f"{name} must contain non-negative values.")
    return farr


def trapezoid_compat(
    y: np.ndarray,
    x: np.ndarray | None = None,
    dx: float = 1.0,
    axis: int = -1,
) -> np.ndarray | float:
    """Trapezoidal quadrature compatible across NumPy 1.26 and NumPy 2.x via SciPy."""
    return _scipy_trapezoid(y, x=x, dx=dx, axis=axis)
