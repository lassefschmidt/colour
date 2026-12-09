"""Compare the CMC distance and its chroma-weight derivative with mpmath."""

from __future__ import annotations

import argparse
import csv
import importlib
import itertools
import math
import sys
from typing import TYPE_CHECKING, Any

import mpmath as mp
import numpy as np

from colour.difference import delta_E_CMC
from colour.utilities import as_ndarray

from .backends import activate
from .reference import evaluate

if TYPE_CHECKING:
    from types import ModuleType


def reference(a: np.ndarray, b: np.ndarray, c: float) -> tuple[float, float]:
    """Evaluate the independent formula and numerically differentiate its weight."""
    with mp.workdps(140):
        inputs = tuple(mp.mpf(float(x)) for x in (*a, *b))
        parts = evaluate("CMC", inputs)

        def distance(weight: Any) -> Any:
            return mp.sqrt(
                parts["dL"] ** 2 + (parts["dC"] / weight) ** 2 + parts["dH"] ** 2
            )

        weight = mp.mpf(c)
        return float(distance(weight)), float(mp.diff(distance, weight))


def observed(
    xp: ModuleType, a: np.ndarray, b: np.ndarray, c: float, jit: bool
) -> tuple:
    """Differentiate the weight alone, keeping both Lab tensors constant."""
    first, second = xp.asarray(a), xp.asarray(b)

    def distance(weight: Any) -> Any:
        return delta_E_CMC(first, second, c=weight)

    weight = xp.asarray(c, dtype=first.dtype)
    if xp.__name__ == "torch":
        value = distance(weight.requires_grad_())
        (slope,) = xp.autograd.grad(value, weight)
    else:
        jax = importlib.import_module("jax")
        calculate = jax.value_and_grad(distance)
        value, slope = (jax.jit(calculate) if jit else calculate)(weight)
    return float(as_ndarray(value)), float(as_ndarray(slope))


def main() -> int:
    """Write all comparisons to CSV and return a nonzero status on a mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["jax", "torch"],
        choices=["jax", "jax-cuda", "torch", "torch-cuda"],
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        (
            "backend",
            "dtype",
            "mode",
            "case",
            "weight",
            "distance",
            "reference_distance",
            "backward",
            "numerical",
            "passed",
        )
    )
    failures = 0
    for backend, dtype in itertools.product(args.backends, ("float32", "float64")):
        dt = np.dtype(dtype).type
        # The radial pair should reduce to abs(dC). The angular pair retains
        # a nonzero hue component even though it differs by only one float.
        for name, a, b in (
            ("radial", [50, 1, 0], [50, np.nextafter(dt(1), dt(2)), 0]),
            (
                "angular",
                [50, 1e-12, -2e-12],
                [50, np.nextafter(dt(1e-12), dt(1)), -2e-12],
            ),
            ("ordinary", [52, 19, 23], [57, -8, 36]),
        ):
            first, second = np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)
            for c in (1.0, float(dt(1e15))):
                value_ref, slope_ref = reference(first, second, c)
                with activate(backend, dtype) as xp:
                    for jit in (False, True) if backend.startswith("jax") else (False,):
                        value, slope = observed(xp, first, second, c, jit)
                        passed = math.isclose(
                            value, value_ref, rel_tol=8 * np.finfo(dt).eps
                        ) and math.isclose(
                            slope,
                            float(dt(slope_ref)),
                            rel_tol=5e-5,
                            abs_tol=float(np.finfo(dt).smallest_subnormal),
                        )
                        writer.writerow(
                            (
                                backend,
                                dtype,
                                "jit" if jit else "eager",
                                name,
                                c,
                                value,
                                value_ref,
                                slope,
                                slope_ref,
                                passed,
                            )
                        )
                        failures += int(not passed)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
