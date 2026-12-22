"""Measure the NumPy UHD forward path and the time spent on hue orientation."""

from __future__ import annotations

import argparse
import csv
import sys
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np

from colour.difference import delta_e
from colour.utilities import array_api_enable, caching_enable

from .backends import activate
from .frames import WORKLOADS, lab_inputs, revision

if TYPE_CHECKING:
    from collections.abc import Callable

CALLS = 5
HELPERS = ("_directions", "_hue_cross_sign")


def measure(metric: Callable, inputs: tuple, *, profile: bool) -> tuple:
    """Time whole-frame calls and optionally accumulate both helpers across blocks."""
    elapsed: dict[str, int] = {}

    def timed(name: str) -> Callable:
        function = getattr(delta_e, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = perf_counter_ns()
            value = function(*args, **kwargs)
            elapsed[name] += perf_counter_ns() - start
            return value

        return wrapper

    def sample() -> tuple:
        elapsed.update(dict.fromkeys(HELPERS, 0))
        start = perf_counter_ns()
        result = metric(*inputs)
        duration = perf_counter_ns() - start
        if result.dtype != np.float32 or result.shape != WORKLOADS["UHD"]:
            message = "Expected a float32 UHD frame."
            raise ValueError(message)
        return duration, sum(elapsed.values()) / duration, *elapsed.values()

    with ExitStack() as stack:
        if profile:
            for name in HELPERS:
                stack.enter_context(patch.object(delta_e, name, timed(name)))
        sample()
        rows = [sample() for _ in range(CALLS)]
    total, share, directions, cross = (
        median(values) for values in zip(*rows, strict=True)
    )
    return (
        total / 1e6,
        directions / 1e6 if profile else None,
        cross / 1e6 if profile else None,
        100 * share if profile else None,
    )


def main() -> None:
    """Write five-call medians for the imported Colour revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", action="store_true", help="Time the PR hue helpers."
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        ("revision", "method", "total_ms", "directions_ms", "cross_ms", "share_pct")
    )
    with activate("numpy", "float32"), array_api_enable(False), caching_enable(False):
        inputs = lab_inputs(WORKLOADS["UHD"], "float32", near_matches=False)
        sha = revision()
        for metric in (delta_e.delta_E_CIE1994, delta_e.delta_E_CMC):
            writer.writerow(
                (sha, metric.__name__, *measure(metric, inputs, profile=args.profile))
            )


if __name__ == "__main__":
    main()
