"""Measure compiled PyTorch CPU distances and both Lab gradients."""

from __future__ import annotations

import argparse
import csv
import sys
from functools import partial
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
import torch

import colour
from colour import constants
from colour.utilities import caching_enable

from .autodiff_runtime import check, evaluate_frame, operation
from .backends import activate
from .frames import METHODS, WORKLOADS, lab_inputs, revision

if TYPE_CHECKING:
    from collections.abc import Callable


def compile_metric(metric: Callable) -> Callable:
    """Trace the tensor operations after selecting the metric and Colour settings."""

    @torch.compiler.nonstrict_trace
    def calculate(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return metric(first, second)

    def distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return calculate(first, second)

    return torch.compile(distance, fullgraph=True, dynamic=True)


def evaluate(
    distance: Callable, first: torch.Tensor, second: torch.Tensor, gradients: bool
) -> tuple:
    """Return all distances and optionally the gradients of their sum."""
    if not gradients:
        with torch.no_grad():
            return (distance(first, second),)
    values = distance(first, second)
    return (values.detach(), *torch.autograd.grad(values.sum(), (first, second)))


def main() -> None:
    """Write warm CPU medians after checking each result against eager execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--workload", choices=WORKLOADS)
    args = parser.parse_args()
    sha = revision()
    dtype = np.dtype(constants.DTYPE_FLOAT_DEFAULT).name
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "revision",
            "method",
            "dtype",
            "workload",
            "gradients",
            "calls",
            "median_seconds",
        )
    )
    with activate("torch", dtype, torch_default_device=False), caching_enable(False):
        metric = colour.DELTA_E_METHODS[args.method]
        distance = compile_metric(metric)
        for workload, shape in WORKLOADS.items():
            if args.workload and workload != args.workload:
                continue
            tensors = tuple(
                torch.asarray(x) for x in lab_inputs(shape, dtype, near_matches=False)
            )
            for gradients in (False, True):
                inputs = tuple(x.requires_grad_(gradients) for x in tensors)
                stride = max(1, inputs[0].numel() // 3 // 16)
                sample = tuple(x.reshape(-1, 3)[::stride] for x in inputs)
                expected = operation(args.method, "torch", "eager", gradients, torch)(
                    *sample
                )
                # Match the memory budget of the PyTorch UHD reverse pass.
                rows = 120 if gradients and workload == "UHD" else 0
                execute = partial(
                    evaluate_frame,
                    partial(evaluate, distance, gradients=gradients),
                    inputs,
                    rows,
                    "torch",
                    torch,
                )
                check(
                    execute(),
                    inputs,
                    expected,
                    "torch",
                    gradients,
                )
                calls = 3 if shape else 31
                times = []
                for _ in range(calls):
                    start = perf_counter_ns()
                    result = execute()
                    times.append(perf_counter_ns() - start)
                    del result
                writer.writerow(
                    (
                        sha,
                        args.method,
                        dtype,
                        workload,
                        gradients,
                        calls,
                        f"{median(times) / 1e9:.9f}",
                    )
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
