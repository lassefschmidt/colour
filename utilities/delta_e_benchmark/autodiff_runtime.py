"""Time public delta E distances with and without gradients of both Lab inputs."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from functools import partial
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np

import colour
from colour import constants

from .backends import activate, jax_evaluator
from .frames import METHODS, WORKLOADS, device_name, lab_inputs, revision, synchronize

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType


# Eager UHD reverse mode retains too many full-frame intermediate arrays.
_EAGER_UHD_ROWS = 120


def operation(
    method: str, backend: str, mode: str, gradients: bool, xp: ModuleType
) -> Callable:
    """Return distances, optionally including both gradients of their sum."""
    metric = partial(colour.delta_E, method=method)
    if backend.startswith("torch"):
        if gradients:

            def torch_gradients(a: Any, b: Any) -> tuple:
                values: Any = metric(a, b)
                da, db = xp.autograd.grad(values.sum(), (a, b))
                return values.detach(), da, db

            return torch_gradients

        @xp.no_grad()
        def torch_forward(a: Any, b: Any) -> tuple:
            return (metric(a, b),)

        return torch_forward

    if gradients:
        transformed = jax_evaluator(metric, compiled=(mode == "jit"))

        def evaluate(a: Any, b: Any) -> tuple:
            (_, values), (da, db) = transformed(a, b)
            return values, da, db

        return evaluate

    call = importlib.import_module("jax").jit(metric) if mode == "jit" else metric
    return lambda a, b: (call(a, b),)


def evaluate_frame(
    call: Callable, inputs: tuple, rows: int, backend: str, xp: ModuleType
) -> tuple:
    """Complete one frame, bounding intermediate storage for eager reverse mode."""
    a, b = inputs
    if not rows:
        result = call(a, b)
    else:
        pieces = []
        for start in range(0, a.shape[0], rows):
            result = call(a[start : start + rows], b[start : start + rows])
            for value in result:
                synchronize(backend, xp, value)
            pieces.append(result)
        result = tuple(xp.concat(parts, axis=0) for parts in zip(*pieces, strict=True))
    for value in result:
        synchronize(backend, xp, value)
    return result


def check(
    result: tuple, inputs: tuple, expected: tuple, backend: str, gradients: bool
) -> None:
    """Verify both full gradient arrays and compare sampled pixels with a small call."""
    first = inputs[0]
    count = first.numel() if backend.startswith("torch") else first.size
    stride = max(1, count // 3 // 16)
    if len(result) != (3 if gradients else 1):
        message = "Missing requested values or input gradients."
        raise ValueError(message)
    for i, (full, reference) in enumerate(zip(result, expected, strict=True)):
        if (
            full.shape != (first.shape if i else first.shape[:-1])
            or full.dtype != first.dtype
            or device_name(backend, full) != device_name(backend, first)
        ):
            message = "The result has the wrong shape, precision or device."
            raise ValueError(message)
        pixels = full.reshape(-1, 3)[::stride] if i else full.reshape(-1)[::stride]
        if backend.startswith("torch"):
            pixels = pixels.detach().cpu().numpy()
            target = reference.detach().cpu().numpy()
        else:
            target = np.asarray(reference)
        np.testing.assert_array_equal(np.isfinite(target), True)
        np.testing.assert_allclose(
            np.asarray(pixels).reshape(target.shape), target, rtol=2e-4, atol=1e-4
        )


def main() -> None:
    """Write synchronized forward and reverse-mode medians in seconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("jax", "jax-cuda", "torch", "torch-cuda", "torch-mps"),
        required=True,
    )
    parser.add_argument("--mode", choices=("eager", "jit"))
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument(
        "--frame-calls",
        type=int,
        default=3,
        help="Timed calls per image after warmup. Single pairs always use 31 calls.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        help="Rows per call (default: 120 for eager UHD, whole frame otherwise).",
    )
    args = parser.parse_args()
    if args.frame_calls < 1:
        parser.error("--frame-calls must be positive.")
    if (args.rows is not None and args.rows < 0) or (
        args.mode == "jit" and not args.backend.startswith("jax")
    ):
        parser.error(
            "Choose a nonnegative strip height and a supported execution mode."
        )
    dtype = np.dtype(constants.DTYPE_FLOAT_DEFAULT).name
    if args.backend == "torch-mps" and dtype == "float64":
        parser.error("MPS requires float32.")
    sha = revision()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "revision",
            "backend",
            "device",
            "mode",
            "dtype",
            "workload",
            "method",
            "gradients",
            "rows_per_call",
            "calls",
            "median_seconds",
        )
    )
    modes = (
        [args.mode]
        if args.mode
        else (["eager", "jit"] if args.backend.startswith("jax") else ["eager"])
    )
    with activate(args.backend, dtype) as xp:
        for workload, shape in WORKLOADS.items():
            if args.workload and workload != args.workload:
                continue
            inputs = tuple(
                xp.asarray(x) for x in lab_inputs(shape, dtype, near_matches=False)
            )
            if args.backend.startswith("torch"):
                inputs = tuple(x.requires_grad_() for x in inputs)
            count = int(np.prod(shape))
            stride = max(1, count // 16)
            small = tuple(x.reshape(-1, 3)[::stride] for x in inputs)
            for method in (args.method,) if args.method else METHODS:
                for mode in modes:
                    height = (
                        args.rows
                        if args.rows is not None
                        else (
                            _EAGER_UHD_ROWS
                            if mode == "eager" and workload == "UHD"
                            else 0
                        )
                    )
                    rows = height if shape and height < shape[0] else 0
                    for gradients in (False, True):
                        call = operation(method, args.backend, mode, gradients, xp)
                        expected = call(*small)
                        execute = partial(
                            evaluate_frame, call, inputs, rows, args.backend, xp
                        )
                        check(execute(), inputs, expected, args.backend, gradients)
                        calls = args.frame_calls if shape else 31
                        times = []
                        for _ in range(calls):
                            start = perf_counter_ns()
                            result = execute()
                            times.append(perf_counter_ns() - start)
                            del result
                        writer.writerow(
                            (
                                sha,
                                args.backend,
                                device_name(args.backend, inputs[0]),
                                mode,
                                dtype,
                                workload,
                                method,
                                gradients,
                                rows,
                                calls,
                                f"{median(times) / 1e9:.9f}",
                            )
                        )
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
