"""Measure eager PyTorch and CUDA Graph replay on identical resident Lab inputs."""

from __future__ import annotations

import argparse
import csv
import gc
import random
import sys
from functools import partial
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
import torch

from colour import constants

from .autodiff_runtime import check, evaluate_frame, operation
from .backends import activate
from .frames import METHODS, WORKLOADS, lab_inputs, revision

if TYPE_CHECKING:
    from collections.abc import Callable


def capture_delta_e(
    first: torch.Tensor, second: torch.Tensor, method: str, gradients: bool
) -> Callable:
    """Capture a fixed shape and copy inputs and outputs on each replay."""
    a = first.detach().clone().requires_grad_(gradients)
    b = second.detach().clone().requires_grad_(gradients)

    evaluate = operation(method, "torch-cuda", "eager", gradients, torch)
    with torch.cuda.device(a.device):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate(a, b)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = evaluate(a, b)

    @torch.no_grad()
    def replay(x: torch.Tensor, y: torch.Tensor) -> tuple:
        for source, target in ((x, a), (y, b)):
            if (source.shape, source.dtype, source.device) != (
                target.shape,
                target.dtype,
                target.device,
            ):
                msg = "Capture a new graph for these inputs."
                raise ValueError(msg)
        a.copy_(x)
        b.copy_(y)
        graph.replay()
        return tuple(v.clone() for v in outputs)

    return replay


def measure(
    inputs: tuple, workload: str, method: str, gradients: bool, *, eager_only: bool
) -> dict[str, float]:
    """Check both input orders and alternate synchronized timings after warmup."""
    rows = 120 if gradients and workload == "UHD" else 0
    args = tuple(x.detach().requires_grad_(gradients) for x in inputs)
    frame = partial(evaluate_frame, rows=rows, backend="torch-cuda", xp=torch)
    eager = operation(method, "torch-cuda", "eager", gradients, torch)
    probe = tuple(x.reshape(-1, 3)[:: max(x.numel() // 48, 1)] for x in args)
    check(frame(eager, args), args, eager(*probe), "torch-cuda", gradients)
    calls = {"eager": eager}
    if not eager_only:
        example = tuple(x[:rows] for x in args) if rows else args
        replay = capture_delta_e(example[0], example[1], method, gradients)
        calls["graph"] = replay
        for pair in (args, args[::-1]):
            expected = frame(eager, pair)
            actual = frame(replay, pair)
            for x, y in zip(actual, expected, strict=True):
                if (x.shape, x.dtype, x.device) != (
                    y.shape,
                    y.dtype,
                    y.device,
                ) or not torch.equal(
                    x.reshape(-1).contiguous().view(torch.uint8),
                    y.reshape(-1).contiguous().view(torch.uint8),
                ):
                    msg = "Graph replay differs from eager execution."
                    raise ValueError(msg)
            del expected, actual, x, y

    rng = random.Random(1432)  # noqa: S311
    times: dict[str, list[int]] = {name: [] for name in calls}
    torch.cuda.synchronize()
    warmups = 3
    for i in range(CALLS[workload] + warmups):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            start = perf_counter_ns()
            values = frame(calls[name], args)
            elapsed = perf_counter_ns() - start
            del values
            if i >= warmups:
                times[name].append(elapsed)
    return {name: median(samples) / 1e9 for name, samples in times.items()}


CALLS = {"single": 31, "1080p": 7, "UHD": 5}


def main() -> None:
    """Time one independent run, leaving repetition to the serial runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--workload", choices=WORKLOADS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dtype = np.dtype(constants.DTYPE_FLOAT_DEFAULT).name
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
    with activate("torch-cuda", dtype):
        for workload, shape in WORKLOADS.items():
            if args.workload and args.workload != workload:
                continue
            inputs = tuple(
                torch.asarray(x, device="cuda")
                for x in lab_inputs(shape, dtype, near_matches=False)
            )
            for method in (args.method,) if args.method else METHODS:
                for gradients in (False, True):
                    times = measure(
                        inputs, workload, method, gradients, eager_only=args.eager_only
                    )
                    for mode, seconds in times.items():
                        writer.writerow(
                            (
                                sha,
                                "torch-cuda",
                                str(inputs[0].device),
                                mode,
                                dtype,
                                workload,
                                method,
                                gradients,
                                120 if gradients and workload == "UHD" else 0,
                                CALLS[workload],
                                f"{seconds:.9f}",
                            )
                        )
                    gc.collect()
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
