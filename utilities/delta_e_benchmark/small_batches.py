"""Measure CIEDE2000 batch latency and PyTorch peak tensor memory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np

from .autodiff_runtime import operation
from .backends import activate
from .frames import device_name, lab_inputs, revision

if TYPE_CHECKING:
    from collections.abc import Callable

_BATCH_SIZES = (1000, 10000)
_TIMED_CALLS = 31


def peak_tensor_bytes(call: Callable, inputs: tuple) -> int:
    """Count live tensor storage allocated during one call with inputs resident."""
    torch = importlib.import_module("torch")
    device = inputs[0].device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        outputs = call(*inputs)
        torch.cuda.synchronize(device)
        del outputs
        return torch.cuda.max_memory_allocated(device) - baseline

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profiler:
        outputs = call(*inputs)
        del outputs

    with TemporaryDirectory() as directory:
        path = Path(directory) / "cpu-trace.json"
        profiler.export_chrome_trace(str(path))
        events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    # Each allocator event is one allocation or free. Operator memory totals
    # include their children and would count the same storage more than once.
    events = sorted(
        (event for event in events if event["name"] == "[memory]"),
        key=lambda event: event["ts"],
    )
    live = peak = 0
    for event in events:
        live += event["args"]["Bytes"]
        peak = max(peak, live)
        if live < 0:
            msg = "CPU trace freed storage allocated outside the measured call."
            raise RuntimeError(msg)
    if live or not peak:
        msg = "Incomplete CPU allocator trace."
        raise RuntimeError(msg)
    return peak


def main() -> None:
    """Write one row per batch and gradient setting for the imported revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("torch", "torch-cuda", "jax", "jax-cuda"), required=True
    )
    parser.add_argument("--mode", choices=("eager", "jit"), default="eager")
    args = parser.parse_args()
    is_torch = args.backend.startswith("torch")
    if is_torch and args.mode == "jit":
        parser.error("The JIT benchmark requires JAX.")
    sha = revision()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "revision",
            "backend",
            "mode",
            "device",
            "dtype",
            "pairs",
            "gradients",
            "calls",
            "median_ms",
            "peak_bytes",
            "distance_sha256",
            "first_gradient_sha256",
            "second_gradient_sha256",
        )
    )

    # The default-device context intercepts every PyTorch operation. Place
    # inputs explicitly so the timer measures a call on resident tensors.
    with activate(args.backend, "float64", torch_default_device=False) as xp:
        if is_torch:
            xp.set_num_threads(1)
            xp.set_num_interop_threads(1)
        for count in _BATCH_SIZES:
            pairs = lab_inputs((count,), "float64", near_matches=False)
            if is_torch:
                target = "cuda" if args.backend == "torch-cuda" else "cpu"
                inputs = tuple(
                    xp.asarray(x, device=target).requires_grad_() for x in pairs
                )
            else:
                inputs = tuple(xp.asarray(x) for x in pairs)
            device = device_name(args.backend, inputs[0])
            calls = [
                operation("CIE 2000", args.backend, args.mode, on, xp)
                for on in (False, True)
            ]
            times: list[list[int]] = [[], []]
            rng = random.Random(1432)  # noqa: S311
            for i in range(5 + _TIMED_CALLS):
                order = [0, 1]
                rng.shuffle(order)
                for j in order:
                    start = perf_counter_ns()
                    outputs = calls[j](*inputs)
                    if not is_torch:
                        for output in outputs:
                            output.block_until_ready()
                    elif args.backend == "torch-cuda":
                        xp.cuda.synchronize(inputs[0].device)
                    elapsed = perf_counter_ns() - start
                    del outputs
                    if i >= 5:
                        times[j].append(elapsed)
            for j, call in enumerate(calls):
                peak = peak_tensor_bytes(call, inputs) if is_torch else ""
                outputs = call(*inputs)
                host = [
                    np.asarray(x.detach().cpu() if is_torch else x) for x in outputs
                ]
                if not all(np.isfinite(x).all() for x in host):
                    msg = "A distance or gradient was non-finite on ordinary inputs."
                    raise ValueError(msg)
                digests = [hashlib.sha256(x.tobytes()).hexdigest() for x in host]
                del host, outputs
                writer.writerow(
                    (
                        sha,
                        args.backend,
                        args.mode,
                        device,
                        "float64",
                        count,
                        bool(j),
                        len(times[j]),
                        f"{median(times[j]) / 1e6:.6f}",
                        peak,
                        *(digests if j else [*digests, "", ""]),
                    )
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
