"""Time public delta E forward calls on one Lab pair, full HD and UHD frames.

Select precision with COLOUR_SCIENCE__DEFAULT_FLOAT_DTYPE before starting Python.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import subprocess
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np

import colour
from colour import constants

from .backends import activate

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

METHODS = ("CIE 1994", "CIE 2000", "CMC")
WORKLOADS = {"single": (), "1080p": (1080, 1920), "UHD": (2160, 3840)}


def revision() -> str:
    """Read the commit of the imported Colour package."""
    return subprocess.check_output(  # noqa: S603
        ["git", "-C", str(Path(colour.__file__).resolve().parent), "rev-parse", "HEAD"],  # noqa: S607
        text=True,
    ).strip()


def lab_inputs(shape: tuple[int, ...], dtype: str, *, near_matches: bool) -> tuple:
    """Generate identical input data for every revision, backend and execution mode."""
    rng = np.random.default_rng(1432)
    first, second = (rng.random((*shape, 3), dtype=np.dtype(dtype)) for _ in range(2))
    for image in (first, second):
        image[...] *= [100, 240, 240]
        image[...] -= [0, 120, 120]
    if near_matches:
        if shape:
            second[::2] = first[::2]
            second[1::2] = np.nextafter(first[1::2], second[1::2])
        else:
            second = np.nextafter(first, second)
    return first, second


def device_name(backend: str, value: Any) -> str:
    """Read the actual device from the array returned by the public dispatcher."""
    if backend == "numpy":
        if not isinstance(value, (np.ndarray, np.generic)):
            message = f"Expected a NumPy result, got {type(value)}."
            raise TypeError(message)
        return "cpu"
    if backend.startswith("jax"):
        return f"{value.device.platform}:{value.device.id}"
    if backend == "cupy":
        return f"cuda:{value.device.id}"
    return str(value.device)


def synchronize(backend: str, xp: ModuleType, result: Any) -> None:
    """Include asynchronous device execution in the wall time of each call."""
    if backend.startswith("jax"):
        result.block_until_ready()
    elif backend == "torch-cuda":
        xp.cuda.synchronize(result.device)
    elif backend == "torch-mps":
        xp.mps.synchronize()
    elif backend == "cupy":
        xp.cuda.get_current_stream().synchronize()


def measure(
    function: Callable,
    inputs: tuple,
    backend: str,
    xp: ModuleType,
    reference: np.ndarray,
    *,
    calls: int,
) -> tuple:
    """Warm the formula, check native results, then time completed calls."""
    first, second = inputs
    result = function(first, second)
    synchronize(backend, xp, result)
    device = device_name(backend, result)
    expected_device = {
        "numpy": "cpu",
        "jax": "cpu:0",
        "jax-cuda": "gpu:0",
        "torch": "cpu",
        "torch-cuda": "cuda:0",
        "torch-mps": "mps:0",
        "cupy": "cuda:0",
    }[backend]
    if (
        device != expected_device
        or device != device_name(backend, first)
        or device != device_name(backend, second)
        or result.shape != first.shape[:-1]
        or result.dtype != first.dtype
    ):
        message = f"Unexpected output shape, precision or device for {backend}."
        raise ValueError(message)
    # Check sixteen distributed pixels outside the timed section, or the one
    # scalar. Keep transfers outside the timer even for asynchronous devices.
    pixels = result.reshape(-1)
    sample = pixels[:: max(1, pixels.shape[0] // 16)]
    if backend == "cupy":
        sample = sample.get()
    elif backend.startswith("torch"):
        sample = sample.detach().cpu().numpy()
    np.testing.assert_allclose(np.asarray(sample), reference, rtol=2e-5, atol=1e-6)
    del result
    times = []
    for _ in range(calls):
        start = perf_counter_ns()
        result = function(first, second)
        synchronize(backend, xp, result)
        times.append(perf_counter_ns() - start)
        del result
    return device, calls, median(times) / 1e9


def main() -> None:
    """Write synchronized forward latencies for the imported Colour revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=(
            "numpy",
            "jax",
            "jax-cuda",
            "torch",
            "torch-cuda",
            "torch-mps",
            "cupy",
        ),
        default="numpy",
    )
    parser.add_argument("--near-matches", action="store_true")
    parser.add_argument("--workload", choices=WORKLOADS)
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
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
            "calls",
            "median_seconds",
        )
    )
    dtype = np.dtype(constants.DTYPE_FLOAT_DEFAULT).name
    methods = (args.method,) if args.method else METHODS
    if args.backend == "torch-mps" and dtype == "float64":
        parser.error("Set COLOUR_SCIENCE__DEFAULT_FLOAT_DTYPE=float32 for MPS.")
    with activate(args.backend, dtype) as xp:
        for name, shape in WORKLOADS.items():
            if args.workload and args.workload != name:
                continue
            first, second = lab_inputs(shape, dtype, near_matches=args.near_matches)
            inputs = xp.asarray(first), xp.asarray(second)
            stride = max(1, first.size // 3 // 16)
            sample_inputs = (
                first.reshape(-1, 3)[::stride],
                second.reshape(-1, 3)[::stride],
            )
            for method in methods:
                function = partial(colour.delta_E, method=method)
                reference = np.asarray(function(*sample_inputs))
                modes: dict[str, Any] = {"eager": function}
                if args.backend.startswith("jax"):
                    modes["jit"] = importlib.import_module("jax").jit(function)
                for mode, fn in modes.items():
                    call = fn
                    calls = 31 if not shape else 3
                    if (
                        shape
                        and args.backend == "jax"
                        and mode == "jit"
                        and method == "CIE 2000"
                    ):
                        # Use the warmed compiled executable for the longer CPU sample.
                        call = call.lower(*inputs).compile()
                        calls = 13
                    device, calls, seconds = measure(
                        call, inputs, args.backend, xp, reference, calls=calls
                    )
                    writer.writerow(
                        (
                            sha,
                            args.backend,
                            device,
                            mode,
                            dtype,
                            name,
                            method,
                            calls,
                            f"{seconds:.9f}",
                        )
                    )
                    sys.stdout.flush()
            del first, second, inputs, sample_inputs


if __name__ == "__main__":
    main()
