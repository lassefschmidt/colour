"""Reproduce the delta E timing comparison, running one worker at a time."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = {
    "1": ("v0.4.7", "a3bfe349685f528100672e5c8ca2dfeeef64a273"),
    "2": ("develop", "4e0015060374ef9001a539d62f68a7f442b94780"),
    "3": ("Before speedups", "36dfcfccb0625f8022b7533eb0378442f0fad19f"),
    "4": ("After speedups", "d45b2c880aecd754c2656577ccc607736bf5380b"),
    "review": ("Before consolidation", "250f1bff6613c7b01ca1dbb6eab4eef780d3bb86"),
    "consolidated": ("After consolidation", "644861ad5db31cbe518b21a6f88f077e5e0d2cca"),
}
BACKENDS = ("numpy", "jax", "torch", "cupy", "jax-cuda", "torch-cuda")
METHODS = ("CIE 1994", "CIE 2000", "CMC")
COLUMNS: tuple[str, ...] = (
    "version",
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
    "median_ms",
)


@contextmanager
def checkout(sha: str) -> Iterator[Path]:
    """Run each revision in its own checkout without touching the caller's files."""
    with TemporaryDirectory() as temp:
        path = Path(temp) / "colour"
        git = ["git", "-C", str(ROOT), "worktree"]
        subprocess.run([*git, "add", "--quiet", "--detach", str(path), sha], check=True)  # noqa: S603
        try:
            yield path
        finally:
            subprocess.run([*git, "remove", str(path)], check=True)  # noqa: S603


def workers(backend: str, version: str, method: str | None) -> Iterator[list[str]]:
    """Select the published forward, paired and compiled measurements."""
    select = ["--method", method] if method else []
    if backend != "torch-cuda":
        yield ["frames", "--backend", backend, *select]
    if backend in ("numpy", "cupy"):
        return
    yield ["autodiff_runtime", "--backend", backend, "--mode", "eager", *select]
    if backend.startswith("jax"):
        calls = "13" if backend == "jax-cuda" else "3"
        yield [
            "autodiff_runtime",
            "--backend",
            backend,
            "--mode",
            "jit",
            "--frame-calls",
            calls,
            *select,
        ]
    elif backend == "torch":
        for key in (method,) if method else METHODS:
            yield ["pytorch_cpu", "--method", key]
    else:
        # The original gradient fix performs a host read during capture.
        yield ["pytorch_cuda", *select, *(["--eager-only"] if version == "3" else [])]


def run_worker(
    path: Path, version: str, dtype: str, job: list[str], workload: str | None
) -> Iterator[dict[str, str]]:
    """Import Colour from the selected worktree and the harness from this branch."""
    label, sha = VERSIONS[version]
    module, *options = job
    cmd = [sys.executable, "-m", f"utilities.delta_e_benchmark.{module}", *options]
    if workload:
        cmd.extend(["--workload", workload])
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(
            [str(path), str(ROOT), *env.get("PYTHONPATH", "").split(os.pathsep)]
        ),
        COLOUR_SCIENCE__DEFAULT_FLOAT_DTYPE=dtype,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    runs = 3 if module == "pytorch_cuda" else 1
    samples = []
    for _ in range(runs):
        data = subprocess.check_output(cmd, cwd=path, env=env, text=True)  # noqa: S603
        sample = list(csv.DictReader(data.splitlines()))
        if not sample or any(
            r["revision"] != sha or r["dtype"] != dtype for r in sample
        ):
            msg = f"Unexpected revision, precision or empty result from {module}."
            raise ValueError(msg)
        samples.append(sample)
    for group in zip(*samples, strict=True):
        times = [float(r.pop("median_seconds")) for r in group]
        row = group[0]
        if any(other != row for other in group[1:]):
            msg = "Repeated CUDA runs returned different configurations."
            raise ValueError(msg)
        row["version"] = label
        on = row.get("gradients") == "True"
        if module == "pytorch_cpu":
            rows = 120 if on and row["workload"] == "UHD" else 0
            row.update(
                backend="torch", device="cpu", mode="compiled", rows_per_call=str(rows)
            )
        if module == "autodiff_runtime" and row["backend"] == "torch-cuda" and on:
            # Eager CUDA and graph replay are measured together instead.
            continue
        row["gradients"] = (
            "On" if on else ("Off (paired)" if module == "autodiff_runtime" else "Off")
        )
        row.setdefault("rows_per_call", "0")
        row["median_ms"] = f"{median(times) * 1000:.6f}"
        yield row


def main() -> None:
    """Write the selected rows in the same format as runtime.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=["4"])
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=["numpy"])
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=("float32", "float64"),
        default=["float32", "float64"],
    )
    parser.add_argument("--workload", choices=("single", "1080p", "UHD"))
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    if args.versions == ["1"] and "numpy" not in args.backends:
        parser.error("v0.4.7 only supports the NumPy backend.")
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for version in args.versions:
        if version == "1" and "numpy" not in args.backends:
            continue
        label, sha = VERSIONS[version]
        with checkout(sha) as path:
            for backend in ["numpy"] if version == "1" else args.backends:
                for dtype in args.dtypes:
                    for job in workers(backend, version, args.method):
                        sys.stderr.write(f"{label} {dtype} {' '.join(job)}\n")
                        writer.writerows(
                            run_worker(path, version, dtype, job, args.workload)
                        )
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
