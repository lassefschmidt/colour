"""Compare Colour distances and gradients with historical and numerical values."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from colour.difference import delta_e
from colour.utilities import as_ndarray

from .backends import (
    activate,
    backward,
    jax_evaluator,
    native_stencils,
    preserves_subnormal_backward,
    quantity,
)
from .cases import cases, forward_groups
from .observations import compare_samples, equal_forward, gradient_columns, sanitized
from .reference import observe, opposite_distances

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

# Both upstream revisions are ancestors of the implementation under review.
BASELINES = {
    "develop": "4e0015060374ef9001a539d62f68a7f442b94780",
    "pr1432": "ac50a25482dd32b8f803680e4b360fb57daa2639",
}
BASE_QUANTITIES = ["dE", "dE_squared", "dL", "dC", "dH"]
ATTRIBUTES = [
    f"attributes.{name}"
    for name in ("S_L", "S_C", "S_H", "delta_L_p", "delta_C_p", "delta_H_p", "R_T")
]


def command(repo: Path, *args: str) -> str:
    """Read a Git object or revision from the benchmark checkout."""
    return subprocess.check_output(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        encoding="utf-8",
    )


def load_source(name: str, source: str, directory: Path) -> ModuleType:
    """Load one historical formula under a distinct module name."""
    path = directory / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        message = f"Cannot load the historical formula from {path}."
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bulk_forward(
    module: ModuleType, method: str, textiles: bool, mode: str, a: Any, b: Any
) -> np.ndarray:
    """Evaluate the public distance with the selected execution mode."""
    function = partial(quantity, module, method, "dE", textiles=textiles)
    if mode == "jit":
        function = importlib.import_module("jax").jit(function)
    return as_ndarray(function(a, b))


def bulk_distances(
    xp: ModuleType,
    modes: list[str],
    dtype: str,
    device: str,
    backend: str,
    method: str,
    versions: dict[str, ModuleType],
    args: argparse.Namespace,
    summary: dict,
) -> None:
    """Compare every seeded distance and retain the largest absolute difference."""
    for mode in modes:
        for group, (host_a, host_b) in forward_groups(args.forward_size, dtype).items():
            a, b = (
                xp.asarray(host_a, dtype=getattr(xp, dtype)),
                xp.asarray(host_b, dtype=getattr(xp, dtype)),
            )
            after = bulk_forward(
                versions["candidate"], method, args.textiles, mode, a, b
            )
            reference = (
                opposite_distances(args.forward_size, dtype, args.textiles)
                if method == "CIE2000" and group == "opposite_hues"
                else None
            )
            after_reference = (
                sum(
                    not equal_forward(x, y, dtype)[0]
                    for x, y in zip(reference, after, strict=True)
                )
                if reference is not None
                else None
            )
            for baseline, module in versions.items():
                if baseline == "candidate":
                    continue
                before = bulk_forward(module, method, args.textiles, mode, a, b)
                flags = [
                    equal_forward(x, y, dtype)[0]
                    for x, y in zip(before, after, strict=True)
                ]
                diff = np.abs(after - before)
                maximum_index = (
                    int(np.nanargmax(diff)) if np.any(np.isfinite(diff)) else 0
                )
                row = dict(
                    backend=backend,
                    mode=mode,
                    device=device,
                    dtype=dtype,
                    method=method,
                    baseline=baseline,
                    group=group,
                    count=len(before),
                    failures=len(flags) - sum(flags),
                    before_reference_failures=(
                        sum(
                            not equal_forward(x, y, dtype)[0]
                            for x, y in zip(reference, before, strict=True)
                        )
                        if reference is not None
                        else None
                    ),
                    after_reference_failures=after_reference,
                    different_values=int(np.count_nonzero(before != after)),
                    different_bit_patterns=int(
                        np.count_nonzero(
                            np.ascontiguousarray(before).view(f"u{before.itemsize}")
                            != np.ascontiguousarray(after).view(f"u{after.itemsize}")
                        )
                    ),
                    maximum_absolute_change=float(np.nanmax(diff)),
                    worst_first=host_a[maximum_index].tolist(),
                    worst_second=host_b[maximum_index].tolist(),
                    worst_before=float(before[maximum_index]),
                    worst_after=float(after[maximum_index]),
                )
                summary["forward"].append(sanitized(row))


def compiled_value(evaluate: Callable, a: Any, b: Any) -> Any:
    """Use the same compiled forward calculation at each finite-difference point."""
    return evaluate(a, b)[0][1]


def evaluate_versions(
    versions: dict[str, ModuleType],
    xp: ModuleType,
    first: Any,
    second: Any,
    method: str,
    name: str,
    mode: str,
    args: argparse.Namespace,
) -> tuple[dict, dict]:
    """Evaluate each source on the same batch, including both input gradients."""
    results = {}
    native = {}
    for label, module in versions.items():
        function = partial(quantity, module, method, name, textiles=args.textiles)
        evaluate = jax_evaluator(function, True) if mode == "jit" else None
        results[label] = backward(
            xp, function, first, second, mode == "jit", evaluate=evaluate
        )
        if args.native_stencils:
            native_function = (
                partial(compiled_value, evaluate) if evaluate is not None else function
            )
            native[label] = native_stencils(
                xp, native_function, first, second, results[label][0]
            )
    return results, native


def prepare_run(args: argparse.Namespace, output: Path) -> tuple[dict, dict, Path]:
    """Read the pinned formula sources and record the software and input provenance."""
    root = Path(__file__).resolve().parent
    repo = root.parents[1]
    source_path = repo / "colour" / "difference" / "delta_e.py"
    if Path(delta_e.__file__).resolve() != source_path:
        message = "Run the benchmark as a module from the root of the Colour checkout."
        raise RuntimeError(message)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        message = f"Choose an empty output directory. {output} already contains files."
        raise ValueError(message)
    snapshots = output / "sources"
    snapshots.mkdir()
    cache = output / "reference-cache"
    cache.mkdir()
    versions = {}
    source_metadata = {}
    for index, baseline in enumerate(args.baselines):
        sha = BASELINES[baseline]
        try:
            blob = command(
                repo, "rev-parse", f"{sha}:colour/difference/delta_e.py"
            ).strip()
            source = command(repo, "cat-file", "blob", blob)
        except subprocess.CalledProcessError as error:
            message = f"Missing history for {baseline}. Use a full clone of the branch."
            raise RuntimeError(message) from error
        label = f"baseline_{sha[:9]}"
        versions[label] = load_source(
            f"audit_baseline_{index}_{sha[:9]}", source, snapshots
        )
        source_metadata[label] = dict(
            commit=sha,
            git_blob=blob,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        )
    versions["candidate"] = delta_e
    source_metadata["candidate"] = dict(
        head=command(repo, "rev-parse", "HEAD").strip(),
        commit=command(
            repo,
            "log",
            "-1",
            "--format=%H",
            "--",
            "colour/difference/delta_e.py",
            "colour/difference/_delta_e_*.py",
        ).strip(),
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
    )
    metadata: dict[str, Any] = dict(
        repo=str(repo),
        audit_sources={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.glob("*.py")
        },
        versions=source_metadata,
        python=sys.version,
        platform=platform.platform(),
        packages={},
        requested_backends=args.backends,
        requested_dtypes=args.dtypes,
        jax_x64=args.jax_x64,
        numerical_reference="mpmath with three adaptive finite-difference steps.",
        forward_tolerances={
            "float32": "2e-5 absolute + 8 eps relative",
            "float64": "1e-12 absolute + 8 eps relative",
            "dH": "absolute tolerance at least 1e-6 for neutral cancellation artifacts",
        },
        gradient_relative_tolerance=5e-4,
        warning="Unequal one-sided slopes and divergent slopes are flagged separately.",
    )
    metadata["candidate_support_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_path.parent.glob("_delta_e_*.py")
    }
    metadata["options"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata["native_stencil_execution"] = (
        "JIT centres and neighbours use the same compiled function."
    )
    for package in (
        "numpy",
        "mpmath",
        "jax",
        "jaxlib",
        "torch",
        "array-api-compat",
        "array-api-extra",
    ):
        with suppress(importlib.metadata.PackageNotFoundError):
            metadata["packages"][package] = importlib.metadata.version(package)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return versions, metadata, cache


def run(args: argparse.Namespace) -> int:
    """Run the selected comparisons and write their numerical observations."""
    if args.forward_size < 0:
        message = "The group size must be non-negative."
        raise ValueError(message)
    if (
        not args.jax_x64
        and "float64" in args.dtypes
        and any(b.startswith("jax") for b in args.backends)
    ):
        message = "Use --dtypes float32 with --no-jax-x64."
        raise ValueError(message)
    output = args.output.resolve()
    versions, metadata, cache = prepare_run(args, output)
    dataset = [
        case
        for case in cases()
        if not args.categories or case.category in args.categories
    ]
    summary = {"forward": [], "gradients": {}, "errors": []}
    detailed_path = output / "observations.jsonl"
    flat_path = output / "gradients.csv"
    counters = defaultdict(Counter)
    started = time.monotonic()
    with detailed_path.open("w") as details, flat_path.open("w", newline="") as flat:
        writer = csv.DictWriter(flat, fieldnames=gradient_columns())
        writer.writeheader()
        for dtype in args.dtypes:
            selected = [case for case in dataset if dtype in case.dtypes]
            if not selected:
                continue
            host_first = np.asarray([case.first for case in selected], dtype=dtype)
            host_second = np.asarray([case.second for case in selected], dtype=dtype)
            references = {}
            for method in args.methods:
                print(  # noqa: T201
                    f"Numerical reference: {method} {dtype}, {len(selected)} cases",
                    flush=True,
                )
                for index in range(len(selected)):
                    references[method, index] = observe(
                        method,
                        host_first[index].astype(float).tolist(),
                        host_second[index].astype(float).tolist(),
                        cache,
                        args.textiles,
                    )
            for backend in args.backends:
                try:
                    with activate(backend, dtype, jax_x64=args.jax_x64) as xp:
                        first = xp.asarray(host_first, dtype=getattr(xp, dtype))
                        second = xp.asarray(host_second, dtype=getattr(xp, dtype))
                        device = str(getattr(first, "device", "cpu"))
                        print(  # noqa: T201
                            f"Native execution: {backend} {dtype} {device}", flush=True
                        )
                        modes = (
                            ["eager", "jit"]
                            if args.jit and backend.startswith("jax")
                            else ["eager"]
                        )
                        subnormal = {
                            mode: preserves_subnormal_backward(xp, dtype, mode == "jit")
                            for mode in modes
                        }
                        metadata.setdefault("backend_subnormal_backward", {}).update(
                            {
                                f"{backend}/{dtype}/{mode}": value
                                for mode, value in subnormal.items()
                            }
                        )
                        for method in args.methods:
                            names = BASE_QUANTITIES + (
                                ATTRIBUTES
                                if method == "CIE2000" and args.attributes
                                else []
                            )
                            for mode in modes:
                                for name in names:
                                    results, native = evaluate_versions(
                                        versions,
                                        xp,
                                        first,
                                        second,
                                        method,
                                        name,
                                        mode,
                                        args,
                                    )
                                    compare_samples(
                                        results,
                                        native,
                                        selected,
                                        (host_first, host_second),
                                        references,
                                        (backend, mode, dtype, method),
                                        device,
                                        name,
                                        writer,
                                        details,
                                        counters,
                                        subnormal[mode],
                                    )
                                details.flush()
                                flat.flush()
                            if args.forward_size:
                                bulk_distances(
                                    xp,
                                    modes,
                                    dtype,
                                    device,
                                    backend,
                                    method,
                                    versions,
                                    args,
                                    summary,
                                )
                except Exception as error:  # noqa: BLE001 - record each backend failure
                    summary["errors"].append(
                        dict(backend=backend, dtype=dtype, exception=repr(error))
                    )
                    traceback.print_exc()
        summary["gradients"] = {
            " / ".join(key): dict(value) for key, value in counters.items()
        }
        summary["elapsed_seconds"] = time.monotonic() - started
        summary["case_count"] = len(dataset)
    (output / "summary.json").write_text(
        json.dumps(sanitized(summary), indent=2, allow_nan=False) + "\n"
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if summary["forward"]:
        with (output / "forward.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary["forward"][0]))
            writer.writeheader()
            writer.writerows(summary["forward"])
    forward_failures = sum(row["failures"] for row in summary["forward"])
    reference_failures = sum(
        row["after_reference_failures"] or 0 for row in summary["forward"]
    )
    detailed_failures = sum(
        row.get("scalar_forward_failures", 0) for row in summary["gradients"].values()
    )
    exact_failures = sum(row["exact_match_failures"] for row in counters.values())
    neighbour_forwards = sum(
        row["neighbour_forward_failures"] for row in counters.values()
    )
    neighbour_failures = sum(row["near_match_failures"] for row in counters.values())
    smooth_failures = sum(
        row["smooth_distance_gradient_failures"] for row in counters.values()
    )
    hue_failures = sum(row["smooth_hue_gradient_failures"] for row in counters.values())
    component_failures = sum(
        row["smooth_component_gradient_failures"] for row in counters.values()
    )
    partial_failures = sum(
        row["smooth_partial_failures"] + row["undefined_partial_failures"]
        for row in counters.values()
    )
    lines = [
        "Local Colour numerical audit",
        "",
        f"Cases: {len(dataset)}",
        f"Elapsed seconds: {summary['elapsed_seconds']:.2f}",
        f"Bulk forward compatibility failures: {forward_failures}",
        f"Detailed scalar forward compatibility failures: {detailed_failures}",
        f"Seeded opposite-hue reference failures: {reference_failures}",
        f"Exact-match failures (per quantity and baseline): {exact_failures}",
        f"Neighbour forward failures (per quantity and baseline): {neighbour_forwards}",
        f"Neighbour gradient failures (direction, baseline): {neighbour_failures}",
        f"Smooth distance gradient failures (direction, baseline): {smooth_failures}",
        f"Smooth hue gradient failures (direction, baseline): {hue_failures}",
        f"Other smooth gradient failures (direction, baseline): {component_failures}",
        f"Coordinate failures at singularities (partial, baseline): {partial_failures}",
        f"Backend execution errors: {len(summary['errors'])}",
        "",
        "Gradient observations (counts are per axis and baseline):",
    ]
    for key, counts in summary["gradients"].items():
        lines.append(
            key + ": " + ", ".join(f"{name}={value}" for name, value in counts.items())
        )
    lines += [
        "",
        "See gradients.csv for slopes, backward derivatives and forward values.",
        "See observations.jsonl for quantized inputs and reference precision.",
        "Exit status checks forwards, smooth gradients, individual partials at",
        "singularities, exact matches and their named neighbours.",
    ]
    (output / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]), flush=True)  # noqa: T201
    if summary["errors"]:
        return 2
    return int(
        bool(
            forward_failures
            or detailed_failures
            or reference_failures
            or exact_failures
            or neighbour_forwards
            or neighbour_failures
            or smooth_failures
            or hue_failures
            or component_failures
            or partial_failures
        )
    )


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the review benchmark."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--baselines", nargs="+", choices=list(BASELINES), default=list(BASELINES)
    )
    result.add_argument("--output", type=Path, required=True)
    result.add_argument(
        "--backends",
        nargs="+",
        choices=["numpy", "jax", "jax-cuda", "torch", "torch-cuda"],
        default=["numpy"],
    )
    result.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float32", "float64"],
        default=["float32", "float64"],
    )
    result.add_argument(
        "--methods",
        nargs="+",
        choices=["CIE1994", "CIE2000", "CMC"],
        default=["CIE1994", "CIE2000", "CMC"],
    )
    result.add_argument(
        "--categories", nargs="+", choices=sorted({case.category for case in cases()})
    )
    result.add_argument(
        "--attributes",
        action="store_true",
        help="Include every public CIEDE2000 intermediate attribute.",
    )
    result.add_argument("--jit", action="store_true")
    result.add_argument(
        "--jax-x64",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow JAX float64 working precision (default: enabled).",
    )
    result.add_argument(
        "--native-stencils", action=argparse.BooleanOptionalAction, default=True
    )
    result.add_argument("--textiles", action="store_true")
    result.add_argument(
        "--forward-size",
        type=int,
        default=10000,
        help="Pairs per seeded group. Zero skips the bulk comparison.",
    )
    return result


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
