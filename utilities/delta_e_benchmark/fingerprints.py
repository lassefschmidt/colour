"""Check the review results against the recorded implementation fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from colour.difference import delta_e
from colour.utilities import as_ndarray

from .backends import activate, backward
from .cases import cases, forward_groups

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType


def record(records: dict, key: str, value: Any) -> None:
    """Fingerprint the raw bytes, count and dtype of a result array."""
    array = np.ascontiguousarray(value)
    records[key] = dict(
        count=array.size,
        dtype=str(array.dtype),
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
    )


def weighted_component(
    metric: Callable, name: str, options: dict, a: Any, b: Any
) -> Any:
    """Return one of the four public components with non-default weights."""
    return getattr(metric(a, b, additional_data=True, **options), name)


def fingerprint(xp: ModuleType, method: str, dtype: str, mode: str) -> str:
    """Combine the seeded distances and the weighted values and Lab gradients."""
    metric = getattr(delta_e, "delta_E_" + method)
    forward = metric
    if mode == "jit":
        forward = importlib.import_module("jax").jit(metric)
    records = {}
    for group, (a, b) in forward_groups(10000, dtype).items():
        record(
            records, "bulk/" + group, as_ndarray(forward(xp.asarray(a), xp.asarray(b)))
        )
    selected = [case for case in cases() if dtype in case.dtypes]
    a = xp.asarray([case.first for case in selected], dtype=getattr(xp, dtype))
    b = xp.asarray([case.second for case in selected], dtype=getattr(xp, dtype))
    options = {"l": 1.3, "c": 0.7} if method == "CMC" else {"textiles": True}
    for name in ("dE", "dL", "dC", "dH"):
        function = partial(weighted_component, metric, name, options)
        result = backward(xp, function, a, b, mode == "jit")
        for part, value in zip(("value", "first", "second"), result, strict=True):
            if value is not None:
                record(records, f"custom-weights/{name}/{part}", value)
    serialized = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(serialized).hexdigest()


def main() -> int:
    """Compare the selected configurations with the recorded reference digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("numpy", "jax", "jax-cuda", "torch", "torch-cuda"),
        default=["numpy"],
    )
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("fingerprints.json").read_text())
    mismatches = []
    for backend in args.backends:
        for dtype in ("float32", "float64"):
            with activate(backend, dtype) as xp, np.errstate(all="ignore"):
                modes = ("eager", "jit") if backend.startswith("jax") else ("eager",)
                for mode in modes:
                    for method in ("CIE1994", "CIE2000", "CMC"):
                        key = f"{backend}/{dtype}/{mode}/{method}"
                        actual = fingerprint(xp, method, dtype, mode)
                        if actual != expected[key]:
                            mismatches.append(key)
                            print(f"{key}: expected {expected[key]}, got {actual}")  # noqa: T201
                        else:
                            print(f"{key}: match")  # noqa: T201
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
