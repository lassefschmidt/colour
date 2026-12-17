"""Reproduce the gradient table from one baseline in a completed audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import BASELINES
from .observations import equal_forward, gradient_status, project, projection_roundoff


def report(output: Path, baseline: str) -> dict[str, Counter]:
    """Count each Lab pair, method and autodiff configuration once per row."""
    metadata = json.loads((output / "metadata.json").read_text())
    baseline_id = "baseline_" + BASELINES[baseline][:9]
    if baseline_id not in metadata["versions"]:
        msg = f"The selected run does not include {baseline}."
        raise ValueError(msg)
    rows: dict[str, Counter] = {}
    undefined = {"unequal_one_sided_limits", "jump_or_unbounded_slope"}
    failures = {
        "nonfinite_backward_at_smooth_stencil",
        "gradient_mismatch",
        "nonzero_backward_at_stationary_limit",
    }

    def count(label: str, values: tuple | list) -> None:
        row = rows.setdefault(label, Counter())
        row["evaluations"] += 1
        for column, value in zip(("baseline", "candidate"), values, strict=True):
            row[column] += int(value)

    with (output / "observations.jsonl").open() as records, np.errstate(all="ignore"):
        for line in records:
            r = json.loads(line)
            name, dtype = r["quantity"], r["dtype"]
            if r["baseline"] != baseline_id or r["backend"] == "numpy":
                continue
            if name not in ("dE", "dH", "dE_squared"):
                continue
            if name == "dE":
                ref = float(r["reference_value"])
                count(
                    "Distance outside reference tolerance",
                    [
                        not equal_forward(ref, float(r[k]), dtype)[0]
                        for k in ("before_value", "after_value")
                    ],
                )
            gradients = [
                np.array(r[k], dtype=float)
                for k in ("before_backward", "after_backward")
            ]
            nan = [np.any(np.isnan(g)) for g in gradients]
            slopes = r["numerical"]
            if any(s["classification"] in undefined for s in slopes):
                if name == "dE":
                    match = r["first"] == r["second"]
                    label = "exact match" if match else "other singularity"
                    count(f"Distance gradient contains NaN at {label}", nan)
                elif name == "dH":
                    count("Hue gradient contains NaN at a singularity", nan)
                continue
            if name == "dE":
                count("Distance gradient contains NaN at a smooth input", nan)
            key = "/".join(r[k] for k in ("backend", "dtype", "mode"))
            preserves = metadata["backend_subnormal_backward"][key]
            failed = [False, False]
            for s in slopes:
                direction = np.array(s["direction"])
                bound = projection_roundoff(slopes, direction, dtype)
                for i, g in enumerate(gradients):
                    actual = project(g, direction)
                    status, _ = gradient_status(s, actual, dtype, False, bound)
                    flushed = (
                        not preserves
                        and actual == 0
                        and 0
                        < abs(float(s["numerical_derivative"]))
                        < np.finfo(dtype).tiny
                    )
                    failed[i] |= status in failures and not flushed
            count(f"Smooth {name} gradient fails a numerical check", failed)
    return rows


def main() -> None:
    """Print the denominator and both failure counts for each quantity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", choices=list(BASELINES), default="develop")
    args = parser.parse_args()
    print(f"{'Check':54} {'Evaluations':>12} {args.baseline:>10}  Candidate")  # noqa: T201
    for label, row in report(args.output, args.baseline).items():
        print(  # noqa: T201
            f"{label:54} {row['evaluations']:12,} {row['baseline']:10,}"
            f" {row['candidate']:10,}"
        )


if __name__ == "__main__":
    main()
