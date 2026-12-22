"""Reproduce the gradient table from one baseline in a completed audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import BASELINES
from .observations import (
    SLOPE_FAILURES,
    UNDEFINED,
    equal_forward,
    gradient_status,
    project,
    projection_roundoff,
)


def report(output: Path, baseline: str) -> dict[str, Counter]:
    """Count smooth pairs and individual coordinate checks at singularities."""
    metadata = json.loads((output / "metadata.json").read_text())
    baseline_id = "baseline_" + BASELINES[baseline][:9]
    if baseline_id not in metadata["versions"]:
        msg = f"The selected run does not include {baseline}."
        raise ValueError(msg)
    rows: dict[str, Counter] = {}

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
            key = "/".join(r[k] for k in ("backend", "dtype", "mode"))
            preserves = metadata["backend_subnormal_backward"][key]
            singular = any(s["classification"] in UNDEFINED for s in slopes)
            if singular and name == "dE" and r["first"] == r["second"]:
                count(
                    "Nonzero or nonfinite distance gradient at a match",
                    [np.any(g != 0) for g in gradients],
                )
                continue
            if not singular and name not in ("dE", "dH", "dE_squared"):
                continue
            if not singular and name == "dE":
                count("Distance gradient contains NaN at a smooth input", nan)
            failed = [False, False]
            # At a singularity the six partials can exist independently.
            # Coupled directions need a total derivative for projection.
            for slope in slopes[:6] if singular else slopes:
                direction = np.array(slope["direction"])
                bound = projection_roundoff(slopes, direction, dtype)
                statuses = [
                    gradient_status(
                        slope,
                        project(g, direction),
                        dtype,
                        bound,
                        preserves_subnormals=preserves,
                    )[0]
                    for g in gradients
                ]
                if singular:
                    if slope["classification"] in UNDEFINED:
                        count(
                            "Undefined partial lacks NaN at a singularity",
                            [status != "undefined_backward" for status in statuses],
                        )
                    else:
                        count(
                            "Smooth partial fails at a singularity",
                            [status in SLOPE_FAILURES for status in statuses],
                        )
                else:
                    for i, status in enumerate(statuses):
                        failed[i] |= status in SLOPE_FAILURES
            if not singular:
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
