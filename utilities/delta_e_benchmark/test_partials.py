"""Regression checks for scoring individual partials at a singularity."""

from __future__ import annotations

import csv
import json
from collections import Counter
from io import StringIO
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("mpmath")

from utilities.delta_e_benchmark.audit import BASELINES
from utilities.delta_e_benchmark.cases import cases
from utilities.delta_e_benchmark.observations import (
    gradient_columns,
    gradient_status,
    record_observation,
)
from utilities.delta_e_benchmark.reference import observe
from utilities.delta_e_benchmark.report import report


def test_opposite_hue_partials(tmp_path: Path) -> None:
    """Catch both a discarded radial derivative and an unmarked angular jump."""
    first, second = [50.0, 0.0, 10.0], [55.0, 0.0, -20.0]
    ref = observe("CIE2000", first, second, tmp_path)
    slopes = ref["quantities"]["dE"]
    expected = np.asarray([s["numerical_derivative"] for s in slopes[:6]], dtype=float)
    np.testing.assert_array_equal(np.isnan(expected), [False, True, False] * 2)
    assert expected[2] == pytest.approx(0.801903479075)
    broken = expected.copy()
    broken[1], broken[2] = 0, np.nan
    baseline = "baseline_" + BASELINES["develop"][:9]
    value = float(ref["values"]["dE"])
    record = dict(
        backend="jax",
        device="cpu",
        mode="eager",
        dtype="float64",
        method="CIE2000",
        case="hue_jump_axis",
        category="hue_boundary",
        quantity="dE",
        baseline=baseline,
        first=first,
        second=second,
        before_value=value,
        after_value=value,
        reference_value=value,
        forward_compatible=True,
        forward_absolute_change=0,
        baseline_nonfinite_repaired=False,
        before_backward=expected.tolist(),
        after_backward=broken.tolist(),
        numerical=slopes,
    )
    counts = Counter()
    with (tmp_path / "observations.jsonl").open("w") as details:
        record_observation(
            csv.DictWriter(StringIO(), fieldnames=gradient_columns()),
            details,
            record,
            broken,
            expected,
            ref,
            {},
            0,
            counts,
            True,
        )
    assert counts["smooth_partial_checks"] == 4
    assert counts["undefined_partial_checks"] == 2
    assert (
        counts["smooth_partial_failures"] == counts["undefined_partial_failures"] == 1
    )
    metadata = {
        "versions": {baseline: {}},
        "backend_subnormal_backward": {"jax/float64/eager": True},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    rows = report(tmp_path, "develop")
    assert rows["Smooth partial fails at a singularity"] == {
        "evaluations": 4,
        "baseline": 0,
        "candidate": 1,
    }
    assert rows["Undefined partial lacks NaN at a singularity"] == {
        "evaluations": 2,
        "baseline": 0,
        "candidate": 1,
    }


def test_red_wrap_one_sided_limits(tmp_path: Path) -> None:
    """Distinguish a tiny persistent slope gap from smooth radial variation."""
    for b in (0.0, 1e-5):
        first, second = [50.0, 20.0, -b], [51.0, 20.0 if b else 10.0, b]
        ref = observe("CIE2000", first, second, tmp_path)
        for name in ("dE", "dE_squared"):
            slopes = ref["quantities"][name]
            assert slopes[1]["classification"] == (
                "unequal_one_sided_limits" if b else "converged_smooth_stencil"
            )
            assert slopes[2]["classification"] == "unequal_one_sided_limits"


def test_case_names() -> None:
    """Distinguish both neighbours of the CMC lightness boundary in the CSV."""
    dataset = cases()
    assert len({case.name for case in dataset}) == len(dataset)


def test_underflow_preserves_a_defined_partial() -> None:
    """A tiny but defined derivative can round to zero, never to NaN."""
    slope = {
        "classification": "converged_smooth_stencil",
        "numerical_derivative": "1e-54",
    }
    assert gradient_status(slope, 0.0, "float32")[0] == "reference_below_dtype_range"
    assert (
        gradient_status(slope, np.nan, "float32")[0]
        == "nonfinite_backward_at_smooth_stencil"
    )
