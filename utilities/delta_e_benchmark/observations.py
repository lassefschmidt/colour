"""Record forward differences and compare backward gradients with numerical slopes."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

if TYPE_CHECKING:
    import csv
    from collections import Counter

    from .cases import AuditCase


UNDEFINED = {"jump_or_unbounded_slope", "unequal_one_sided_limits"}
SLOPE_FAILURES = {
    "nonfinite_backward_at_smooth_stencil",
    "nonzero_backward_at_stationary_limit",
    "gradient_mismatch",
}


def finite(value: Any) -> bool:
    """Return whether a recorded scalar has a finite value."""
    return value is not None and math.isfinite(float(value))


def sanitized(value: Any) -> Any:
    """Convert arrays of scalar records to portable JSON values."""
    if isinstance(value, dict):
        return {key: sanitized(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitized(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return (
            "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        )
    return value


def equal_forward(
    before: float, after: float, dtype: str, component: str = "dE"
) -> tuple[bool, float | None]:
    """Compare forward values using the recorded per-precision tolerances."""
    if not finite(before) or not finite(after):
        return bool(
            (math.isnan(float(before)) and math.isnan(float(after))) or before == after
        ), None
    delta = abs(float(after) - float(before))
    # Explicit, reported absolute limits plus eight machine epsilons relative.
    # These permit insignificant roundoff while rejecting hue-branch jumps.
    absolute = 2e-5 if dtype == "float32" else 1e-12
    if component == "dH":
        absolute = max(absolute, 1e-6)
    limit = absolute + 8 * np.finfo(dtype).eps * abs(float(before))
    return bool(delta <= limit), delta


def gradient_status(  # noqa: PLR0911 - each return names a distinct outcome
    observation: dict,
    actual: float | None,
    dtype: str,
    roundoff_bound: float = 0,
    *,
    preserves_subnormals: bool = True,
) -> tuple[str, float | None]:
    """Compare a backward derivative with the independent one-sided slopes."""
    classification = observation["classification"]
    if classification in UNDEFINED:
        if actual is None:
            return "undefined_reference", None
        return (
            "undefined_backward" if math.isnan(actual) else "missing_undefined_marker"
        ), None
    if actual is None:
        return "no_autodiff_backend", None
    numerical = float(observation["numerical_derivative"])
    # Underflow can round a valid partial to zero, never to NaN.
    info = np.finfo(dtype)
    if abs(numerical) > float(info.max):
        return "reference_above_dtype_range", None
    if not finite(actual):
        return "nonfinite_backward_at_smooth_stencil", None
    if numerical == 0 and Decimal(observation["numerical_derivative"]) != 0:
        return "reference_below_float64_range", None
    info = np.finfo(dtype)
    if (
        not preserves_subnormals
        and actual == 0
        and 0 < abs(numerical) < float(info.tiny)
    ):
        return "backend_flushes_subnormal_derivative", None
    if numerical != 0 and abs(numerical) < float(info.tiny) * float(info.eps):
        return "reference_below_dtype_range", None
    if abs(float(actual) - numerical) <= roundoff_bound and float(actual) != numerical:
        return "within_recorded_roundoff_bound", abs(float(actual) - numerical)
    if numerical == 0:
        return (
            "matches_stationary_limit"
            if float(actual) == 0
            else "nonzero_backward_at_stationary_limit"
        ), abs(float(actual))
    error = abs((float(actual) - numerical) / numerical)
    return ("matches_numerical" if error <= 5e-4 else "gradient_mismatch"), error


def projection_roundoff(
    observations: list[dict], direction: np.ndarray, dtype: str
) -> float:
    """Estimate the rounding error when projecting a gradient onto a direction."""
    coordinate = observations[:6]
    # A missing partial in a different coordinate cannot affect the
    # rounding error of a finite partial (including a subnormal one).
    if any(
        item["numerical_derivative"] is None and weight != 0
        for item, weight in zip(coordinate, direction, strict=True)
    ):
        return 0.0
    coefficients = np.array(
        [float(item["numerical_derivative"] or 0) for item in coordinate]
    )
    if not np.all(np.isfinite(coefficients)):
        return 0.0
    with np.errstate(all="ignore"):
        rounded = coefficients.astype(dtype)
        ulps = np.abs(np.spacing(rounded)).astype(float)
    if not np.all(np.isfinite(ulps)):
        return 0.0
    budget = float(np.sum(4 * ulps * np.abs(direction)))
    # Exact stationary partials can retain cancellation noise from their own
    # chromatic block. Never use lightness to excuse a tiny chromatic error.
    if np.count_nonzero(direction) == 1:
        axis = int(np.flatnonzero(direction)[0])
        if coefficients[axis] == 0 and axis % 3:
            block = coefficients[[1, 2, 4, 5]]
            budget = max(budget, float(8 * np.finfo(dtype).eps * np.max(np.abs(block))))
    return budget


def project(gradient: np.ndarray | None, direction: np.ndarray) -> float | None:
    """Project the participating gradient components onto one test direction."""
    if gradient is None:
        return None
    used = direction != 0
    return float(np.sum(gradient[used] * direction[used]))


def record_observation(
    writer: csv.DictWriter,
    details: TextIO,
    record: dict,
    candidate_gradient: np.ndarray | None,
    old_gradient: np.ndarray | None,
    reference: dict,
    native: dict,
    index: int,
    counts: Counter,
    preserves_subnormals: bool,
) -> None:
    """Record one case and its coordinate and coupled directional derivatives."""
    dtype, baseline = record["dtype"], record["baseline"]
    name = record["quantity"]
    if native:
        record["native_stencils"] = {
            label: [
                [
                    {field: float(values[index]) for field, values in step.items()}
                    for step in axis
                ]
                for axis in native[label]
            ]
            for label in (baseline, "candidate")
        }
    details.write(json.dumps(sanitized(record), allow_nan=False) + "\n")
    counts["forward_compared"] += 1
    counts["forward_failures"] += int(not record["forward_compatible"])
    if record["baseline_nonfinite_repaired"]:
        counts["baseline_nonfinite_repaired"] += 1
    if not finite(record["before_value"]) and not finite(record["after_value"]):
        counts["paired_nonfinite_forwards"] += 1
    if name == "dE":
        counts["scalar_forward_failures"] += int(not record["forward_compatible"])
    distance = name in ("dE", "dE_squared")
    exact = record["first"] == record["second"]
    near_case = record["category"] in ("match_convention", "transverse_gradient")
    neighbour = distance and not exact and near_case
    if distance and exact:
        counts["exact_match_checks"] += 1
        counts["exact_match_failures"] += int(
            record["after_value"] != 0
            or (candidate_gradient is not None and not np.all(candidate_gradient == 0))
        )
    elif neighbour or (name == "dH" and near_case):
        # The general absolute tolerance would accept zero for a one-ULP
        # neighbour. Compare to the reference rounded to the result dtype,
        # including a squared distance that legitimately underflows to zero.
        expected = float(np.asarray(record["reference_value"], dtype=dtype))
        counts["neighbour_forward_failures"] += int(
            not math.isclose(
                record["after_value"], expected, rel_tol=8 * np.finfo(dtype).eps
            )
        )
    # A finite derivative can fit the result dtype even when the value
    # itself overflows. Keep the two classifications independent.
    if abs(float(reference["values"][name])) > float(np.finfo(dtype).max):
        counts["quantity_value_above_dtype_range"] += 1
    quantity_undefined = any(
        item["classification"] in UNDEFINED for item in reference["quantities"][name]
    )
    for axis, observation in enumerate(reference["quantities"][name]):
        direction = np.asarray(observation["direction"], dtype=float)

        actual = project(candidate_gradient, direction)
        bound = projection_roundoff(reference["quantities"][name], direction, dtype)
        status, error = gradient_status(
            observation, actual, dtype, bound, preserves_subnormals=preserves_subnormals
        )
        if quantity_undefined and axis >= 6 and actual is not None:
            # At a singularity a coupled directional derivative need not
            # equal the projection of the six coordinate derivatives.
            status, error = "coupled_direction_at_singularity", None
        if (
            name == "dE_squared"
            and not exact
            and actual is not None
            and not finite(actual)
            and any(
                item["classification"] in UNDEFINED
                for item in reference["quantities"]["dE"]
            )
            and not quantity_undefined
        ):
            status = "composition_through_undefined_distance"
        if distance and exact and actual is not None:
            if actual != 0:
                status, error = "exact_match_gradient_failure", None
            elif name == "dE":
                status, error = "documented_zero_at_exact_match", None
        if neighbour:
            # All chromatic coordinates in the transverse controls have a
            # nonzero slope. A falsely stationary reference could otherwise
            # pass a zero backward result for the very signal under test.
            chromatic = (
                axis < 6 and axis % 3 != 0 and record["first"][0] == record["second"][0]
            )
            if quantity_undefined or (
                chromatic
                and observation["classification"] != "converged_smooth_stencil"
            ):
                status = "unresolved_neighbour_reference"
            if actual is not None and status in (
                "reference_below_dtype_range",
                "reference_below_float64_range",
            ):
                smallest = float(np.finfo(dtype).tiny) * float(np.finfo(dtype).eps)
                if not finite(actual) or abs(actual) > smallest:
                    status = "gradient_mismatch"
        bad_slope = status in SLOPE_FAILURES
        if (
            quantity_undefined
            and axis < 6
            and actual is not None
            and not (distance and exact)
        ):
            if observation["classification"] in UNDEFINED:
                counts["undefined_partial_checks"] += 1
                counts["undefined_partial_failures"] += int(
                    status != "undefined_backward"
                )
            else:
                counts["smooth_partial_checks"] += 1
                counts["smooth_partial_failures"] += int(bad_slope)
        if neighbour and (bad_slope or status == "unresolved_neighbour_reference"):
            counts["near_match_failures"] += 1
        if distance and not quantity_undefined and bad_slope:
            counts["smooth_distance_gradient_failures"] += 1
        if name == "dH" and not quantity_undefined and bad_slope:
            counts["smooth_hue_gradient_failures"] += 1
        if not distance and name != "dH" and not quantity_undefined and bad_slope:
            counts["smooth_component_gradient_failures"] += 1
        row = {
            key: record[key]
            for key in (
                "backend",
                "mode",
                "device",
                "dtype",
                "method",
                "case",
                "category",
                "quantity",
                "baseline",
                "before_value",
                "after_value",
                "forward_compatible",
                "forward_absolute_change",
                "reference_value",
            )
        }
        row.update(
            axis=observation["label"],
            numerical_classification=observation["classification"],
            numerical_derivative=observation["numerical_derivative"],
            before_backward=project(old_gradient, direction),
            after_backward=actual,
            quantity_differentiability="undefined_or_unresolved"
            if quantity_undefined
            else "consistent_smooth_stencils",
            gradient_status=status,
            gradient_relative_error=error,
            roundoff_bound=bound,
            baseline_nonfinite_repaired=record["baseline_nonfinite_repaired"],
        )
        for count, stencil in enumerate(observation["stencil"], 1):
            row.update(
                {
                    f"{key}_{count}": stencil[key]
                    for key in ("step", "left", "right", "central")
                }
            )
        if native:
            for label, prefix in ((baseline, "before"), ("candidate", "after")):
                for count, step in enumerate(native[label][axis], 1):
                    row.update(
                        {
                            f"{prefix}_native_{field}_{count}": float(values[index])
                            for field, values in step.items()
                        }
                    )
        writer.writerow(sanitized(row))
        counts[status] += 1


def compare_samples(
    results: dict,
    native: dict,
    selected: list[AuditCase],
    host_inputs: tuple[np.ndarray, np.ndarray],
    references: dict,
    configuration: tuple[str, str, str, str],
    device: str,
    name: str,
    writer: csv.DictWriter,
    details: TextIO,
    counters: dict,
    preserves_subnormals: bool,
) -> None:
    """Compare each pair of colours with each historical implementation."""
    backend, mode, dtype, method = configuration
    host_first, host_second = host_inputs
    candidate_value, candidate_a, candidate_b = results["candidate"]
    for index, case in enumerate(selected):
        reference = references[method, index]
        candidate_gradient = (
            None
            if candidate_a is None
            else np.concatenate([candidate_a[index], candidate_b[index]])
        )
        for baseline in (key for key in results if key != "candidate"):
            before, old_a, old_b = results[baseline]
            old_gradient = (
                None if old_a is None else np.concatenate([old_a[index], old_b[index]])
            )
            compatible, delta = equal_forward(
                before[index],
                candidate_value[index],
                dtype,
                name,
            )
            repaired_nonfinite = (
                not finite(before[index])
                and finite(candidate_value[index])
                and equal_forward(
                    float(reference["values"][name]),
                    candidate_value[index],
                    dtype,
                    name,
                )[0]
            )
            compatible = compatible or repaired_nonfinite
            record = dict(
                baseline_nonfinite_repaired=repaired_nonfinite,
                backend=backend,
                mode=mode,
                device=device,
                dtype=dtype,
                method=method,
                case=case.name,
                category=case.category,
                first=host_first[index].tolist(),
                second=host_second[index].tolist(),
                quantity=name,
                baseline=baseline,
                before_value=float(before[index]),
                after_value=float(candidate_value[index]),
                forward_compatible=compatible,
                forward_absolute_change=delta,
                reference_value=reference["values"][name],
                before_backward=None if old_gradient is None else old_gradient.tolist(),
                after_backward=None
                if candidate_gradient is None
                else candidate_gradient.tolist(),
                numerical=reference["quantities"][name],
                reference_precision=reference["precision_decimal_digits"],
            )
            record_observation(
                writer,
                details,
                record,
                candidate_gradient,
                old_gradient,
                reference,
                native,
                index,
                counters[backend, mode, dtype, method, baseline],
                preserves_subnormals,
            )


def gradient_columns() -> list[str]:
    """Return the ordered columns of the detailed gradient report."""
    columns = [
        "backend",
        "mode",
        "device",
        "dtype",
        "method",
        "case",
        "category",
        "quantity",
        "axis",
        "baseline",
        "before_value",
        "after_value",
        "forward_compatible",
        "forward_absolute_change",
        "reference_value",
        "quantity_differentiability",
        "numerical_classification",
        "numerical_derivative",
        "before_backward",
        "after_backward",
        "gradient_status",
        "gradient_relative_error",
        "roundoff_bound",
        "baseline_nonfinite_repaired",
    ]
    columns += [
        f"{name}_{index}"
        for index in (1, 2, 3)
        for name in ("step", "left", "right", "central")
    ]
    columns += [
        f"{version}_native_{name}_{index}"
        for version in ("before", "after")
        for index in (1, 2, 3)
        for name in (
            "step",
            "actual_plus_step",
            "actual_minus_step",
            "left",
            "right",
            "central",
        )
    ]
    return columns
