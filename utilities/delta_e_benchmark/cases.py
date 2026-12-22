"""Deterministic local colour-difference audit cases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AuditCase:
    """Specify a named pair of Lab colours and the precisions that can represent it."""

    name: str
    category: str
    first: tuple[float, float, float]
    second: tuple[float, float, float]
    dtypes: tuple[str, ...] = ("float32", "float64")
    note: str = ""


def cases() -> list[AuditCase]:
    """Return the named cases and independently seeded holdout samples."""
    result = [
        AuditCase(
            "ordinary_paper", "ordinary", (48.0, -0.1, 12.0), (50.6, -0.11, 14.8)
        ),
        AuditCase("ordinary_red", "ordinary", (50.0, 40.0, 20.0), (52.0, 43.0, 18.0)),
        AuditCase(
            "ordinary_blue", "ordinary", (45.0, 15.0, -40.0), (47.0, 12.0, -35.0)
        ),
        AuditCase(
            "ordinary_near_match",
            "near_match",
            (55.0, 12.0, -24.0),
            (55.00001, 12.00002, -24.00003),
        ),
        AuditCase(
            "very_different",
            "large_difference",
            (5.0, -80.0, 90.0),
            (95.0, 100.0, -90.0),
        ),
        AuditCase("black_white", "jointly_neutral", (0.0, 0.0, 0.0), (100.0, 0.0, 0.0)),
        AuditCase(
            "neutral_lightness", "jointly_neutral", (50.0, 0.0, 0.0), (60.0, 0.0, 0.0)
        ),
        AuditCase(
            "single_neutral", "single_neutral", (50.0, 0.0, 0.0), (51.0, 1.0, 1.0)
        ),
        AuditCase(
            "single_neutral_reverse",
            "single_neutral",
            (51.0, 1.0, 1.0),
            (50.0, 0.0, 0.0),
        ),
        AuditCase(
            "neutral_sharma", "single_neutral", (50.0, 0.0, 0.0), (50.0, -1.0, 2.0)
        ),
        AuditCase(
            "neutral_blue",
            "single_neutral",
            (50.0, 0.0, 0.0),
            (51.0, 0.0, -40.0),
            note="CIEDE2000 rotation gives an unbounded chromatic slope.",
        ),
        AuditCase("equal_chroma", "zero_hue", (50.0, 10.0, 20.0), (60.0, 10.0, 20.0)),
        AuditCase(
            "collinear_chroma", "zero_hue", (50.0, 10.0, 20.0), (51.0, 20.0, 40.0)
        ),
        AuditCase(
            "hue_jump_axis", "hue_boundary", (50.0, 0.0, 10.0), (55.0, 0.0, -20.0)
        ),
        AuditCase(
            "hue_jump_integer", "hue_boundary", (50.0, 7.0, 12.0), (55.0, -14.0, -24.0)
        ),
        AuditCase(
            "hue_jump_rounding", "hue_boundary", (50.0, 2.0, 34.0), (55.0, -4.0, -68.0)
        ),
        AuditCase("hue_wrap", "hue_wrap", (50.0, 20.0, -1e-5), (51.0, 20.0, 1e-5)),
        AuditCase(
            "large_chroma",
            "large_values",
            (30.0, 1000.0, -2000.0),
            (80.0, -3000.0, 1500.0),
        ),
        AuditCase(
            "power_overflow", "range_limit", (30.0, 1e6, -2e6), (80.0, -3e6, 1.5e6)
        ),
    ]
    for first in ((55.0, 12.0, -24.0), (50.0, 0.0, 0.0), (0.0, 0.0, 0.0)):
        result.append(AuditCase(f"match_{len(result)}", "exact_match", first, first))
    result.extend(
        AuditCase(
            f"hue_side_{offset:g}",
            "near_hue_boundary",
            (50.0, offset, 10.0),
            (55.0, 0.0, -20.0),
        )
        for offset in (-0.001, -1e-06, 1e-06, 0.001)
    )
    for scale in (1e-3, 1e-6, 1e-9, 1e-13, 1e-20, 1e-30, 1e-90, 1e-160, 1e-250):
        dtypes = ("float64",) if scale < 1e-35 else ("float32", "float64")
        result.extend(
            AuditCase(
                f"balanced_{scale:g}_L{lightness:g}",
                "tiny_balanced",
                (50.0, scale, 2 * scale),
                (lightness, 3 * scale, 4 * scale),
                dtypes,
            )
            for lightness in (50.0, 51.0)
        )
    for small, large in (
        (1e-20, 1e-8),
        (1e-30, 1e-8),
        (1e-30, 1e-6),
        (1e-30, 1.0),
        (1e-30, 40.0),
        (1e-13, 1.0),
        (1e-160, 1e-6),
    ):
        dtypes = ("float64",) if small < 1e-35 else ("float32", "float64")
        first, second = (50.0, small, 2 * small), (51.0, 3 * large, 4 * large)
        result.append(
            AuditCase(
                f"unbalanced_{small:g}_{large:g}",
                "tiny_unbalanced",
                first,
                second,
                dtypes,
            )
        )
        result.append(
            AuditCase(
                f"unbalanced_reverse_{small:g}_{large:g}",
                "tiny_unbalanced",
                second,
                first,
                dtypes,
            )
        )
    result.extend(
        AuditCase(
            f"cmc_lightness_{lightness:.9g}",
            "cmc_boundary",
            (lightness, 20.0, 10.0),
            (50.0, 21.0, 11.0),
        )
        for lightness in (15.999999, 16.0, 16.000001)
    )
    rng = np.random.default_rng(1432)
    for index in range(8):
        first = tuple(rng.uniform([0, -100, -100], [100, 100, 100]))
        second = tuple(rng.uniform([0, -100, -100], [100, 100, 100]))
        result.append(AuditCase(f"random_{index}", "ordinary_random", first, second))
    # Independent holdout inputs, generated after developing the repairs.
    validation_rng = np.random.default_rng(20261208)
    for index in range(8):
        first = validation_rng.uniform([1, -100, -100], [99, 100, 100])
        second = validation_rng.uniform([1, -100, -100], [99, 100, 100])
        result.append(
            AuditCase(
                f"holdout_ordinary_{index}",
                "holdout_ordinary",
                tuple(first),
                tuple(second),
            )
        )
        delta = validation_rng.uniform(-1, 1, 3) * 10 ** validation_rng.uniform(-7, -3)
        result.append(
            AuditCase(
                f"holdout_near_{index}",
                "holdout_near",
                tuple(first),
                tuple(first + delta),
            )
        )
        scale = 10 ** validation_rng.uniform(-30, -3)
        one = validation_rng.uniform(-4, 4, 2) * scale
        two = validation_rng.uniform(-4, 4, 2) * scale
        result.append(
            AuditCase(
                f"holdout_tiny_{index}",
                "holdout_tiny",
                (50.0, *one),
                (50.0 + index % 2, *two),
            )
        )
        small = 10 ** validation_rng.uniform(-30, -10)
        large = 10 ** validation_rng.uniform(-8, 2)
        one = validation_rng.uniform(-4, 4, 2) * small
        two = validation_rng.uniform(-4, 4, 2) * large
        result.append(
            AuditCase(
                f"holdout_unbalanced_{index}",
                "holdout_unbalanced",
                (50.0, *one),
                (51.0, *two),
            )
        )
    result += [
        AuditCase(
            "huge_chroma_100",
            "extra_range",
            (30.0, 1e100, -2e100),
            (80.0, -3e100, 1.5e100),
            ("float64",),
        ),
        AuditCase(
            "huge_chroma_250",
            "extra_range",
            (30.0, 1e250, -2e250),
            (80.0, -3e250, 1.5e250),
            ("float64",),
        ),
        AuditCase(
            "huge_opposed_lightness",
            "extra_range",
            (1e200, 10.0, 20.0),
            (-1e200, 12.0, 18.0),
            ("float64",),
        ),
        AuditCase(
            "huge_same_sign_lightness",
            "extra_range",
            (1e200, 10.0, 20.0),
            (2e200, 12.0, 18.0),
            ("float64",),
        ),
        AuditCase(
            "inactive_cmc_pole",
            "extra_range",
            (-1 / 0.01765, 10.0, 20.0),
            (50.0, 11.0, 18.0),
        ),
    ]
    # Probe equality in the input dtype and both sides of the distance cusp.
    for scale, dtypes in (
        (1e-20, ("float32", "float64")),
        (1e-40, ("float32",)),
        (1e-160, ("float64",)),
        (1e-310, ("float64",)),
    ):
        lab = (50.0, scale, 2 * scale)
        result.append(
            AuditCase(f"match_chroma_{scale:g}", "match_convention", lab, lab, dtypes)
        )

    for sign, side in ((-1, "below"), (1, "above")):
        result.append(
            AuditCase(
                f"lightness_ulp_{side}",
                "match_convention",
                (50.0, 10.0, 20.0),
                (50.0 + sign * float(np.spacing(np.float32(50))), 10.0, 20.0),
            )
        )
    a = np.float32(1e-20)
    result.append(
        AuditCase(
            "tiny_chroma_ulp_above",
            "match_convention",
            (50.0, float(a), float(2 * a)),
            (50.0, float(np.nextafter(a, np.float32(np.inf))), float(2 * a)),
        )
    )
    result.append(
        AuditCase(
            "match_only_in_float32",
            "match_convention",
            (50.0, 10.0, 20.0),
            (50.0 + 2.0**-23, 10.0, 20.0),
        )
    )
    # Probe the small derivative perpendicular to a one-coordinate step.
    # A true float64 neighbour is distinct only when evaluated in float64.
    for dtype, scale in ((np.float32, 1e-20), (np.float64, 1e-20)):
        lab = (50.0, float(dtype(scale)), float(dtype(-2 * scale)))
        dtypes = ("float64",) if dtype is np.float64 else ("float32", "float64")
        for axis, coordinate in ((1, "a"), (2, "b")):
            for sign, side in ((-1, "below"), (1, "above")):
                stepped = float(np.nextafter(dtype(lab[axis]), dtype(sign * np.inf)))
                adjacent = (
                    (lab[0], stepped, lab[2])
                    if axis == 1
                    else (lab[0], lab[1], stepped)
                )
                name = f"ulp_{dtype.__name__}_{coordinate}_{side}"
                for suffix, first, second in (
                    ("", lab, adjacent),
                    ("_reverse", adjacent, lab),
                ):
                    result.append(
                        AuditCase(
                            name + suffix, "transverse_gradient", first, second, dtypes
                        )
                    )
    for scale, dtype in ((1e-8, np.float32), (1e-90, np.float64), (8.0, np.float64)):
        a, b = dtype(-scale), dtype(3 * scale)
        a_next = np.nextafter(a, dtype(np.inf))
        result.append(
            AuditCase(
                f"ulp_scale_{scale:g}",
                "transverse_gradient",
                (50.0, float(a), float(b)),
                (50.0, float(a_next), float(b)),
                ("float64",) if dtype is np.float64 else ("float32", "float64"),
            )
        )
    result.extend(
        [
            AuditCase("opposite_a", "axis_hue", (50.0, 10.0, 0.0), (55.0, -20.0, 0.0)),
            AuditCase("red_axis", "axis_hue", (50.0, 10.0, 0.0), (55.0, 20.0, 0.0)),
            AuditCase("same_b", "axis_hue", (50.0, 0.0, 10.0), (55.0, 0.0, 20.0)),
        ]
    )
    return result


def forward_groups(size: int, dtype: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate ordinary and exactly opposite pairs from the recorded random seed."""
    rng = np.random.default_rng(1432)
    first = rng.uniform([0, -100, -100], [100, 100, 100], (size, 3)).astype(dtype)
    second = rng.uniform([0, -100, -100], [100, 100, 100], (size, 3)).astype(dtype)
    opposite = rng.uniform([30, -50, -50], [70, 50, 50], (size, 3)).astype(dtype)
    other = opposite.copy()
    other[:, 0] += 5
    other[:, 1:] *= -2
    return {"ordinary_random": (first, second), "opposite_hues": (opposite, other)}
