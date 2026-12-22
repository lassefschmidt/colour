"""Independent high-precision formulas and numerical directional observations.

This module never imports the implementation being audited. The scalar,
components and public CIEDE2000 attributes are assessed independently.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import cache
from pathlib import Path
from typing import cast

import mpmath as mp
import numpy as np

from .cases import forward_groups


def sind(h: mp.mpf | float) -> mp.mpf:
    """Return the sine of an angle in degrees."""
    return cast("mp.mpf", mp.sin(h * mp.pi / 180))


def cosd(h: mp.mpf | float) -> mp.mpf:
    """Return the cosine of an angle in degrees."""
    return cast("mp.mpf", mp.cos(h * mp.pi / 180))


def evaluate(method: str, inputs: tuple, textiles: bool = False) -> dict:
    """Evaluate the distance and diagnostic components using arbitrary precision."""
    L1, a1, b1, L2, a2, b2 = inputs
    c1 = mp.sqrt(a1 * a1 + b1 * b1)
    c2 = mp.sqrt(a2 * a2 + b2 * b2)
    m = mp.mpf
    if method == "CIE2000":
        cb = (c1 + c2) / 2
        g = (1 - mp.sqrt(cb**7 / (cb**7 + 25**7))) / 2
        ap1, ap2 = (1 + g) * a1, (1 + g) * a2
        cp1, cp2 = mp.sqrt(ap1**2 + b1**2), mp.sqrt(ap2**2 + b2**2)
        h1 = 0 if cp1 == 0 else mp.atan2(b1, ap1) * 180 / mp.pi % 360
        h2 = 0 if cp2 == 0 else mp.atan2(b2, ap2) * 180 / mp.pi % 360
        dh = h2 - h1
        # A common positive a-axis scaling preserves exact collinearity.
        opposite = a1 * b2 == b1 * a2 and a1 * a2 + b1 * b2 < 0
        if cp1 == 0 or cp2 == 0:
            dh = m(0)
        elif opposite:
            dh = 180 if dh > 0 else -180
        elif dh > 180:
            dh -= 360
        elif dh < -180:
            dh += 360
        if cp1 == 0 or cp2 == 0:
            hb = h1 + h2
        elif opposite or abs(h1 - h2) <= 180:
            hb = (h1 + h2) / 2
        elif h1 + h2 < 360:
            hb = (h1 + h2 + 360) / 2
        else:
            hb = (h1 + h2 - 360) / 2
        cb, lb = (cp1 + cp2) / 2, (L1 + L2) / 2
        T = (
            1
            - m(".17") * cosd(hb - 30)
            + m(".24") * cosd(2 * hb)
            + m(".32") * cosd(3 * hb + 6)
            - m(".20") * cosd(4 * hb - 63)
        )
        SL = 1 + m(".015") * (lb - 50) ** 2 / mp.sqrt(20 + (lb - 50) ** 2)
        SC, SH = 1 + m(".045") * cb, 1 + m(".015") * cb * T
        RT = (
            -2
            * mp.sqrt(cb**7 / (cb**7 + 25**7))
            * sind(60 * mp.exp(-(((hb - 275) / 25) ** 2)))
        )
        dl, dc = L2 - L1, cp2 - cp1
        dH = 2 * mp.sqrt(cp1 * cp2) * sind(dh / 2)
        L, C, H = dl / ((2 if textiles else 1) * SL), dc / SC, dH / SH
        attributes = dict(
            S_L=SL, S_C=SC, S_H=SH, delta_L_p=dl, delta_C_p=dc, delta_H_p=dH, R_T=RT
        )
        squared = L**2 + C**2 + H**2 + RT * C * H
    else:
        dl, dc = L1 - L2, c1 - c2
        radical = (a1 - a2) ** 2 + (b1 - b2) ** 2 - dc**2
        radical = max(m(0), radical)
        # The exact standard expression is zero at a neutral colour. This
        # avoids arbitrary-precision roundoff misclassifying its zero limit.
        if c1 == 0 or c2 == 0:
            radical = m(0)
        if method == "CIE1994":
            k1, k2 = (m(".048"), m(".014")) if textiles else (m(".045"), m(".015"))
            SL, SC, SH = (2 if textiles else 1), 1 + k1 * c1, 1 + k2 * c1
        elif method == "CMC":
            h1 = 0 if c1 == 0 else mp.atan2(b1, a1) * 180 / mp.pi % 360
            t = (
                m(".56") + abs(m(".2") * cosd(h1 + 168))
                if 164 <= h1 <= 345
                else m(".36") + abs(m(".4") * cosd(h1 + 35))
            )
            f = mp.sqrt(c1**4 / (c1**4 + 1900))
            SL = 2 * (
                m(".511") if L1 < 16 else m(".040975") * L1 / (1 + m(".01765") * L1)
            )
            SC = m(".0638") * c1 / (1 + m(".0131") * c1) + m(".638")
            SH = SC * (f * t + 1 - f)
        else:
            raise ValueError(method)
        L, C, H = dl / SL, dc / SC, mp.sqrt(radical) / SH
        squared = L**2 + C**2 + H**2
        attributes = {}
    result = dict(dE=mp.sqrt(max(m(0), squared)), dE_squared=squared, dL=L, dC=C, dH=H)
    result.update({f"attributes.{name}": value for name, value in attributes.items()})
    return result


def magnitude_exponent(inputs: tuple) -> int:
    """Return the largest absolute decimal exponent among nonzero coordinates."""
    exponents = (abs(mp.log10(abs(x))) for x in inputs if x != 0)
    return int(cast("mp.mpf", mp.ceil(max(exponents, default=0))))


@cache
def opposite_distances(size: int, dtype: str, textiles: bool) -> np.ndarray:
    """Evaluate each seeded opposite-hue pair once at 80 decimal digits."""
    first, second = forward_groups(size, dtype)["opposite_hues"]
    with mp.workdps(80):
        return np.array(
            [
                float(
                    evaluate(
                        "CIE2000", tuple(mp.mpf(float(x)) for x in (*a, *b)), textiles
                    )["dE"]
                )
                for a, b in zip(first, second, strict=True)
            ]
        )


def observe(
    method: str, first: list, second: list, cache: Path, textiles: bool = False
) -> dict:
    """Evaluate independent central and one-sided slopes at three step sizes."""
    spec = {
        "method": method,
        "first": first,
        "second": second,
        "textiles": textiles,
        "reference_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    destination = cache / f"{key}.json"
    if destination.exists():
        return json.loads(destination.read_text())
    inputs = tuple(mp.mpf(x) for x in first + second)
    dps = max(110, 4 * magnitude_exponent(inputs) + 100)
    with mp.workdps(dps):
        inputs = tuple(mp.mpf(x) for x in first + second)
        base = evaluate(method, inputs, textiles)
        values = {name: mp.nstr(value, 40) for name, value in base.items()}
        observations = {name: [] for name in base}
        directions = [
            (
                ("first." if axis < 3 else "second.") + ("L", "a", "b")[axis % 3],
                tuple(int(i == axis) for i in range(6)),
            )
            for axis in range(6)
        ]
        directions += [
            ("direction.cross_chroma", (0, 1, 0, 0, 0, 1)),
            ("direction.unequal_chroma", (0, 1, 0, 0, 0, 2)),
            ("direction.opposed_chroma", (0, 1, 2, 0, -2, -1)),
        ]
        last_exponent = max(20, magnitude_exponent(inputs) + 12)
        # At a one-axis chromatic step the perpendicular CMC derivative can
        # scale as chroma squared. Resolve it on both sides before classifying
        # the direction as stationary or singular.
        if first[0] == second[0] and (
            (first[1] == second[1]) != (first[2] == second[2])
        ):
            last_exponent = max(36, 2 * magnitude_exponent(inputs) + 18)
        # At a mean hue of zero the rotation takes different values on
        # the two sides. A small chroma change can hide the slope gap
        # beneath the usual relative threshold. Resolve it at two finer steps.
        _, a1, b1, _, a2, b2 = inputs
        red_wrap = method == "CIE2000" and a1 > 0 and a2 > 0 and a1 * b2 == -a2 * b1
        if red_wrap:
            last_exponent = max(last_exponent, 48)
        relative_exponents = (8, (8 + last_exponent) // 2, last_exponent)
        for axis, (label, direction) in enumerate(directions):
            if axis < 6:
                colour = inputs[:3] if axis < 3 else inputs[3:]
                other = inputs[3:] if axis < 3 else inputs[:3]
                if axis % 3 == 0:
                    scale = mp.mpf(1)
                else:
                    scale = max(abs(colour[1]), abs(colour[2]))
                    if scale == 0:
                        scale = max(abs(other[1]), abs(other[2])) or mp.mpf(1)
            else:
                positive = [max(abs(inputs[i + 1]), abs(inputs[i + 2])) for i in (0, 3)]
                scale = min(
                    (value for value in positive if value > 0), default=mp.mpf(1)
                )
            # Keep every stencil local relative to a nonzero separation, even
            # when the colours themselves have much larger coordinates.
            separation = max(abs(inputs[i] - inputs[i + 3]) for i in range(3))
            if separation > 0:
                scale = min(scale, separation)
            sequences = {name: [] for name in base}
            for exponent in relative_exponents:
                step = scale * mp.mpf(10) ** -exponent
                plus, minus = list(inputs), list(inputs)
                for coordinate, coefficient in enumerate(direction):
                    plus[coordinate] += step * coefficient
                    minus[coordinate] -= step * coefficient
                high, low = (
                    evaluate(method, tuple(plus), textiles),
                    evaluate(method, tuple(minus), textiles),
                )
                for name, value in base.items():
                    left = (value - low[name]) / step
                    right = (high[name] - value) / step
                    central = (high[name] - low[name]) / (2 * step)
                    sequences[name].append(
                        dict(
                            step=mp.nstr(step, 40),
                            left=mp.nstr(left, 40),
                            right=mp.nstr(right, 40),
                            central=mp.nstr(central, 40),
                        )
                    )
            for name in base:
                seq = sequences[name]
                left, right, central = (
                    mp.mpf(seq[-1][key]) for key in ("left", "right", "central")
                )
                previous = max(
                    abs(mp.mpf(seq[-2]["left"])), abs(mp.mpf(seq[-2]["right"]))
                )
                magnitude = max(abs(left), abs(right))
                growth = (
                    magnitude / previous if previous else (mp.inf if magnitude else 1)
                )
                gap = abs(left - right)
                previous_gap = abs(mp.mpf(seq[-2]["left"]) - mp.mpf(seq[-2]["right"]))
                persistent_gap = (
                    red_wrap
                    and gap > magnitude * mp.mpf("1e-22")
                    and gap >= previous_gap / 2
                )
                if magnitude == 0 or (
                    growth < mp.mpf(".1") and abs(central) < magnitude * mp.mpf("1e-4")
                ):
                    status, derivative = "stationary_limit", mp.mpf(0)
                elif growth > 2:
                    status, derivative = "jump_or_unbounded_slope", None
                elif persistent_gap or gap > magnitude * mp.mpf("1e-4"):
                    status, derivative = "unequal_one_sided_limits", None
                else:
                    status, derivative = "converged_smooth_stencil", central
                origin_bound = name == "attributes.R_T" and all(
                    inputs[i] == 0 for i in (1, 2, 4, 5)
                )
                if origin_bound:
                    # |R_T| <= 2*(Cbar/25)^3.5 proves a zero Frechet
                    # derivative at the jointly neutral origin, irrespective
                    # of angular branch jumps in its polar representation.
                    status, derivative = "stationary_limit", mp.mpf(0)
                observations[name].append(
                    dict(
                        axis=axis,
                        label=label,
                        direction=direction,
                        classification=status,
                        numerical_derivative=mp.nstr(derivative, 40)
                        if derivative is not None
                        else None,
                        stencil=seq,
                        relative_exponents=relative_exponents,
                        analytic_origin_bound=origin_bound,
                    )
                )
        result = dict(
            values=values,
            quantities=observations,
            precision_decimal_digits=dps,
            warning=(
                "Finite stencils are evidence, not a proof of differentiability. "
                "Opposite-hue reference ties use the published <=180 branch."
            ),
        )
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(destination)
    return result
