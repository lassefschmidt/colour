"""Explicit backend/device and precision contexts for the local audit."""

from __future__ import annotations

import contextlib
import importlib
from typing import TYPE_CHECKING, Any

import numpy as np

from colour import constants, utilities
from colour.utilities import set_default_float_dtype

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType


@contextlib.contextmanager
def activate(
    name: str, dtype: str, *, jax_x64: bool = True, torch_default_device: bool = True
) -> Iterator[ModuleType]:
    """Select a backend, device and floating-point precision for one batch."""
    with contextlib.ExitStack() as stack:
        if getattr(np, dtype) != constants.DTYPE_FLOAT_DEFAULT:
            stack.callback(set_default_float_dtype, constants.DTYPE_FLOAT_DEFAULT)
            set_default_float_dtype(getattr(np, dtype))
        if name == "numpy":
            yield np
            return
        stack.enter_context(utilities.array_api_enable(True))
        if name == "cupy":
            xp = importlib.import_module("cupy")
            stack.enter_context(xp.cuda.Device(0))
            yield xp
        elif name.startswith("jax"):
            jax = importlib.import_module("jax")
            stack.callback(
                jax.config.update, "jax_enable_x64", jax.config.jax_enable_x64
            )
            jax.config.update("jax_enable_x64", jax_x64)
            device = jax.devices("gpu" if name.endswith("cuda") else "cpu")[0]
            stack.enter_context(jax.default_device(device))
            yield importlib.import_module("jax.numpy")
        elif name.startswith("torch"):
            xp = importlib.import_module("torch")
            stack.callback(xp.set_default_dtype, xp.get_default_dtype())
            xp.set_default_dtype(getattr(xp, dtype))
            if torch_default_device:
                stack.enter_context(
                    xp.device(name.split("-", 1)[1] if "-" in name else "cpu")
                )
            yield xp
        else:
            raise ValueError(name)


def quantity(
    module: ModuleType,
    method: str,
    name: str,
    first: Any,
    second: Any,
    textiles: bool = False,
) -> Any:
    """Evaluate one public distance, diagnostic component or CIEDE2000 attribute."""
    function = getattr(module, f"delta_E_{method}")
    kwargs = {"textiles": textiles} if method.startswith("CIE") else {}
    if name == "dE_squared":
        return function(first, second, **kwargs) ** 2
    if name.startswith("attributes."):
        return getattr(
            module.intermediate_attributes_CIE2000(first, second), name.split(".", 1)[1]
        )
    if name == "dE":
        return function(first, second, **kwargs)
    return getattr(function(first, second, additional_data=True, **kwargs), name)


def jax_evaluator(function: Callable, compiled: bool = False) -> Callable:
    """Share one executable between the centre and numerical neighbours."""
    jax = importlib.import_module("jax")
    xp = importlib.import_module("jax.numpy")

    def objective(a: Any, b: Any) -> tuple:
        value = function(a, b)
        return xp.sum(value), value

    evaluate = jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)
    return jax.jit(evaluate) if compiled else evaluate


def preserves_subnormal_backward(
    xp: ModuleType, dtype: str, compiled: bool = False
) -> bool:
    """Probe backend conversion alone, independently of any Colour formula."""
    if dtype != "float32" or xp.__name__ == "numpy":
        return True
    coefficient = float(np.finfo(np.float32).tiny) / 4
    if xp.__name__ == "torch":
        x = xp.tensor(1.0, dtype=xp.float32, requires_grad=True)
        result = (0.5 * x.to(dtype=xp.float64) ** 2 * coefficient).to(dtype=xp.float32)
        derivative = xp.autograd.grad(result, x)[0]
    else:
        jax = importlib.import_module("jax")
        working_dtype = xp.float64 if jax.config.jax_enable_x64 else xp.float32
        derivative_function = jax.grad(
            lambda x: (0.5 * x.astype(working_dtype) ** 2 * coefficient).astype(
                xp.float32
            )
        )
        if compiled:
            derivative_function = jax.jit(derivative_function)
        derivative = derivative_function(xp.asarray(1.0, dtype=xp.float32))
    return bool(float(utilities.as_ndarray(derivative)) != 0)


def backward(
    xp: ModuleType,
    function: Callable,
    first: Any,
    second: Any,
    compiled: bool = False,
    evaluate: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return the forward result and both Lab gradients on the host."""
    if xp.__name__ == "numpy":
        return utilities.as_ndarray(function(first, second)), None, None
    if xp.__name__ == "torch":
        a = first.detach().clone().requires_grad_(True)
        b = second.detach().clone().requires_grad_(True)
        result = function(a, b)
        gradients = xp.autograd.grad(xp.sum(result), (a, b))
    else:
        evaluate = evaluate or jax_evaluator(function, compiled)
        (_, result), gradients = evaluate(first, second)
    for value in (result, *gradients):
        if value.dtype != first.dtype or value.device != first.device:
            message = (
                f"Expected {first.dtype} on {first.device}, "
                f"got {value.dtype} on {value.device}."
            )
            raise AssertionError(message)
    return (
        utilities.as_ndarray(result),
        utilities.as_ndarray(gradients[0]),
        utilities.as_ndarray(gradients[1]),
    )


def native_stencils(
    xp: ModuleType, function: Callable, first: Any, second: Any, base: np.ndarray
) -> list:
    """Record native finite differences, including actual input perturbations."""

    host = [
        utilities.as_ndarray(first).astype(float),
        utilities.as_ndarray(second).astype(float),
    ]
    observations = []
    directions = [tuple(int(i == axis) for i in range(6)) for axis in range(6)]
    directions += [(0, 1, 0, 0, 0, 1), (0, 1, 0, 0, 0, 2), (0, 1, 2, 0, -2, -1)]
    context = xp.no_grad() if xp.__name__ == "torch" else contextlib.nullcontext()
    with context, np.errstate(all="ignore"):
        for axis, direction in enumerate(directions):
            if axis < 6:
                which, coordinate = divmod(axis, 3)
                if coordinate == 0:
                    scales = np.maximum(1, np.abs(host[which][:, 0]))
                else:
                    scales = np.max(np.abs(host[which][:, 1:]), axis=1)
                    other = np.max(np.abs(host[1 - which][:, 1:]), axis=1)
                    scales = np.where(scales > 0, scales, np.where(other > 0, other, 1))
            else:
                one = np.max(np.abs(host[0][:, 1:]), axis=1)
                two = np.max(np.abs(host[1][:, 1:]), axis=1)
                scales = np.where(
                    (one > 0) & (two > 0), np.minimum(one, two), np.maximum(one, two)
                )
                scales = np.where(scales > 0, scales, 1)
            separation = np.max(np.abs(host[0] - host[1]), axis=1)
            scales = np.where(separation > 0, np.minimum(scales, separation), scales)
            direction_values = np.asarray(direction, dtype=float)
            length_squared = np.sum(direction_values**2)
            axis_records = []
            for relative in (1e-2, 1e-3, 1e-4):
                increments = [
                    xp.asarray(
                        scales[:, None] * relative * direction_values[part : part + 3],
                        dtype=first.dtype,
                    )
                    for part in (0, 3)
                ]
                plus = [first + increments[0], second + increments[1]]
                minus = [first - increments[0], second - increments[1]]
                high = utilities.as_ndarray(function(*plus)).astype(float)
                low = utilities.as_ndarray(function(*minus)).astype(float)
                plus_delta = np.concatenate(
                    [
                        utilities.as_ndarray(plus[i]).astype(float) - host[i]
                        for i in (0, 1)
                    ],
                    axis=1,
                )
                minus_delta = np.concatenate(
                    [
                        host[i] - utilities.as_ndarray(minus[i]).astype(float)
                        for i in (0, 1)
                    ],
                    axis=1,
                )
                actual_plus = (
                    np.sum(plus_delta * direction_values, axis=1) / length_squared
                )
                actual_minus = (
                    np.sum(minus_delta * direction_values, axis=1) / length_squared
                )
                left = np.divide(base.astype(float) - low, actual_minus)
                right = np.divide(high - base.astype(float), actual_plus)
                central = np.divide(high - low, actual_plus + actual_minus)
                axis_records.append(
                    dict(
                        step=scales * relative,
                        actual_plus_step=actual_plus,
                        actual_minus_step=actual_minus,
                        left=left,
                        right=right,
                        central=central,
                    )
                )
            observations.append(axis_records)
    return observations
