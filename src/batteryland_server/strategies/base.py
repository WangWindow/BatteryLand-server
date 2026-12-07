"""Backend-neutral helpers and FedAvg, the basis of every other strategy.

The helpers duck-type NumPy arrays and torch tensors.  They are the only place
where strategy code touches backend-specific methods, so the algorithm math
stays readable and the same code serves a plain server and a training
environment.

The client repository keeps the paired client halves and a mirror of these
server halves; the two must stay mathematically identical.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from batteryland_server.contract import (
    AggregateResult,
    ClientUpdate,
    Parameters,
    Record,
    StrategyState,
)


def clone(value: Any) -> Any:
    """Return a detached copy of one framework value."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    clone_method = getattr(value, "clone", None)
    if callable(clone_method):
        return clone_method()
    return np.array(value, copy=True)


def clone_map(parameters: Parameters) -> dict[str, Any]:
    """Return a detached copy of a whole parameter mapping."""
    return {name: clone(value) for name, value in parameters.items()}


def cpu(value: Any) -> Any:
    """Return a CPU view of a framework value without copying when possible."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu_method = getattr(value, "cpu", None)
    if callable(cpu_method):
        return cpu_method()
    return np.asarray(value)


def zeros_like(value: Any) -> Any:
    """Return a zero value with the same shape, dtype and backend."""
    shape = getattr(value, "shape", None)
    new_zeros = getattr(value, "new_zeros", None)
    if callable(new_zeros) and shape is not None:
        return new_zeros(tuple(shape))
    return np.zeros_like(np.asarray(value))


def is_floating(value: Any) -> bool:
    """Whether a framework value has a floating-point dtype."""
    method = getattr(value, "is_floating_point", None)
    if callable(method):
        return bool(method())
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        dtype = np.asarray(value).dtype
    return np.issubdtype(dtype, np.floating)


def cast_like(value: Any, target: Any) -> Any:
    """Cast ``target`` to the dtype of ``value`` on the same backend."""
    to_method = getattr(target, "to", None)
    if callable(to_method):
        return to_method(dtype=value.dtype)
    return np.asarray(target).astype(np.asarray(value).dtype)


def sign(value: Any) -> Any:
    method = getattr(value, "sign", None)
    return method() if callable(method) else np.sign(value)


def sqrt(value: Any) -> Any:
    method = getattr(value, "sqrt", None)
    return method() if callable(method) else np.sqrt(value)


def clamp_min(value: Any, minimum: float) -> Any:
    method = getattr(value, "clamp", None)
    return method(min=minimum) if callable(method) else np.maximum(value, minimum)


def where(condition: Any, value: Any, other: Any) -> Any:
    method = getattr(value, "where", None)
    return method(condition, other) if callable(method) else np.where(condition, value, other)


def isfinite(value: Any) -> Any:
    method = getattr(value, "isfinite", None)
    return method() if callable(method) else np.isfinite(value)


def nan_to_num(value: Any) -> Any:
    method = getattr(value, "nan_to_num", None)
    if callable(method):
        return method(nan=0.0, posinf=0.0, neginf=0.0)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def weighted_average(updates: Sequence[ClientUpdate]) -> Parameters:
    """Return the sample-weighted mean of the clients' parameter mappings."""
    if not updates:
        raise ValueError("联邦聚合至少需要一个客户端更新")
    total = sum(update.samples for update in updates)
    if total <= 0:
        raise ValueError("联邦聚合需要正的样本总数")
    names = list(updates[0].parameters)
    expected = set(names)
    for update in updates:
        if update.samples < 0:
            raise ValueError(f"客户端 {update.client!r} 的样本数为负数")
        if set(update.parameters) != expected:
            missing = sorted(expected - set(update.parameters))
            extra = sorted(set(update.parameters) - expected)
            raise ValueError(
                f"客户端 {update.client!r} 的参数名不一致；缺少={missing}，多出={extra}"
            )
    aggregated: dict[str, object] = {}
    for name in names:
        accumulator = None
        for update in updates:
            share = update.samples / total
            term = update.parameters[name] * share
            accumulator = term if accumulator is None else accumulator + term
        aggregated[name] = accumulator
    return aggregated


class FedAvgServer:
    """Sample-weighted parameter averaging with no extra state."""

    def initialize(
        self,
        parameters: Parameters,
        clients: Sequence[Any],
        config: Record,
    ) -> StrategyState:
        return {}

    def client_context(self, state: StrategyState, client: Any) -> StrategyState:
        return {}

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        state: StrategyState,
        config: Record,
    ) -> AggregateResult:
        return AggregateResult(parameters=weighted_average(updates), state=state)

    def save_state(self, state: StrategyState) -> Record:
        return deepcopy(dict(state))

    def load_state(self, payload: Record) -> StrategyState:
        return deepcopy(dict(payload))
