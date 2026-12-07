"""FedOpt: server-side optimizers over client pseudo-gradients.

The server treats the round-start global parameters as its iterate and the
sample-weighted average of the clients' finished parameters as the target.
Their difference ``w_start - w_avg`` is the pseudo-gradient; one server
optimizer step then produces the next global parameters.  The optimizer buffers
live in the opaque strategy state, so a future resume can restore the same
trajectory.  The local half is ordinary FedAvg.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from batteryland_server.contract import (
    AggregateResult,
    ClientUpdate,
    Parameters,
    Record,
    StrategyState,
)
from batteryland_server.strategies.base import (
    cast_like,
    clamp_min,
    clone_map,
    cpu,
    is_floating,
    isfinite,
    nan_to_num,
    sign,
    sqrt,
    weighted_average,
    where,
    zeros_like,
)

_SERVER_OPTIMIZERS = ("adam", "sgd", "yogi", "adagrad")


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"FedOpt 的 {label} 必须是数字")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"FedOpt 的 {label} 必须是有限数字")
    return result


def _positive(value: object, label: str) -> float:
    result = _number(value, label)
    if result <= 0:
        raise ValueError(f"FedOpt 的 {label} 必须是正数")
    return result


def _fraction(value: object, label: str) -> float:
    result = _number(value, label)
    if result < 0 or result >= 1:
        raise ValueError(f"FedOpt 的 {label} 必须在 [0, 1) 内")
    return result


def _initial_buffers(parameters: Parameters) -> dict[str, Any]:
    return {name: zeros_like(value) for name, value in parameters.items() if is_floating(value)}


def _same_shape(left: Any, right: Any) -> bool:
    shape = getattr(left, "shape", None)
    return shape is not None and tuple(shape) == tuple(right.shape)


class FedOptServer:
    """FedAvg as the local step plus a server optimizer over pseudo-gradients.

    Supported ``server_optimizer`` values mirror the reference implementation:
    ``adam``, ``yogi`` and ``adagrad``.  ``sgd`` is SGD with heavy-ball momentum;
    ``server_beta1`` is its momentum coefficient.  ``server_tau`` is the
    denominator floor for the adaptive optimizers.
    """

    def __init__(
        self,
        server_optimizer: str = "yogi",
        server_lr: float = 0.01,
        server_beta1: float = 0.9,
        server_beta2: float = 0.99,
        server_tau: float = 0.01,
    ) -> None:
        if not isinstance(server_optimizer, str):
            raise ValueError("FedOpt 的 server_optimizer 必须是字符串")
        optimizer = server_optimizer.strip().casefold()
        if optimizer not in _SERVER_OPTIMIZERS:
            raise ValueError(
                "FedOpt 的 server_optimizer 必须是 "
                + "、".join(repr(name) for name in _SERVER_OPTIMIZERS)
                + " 之一"
            )
        self.server_optimizer = optimizer
        self.server_lr = _positive(server_lr, "server_lr")
        self.server_beta1 = _fraction(server_beta1, "server_beta1")
        self.server_beta2 = _fraction(server_beta2, "server_beta2")
        self.server_tau = _positive(server_tau, "server_tau")

    def initialize(
        self,
        parameters: Parameters,
        clients: Sequence[Any],
        config: Record,
    ) -> StrategyState:
        return {
            "parameters": clone_map(parameters),
            "t": 0,
            "m": _initial_buffers(parameters),
            "v": _initial_buffers(parameters),
        }

    def client_context(self, state: StrategyState, client: Any) -> StrategyState:
        return {}

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        state: StrategyState,
        config: Record,
    ) -> AggregateResult:
        base = state.get("parameters")
        if not isinstance(base, Mapping):
            raise ValueError("FedOpt 状态缺少轮次开始的全局参数")
        averaged = weighted_average(updates)
        missing = sorted(set(base) - set(averaged))
        if missing:
            raise ValueError(f"FedOpt 客户端参数名与全局模型不一致；缺少={missing}")

        step = int(state.get("t", 0)) + 1
        moment = dict(state.get("m") or {})
        velocity = dict(state.get("v") or {})
        next_parameters: dict[str, Any] = {}

        for name, base_value in base.items():
            target = averaged[name]
            if not is_floating(base_value):
                next_parameters[name] = cast_like(base_value, target)
                continue
            base_value = cpu(base_value)
            target = cpu(target)
            gradient = base_value - target
            current_m = moment.get(name)
            if current_m is None or not _same_shape(current_m, base_value):
                current_m = zeros_like(base_value)
            current_v = velocity.get(name)
            if current_v is None or not _same_shape(current_v, base_value):
                current_v = zeros_like(base_value)

            if self.server_optimizer == "sgd":
                # PyTorch-style heavy-ball momentum: m <- beta1 * m + g, step = m.
                current_m = self.server_beta1 * current_m + gradient
                update = current_m
            else:
                current_m = self.server_beta1 * current_m + (1.0 - self.server_beta1) * gradient
                squared = gradient * gradient
                if self.server_optimizer == "adam":
                    current_v = self.server_beta2 * current_v + (1.0 - self.server_beta2) * squared
                    velocity_hat = current_v / (1.0 - self.server_beta2**step)
                elif self.server_optimizer == "yogi":
                    current_v = current_v + (1.0 - self.server_beta2) * (
                        sign(squared - current_v) * squared
                    )
                    velocity_hat = current_v / (1.0 - self.server_beta2**step)
                else:  # adagrad
                    current_v = current_v + squared
                    velocity_hat = current_v
                momentum_hat = current_m / (1.0 - self.server_beta1**step)
                denominator = clamp_min(velocity_hat, 0.0)
                denominator = sqrt(denominator) + self.server_tau
                denominator = where(isfinite(denominator), denominator, self.server_tau)
                update = nan_to_num(momentum_hat / denominator)

            next_value = base_value - self.server_lr * update
            next_parameters[name] = where(isfinite(next_value), next_value, base_value)
            moment[name] = current_m
            velocity[name] = current_v

        return AggregateResult(
            parameters=next_parameters,
            state={
                "parameters": clone_map(next_parameters),
                "t": step,
                "m": moment,
                "v": velocity,
            },
        )

    def save_state(self, state: StrategyState) -> Record:
        return deepcopy(dict(state))

    def load_state(self, payload: Record) -> StrategyState:
        return deepcopy(dict(payload))


def create(parameters: Record) -> FedOptServer:
    """Build the server half from one already-validated parameter mapping."""
    return FedOptServer(**parameters)
