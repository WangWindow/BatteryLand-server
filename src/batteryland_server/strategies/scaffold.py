"""SCAFFOLD: per-client control variates that correct client drift.

Each client keeps a control variate ``c_i`` and the server keeps ``c``.  The
local update is corrected every step with ``c - c_i`` in gradient space; here
the same correction is expressed as the linear loss term
``sum((c - c_i) * w)``, whose gradient is exactly ``c - c_i``.  After the
local steps the client reports its new variate, and the server moves ``c`` by
the mean of the clients' variate deltas.

The server never sends another client's variate: ``client_context`` returns only
the server variate and the requesting client's own variate.  The local half lives
in the client repository; this module implements the server half.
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
    clone_map,
    cpu,
    is_floating,
    weighted_average,
    zeros_like,
)


def _positive(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"SCAFFOLD 的 {label} 必须是数字")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"SCAFFOLD 的 {label} 必须是有限正数")
    return result


def _zero_controls(parameters: Parameters) -> dict[str, Any]:
    """Zero variates for the floating-point entries of a state mapping."""
    return {name: zeros_like(value) for name, value in parameters.items() if is_floating(value)}


class ScaffoldServer:
    """SCAFFOLD with textbook client and server control variates."""

    def __init__(self, scaffold_server_lr: float = 1.0) -> None:
        self.server_lr = _positive(scaffold_server_lr, "scaffold_server_lr")

    def initialize(
        self,
        parameters: Parameters,
        clients: Sequence[Any],
        config: Record,
    ) -> StrategyState:
        names = [client.name for client in clients]
        if not names:
            raise ValueError("SCAFFOLD 至少需要一个客户端")
        if len(set(names)) != len(names):
            raise ValueError("SCAFFOLD 的客户端名称必须唯一")
        server_control = _zero_controls(parameters)
        return {
            "parameters": clone_map(parameters),
            "server_control": server_control,
            "client_controls": {name: clone_map(server_control) for name in names},
        }

    def client_context(self, state: StrategyState, client: Any) -> StrategyState:
        server_control = state.get("server_control")
        if not isinstance(server_control, Mapping):
            raise ValueError("SCAFFOLD 状态缺少服务器控制变量")
        client_controls = state.get("client_controls")
        if not isinstance(client_controls, Mapping):
            raise ValueError("SCAFFOLD 状态缺少客户端控制变量")
        stored = client_controls.get(client.name)
        if not isinstance(stored, Mapping):
            stored = _zero_controls(server_control)
        return {
            "server_control": clone_map(server_control),
            "client_control": clone_map(stored),
        }

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        state: StrategyState,
        config: Record,
    ) -> AggregateResult:
        base = state.get("parameters")
        if not isinstance(base, Mapping):
            raise ValueError("SCAFFOLD 状态缺少轮次开始的全局参数")
        server_control = state.get("server_control")
        if not isinstance(server_control, Mapping):
            raise ValueError("SCAFFOLD 状态缺少服务器控制变量")
        client_controls = state.get("client_controls")
        if not isinstance(client_controls, Mapping) or not client_controls:
            raise ValueError("SCAFFOLD 状态缺少客户端控制变量")

        averaged = weighted_average(updates)
        missing = sorted(set(base) - set(averaged))
        if missing:
            raise ValueError(f"SCAFFOLD 客户端参数名与全局模型不一致；缺少={missing}")

        next_parameters: dict[str, Any] = {}
        for key, base_value in base.items():
            target = averaged[key]
            if is_floating(base_value):
                base_value = cpu(base_value)
                next_parameters[key] = base_value + self.server_lr * (cpu(target) - base_value)
            else:
                next_parameters[key] = cast_like(base_value, target)

        accumulators = {key: zeros_like(value) for key, value in server_control.items()}
        next_client_controls = dict(client_controls)
        for update in updates:
            reported = update.state.get("client_control")
            if not isinstance(reported, Mapping):
                raise ValueError(f"SCAFFOLD 客户端 {update.client!r} 没有上报控制变量")
            previous = client_controls.get(update.client)
            if not isinstance(previous, Mapping):
                previous = {key: zeros_like(value) for key, value in accumulators.items()}
            for key, accumulator in accumulators.items():
                if key not in reported or key not in previous:
                    continue
                accumulators[key] = accumulator + (cpu(reported[key]) - cpu(previous[key]))
            next_client_controls[update.client] = clone_map(reported)

        client_count = float(len(client_controls))
        next_server_control = {
            key: cpu(value) + accumulators[key] / client_count
            for key, value in server_control.items()
        }
        return AggregateResult(
            parameters=next_parameters,
            state={
                "parameters": clone_map(next_parameters),
                "server_control": next_server_control,
                "client_controls": next_client_controls,
            },
        )

    def save_state(self, state: StrategyState) -> Record:
        return deepcopy(dict(state))

    def load_state(self, payload: Record) -> StrategyState:
        return deepcopy(dict(payload))


def create(parameters: Record) -> ScaffoldServer:
    """Build the server half from one already-validated parameter mapping."""
    server_lr = parameters.get("scaffold_server_lr", 1.0)
    return ScaffoldServer(scaffold_server_lr=server_lr)
