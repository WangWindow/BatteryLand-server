"""The server strategy registry: parameter schemas and server halves.

One algorithm name selects one server plugin.  The paired client half lives in
the client repository; both halves are built from the same parameter mapping.
The JSON Schemas mirror the client repository's platform-facing schemas.  The
small validator here keeps room creation from starting with parameters a
constructor would refuse.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from batteryland_server.contract import Record, ServerStrategy
from batteryland_server.strategies import fedopt, fedprox, scaffold
from batteryland_server.strategies.base import FedAvgServer

FEDAVG_PARAMETERS: Record = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "FedAvg parameters",
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}

FEDPROX_PARAMETERS: Record = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "FedProx parameters",
    "type": "object",
    "properties": {
        "mu": {
            "type": "number",
            "minimum": 0,
            "description": "Strength of the proximal term toward the round-start global model.",
        }
    },
    "required": ["mu"],
    "additionalProperties": False,
}

FEDOPT_PARAMETERS: Record = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "FedOpt parameters",
    "type": "object",
    "properties": {
        "server_optimizer": {
            "type": "string",
            "enum": ["adam", "sgd", "yogi", "adagrad"],
            "description": (
                "Server optimizer over client pseudo-gradients; sgd uses "
                "server_beta1 as its momentum coefficient. Default: yogi."
            ),
        },
        "server_lr": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Server optimizer learning rate. Default: 0.01.",
        },
        "server_beta1": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "description": "First-moment decay (SGD momentum for sgd). Default: 0.9.",
        },
        "server_beta2": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "description": "Second-moment decay for adam and yogi. Default: 0.99.",
        },
        "server_tau": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Adam/Yogi/Adagrad denominator floor. Default: 0.01.",
        },
    },
    "additionalProperties": False,
}

SCAFFOLD_PARAMETERS: Record = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "SCAFFOLD parameters",
    "type": "object",
    "properties": {
        "scaffold_server_lr": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": (
                "Server step size applied toward the client mean; 1 is plain "
                "sample-weighted averaging. Default: 1.0."
            ),
        }
    },
    "additionalProperties": False,
}


def _fedavg(_parameters: Record) -> ServerStrategy:
    return FedAvgServer()


def _fedprox(parameters: Record) -> ServerStrategy:
    return fedprox.create(parameters)


def _fedopt(parameters: Record) -> ServerStrategy:
    return fedopt.create(parameters)


def _scaffold(parameters: Record) -> ServerStrategy:
    return scaffold.create(parameters)


@dataclass(frozen=True, slots=True)
class StrategyDefinition:
    """One registered algorithm and the schema of its parameters."""

    name: str
    parameters: Record
    description: str
    factory: Callable[[Record], ServerStrategy]


STRATEGIES: tuple[StrategyDefinition, ...] = (
    StrategyDefinition(
        name="fedavg",
        parameters=FEDAVG_PARAMETERS,
        description="Sample-weighted Federated Averaging.",
        factory=_fedavg,
    ),
    StrategyDefinition(
        name="fedprox",
        parameters=FEDPROX_PARAMETERS,
        description="FedAvg with a per-step proximal term controlled by mu.",
        factory=_fedprox,
    ),
    StrategyDefinition(
        name="fedopt",
        parameters=FEDOPT_PARAMETERS,
        description=(
            "FedAvg local steps plus an Adam, SGD-with-momentum, Yogi or Adagrad "
            "server optimizer over client pseudo-gradients."
        ),
        factory=_fedopt,
    ),
    StrategyDefinition(
        name="scaffold",
        parameters=SCAFFOLD_PARAMETERS,
        description="SCAFFOLD with per-client control variates and a server control variate.",
        factory=_scaffold,
    ),
)


def _schema_error(value: object, schema: Record, path: str) -> str | None:
    """Validate the small JSON Schema subset the strategy parameters use."""
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return f"{path} 必须是对象"
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        for name in schema.get("required", []):
            if name not in value:
                return f"{path}.{name} 是必填项"
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                return f"{path} 包含未知字段：" + "、".join(unknown)
        for name, child in value.items():
            child_schema = properties.get(name)
            if isinstance(child_schema, dict):
                problem = _schema_error(child, child_schema, f"{path}.{name}")
                if problem is not None:
                    return problem
        return None
    if expected == "string":
        if not isinstance(value, str):
            return f"{path} 必须是字符串"
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{path} 必须是整数"
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{path} 必须是数字"
        if not math.isfinite(float(value)):
            return f"{path} 必须是有限数字"
    elif expected == "boolean":
        if not isinstance(value, bool):
            return f"{path} 必须是布尔值"
    elif expected == "array":
        if not isinstance(value, list):
            return f"{path} 必须是数组"
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return f"{path} 必须是以下之一：" + "、".join(map(str, enum))
    if expected in {"integer", "number"} and isinstance(value, (int, float)):
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            return f"{path} 不能小于 {minimum}"
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            return f"{path} 不能大于 {maximum}"
        exclusive_minimum = schema.get("exclusiveMinimum")
        if isinstance(exclusive_minimum, (int, float)) and value <= exclusive_minimum:
            return f"{path} 必须大于 {exclusive_minimum}"
        exclusive_maximum = schema.get("exclusiveMaximum")
        if isinstance(exclusive_maximum, (int, float)) and value >= exclusive_maximum:
            return f"{path} 必须小于 {exclusive_maximum}"
    return None


def find_strategy(name: object) -> StrategyDefinition | None:
    """Return the registered strategy definition for ``name``."""
    if not isinstance(name, str) or not name.strip():
        return None
    wanted = name.strip().casefold()
    return next((item for item in STRATEGIES if item.name == wanted), None)


def create_strategy(
    name: str,
    parameters: Record | None = None,
) -> ServerStrategy:
    """Build the server half of one algorithm.

    Args:
        name: Registered strategy name.
        parameters: Strategy parameters; validated against the registered JSON
            Schema before the constructors run.

    Raises:
        ValueError: The name is unknown, the parameters are invalid, or the
            constructor rejects a value.
    """
    definition = find_strategy(name)
    if definition is None:
        raise ValueError(f"不支持的联邦策略：{name!r}")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError("联邦策略参数必须是对象")
    problem = _schema_error(parameters, definition.parameters, "parameters")
    if problem is not None:
        raise ValueError(f"联邦策略 {definition.name!r} 的参数无效：{problem}")
    try:
        return definition.factory(parameters)
    except TypeError as exc:
        raise ValueError(f"联邦策略 {name!r} 的参数无效：{exc}") from exc
