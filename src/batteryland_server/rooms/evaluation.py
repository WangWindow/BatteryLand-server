"""Evaluator protocol, metric sanitising and the default null evaluator.

An evaluator is third-party code.  A room keeps the finite numeric entries of
the mapping it returns and warns about the rest instead of failing a run for a
stray string or non-finite value.  A non-mapping result, an evaluator exception,
or a non-empty mapping with no usable numeric entry fails the room with a clear
detail.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any, Protocol, runtime_checkable

from batteryland_server.contract import Parameters

logger = logging.getLogger(__name__)

# The evaluation stages a room asks its evaluator for after every aggregation.
EVALUATION_STAGES: tuple[str, str] = ("validation", "test")


@runtime_checkable
class Evaluator(Protocol):
    """Scores one global model after each aggregation.

    ``stage`` is ``"validation"`` or ``"test"``.  Finite numeric entries of the
    returned mapping become that stage's metrics; other entries are ignored
    with a warning.  An empty mapping reports no metrics.
    """

    def evaluate(self, parameters: Parameters, stage: str) -> Mapping[str, Any]:
        """Return this stage's metrics for the parameters."""
        ...


class NullEvaluator:
    """An evaluator that reports no metrics, used when none is configured."""

    def evaluate(self, parameters: Parameters, stage: str) -> Mapping[str, Any]:
        """Return an empty metric mapping."""
        return {}


type EvaluatorFactory = Callable[[Mapping[str, Any]], Evaluator]


def null_evaluator_factory(spec: Mapping[str, Any]) -> Evaluator:
    """Build the default evaluator, ignoring the room's opaque spec."""
    return NullEvaluator()


def clean_metrics(raw: Any, stage: str) -> dict[str, float]:
    """Keep finite numeric entries of one evaluator result.

    Non-numeric and non-finite entries are dropped with a warning naming them.
    An empty mapping is the evaluator's way of reporting no metrics.  A
    non-empty mapping that contains no usable numeric entry is an evaluator
    error.

    Raises:
        ValueError: The result is not a mapping or has no usable numeric entry.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"评估器在 {stage} 阶段没有返回对象")
    metrics: dict[str, float] = {}
    dropped: list[str] = []
    for name, value in raw.items():
        if not isinstance(name, str) or not name:
            dropped.append(repr(name))
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            dropped.append(name)
            continue
        number = float(value)
        if not math.isfinite(number):
            dropped.append(name)
            continue
        metrics[name] = number
    if dropped:
        logger.warning(
            "evaluator stage %s ignored non-numeric or non-finite metrics: %s",
            stage,
            ", ".join(sorted(set(dropped))),
        )
    if len(raw) > 0 and not metrics:
        names = ", ".join(sorted(set(dropped))) or "(no entries)"
        raise ValueError(f"评估器在 {stage} 阶段没有返回可用的数值指标：{names}")
    return metrics
