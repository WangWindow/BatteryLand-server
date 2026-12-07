"""Run the real client library against this application in one event loop.

The test is opt-in: ``BATTERYLAND_CLIENT_SRC`` must point at the client
repository's ``src`` directory.  The package is imported from that directory and
never installed.  Three workers with different datasets run two rounds for
FedAvg and SCAFFOLD.

The worker shape follows the client repository's own integration test:
``name``, ``signature()``, ``start_round(global_parameters)``,
``train(objective, local_epochs)`` and ``local_learning_rate`` for SCAFFOLD.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from support import (
    DATA,
    create_room_ok,
    make_app,
    result_data,
    room_spec,
    sum_evaluator_factory,
)

from batteryland_server.parameters import encode
from batteryland_server.signature import signature

CLIENT_SRC = os.environ.get("BATTERYLAND_CLIENT_SRC", "")

pytestmark = pytest.mark.skipif(
    not CLIENT_SRC,
    reason="set BATTERYLAND_CLIENT_SRC to the client repository's src directory",
)


def _scalar(value: Any) -> float:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    return float(np.asarray(value).reshape(-1)[0])


class LinearWorker:
    """A tiny linear-regression worker with its own NumPy dataset."""

    def __init__(self, name: str, x: np.ndarray, y: np.ndarray) -> None:
        self.name = name
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.local_learning_rate = 0.05
        self.global_parameters: dict[str, Any] = {}

    def signature(self) -> dict[str, Any]:
        """Return the wire signature of the one-parameter model."""
        return signature(
            {
                "w": np.zeros(1, dtype=np.float32),
                "b": np.zeros(1, dtype=np.float32),
            }
        )

    def start_round(self, global_parameters: Any) -> None:
        """Load the round's global parameters."""
        self.global_parameters = dict(global_parameters)

    def _loss(self, weight: float, bias: float, objective: Any) -> float:
        prediction = weight * self.x + bias
        loss = np.asarray(((prediction - self.y) ** 2).mean())
        if objective is not None:
            loss = objective(
                {
                    "w": np.array([weight], dtype=np.float32),
                    "b": np.array([bias], dtype=np.float32),
                },
                self.global_parameters,
                loss,
            )
        return _scalar(loss)

    def train(self, objective: Any, local_epochs: int) -> Any:
        """Run local epochs and return the client contract's result shape."""
        weight = _scalar(self.global_parameters["w"])
        bias = _scalar(self.global_parameters["b"])
        epsilon = 1e-3
        loss = 0.0
        for _ in range(local_epochs):
            loss = self._loss(weight, bias, objective)
            gradient_weight = (
                self._loss(weight + epsilon, bias, objective)
                - self._loss(weight - epsilon, bias, objective)
            ) / (2 * epsilon)
            gradient_bias = (
                self._loss(weight, bias + epsilon, objective)
                - self._loss(weight, bias - epsilon, objective)
            ) / (2 * epsilon)
            weight -= self.local_learning_rate * gradient_weight
            bias -= self.local_learning_rate * gradient_bias
        return SimpleNamespace(
            parameters={
                "w": np.array([weight], dtype=np.float32),
                "b": np.array([bias], dtype=np.float32),
            },
            samples=len(self.x),
            metrics={"loss": loss},
        )


def _federated_session_class() -> Any:
    source = Path(CLIENT_SRC).resolve()
    assert (source / "batteryland_federated").is_dir(), "BATTERYLAND_CLIENT_SRC is not src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    session = importlib.import_module("batteryland_federated.client.session")
    return session.FederatedSession


def _workers() -> list[LinearWorker]:
    names = ("site-a", "site-b", "site-c")
    return [LinearWorker(name, data[0], data[1]) for name, data in zip(names, DATA, strict=True)]


@pytest.mark.parametrize("strategy", ["fedavg", "scaffold"])
def test_real_client_completes_two_rounds(tmp_path: Path, strategy: str) -> None:
    async def scenario() -> None:
        FederatedSession = _federated_session_class()
        app = make_app(tmp_path / "artifacts", evaluator_factory=sum_evaluator_factory)
        initial = encode(
            {
                "w": np.zeros(1, dtype=np.float32),
                "b": np.zeros(1, dtype=np.float32),
            }
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as operator:
                parameters = {"scaffold_server_lr": 1.0} if strategy == "scaffold" else {}
                room_id, secret = await create_room_ok(
                    operator,
                    room_spec(
                        rounds=2,
                        expected_clients=3,
                        min_updates=3,
                        max_concurrent=3,
                        poll_seconds=0.01,
                        strategy={"name": strategy, "parameters": parameters},
                        evaluation={"name": "sum"},
                    ),
                    model=initial,
                )

                sessions = [
                    FederatedSession(
                        base_url="http://federated.test",
                        room_id=room_id,
                        join_secret=secret,
                        worker=worker,
                        transport=httpx.ASGITransport(app=app),
                        poll_seconds=0.01,
                        timeout=20.0,
                    )
                    for worker in _workers()
                ]
                outcomes = await asyncio.gather(*(session.run() for session in sessions))

                assert [outcome.status for outcome in outcomes] == ["completed"] * 3
                assert all(outcome.failure is None for outcome in outcomes)
                result = await result_data(operator, room_id)
                assert result["status"] == "completed"
                assert result["completed_rounds"] == 2
                assert result["best_round"] == outcomes[0].best_round
                assert result["best_round"] in {1, 2}
                assert [item["round"] for item in result["round_results"]] == [1, 2]
                for round_result in result["round_results"]:
                    assert set(round_result["clients"]) == {"site-a", "site-b", "site-c"}
                    assert round_result["samples"] == 9
                    assert set(round_result["client_metrics"]) == {
                        "site-a",
                        "site-b",
                        "site-c",
                    }
                    for metrics in round_result["client_metrics"].values():
                        assert "loss" in metrics
                        assert np.isfinite(metrics["loss"])
                    assert np.isfinite(round_result["validation"]["loss"])
                    assert np.isfinite(round_result["test"]["loss"])
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())
