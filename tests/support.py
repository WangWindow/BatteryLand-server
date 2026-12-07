"""Shared test support: room creation, scripted clients and small evaluators."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from batteryland_server.parameters import decode, decode_context, encode, encode_context
from batteryland_server.rooms.evaluation import null_evaluator_factory
from batteryland_server.rooms.manager import ServerSettings
from batteryland_server.server.app import create_app
from batteryland_server.signature import signature

OPERATOR_TOKEN = "test-operator-token"

MODEL_SIGNATURE: dict[str, dict[str, Any]] = {
    "w": {"shape": [2], "dtype": "float32"},
    "b": {"shape": [1], "dtype": "float32"},
}


def model_bytes(**arrays: np.ndarray) -> bytes:
    """Encode test parameters as safetensors."""
    return encode(arrays)


def initial_model_bytes() -> bytes:
    """Return the standard two-parameter float32 initial model."""
    return model_bytes(
        w=np.zeros(2, dtype=np.float32),
        b=np.zeros(1, dtype=np.float32),
    )


def room_spec(**overrides: Any) -> dict[str, Any]:
    """Return a valid create-room spec with optional overrides."""
    spec: dict[str, Any] = {
        "rounds": 1,
        "local_epochs": 1,
        "expected_clients": 1,
        "join_timeout_seconds": 5.0,
        "round_timeout_seconds": 5.0,
        "poll_seconds": 0.01,
        "strategy": {"name": "fedavg", "parameters": {}},
        "evaluation": {},
    }
    spec.update(overrides)
    return spec


def make_app(
    artifact_root: Path,
    *,
    evaluator_factory: Callable[[Mapping[str, Any]], Any] = null_evaluator_factory,
    max_poll_seconds: float = 2.0,
) -> Any:
    """Build an application with the shared operator token."""
    return create_app(
        ServerSettings(
            operator_token=OPERATOR_TOKEN,
            artifact_root=artifact_root,
            max_poll_seconds=max_poll_seconds,
            evaluator_factory=evaluator_factory,
        )
    )


def operator_headers() -> dict[str, str]:
    """Return the operator authorization header."""
    return {"Authorization": f"Bearer {OPERATOR_TOKEN}"}


async def create_room(
    client: httpx.AsyncClient,
    spec: Mapping[str, Any],
    *,
    model: bytes | None = None,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    """Call the operator create-room endpoint."""
    return await client.post(
        "/api/v1/operator/rooms",
        headers=dict(headers) if headers is not None else operator_headers(),
        data={"spec": json.dumps(dict(spec))},
        files={"model": ("model.safetensors", model or initial_model_bytes())},
    )


async def create_room_ok(
    client: httpx.AsyncClient,
    spec: Mapping[str, Any],
    *,
    model: bytes | None = None,
) -> tuple[str, str]:
    """Create a room and return ``(room_id, join_secret)``."""
    response = await create_room(client, spec, model=model)
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    return data["room_id"], data["join_secret"]


async def join_room(
    client: httpx.AsyncClient,
    room_id: str,
    name: str,
    secret: str,
    *,
    model_signature: Mapping[str, Any] | None = None,
) -> httpx.Response:
    """Call the client join endpoint."""
    return await client.post(
        f"/api/v1/rooms/{room_id}/join",
        json={
            "join_secret": secret,
            "client_name": name,
            "signature": dict(model_signature or MODEL_SIGNATURE),
        },
    )


async def join_room_ok(
    client: httpx.AsyncClient,
    room_id: str,
    name: str,
    secret: str,
    *,
    model_signature: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Join and return the join response data."""
    response = await join_room(
        client,
        room_id,
        name,
        secret,
        model_signature=model_signature,
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


def auth(token: str) -> dict[str, str]:
    """Return a client authorization header."""
    return {"Authorization": f"Bearer {token}"}


async def request_task(
    client: httpx.AsyncClient,
    room_id: str,
    token: str,
    *,
    wait_seconds: float = 1.0,
) -> httpx.Response:
    """Call the client task endpoint."""
    return await client.get(
        f"/api/v1/rooms/{room_id}/task",
        params={"wait_seconds": wait_seconds},
        headers=auth(token),
    )


async def task_data(
    client: httpx.AsyncClient,
    room_id: str,
    token: str,
    *,
    wait_seconds: float = 1.0,
) -> dict[str, Any]:
    """Long-poll once and return the task data."""
    response = await request_task(client, room_id, token, wait_seconds=wait_seconds)
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def download_model(
    client: httpx.AsyncClient,
    room_id: str,
    token: str,
    version: int,
) -> bytes:
    """Download one model version."""
    response = await client.get(
        f"/api/v1/rooms/{room_id}/model",
        params={"version": version},
        headers=auth(token),
    )
    assert response.status_code == 200, response.text
    return response.content


async def upload_update(
    client: httpx.AsyncClient,
    room_id: str,
    token: str,
    round_number: int,
    *,
    parameters: Mapping[str, Any] | None = None,
    samples: int = 3,
    metrics: Mapping[str, float] | None = None,
    state: Mapping[str, Any] | None = None,
    weights: bytes | None = None,
    meta: Mapping[str, Any] | None = None,
) -> httpx.Response:
    """Upload either encoded parameters or raw weights and a raw meta document."""
    if weights is None:
        parameters = parameters or {
            "w": np.array([1.0, 1.0], dtype=np.float32),
            "b": np.array([0.5], dtype=np.float32),
        }
        weights = encode(parameters)
    body = (
        dict(meta)
        if meta is not None
        else {
            "samples": samples,
            "metrics": dict(metrics or {"loss": 0.5}),
            "context": encode_context(dict(state or {})),
        }
    )
    return await client.put(
        f"/api/v1/rooms/{room_id}/rounds/{round_number}/update",
        headers=auth(token),
        files={"weights": ("update.safetensors", weights)},
        data={"meta": json.dumps(body)},
    )


async def progress_data(client: httpx.AsyncClient, room_id: str) -> dict[str, Any]:
    """Return the operator's room progress."""
    response = await client.get(
        f"/api/v1/operator/rooms/{room_id}",
        headers=operator_headers(),
    )
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def result_data(client: httpx.AsyncClient, room_id: str) -> dict[str, Any]:
    """Return the operator's room result."""
    response = await client.get(
        f"/api/v1/operator/rooms/{room_id}/result",
        headers=operator_headers(),
    )
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 2.0,
    interval: float = 0.005,
) -> None:
    """Poll a synchronous predicate until it is true or fail."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition was not reached before the test deadline")
        await asyncio.sleep(interval)


class SumEvaluator:
    """A deterministic evaluator whose validation loss is the sum of abs values."""

    def evaluate(self, parameters: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
        """Return a finite loss that changes with the aggregated parameters."""
        total = 0.0
        for value in parameters.values():
            total += float(np.sum(np.abs(np.asarray(value, dtype=np.float64))))
        return {
            "loss": total,
            f"{stage}_score": float(total + (0.0 if stage == "validation" else 1.0)),
        }


def sum_evaluator_factory(spec: Mapping[str, Any]) -> Any:
    """Build the deterministic test evaluator."""
    return SumEvaluator()


# Local linear regression data used by scripted clients and the real client test.
DATA: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([0.0, 1.0, 2.0]), np.array([0.1, 1.1, 2.1])),
    (np.array([-1.0, 0.0, 1.0]), np.array([1.0, 0.2, -0.6])),
    (np.array([2.0, 3.0, 4.0]), np.array([-0.5, 0.5, 1.5])),
)


def _scalar(value: Any) -> float:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    return float(np.asarray(value).reshape(-1)[0])


def local_linear_update(
    parameters: Mapping[str, Any],
    data: tuple[np.ndarray, np.ndarray],
    *,
    learning_rate: float = 0.05,
) -> tuple[dict[str, np.ndarray], float]:
    """Take one analytical gradient step on a shared linear model."""
    x, y = data
    weight = _scalar(parameters["w"])
    bias = _scalar(parameters["b"])
    prediction = weight * x + bias
    loss = float(np.mean((prediction - y) ** 2))
    residual = prediction - y
    gradient_weight = float(np.mean(2.0 * residual * x))
    gradient_bias = float(np.mean(2.0 * residual))
    next_weight = np.float32(weight - learning_rate * gradient_weight)
    next_bias = np.float32(bias - learning_rate * gradient_bias)
    return (
        {
            "w": np.full_like(np.asarray(parameters["w"]), next_weight, dtype=np.float32),
            "b": np.full_like(np.asarray(parameters["b"]), next_bias, dtype=np.float32),
        },
        loss,
    )


async def run_scripted_client(
    client: httpx.AsyncClient,
    room_id: str,
    token: str,
    data: tuple[np.ndarray, np.ndarray],
    *,
    strategy: str,
    wait_seconds: float = 1.0,
) -> dict[str, Any]:
    """Run one plain-httpx client until the room completes or fails."""
    while True:
        task = await task_data(client, room_id, token, wait_seconds=wait_seconds)
        status = task["status"]
        if status in {"completed", "failed"}:
            return task
        if status == "waiting":
            continue

        weights = await download_model(client, room_id, token, task["model_version"])
        parameters = decode(weights)
        context = decode_context(task["context"])
        local, loss = local_linear_update(parameters, data)
        state: dict[str, Any] = {}
        if strategy == "scaffold":
            state["client_control"] = context["client_control"]
        response = await upload_update(
            client,
            room_id,
            token,
            task["round"],
            parameters=local,
            samples=len(data[0]),
            metrics={"loss": loss},
            state=state,
        )
        if response.status_code == 409:
            # Another client's upload may have closed the round first; poll again.
            continue
        assert response.status_code == 200, response.text


__all__ = [
    "DATA",
    "MODEL_SIGNATURE",
    "OPERATOR_TOKEN",
    "SumEvaluator",
    "auth",
    "create_room",
    "create_room_ok",
    "download_model",
    "initial_model_bytes",
    "join_room",
    "join_room_ok",
    "local_linear_update",
    "make_app",
    "model_bytes",
    "operator_headers",
    "progress_data",
    "request_task",
    "result_data",
    "room_spec",
    "run_scripted_client",
    "signature",
    "sum_evaluator_factory",
    "task_data",
    "upload_update",
    "wait_until",
]
