"""Integration tests through the FastAPI application with plain httpx clients.

These clients deliberately do not use the client repository's session: they
speak the wire protocol directly so the tests stay focused on the server.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from support import (
    DATA,
    create_room,
    create_room_ok,
    join_room,
    join_room_ok,
    make_app,
    operator_headers,
    progress_data,
    request_task,
    result_data,
    room_spec,
    run_scripted_client,
    sum_evaluator_factory,
    task_data,
    upload_update,
)

from batteryland_server.parameters import decode, encode


def _transport(app: Any) -> httpx.ASGITransport:
    return httpx.ASGITransport(app=app)


@pytest.mark.parametrize("strategy", ["fedavg", "scaffold"])
def test_three_clients_complete_two_rounds(tmp_path: Path, strategy: str) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts", evaluator_factory=sum_evaluator_factory)
        transport = _transport(app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                parameters = {"scaffold_server_lr": 1.0} if strategy == "scaffold" else {}
                spec = room_spec(
                    rounds=2,
                    expected_clients=3,
                    min_updates=3,
                    max_concurrent=3,
                    strategy={"name": strategy, "parameters": parameters},
                    evaluation={"name": "sum"},
                )
                room_id, secret = await create_room_ok(client, spec)
                tokens = []
                for index, name in enumerate(("site-a", "site-b", "site-c")):
                    joined = await join_room_ok(client, room_id, name, secret)
                    assert joined["client_id"] == f"client-{index + 1}"
                    tokens.append(joined["client_token"])

                outcomes = await asyncio.gather(
                    *(
                        run_scripted_client(
                            client,
                            room_id,
                            token,
                            DATA[index],
                            strategy=strategy,
                        )
                        for index, token in enumerate(tokens)
                    )
                )
                assert [outcome["status"] for outcome in outcomes] == ["completed"] * 3

                result = await result_data(client, room_id)
                assert result["status"] == "completed"
                assert result["strategy"] == strategy
                assert result["completed_rounds"] == 2
                assert result["best_round"] in {1, 2}
                assert [item["round"] for item in result["round_results"]] == [1, 2]
                for round_result in result["round_results"]:
                    assert set(round_result["clients"]) == {"site-a", "site-b", "site-c"}
                    assert round_result["samples"] == 9
                    assert set(round_result["client_metrics"]) == {"site-a", "site-b", "site-c"}
                    for metrics in round_result["client_metrics"].values():
                        assert np.isfinite(metrics["loss"])
                    assert set(round_result["validation"]) == {"loss", "validation_score"}
                    assert set(round_result["test"]) == {"loss", "test_score"}
                assert [outcome["best_round"] for outcome in outcomes] == [result["best_round"]] * 3

                progress = await progress_data(client, room_id)
                assert progress["rounds"] == 2
                assert progress["round"] == 2
                assert len(progress["joined"]) == 3
                assert progress["failure"] is None

                last = await client.get(
                    f"/api/v1/operator/rooms/{room_id}/weights/last",
                    headers=operator_headers(),
                )
                assert last.status_code == 200
                last_parameters = decode(last.content)
                assert set(last_parameters) == {"w", "b"}
                best = await client.get(
                    f"/api/v1/operator/rooms/{room_id}/weights/best",
                    headers=operator_headers(),
                )
                assert best.status_code == 200
                assert decode(best.content)

                root = tmp_path / "artifacts" / room_id
                assert (root / "rounds" / "round-0001" / "model.safetensors").is_file()
                assert (root / "rounds" / "round-0002" / "model.safetensors").is_file()
                assert (root / "best" / "model.safetensors").is_file()
                assert (root / "last" / "model.safetensors").is_file()
                assert len((root / "rounds.jsonl").read_text(encoding="utf-8").splitlines()) == 2
                stored = json.loads((root / "result.json").read_text(encoding="utf-8"))
                assert stored["status"] == "completed"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_wrong_join_secret_is_unauthorized(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, _secret = await create_room_ok(client, room_spec(expected_clients=2))
                response = await join_room(client, room_id, "site-a", "wrong")
                assert response.status_code == 401
                body = response.json()
                assert body["code"] == 2003
                assert body["data"]["error"] == "unauthorized"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_join_authenticates_before_room_state_checks(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec(expected_clients=2))
                await join_room_ok(client, room_id, "site-a", secret)
                await join_room_ok(client, room_id, "site-b", secret)

                wrong = await join_room(client, room_id, "site-c", "wrong")
                assert wrong.status_code == 401
                assert wrong.json()["data"]["error"] == "unauthorized"

                correct = await join_room(client, room_id, "site-c", secret)
                assert correct.status_code == 409
                assert correct.json()["data"]["error"] == "conflict"

                unknown = await join_room(client, "does-not-exist", "site-a", secret)
                assert unknown.status_code == 404
                assert unknown.json()["data"]["error"] == "not_found"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_taken_name_is_a_conflict(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec(expected_clients=2))
                await join_room_ok(client, room_id, "site-a", secret)
                response = await join_room(client, room_id, "site-a", secret)
                assert response.status_code == 409
                assert response.json()["data"]["error"] == "conflict"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_signature_mismatch_at_join_lists_differences(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec(expected_clients=2))
                response = await join_room(
                    client,
                    room_id,
                    "site-a",
                    secret,
                    model_signature={"w": {"shape": [1], "dtype": "float32"}},
                )
                assert response.status_code == 409
                body = response.json()
                assert body["data"]["error"] == "model_mismatch"
                differences = body["data"]["details"]["differences"]
                text = " ".join(differences)
                assert "缺少参数" in text
                assert "形状不一致" in text
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_non_finite_upload_is_rejected_then_retried(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec())
                joined = await join_room_ok(client, room_id, "site-a", secret)
                token = joined["client_token"]
                task = await task_data(client, room_id, token)
                assert task["status"] == "train"

                bad = await upload_update(
                    client,
                    room_id,
                    token,
                    task["round"],
                    parameters={
                        "w": np.array([np.nan, 0.0], dtype=np.float32),
                        "b": np.array([0.0], dtype=np.float32),
                    },
                )
                assert bad.status_code == 422
                assert bad.json()["data"]["error"] == "invalid_update"
                progress = await progress_data(client, room_id)
                assert progress["permits"] == 0
                assert len(progress["rejections"]) == 1
                assert progress["rejections"][0]["symbol"] == "invalid_update"

                retry = await task_data(client, room_id, token)
                assert retry["status"] == "train"
                good = await upload_update(client, room_id, token, retry["round"])
                assert good.status_code == 200
                completed = await task_data(client, room_id, token)
                assert completed["status"] == "completed"
                assert (await result_data(client, room_id))["best_round"] == 1
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_round_timeout_with_missing_upload_fails_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(
                    client,
                    room_spec(
                        expected_clients=2,
                        min_updates=2,
                        round_timeout_seconds=0.15,
                    ),
                )
                first = await join_room_ok(client, room_id, "site-a", secret)
                second = await join_room_ok(client, room_id, "site-b", secret)
                assert (await task_data(client, room_id, first["client_token"]))[
                    "status"
                ] == "train"
                assert (await task_data(client, room_id, second["client_token"]))[
                    "status"
                ] == "train"

                await wait_until_http(client, room_id, "failed")
                task = await task_data(client, room_id, first["client_token"], wait_seconds=0.1)
                assert task["status"] == "failed"
                assert task["reason"] == "too_few_updates"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


async def wait_until_http(client: httpx.AsyncClient, room_id: str, status: str) -> None:
    """Poll operator progress until the room reaches a status."""
    deadline = asyncio.get_running_loop().time() + 2.0
    while True:
        progress = await progress_data(client, room_id)
        if progress["status"] == status:
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"room did not reach {status}: {progress}")
        await asyncio.sleep(0.01)


def test_join_timeout_fails_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(
                    client,
                    room_spec(expected_clients=2, join_timeout_seconds=0.15),
                )
                first = await join_room_ok(client, room_id, "site-a", secret)
                await wait_until_http(client, room_id, "failed")
                task = await task_data(client, room_id, first["client_token"], wait_seconds=0.1)
                assert task["status"] == "failed"
                assert task["reason"] == "join_timeout"
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_operator_abort_stops_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec())
                joined = await join_room_ok(client, room_id, "site-a", secret)
                response = await client.post(
                    f"/api/v1/operator/rooms/{room_id}/abort",
                    headers=operator_headers(),
                )
                assert response.status_code == 200
                assert response.json()["data"]["failure"]["reason"] == "aborted"
                task = await task_data(client, room_id, joined["client_token"], wait_seconds=0.1)
                assert task["status"] == "failed"
                assert task["reason"] == "aborted"
                again = await client.post(
                    f"/api/v1/operator/rooms/{room_id}/abort",
                    headers=operator_headers(),
                )
                assert again.status_code == 409
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_long_poll_returns_promptly_on_a_state_change(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(
                    client,
                    room_spec(
                        expected_clients=2,
                        min_updates=2,
                        max_concurrent=1,
                    ),
                )
                first = await join_room_ok(client, room_id, "site-a", secret)
                second = await join_room_ok(client, room_id, "site-b", secret)
                assert (await task_data(client, room_id, first["client_token"]))[
                    "status"
                ] == "train"

                started = time.monotonic()
                polling = asyncio.create_task(
                    request_task(
                        client,
                        room_id,
                        second["client_token"],
                        wait_seconds=5.0,
                    )
                )
                await asyncio.sleep(0.05)
                assert not polling.done()
                upload = await upload_update(
                    client,
                    room_id,
                    first["client_token"],
                    1,
                )
                assert upload.status_code == 200
                response = await polling
                elapsed = time.monotonic() - started
                assert response.status_code == 200
                assert response.json()["data"]["status"] == "train"
                assert elapsed < 1.0
                await client.post(
                    f"/api/v1/operator/rooms/{room_id}/abort",
                    headers=operator_headers(),
                )
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_long_poll_is_capped_by_the_server_setting(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts", max_poll_seconds=0.1)
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                room_id, secret = await create_room_ok(client, room_spec(expected_clients=2))
                joined = await join_room_ok(client, room_id, "site-a", secret)
                started = time.monotonic()
                response = await request_task(
                    client,
                    room_id,
                    joined["client_token"],
                    wait_seconds=5.0,
                )
                elapsed = time.monotonic() - started
                assert response.status_code == 200
                assert response.json()["data"]["status"] == "waiting"
                assert elapsed < 1.0
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_operator_endpoints_require_the_operator_token(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                missing = await client.get("/api/v1/operator/rooms")
                assert missing.status_code == 401
                assert missing.json()["data"]["error"] == "unauthorized"
                wrong = await client.get(
                    "/api/v1/operator/rooms",
                    headers={"Authorization": "Bearer wrong"},
                )
                assert wrong.status_code == 401
                ok = await client.get("/api/v1/operator/rooms", headers=operator_headers())
                assert ok.status_code == 200
                assert ok.json()["data"] == []

                create = await create_room(
                    client,
                    room_spec(),
                    headers={"Authorization": "Bearer wrong"},
                )
                assert create.status_code == 401
                assert create.json()["data"]["error"] == "unauthorized"

                room_id, secret = await create_room_ok(client, room_spec())
                joined = await join_room_ok(client, room_id, "site-a", secret)
                task = await task_data(client, room_id, joined["client_token"])
                assert task["status"] == "train"
                assert (
                    await request_task(client, room_id, joined["client_token"], wait_seconds=0)
                ).status_code == 200
                unauthorized = await client.get(
                    f"/api/v1/rooms/{room_id}/model",
                    params={"version": 0},
                )
                assert unauthorized.status_code == 401
                unauthorized = await client.put(
                    f"/api/v1/rooms/{room_id}/rounds/1/update",
                    files={
                        "weights": ("u.safetensors", encode({"w": np.zeros(2, dtype=np.float32)}))
                    },
                    data={"meta": "{}"},
                )
                assert unauthorized.status_code == 401
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())


def test_room_creation_validates_the_initial_model_and_strategy(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path / "artifacts")
        try:
            async with httpx.AsyncClient(
                transport=_transport(app), base_url="http://test"
            ) as client:
                bad_model = await create_room(
                    client,
                    room_spec(),
                    model=b"not-safetensors",
                )
                assert bad_model.status_code == 422
                assert bad_model.json()["data"]["error"] == "invalid_input"

                bad_strategy = await create_room(
                    client,
                    room_spec(strategy={"name": "nope", "parameters": {}}),
                )
                assert bad_strategy.status_code == 422
                assert bad_strategy.json()["data"]["error"] == "invalid_input"

                bad_limits = await create_room(
                    client,
                    room_spec(expected_clients=1, min_updates=2),
                )
                assert bad_limits.status_code == 422
        finally:
            await app.state.manager.aclose()

    asyncio.run(scenario())
