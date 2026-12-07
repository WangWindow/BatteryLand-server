"""Unit tests for the room state machine, driven through its own API."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from support import MODEL_SIGNATURE, initial_model_bytes, room_spec, wait_until

from batteryland_server.contract import Record
from batteryland_server.parameters import decode, encode, encode_context
from batteryland_server.protocol import (
    JoinRequest,
    RoomSpec,
    TaskCompleted,
    TaskFailed,
    TaskTrain,
    TaskWaiting,
)
from batteryland_server.rooms.manager import RoomManager, ServerSettings
from batteryland_server.rooms.room import Room, ServerError


def _manager(tmp_path: Path, evaluator_factory: Any = None) -> RoomManager:
    settings = ServerSettings(
        operator_token="operator",
        artifact_root=tmp_path / "artifacts",
        evaluator_factory=evaluator_factory or (lambda spec: _EmptyEvaluator()),
    )
    return RoomManager(settings)


class _EmptyEvaluator:
    def evaluate(self, parameters: Any, stage: str) -> Record:
        return {}


class _LossEvaluator:
    def evaluate(self, parameters: Any, stage: str) -> Record:
        return {"loss": float(np.sum(np.abs(np.asarray(parameters["w"]))))}


class _NoisyEvaluator:
    def evaluate(self, parameters: Any, stage: str) -> Record:
        return {
            "loss": 1.0,
            "stage": stage,
            "note": "not a metric",
            "not_finite": float("nan"),
        }


class _BrokenEvaluator:
    def evaluate(self, parameters: Any, stage: str) -> Record:
        raise RuntimeError("evaluator exploded")


class _AllInvalidEvaluator:
    def evaluate(self, parameters: Any, stage: str) -> Record:
        return {"stage": stage, "note": "text"}


async def _create(manager: RoomManager, **overrides: Any) -> tuple[Room, str]:
    spec = RoomSpec.model_validate(room_spec(**overrides))
    created = await manager.create_room(spec, initial_model_bytes())
    return manager.get(created.room_id), created.join_secret


def _join(secret: str, name: str, model_signature: Any = MODEL_SIGNATURE) -> JoinRequest:
    return JoinRequest.model_validate(
        {
            "join_secret": secret,
            "client_name": name,
            "signature": dict(model_signature or MODEL_SIGNATURE),
        }
    )


async def _upload(room: Room, name: str, round_number: int, value: float = 1.0) -> None:
    weights = encode(
        {
            "w": np.array([value, value], dtype=np.float32),
            "b": np.array([value], dtype=np.float32),
        }
    )
    response = room.upload(
        name,
        round_number,
        weights,
        json.dumps(
            {
                "samples": 3,
                "metrics": {"loss": value},
                "context": encode_context({}),
            }
        ),
    )
    assert response.accepted


def test_rooms_package_is_an_importable_namespace() -> None:
    import batteryland_server.rooms as rooms_package

    assert rooms_package.__path__
    assert not any(Path(path, "__init__.py").exists() for path in rooms_package.__path__)


def test_join_order_then_full_room_starts_training(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager, expected_clients=2, rounds=1)
            first = await room.join(_join(secret, "site-a"))
            assert first.client_id == "client-1"
            assert isinstance(await room.task("site-a", 0.01), TaskWaiting)
            assert room.progress().status == "waiting"

            second = await room.join(_join(secret, "site-b"))
            assert second.client_id == "client-2"
            progress = room.progress()
            assert progress.status == "training"
            assert [client.name for client in progress.joined] == ["site-a", "site-b"]
            assert progress.round == 1

            assert isinstance(await room.task("site-a", 0.1), TaskTrain)
            assert isinstance(await room.task("site-b", 0.1), TaskTrain)
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_wrong_secret_and_duplicate_name_are_refused(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager, expected_clients=2)
            with pytest.raises(ServerError) as wrong:
                await room.join(_join("wrong", "site-a"))
            assert wrong.value.symbol == "unauthorized"
            await room.join(_join(secret, "site-a"))
            with pytest.raises(ServerError) as duplicate:
                await room.join(_join(secret, "site-a"))
            assert duplicate.value.symbol == "conflict"
            with pytest.raises(ServerError) as mismatch:
                await room.join(_join(secret, "site-c", {"w": {"shape": [1], "dtype": "float32"}}))
            assert mismatch.value.symbol == "model_mismatch"
            differences = mismatch.value.details["differences"]
            assert any("缺少参数" in message for message in differences)

            # Fill the room; authentication still precedes every state check.
            await room.join(_join(secret, "site-b"))
            assert room.progress().status == "training"
            with pytest.raises(ServerError) as wrong_full:
                await room.join(_join("wrong", "site-c"))
            assert wrong_full.value.symbol == "unauthorized"
            with pytest.raises(ServerError) as correct_full:
                await room.join(_join(secret, "site-c"))
            assert correct_full.value.symbol == "conflict"
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_join_timeout_fails_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager, expected_clients=2, join_timeout_seconds=0.08)
            await room.join(_join(secret, "site-a"))
            task = await room.task("site-a", 0.5)
            assert isinstance(task, TaskFailed)
            assert task.reason == "join_timeout"
            progress = room.progress()
            assert progress.status == "failed"
            assert progress.failure is not None
            assert progress.failure.reason == "join_timeout"
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_training_permits_are_capped_by_max_concurrent(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(
                manager,
                expected_clients=3,
                min_updates=3,
                max_concurrent=1,
            )
            for name in ("site-a", "site-b", "site-c"):
                await room.join(_join(secret, name))

            assert isinstance(await room.task("site-a", 0.1), TaskTrain)
            assert isinstance(await room.task("site-b", 0.01), TaskWaiting)
            assert room.progress().permits == 1

            await _upload(room, "site-a", 1)
            assert isinstance(await room.task("site-b", 0.5), TaskTrain)
            await _upload(room, "site-b", 1)
            assert isinstance(await room.task("site-c", 0.5), TaskTrain)
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_two_rounds_complete_and_clients_see_completion(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager, expected_clients=2, rounds=2)
            for name in ("site-a", "site-b"):
                await room.join(_join(secret, name))

            first_a = await room.task("site-a", 0.5)
            first_b = await room.task("site-b", 0.5)
            assert isinstance(first_a, TaskTrain)
            assert isinstance(first_b, TaskTrain)
            assert (first_a.round, first_a.model_version) == (1, 0)
            await _upload(room, "site-a", 1)
            await _upload(room, "site-b", 1)
            await wait_until(lambda: room.progress().round == 2)

            second_a = await room.task("site-a", 0.5)
            second_b = await room.task("site-b", 0.5)
            assert isinstance(second_a, TaskTrain)
            assert isinstance(second_b, TaskTrain)
            assert (second_a.round, second_a.model_version) == (2, 1)
            await _upload(room, "site-a", 2)
            await _upload(room, "site-b", 2)
            await wait_until(lambda: room.progress().status == "completed")

            completed = await room.task("site-a", 0.1)
            assert isinstance(completed, TaskCompleted)
            assert completed.best_round == 2
            result = room.result()
            assert result.completed_rounds == 2
            assert [item.round for item in result.round_results] == [1, 2]
            assert result.best_round == 2
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_min_updates_closes_the_round_early(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(
                manager,
                expected_clients=3,
                min_updates=2,
                max_concurrent=3,
            )
            for name in ("site-a", "site-b", "site-c"):
                await room.join(_join(secret, name))
            for name in ("site-a", "site-b", "site-c"):
                assert isinstance(await room.task(name, 0.1), TaskTrain)

            await _upload(room, "site-a", 1)
            await _upload(room, "site-b", 1)
            with pytest.raises(ServerError) as late:
                await _upload(room, "site-c", 1)
            assert late.value.symbol == "conflict"

            await wait_until(lambda: room.progress().status == "completed")
            result = room.result()
            assert result.completed_rounds == 1
            assert result.round_results[0].clients == ["site-a", "site-b"]
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_round_timeout_with_too_few_updates_fails(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(
                manager,
                expected_clients=2,
                min_updates=2,
                round_timeout_seconds=0.08,
            )
            for name in ("site-a", "site-b"):
                await room.join(_join(secret, name))
            assert isinstance(await room.task("site-a", 0.1), TaskTrain)

            await wait_until(lambda: room.progress().status == "failed", timeout=1.0)
            task = await room.task("site-a", 0.1)
            assert isinstance(task, TaskFailed)
            assert task.reason == "too_few_updates"
            progress = room.progress()
            assert progress.status == "failed"
            assert progress.failure is not None
            assert "低于最少" in progress.failure.detail
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_abort_fails_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager, expected_clients=1)
            await room.join(_join(secret, "site-a"))
            progress = room.abort()
            assert progress.status == "failed"
            assert progress.failure is not None
            assert progress.failure.reason == "aborted"
            task = await room.task("site-a", 0.1)
            assert isinstance(task, TaskFailed)
            assert task.reason == "aborted"
            with pytest.raises(ServerError):
                room.abort()
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_best_round_selection_uses_the_validation_metric(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path, evaluator_factory=lambda spec: _LossEvaluator())
        try:
            room, secret = await _create(manager, rounds=3)
            await room.join(_join(secret, "site-a"))
            for round_number, value in enumerate((3.0, 1.0, 2.0), start=1):
                task = await room.task("site-a", 0.5)
                assert isinstance(task, TaskTrain)
                await _upload(room, "site-a", round_number, value)
                if round_number < 3:
                    await wait_until(
                        lambda expected=round_number: room.progress().round == expected + 1
                    )
                else:
                    await wait_until(lambda: room.progress().status == "completed")

            progress = room.progress()
            assert progress.best_round == 2
            best = decode(room.best_model_bytes())
            last = decode(room.last_model_bytes())
            assert float(best["w"][0]) == pytest.approx(1.0)
            assert float(last["w"][0]) == pytest.approx(2.0)
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_rejected_upload_releases_the_permit_and_can_be_retried(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            task = await room.task("site-a", 0.5)
            assert isinstance(task, TaskTrain)

            bad_weights = encode(
                {
                    "w": np.array([np.nan, 0.0], dtype=np.float32),
                    "b": np.array([0.0], dtype=np.float32),
                }
            )
            meta = json.dumps(
                {
                    "samples": 3,
                    "metrics": {},
                    "context": encode_context({}),
                }
            )
            with pytest.raises(ServerError) as rejected:
                room.upload("site-a", 1, bad_weights, meta)
            assert rejected.value.symbol == "invalid_update"
            progress = room.progress()
            assert progress.permits == 0
            assert len(progress.rejections) == 1
            assert progress.rejections[0].symbol == "invalid_update"

            retry = await room.task("site-a", 0.5)
            assert isinstance(retry, TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "completed")
            assert len(room.progress().rejections) == 1
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_upload_signature_mismatch_and_non_positive_samples_are_rejected(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            assert isinstance(await room.task("site-a", 0.5), TaskTrain)

            wrong_shape = encode(
                {
                    "w": np.array([0.0], dtype=np.float32),
                    "b": np.array([0.0], dtype=np.float32),
                }
            )
            meta = json.dumps({"samples": 3, "metrics": {}, "context": encode_context({})})
            with pytest.raises(ServerError) as mismatch:
                room.upload("site-a", 1, wrong_shape, meta)
            assert mismatch.value.symbol == "model_mismatch"
            assert room.progress().permits == 0

            assert isinstance(await room.task("site-a", 0.5), TaskTrain)
            valid = encode(
                {
                    "w": np.array([1.0, 1.0], dtype=np.float32),
                    "b": np.array([0.5], dtype=np.float32),
                }
            )
            bad_samples = json.dumps({"samples": 0, "metrics": {}, "context": encode_context({})})
            with pytest.raises(ServerError) as samples:
                room.upload("site-a", 1, valid, bad_samples)
            assert samples.value.symbol == "invalid_update"
            progress = room.progress()
            assert progress.permits == 0
            assert [item.symbol for item in progress.rejections] == [
                "model_mismatch",
                "invalid_update",
            ]

            assert isinstance(await room.task("site-a", 0.5), TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "completed")
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_non_numeric_evaluator_entries_are_dropped_with_a_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path, evaluator_factory=lambda spec: _NoisyEvaluator())
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            assert isinstance(await room.task("site-a", 0.5), TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "completed")
            record = room.result().round_results[0]
            assert record.validation == {"loss": 1.0}
            assert record.test == {"loss": 1.0}
        finally:
            await manager.aclose()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    warnings = [record.message for record in caplog.records if record.levelno == logging.WARNING]
    assert any(
        "stage" in message and "note" in message and "not_finite" in message for message in warnings
    )


def test_evaluator_exception_fails_the_room_with_detail(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path, evaluator_factory=lambda spec: _BrokenEvaluator())
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            assert isinstance(await room.task("site-a", 0.5), TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "failed")
            failure = room.progress().failure
            assert failure is not None
            assert failure.reason == "error"
            assert "evaluator exploded" in failure.detail
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_evaluator_with_no_usable_metrics_fails_the_room(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path, evaluator_factory=lambda spec: _AllInvalidEvaluator())
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            assert isinstance(await room.task("site-a", 0.5), TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "failed")
            failure = room.progress().failure
            assert failure is not None
            assert failure.reason == "error"
            assert "没有返回可用的数值指标" in failure.detail
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_long_poll_returns_promptly_when_a_permit_is_freed(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(
                manager,
                expected_clients=2,
                min_updates=2,
                max_concurrent=1,
            )
            for name in ("site-a", "site-b"):
                await room.join(_join(secret, name))
            assert isinstance(await room.task("site-a", 0.1), TaskTrain)

            loop = asyncio.get_running_loop()
            started = loop.time()
            polling = asyncio.create_task(room.task("site-b", 3.0))
            await asyncio.sleep(0.05)
            assert not polling.done()
            await _upload(room, "site-a", 1)
            response = await polling
            elapsed = loop.time() - started
            assert isinstance(response, TaskTrain)
            assert elapsed < 1.0
        finally:
            await manager.aclose()

    asyncio.run(scenario())


def test_artifacts_are_written_under_the_configured_root(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = _manager(tmp_path)
        try:
            room, secret = await _create(manager)
            await room.join(_join(secret, "site-a"))
            task = await room.task("site-a", 0.5)
            assert isinstance(task, TaskTrain)
            await _upload(room, "site-a", 1)
            await wait_until(lambda: room.progress().status == "completed")
            root = tmp_path / "artifacts" / room.room_id
            assert (root / "rounds" / "round-0001" / "model.safetensors").is_file()
            assert (root / "best" / "model.safetensors").is_file()
            assert (root / "last" / "model.safetensors").is_file()
            assert (root / "rounds.jsonl").is_file()
            result = json.loads((root / "result.json").read_text(encoding="utf-8"))
            assert result["status"] == "completed"
            assert len(result["round_results"]) == 1
        finally:
            await manager.aclose()

    asyncio.run(scenario())
