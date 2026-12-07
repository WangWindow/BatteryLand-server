"""Process settings and the collection of all rooms."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path

from batteryland_server.parameters import decode, ensure_finite
from batteryland_server.protocol import RoomCreatedResponse, RoomSpec, RoomSummary
from batteryland_server.rooms.artifacts import ArtifactStore
from batteryland_server.rooms.clock import Clock, SystemClock
from batteryland_server.rooms.evaluation import (
    Evaluator,
    EvaluatorFactory,
    null_evaluator_factory,
)
from batteryland_server.rooms.room import Room, ServerError
from batteryland_server.signature import signature
from batteryland_server.strategies.registry import create_strategy, find_strategy


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Process-wide settings shared by every room."""

    operator_token: str
    artifact_root: Path | None = None
    max_poll_seconds: float = 30.0
    evaluator_factory: EvaluatorFactory = null_evaluator_factory


class RoomManager:
    """Owns every room in one server process."""

    def __init__(self, settings: ServerSettings, *, clock: Clock | None = None) -> None:
        self.settings = settings
        self._clock = clock or SystemClock()
        self._rooms: dict[str, Room] = {}
        self._artifacts = (
            ArtifactStore(settings.artifact_root) if settings.artifact_root is not None else None
        )

    async def create_room(self, spec: RoomSpec, model_bytes: bytes) -> RoomCreatedResponse:
        """Validate the initial model and strategy, then create a room."""
        if spec.min_updates is not None and spec.min_updates > spec.expected_clients:
            raise ServerError("invalid_input", "min_updates 不能超过 expected_clients")
        if spec.max_concurrent is not None and spec.max_concurrent > spec.expected_clients:
            raise ServerError("invalid_input", "max_concurrent 不能超过 expected_clients")
        if not model_bytes:
            raise ServerError("invalid_input", "初始模型文件为空")
        try:
            parameters = decode(model_bytes)
            ensure_finite(parameters)
            reference = signature(parameters)
        except ValueError as exc:
            raise ServerError("invalid_input", f"初始模型无效：{exc}") from exc

        definition = find_strategy(spec.strategy.name)
        if definition is None:
            raise ServerError("invalid_input", f"不支持的联邦策略：{spec.strategy.name!r}")
        try:
            strategy = create_strategy(definition.name, spec.strategy.parameters)
        except ValueError as exc:
            raise ServerError("invalid_input", str(exc)) from exc
        try:
            evaluator = self.settings.evaluator_factory(dict(spec.evaluation))
        except Exception as exc:
            raise ServerError("invalid_input", f"评估器工厂失败：{exc}") from exc
        if not isinstance(evaluator, Evaluator):
            raise ServerError("invalid_input", "评估器工厂没有返回带 evaluate 的对象")

        room_id = secrets.token_hex(8)
        while room_id in self._rooms:
            room_id = secrets.token_hex(8)
        room = Room(
            room_id=room_id,
            spec=spec,
            initial_parameters=parameters,
            initial_bytes=model_bytes,
            reference_signature=reference,
            strategy=strategy,
            evaluator=evaluator,
            artifacts=self._artifacts,
            clock=self._clock,
            strategy_name=definition.name,
        )
        self._rooms[room_id] = room
        await room.start()
        return room.created_response()

    def get(self, room_id: str) -> Room:
        """Return a room or refuse with ``not_found``."""
        room = self._rooms.get(room_id)
        if room is None:
            raise ServerError("not_found", "房间不存在")
        return room

    def list_rooms(self) -> list[RoomSummary]:
        """Return every room's compact summary in creation order."""
        return [room.summary() for room in self._rooms.values()]

    async def aclose(self) -> None:
        """Cancel every room's background work."""
        for room in list(self._rooms.values()):
            await room.aclose()
