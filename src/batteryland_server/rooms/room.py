"""One federated room's state machine."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from batteryland_server.contract import ClientUpdate, FederatedClient, Parameters, Record
from batteryland_server.parameters import (
    decode,
    decode_context,
    encode,
    encode_context,
    ensure_finite,
)
from batteryland_server.protocol import (
    ERRORS,
    ContextPayload,
    FailureInfo,
    FailureReason,
    JoinedClient,
    JoinRequest,
    JoinResponse,
    RoomCreatedResponse,
    RoomProgress,
    RoomResult,
    RoomSpec,
    RoomStatus,
    RoomSummary,
    RoundResult,
    StrategyWire,
    TaskCompleted,
    TaskFailed,
    TaskResponse,
    TaskTrain,
    TaskWaiting,
    UpdateMeta,
    UpdateResponse,
    UploadRejection,
)
from batteryland_server.rooms.artifacts import ArtifactStore
from batteryland_server.rooms.clock import Clock
from batteryland_server.rooms.evaluation import EVALUATION_STAGES, Evaluator, clean_metrics
from batteryland_server.signature import differences, signature

logger = logging.getLogger(__name__)


class ServerError(Exception):
    """A request refusal that the HTTP layer turns into an error envelope."""

    def __init__(
        self,
        symbol: str,
        message: str | None = None,
        details: Any = None,
    ) -> None:
        code, status, default_message = ERRORS[symbol]
        self.symbol = symbol
        self.code = code
        self.status = status
        self.message = message or default_message
        self.details = details
        super().__init__(self.message)


@dataclass(frozen=True, slots=True)
class _RoundOutcome:
    """What one aggregation and evaluation produced off the event loop."""

    state: Mapping[str, Any]
    parameters: dict[str, Any]
    model_bytes: bytes
    record: RoundResult
    payload: dict[str, Any]


class Room:
    """One federated room.

    Construct it through :meth:`RoomManager.create_room`, then call
    :meth:`start` to arm the join deadline.  Client paths are :meth:`join`,
    :meth:`task`, :meth:`model_bytes` and :meth:`upload`; operator paths are
    :meth:`progress`, :meth:`result`, :meth:`best_model_bytes` and
    :meth:`abort`.
    """

    def __init__(
        self,
        *,
        room_id: str,
        spec: RoomSpec,
        initial_parameters: Parameters,
        initial_bytes: bytes,
        reference_signature: Record,
        strategy: Any,
        evaluator: Evaluator,
        artifacts: ArtifactStore | None,
        clock: Clock,
        strategy_name: str,
    ) -> None:
        self.room_id = room_id
        self.name = spec.name
        self.rounds = spec.rounds
        self.local_epochs = spec.local_epochs
        self.expected_clients = spec.expected_clients
        self.min_updates = spec.min_updates or spec.expected_clients
        self.max_concurrent = spec.max_concurrent or spec.expected_clients
        self.poll_seconds = spec.poll_seconds
        self.best_metric = spec.best_metric
        self.best_mode = spec.best_mode
        self.strategy_name = strategy_name
        self.strategy_parameters = dict(spec.strategy.parameters)

        self._spec = spec
        self._strategy = strategy
        self._evaluator = evaluator
        self._artifacts = artifacts
        self._clock = clock

        self._reference_signature = reference_signature
        self._join_secret = secrets.token_urlsafe(32)
        self._join_deadline = clock.now() + spec.join_timeout_seconds
        self._round_deadline: float | None = None

        self._status: RoomStatus = "waiting"
        self._round = 0
        self._rounds_completed = 0
        self._closing = False
        self._joined: dict[str, JoinedClient] = {}
        self._tokens: dict[str, str] = {}
        self._next_client = 1
        self._permits: dict[str, int] = {}
        self._uploads: dict[str, ClientUpdate] = {}
        self._rejections: list[UploadRejection] = []
        self._failure: FailureInfo | None = None
        self._best_round: int | None = None
        self._best_value: float | None = None
        self._round_results: list[RoundResult] = []
        self._round_payloads: list[dict[str, Any]] = []
        self._state: Mapping[str, Any] = {}
        self._parameters: Parameters = dict(initial_parameters)
        self._version = 0
        self._model_versions: dict[int, bytes] = {0: initial_bytes}

        self._changed = asyncio.Event()
        self._join_watchdog: asyncio.Task[None] | None = None
        self._round_watchdog: asyncio.Task[None] | None = None
        self._finalize_task: asyncio.Task[None] | None = None

    # ---- lifecycle ----

    def created_response(self) -> RoomCreatedResponse:
        """Return the one response that carries the join secret."""
        return RoomCreatedResponse(
            room_id=self.room_id,
            join_secret=self._join_secret,
            status=self._status,
            rounds=self.rounds,
            expected_clients=self.expected_clients,
        )

    async def start(self) -> None:
        """Arm the join deadline watchdog."""
        self._join_watchdog = asyncio.create_task(
            self._watch_join(),
            name=f"room-{self.room_id}-join",
        )

    async def aclose(self) -> None:
        """Cancel every background task owned by the room."""
        tasks = [
            task
            for task in (self._join_watchdog, self._round_watchdog, self._finalize_task)
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ---- client paths ----

    async def join(self, request: JoinRequest) -> JoinResponse:
        """Authenticate first, then add the client and start training if full.

        The secret is checked before any room-state check so a wrong secret is
        always ``unauthorized`` and the client library does not retry it.
        """
        if not hmac.compare_digest(request.join_secret, self._join_secret):
            raise ServerError("unauthorized", "加入密钥不正确")
        self._expire_join_if_due()
        if self._status != "waiting":
            raise ServerError("conflict", "房间不处于等待加入状态")
        client_name = request.client_name
        if client_name in self._joined:
            raise ServerError("conflict", "客户端名称已被占用")
        if len(self._joined) >= self.expected_clients:
            raise ServerError("conflict", "房间已满")

        candidate = {
            name: value.model_dump(mode="json") for name, value in request.signature.items()
        }
        problems = differences(self._reference_signature, candidate)
        if problems:
            raise ServerError(
                "model_mismatch",
                "客户端模型与服务端参考模型不一致",
                {"differences": problems},
            )

        client_id = f"client-{self._next_client}"
        self._next_client += 1
        token = secrets.token_urlsafe(32)
        self._tokens[token] = client_name
        self._joined[client_name] = JoinedClient(client_id=client_id, name=client_name)
        self._notify()

        if len(self._joined) == self.expected_clients:
            await self._start_training()

        return JoinResponse(
            client_id=client_id,
            client_token=token,
            rounds=self.rounds,
            local_epochs=self.local_epochs,
            strategy=StrategyWire(
                name=self.strategy_name,
                parameters=self.strategy_parameters,
            ),
            poll_seconds=self.poll_seconds,
        )

    def authenticate(self, token: str | None) -> str:
        """Return the client name behind a token or refuse with ``unauthorized``."""
        if not token:
            raise ServerError("unauthorized", "缺少客户端令牌")
        client_name = self._tokens.get(token)
        if client_name is None:
            raise ServerError("unauthorized", "客户端令牌无效")
        return client_name

    async def task(self, client_name: str, wait_seconds: float) -> TaskResponse:
        """Return the client's next task, long-polling while there is none."""
        deadline = self._clock.now() + max(0.0, wait_seconds)
        while True:
            self._expire_round_if_due()
            response = self._task_response(client_name)
            if not isinstance(response, TaskWaiting):
                return response
            remaining = deadline - self._clock.now()
            if remaining <= 0:
                return TaskWaiting()
            event = self._changed
            try:
                await asyncio.wait_for(event.wait(), timeout=remaining)
            except TimeoutError:
                return TaskWaiting()

    def model_bytes(self, version: int) -> bytes:
        """Return the safetensors payload for one retained model version."""
        data = self._model_versions.get(version)
        if data is None:
            raise ServerError("not_found", "模型版本不存在")
        return data

    def upload(
        self, client_name: str, round_number: int, weights: bytes, meta: str
    ) -> UpdateResponse:
        """Validate and record one client update, releasing its permit.

        A failed validation records a rejection and frees the permit so the
        client can request another permit and retry.
        """
        self._expire_round_if_due()
        if self._status != "training":
            raise ServerError("conflict", "房间不处于训练状态")
        if self._closing:
            raise ServerError("conflict", "本轮正在关闭")
        if round_number != self._round:
            raise ServerError("conflict", "该轮次已经关闭")
        if client_name in self._uploads:
            raise ServerError("conflict", "该客户端本轮已经上传")
        if client_name not in self._permits:
            raise ServerError("conflict", "该客户端没有训练许可")

        try:
            raw_meta = json.loads(meta)
            if not isinstance(raw_meta, dict):
                raise ValueError("meta 必须是 JSON 对象")
            parsed_meta = UpdateMeta.model_validate(raw_meta)
        except (ValueError, ValidationError) as exc:
            raise self._reject(
                client_name,
                round_number,
                "invalid_update",
                "上传的元数据无效",
                {"errors": _validation_errors(exc)},
            ) from exc

        try:
            parameters = decode(weights)
        except ValueError as exc:
            raise self._reject(
                client_name,
                round_number,
                "invalid_update",
                f"上传的权重无法解码：{exc}",
            ) from exc

        try:
            candidate = signature(parameters)
        except ValueError as exc:
            raise self._reject(
                client_name,
                round_number,
                "invalid_update",
                f"上传的权重无法生成签名：{exc}",
            ) from exc
        problems = differences(self._reference_signature, candidate)
        if problems:
            raise self._reject(
                client_name,
                round_number,
                "model_mismatch",
                "上传的模型与服务端参考模型不一致",
                {"differences": problems},
            )

        try:
            ensure_finite(parameters)
        except ValueError as exc:
            raise self._reject(
                client_name,
                round_number,
                "invalid_update",
                str(exc),
            ) from exc

        try:
            context = decode_context(parsed_meta.context.model_dump(mode="json"))
        except ValueError as exc:
            raise self._reject(
                client_name,
                round_number,
                "invalid_update",
                f"上传的策略上下文无效：{exc}",
            ) from exc

        self._permits.pop(client_name, None)
        self._uploads[client_name] = ClientUpdate(
            client=client_name,
            parameters=parameters,
            samples=parsed_meta.samples,
            metrics=dict(parsed_meta.metrics),
            state=context,
        )
        self._notify()
        if len(self._uploads) >= self.min_updates:
            self._begin_close(expired=False)
        return UpdateResponse(accepted=True, round=round_number)

    # ---- operator paths ----

    def progress(self) -> RoomProgress:
        """Return the operator's current view of the room."""
        now = self._clock.now()
        join_remaining = max(0.0, self._join_deadline - now) if self._status == "waiting" else None
        round_remaining = (
            max(0.0, self._round_deadline - now)
            if self._status == "training" and self._round_deadline is not None
            else None
        )
        return RoomProgress(
            room_id=self.room_id,
            name=self.name,
            status=self._status,
            round=self._round,
            rounds=self.rounds,
            expected_clients=self.expected_clients,
            min_updates=self.min_updates,
            max_concurrent=self.max_concurrent,
            joined=list(self._joined.values()),
            uploads=len(self._uploads),
            permits=len(self._permits),
            rejections=list(self._rejections),
            best_round=self._best_round,
            failure=self._failure,
            join_seconds_remaining=join_remaining,
            round_seconds_remaining=round_remaining,
        )

    def result(self) -> RoomResult:
        """Return the rounds finished so far and the room's terminal outcome."""
        return RoomResult(
            room_id=self.room_id,
            name=self.name,
            status=self._status,
            strategy=self.strategy_name,
            rounds=self.rounds,
            completed_rounds=self._rounds_completed,
            best_round=self._best_round,
            failure=self._failure,
            round_results=list(self._round_results),
        )

    def summary(self) -> RoomSummary:
        """Return a compact room-list entry."""
        return RoomSummary(
            room_id=self.room_id,
            name=self.name,
            status=self._status,
            round=self._round,
            rounds=self.rounds,
            expected_clients=self.expected_clients,
            joined=len(self._joined),
            best_round=self._best_round,
            failure=self._failure,
        )

    def best_model_bytes(self) -> bytes:
        """Return the best round's weights, or ``not_found`` before any round."""
        if self._best_round is None:
            raise ServerError("not_found", "最佳轮次模型尚不可用")
        return self._model_versions[self._best_round]

    def last_model_bytes(self) -> bytes:
        """Return the current (last aggregated) model bytes."""
        return self._model_versions[self._version]

    def abort(self) -> RoomProgress:
        """Stop a non-terminal room with reason ``aborted``."""
        if self._status not in {"waiting", "training"}:
            raise ServerError("conflict", "房间已经结束，无法中止")
        self._fail("aborted", "操作员中止了房间")
        return self.progress()

    # ---- state transitions ----

    async def _start_training(self) -> None:
        clients = [FederatedClient(name=name) for name in self._joined]
        config = {
            "round": 1,
            "rounds": self.rounds,
            "client_names": [client.name for client in clients],
        }
        try:
            state = self._strategy.initialize(self._parameters, clients, config)
        except Exception as exc:
            logger.exception("room %s strategy initialization failed", self.room_id)
            self._fail("error", f"聚合策略初始化失败：{exc}")
            return
        self._state = state
        self._status = "training"
        self._cancel_join_watchdog()
        self._start_round(1)

    def _start_round(self, round_number: int) -> None:
        self._round = round_number
        self._rounds_completed = round_number - 1
        self._closing = False
        self._uploads = {}
        self._permits = {}
        self._round_deadline = self._clock.now() + self._spec.round_timeout_seconds
        self._round_watchdog = asyncio.create_task(
            self._watch_round(round_number, self._round_deadline),
            name=f"room-{self.room_id}-round-{round_number}",
        )
        self._notify()

    async def _watch_join(self) -> None:
        await self._clock.sleep_until(self._join_deadline)
        if self._status == "waiting":
            self._fail(
                "join_timeout",
                f"等待客户端加入超时（{self._spec.join_timeout_seconds:g} 秒）",
            )

    async def _watch_round(self, round_number: int, deadline: float) -> None:
        await self._clock.sleep_until(deadline)
        if self._status == "training" and self._round == round_number and not self._closing:
            self._begin_close(expired=True)

    def _expire_join_if_due(self) -> None:
        if self._status == "waiting" and self._clock.now() >= self._join_deadline:
            self._fail(
                "join_timeout",
                f"等待客户端加入超时（{self._spec.join_timeout_seconds:g} 秒）",
            )

    def _expire_round_if_due(self) -> None:
        if (
            self._status == "training"
            and not self._closing
            and self._round_deadline is not None
            and self._clock.now() >= self._round_deadline
        ):
            self._begin_close(expired=True)

    def _begin_close(self, *, expired: bool) -> None:
        if self._closing or self._status != "training":
            return
        self._closing = True
        self._cancel_round_watchdog()
        self._notify()
        self._finalize_task = asyncio.create_task(
            self._finalize_round(expired=expired),
            name=f"room-{self.room_id}-finalize-round-{self._round}",
        )

    async def _finalize_round(self, *, expired: bool) -> None:
        round_number = self._round
        received = len(self._uploads)
        if received < self.min_updates:
            self._fail(
                "too_few_updates",
                f"第 {round_number} 轮只收到 {received} 份更新，低于最少 {self.min_updates} 份",
            )
            return

        updates = list(self._uploads.values())
        config = {
            "round": round_number,
            "rounds": self.rounds,
            "expired": expired,
            "client_names": [update.client for update in updates],
        }
        try:
            outcome = await asyncio.to_thread(
                self._aggregate_and_evaluate,
                updates,
                config,
                round_number,
            )
        except Exception as exc:
            logger.exception("room %s round %s aggregation failed", self.room_id, round_number)
            self._fail("error", f"第 {round_number} 轮聚合或评估失败：{exc}")
            return

        self._state = outcome.state
        self._parameters = outcome.parameters
        self._version = round_number
        self._model_versions[round_number] = outcome.model_bytes
        self._round_results.append(outcome.record)
        self._round_payloads.append(outcome.payload)
        self._rounds_completed = round_number
        self._update_best(round_number, outcome.record.validation)

        try:
            await asyncio.to_thread(
                self._write_round_artifacts,
                round_number,
                outcome.model_bytes,
            )
        except Exception as exc:
            logger.exception("room %s round %s artefacts failed", self.room_id, round_number)
            self._fail("error", f"写入第 {round_number} 轮结果文件失败：{exc}")
            return

        self._closing = False
        if round_number >= self.rounds:
            if self._best_round is None:
                # No validation metric selected a round; keep the last one so
                # an operator still gets a best model.
                self._best_round = round_number
            try:
                await asyncio.to_thread(self._write_terminal_artifacts)
            except Exception as exc:
                logger.exception("room %s terminal artefacts failed", self.room_id)
                self._fail("error", f"写入最终结果文件失败：{exc}")
                return
            self._status = "completed"
            self._cancel_watchdogs()
            self._notify()
        else:
            self._start_round(round_number + 1)

    def _aggregate_and_evaluate(
        self,
        updates: list[ClientUpdate],
        config: Record,
        round_number: int,
    ) -> _RoundOutcome:
        aggregated = self._strategy.aggregate(updates, self._state, config)
        parameters = dict(aggregated.parameters)
        ensure_finite(parameters)
        model_bytes = encode(parameters)
        stage_metrics = {
            stage: clean_metrics(self._evaluator.evaluate(parameters, stage), stage)
            for stage in EVALUATION_STAGES
        }
        record = RoundResult(
            round=round_number,
            clients=[update.client for update in updates],
            samples=sum(update.samples for update in updates),
            client_metrics={
                update.client: {name: float(value) for name, value in update.metrics.items()}
                for update in updates
            },
            validation=stage_metrics["validation"],
            test=stage_metrics["test"],
        )
        return _RoundOutcome(
            state=aggregated.state,
            parameters=parameters,
            model_bytes=model_bytes,
            record=record,
            payload=record.model_dump(mode="json"),
        )

    def _update_best(self, round_number: int, validation: Mapping[str, float]) -> None:
        value = validation.get(self.best_metric)
        if value is None or not math.isfinite(float(value)):
            return
        value = float(value)
        better = (
            self._best_value is None
            or (self.best_mode == "min" and value < self._best_value)
            or (self.best_mode == "max" and value > self._best_value)
        )
        if better:
            self._best_round = round_number
            self._best_value = value

    def _write_round_artifacts(self, round_number: int, model_bytes: bytes) -> None:
        if self._artifacts is None:
            return
        self._artifacts.write_round_model(self.room_id, round_number, model_bytes)
        self._artifacts.write_rounds(self.room_id, self._round_payloads)

    def _write_terminal_artifacts(self) -> None:
        if self._artifacts is None:
            return
        if self._best_round is not None:
            self._artifacts.write_best(self.room_id, self._model_versions[self._best_round])
        self._artifacts.write_last(self.room_id, self._model_versions[self._version])
        # The status flips to ``completed`` only after this write returns, so
        # the document says what the room will be once the write lands.
        payload = self.result().model_dump(mode="json")
        payload["status"] = "completed"
        self._artifacts.write_result(self.room_id, payload)

    def _fail(self, reason: FailureReason, detail: str) -> bool:
        if self._status in {"completed", "failed"}:
            return False
        self._status = "failed"
        self._failure = FailureInfo(reason=reason, detail=detail)
        self._cancel_watchdogs()
        self._notify()
        self._write_result_safely()
        return True

    def _write_result_safely(self) -> None:
        if self._artifacts is None:
            return
        try:
            self._artifacts.write_result(self.room_id, self.result().model_dump(mode="json"))
        except Exception:
            logger.exception("room %s result.json failed", self.room_id)

    # ---- helpers ----

    def _task_response(self, client_name: str) -> TaskResponse:
        if self._status == "completed":
            return TaskCompleted(best_round=self._best_round)
        if self._status == "failed":
            failure = self._failure or FailureInfo(reason="error")
            return TaskFailed(reason=failure.reason, detail=failure.detail)
        if self._status == "waiting" or self._closing:
            return TaskWaiting()
        if self._round_deadline is not None and self._clock.now() >= self._round_deadline:
            return TaskWaiting()
        if client_name in self._uploads:
            return TaskWaiting()
        if client_name in self._permits:
            return self._train_task(client_name, new_permit=False)
        if len(self._permits) >= self.max_concurrent:
            return TaskWaiting()
        return self._train_task(client_name, new_permit=True)

    def _train_task(self, client_name: str, *, new_permit: bool) -> TaskResponse:
        try:
            context = self._strategy.client_context(
                self._state,
                FederatedClient(name=client_name),
            )
            payload = encode_context(context)
            context_payload = ContextPayload.model_validate(payload)
        except Exception as exc:
            logger.exception("room %s client context failed", self.room_id)
            self._fail("error", f"生成客户端上下文失败：{exc}")
            failure = self._failure or FailureInfo(reason="error")
            return TaskFailed(reason=failure.reason, detail=failure.detail)

        remaining = 0.0
        if self._round_deadline is not None:
            remaining = max(0.0, self._round_deadline - self._clock.now())
        if new_permit:
            self._permits[client_name] = self._round
            self._notify()
        return TaskTrain(
            round=self._round,
            model_version=self._round - 1,
            local_epochs=self.local_epochs,
            remaining_seconds=remaining,
            context=context_payload,
        )

    def _reject(
        self,
        client_name: str,
        round_number: int,
        symbol: str,
        message: str,
        details: Any = None,
    ) -> ServerError:
        self._permits.pop(client_name, None)
        rejection = UploadRejection(
            client=client_name,
            round=round_number,
            symbol=symbol,
            message=message,
            details=details,
        )
        self._rejections.append(rejection)
        # Keep operator output bounded; recent rejections are the useful ones.
        if len(self._rejections) > 50:
            self._rejections = self._rejections[-50:]
        self._notify()
        return ServerError(symbol, message, details)

    def _notify(self) -> None:
        # Replacing the event avoids lost wakeups: a waiter checks state first
        # and then waits on the event captured at that moment.
        event = self._changed
        self._changed = asyncio.Event()
        event.set()

    def _cancel_join_watchdog(self) -> None:
        task = self._join_watchdog
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _cancel_round_watchdog(self) -> None:
        task = self._round_watchdog
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _cancel_watchdogs(self) -> None:
        current = asyncio.current_task()
        for task in (self._join_watchdog, self._round_watchdog):
            if task is not None and task is not current and not task.done():
                task.cancel()


def _validation_errors(exc: Exception) -> list[dict[str, Any]]:
    if isinstance(exc, ValidationError):
        return [
            {
                "loc": [str(item) for item in error.get("loc", ())],
                "msg": error.get("msg", ""),
                "type": error.get("type", ""),
            }
            for error in exc.errors(include_url=False)
        ]
    return [{"msg": str(exc)}]
