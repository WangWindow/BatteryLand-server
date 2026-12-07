"""The authoritative federated wire protocol.

This project owns the protocol.  The client repository mirrors the
client-facing subset in ``batteryland_federated.protocol`` until this project
publishes a protocol package; until then, changes here must be made there too.

Success and failure both use the platform's envelope shape::

    {"code": 0, "message": "ok", "data": ...}
    {"code": <int>, "message": <Chinese>, "data": {"error": <symbol>,
     "details": ...}}

Every request and response model forbids unknown fields and non-finite numbers.
Error symbols are stable and listed in :data:`ERRORS`; the numeric ``code`` is
this project's own, not the platform's.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# symbol -> (project code, HTTP status, default Chinese message)
ERRORS: dict[str, tuple[int, int, str]] = {
    "invalid_input": (2001, 422, "请求参数无效"),
    "not_found": (2002, 404, "资源不存在"),
    "unauthorized": (2003, 401, "认证失败"),
    "conflict": (2004, 409, "请求与房间当前状态冲突"),
    "model_mismatch": (2005, 409, "客户端模型与服务端参考模型不一致"),
    "invalid_update": (2006, 422, "客户端更新无效"),
    "internal": (2007, 500, "服务端内部错误"),
}

type FailureReason = Literal["join_timeout", "too_few_updates", "aborted", "error"]
type RoomStatus = Literal["waiting", "training", "completed", "failed"]


class StrictModel(BaseModel):
    """Base class for every request and response model in this project."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Envelope[T](BaseModel):
    """The success envelope."""

    code: Literal[0] = 0
    message: str = "ok"
    data: T


class ErrorData(StrictModel):
    error: str
    details: Any = None


class ErrorEnvelope(StrictModel):
    code: int
    message: str
    data: ErrorData


class SignatureValue(StrictModel):
    """The shape and dtype of one model parameter."""

    shape: list[Annotated[int, Field(ge=0)]]
    dtype: str = Field(min_length=1, max_length=64)


def _clean_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise ValueError("客户端名称不能为空")
    if len(name) > 128:
        raise ValueError("客户端名称不能超过 128 个字符")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise ValueError("客户端名称不能包含控制字符")
    return name


# ---- client-facing models (mirrored by the client repository) ----


class JoinRequest(StrictModel):
    """A client asking for a room slot."""

    join_secret: str = Field(min_length=1, max_length=512)
    client_name: str
    signature: dict[str, SignatureValue] = Field(min_length=1)

    @field_validator("client_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _clean_name(value)


class StrategyWire(StrictModel):
    """A strategy name and its JSON parameters."""

    name: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class JoinResponse(StrictModel):
    """Everything a client needs to run its half of the strategy."""

    client_id: str
    client_token: str
    rounds: int
    local_epochs: int
    strategy: StrategyWire
    poll_seconds: float


class ContextPayload(StrictModel):
    """A strategy context split into binary tensors and JSON values."""

    tensors: str = ""
    values: dict[str, Any] = Field(default_factory=dict)


class TaskWaiting(StrictModel):
    """No permit or new round yet; poll again."""

    status: Literal["waiting"] = "waiting"


class TaskTrain(StrictModel):
    """A permit to train one round."""

    status: Literal["train"] = "train"
    round: int
    model_version: int
    local_epochs: int
    remaining_seconds: float
    context: ContextPayload


class TaskCompleted(StrictModel):
    """The room finished every round."""

    status: Literal["completed"] = "completed"
    best_round: int | None = None


class TaskFailed(StrictModel):
    """The room stopped before finishing."""

    status: Literal["failed"] = "failed"
    reason: FailureReason
    detail: str = ""


type TaskResponse = Annotated[
    TaskWaiting | TaskTrain | TaskCompleted | TaskFailed,
    Field(discriminator="status"),
]


class UpdateMeta(StrictModel):
    """The JSON part of a client's upload; weights travel in the file part."""

    samples: int = Field(gt=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    context: ContextPayload = Field(default_factory=ContextPayload)


class UpdateResponse(StrictModel):
    accepted: bool = True
    round: int


# ---- operator models ----


class RoomSpec(StrictModel):
    """The operator-provided description of one room.

    ``min_updates`` and ``max_concurrent`` default to every expected client.
    ``evaluation`` is opaque to the room: it is handed to the configured
    evaluator factory when the room is created.
    """

    name: str = ""
    rounds: int = Field(ge=1)
    local_epochs: int = Field(ge=1)
    expected_clients: int = Field(ge=1)
    min_updates: int | None = Field(default=None, gt=0)
    max_concurrent: int | None = Field(default=None, gt=0)
    join_timeout_seconds: float = Field(default=120.0, gt=0)
    round_timeout_seconds: float = Field(default=300.0, gt=0)
    poll_seconds: float = Field(default=1.0, gt=0)
    strategy: StrategyWire
    evaluation: dict[str, Any] = Field(default_factory=dict)
    best_metric: str = Field(default="loss", min_length=1, max_length=128)
    best_mode: Literal["min", "max"] = "min"


class RoomCreatedResponse(StrictModel):
    """The only response that ever carries the join secret."""

    room_id: str
    join_secret: str
    status: RoomStatus
    rounds: int
    expected_clients: int


class JoinedClient(StrictModel):
    """A client that joined the room.  Tokens are never exposed."""

    client_id: str
    name: str


class UploadRejection(StrictModel):
    """One refused upload, kept so an operator can see retries."""

    client: str
    round: int
    symbol: str
    message: str
    details: Any = None


class FailureInfo(StrictModel):
    """Why a failed room stopped."""

    reason: FailureReason
    detail: str = ""


class RoomProgress(StrictModel):
    """The operator's view of a room at one moment."""

    room_id: str
    name: str
    status: RoomStatus
    round: int
    rounds: int
    expected_clients: int
    min_updates: int
    max_concurrent: int
    joined: list[JoinedClient]
    uploads: int
    permits: int
    rejections: list[UploadRejection]
    best_round: int | None = None
    failure: FailureInfo | None = None
    join_seconds_remaining: float | None = None
    round_seconds_remaining: float | None = None


class RoundResult(StrictModel):
    """One finished round: who uploaded what and how the model scored."""

    round: int
    clients: list[str]
    samples: int
    client_metrics: dict[str, dict[str, float]]
    validation: dict[str, float]
    test: dict[str, float]


class RoomResult(StrictModel):
    """The room's result, available while running and after it stops."""

    room_id: str
    name: str
    status: RoomStatus
    strategy: str
    rounds: int
    completed_rounds: int
    best_round: int | None
    failure: FailureInfo | None
    round_results: list[RoundResult]


class RoomSummary(StrictModel):
    """A compact entry for the operator's room list."""

    room_id: str
    name: str
    status: RoomStatus
    round: int
    rounds: int
    expected_clients: int
    joined: int
    best_round: int | None = None
    failure: FailureInfo | None = None
