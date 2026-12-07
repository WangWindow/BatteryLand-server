"""The FastAPI application: client wire endpoints and operator controls.

Client paths mirror exactly what the client library calls.  Operator paths are
grouped under ``/api/v1/operator`` and require an operator bearer token.  Every
JSON response uses the platform envelope; weights endpoints return raw
safetensors bytes.  Unknown routes and request validation errors are mapped to
the documented error symbols instead of FastAPI's default body.
"""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from batteryland_server.protocol import (
    ERRORS,
    Envelope,
    JoinRequest,
    RoomSpec,
)
from batteryland_server.rooms.manager import RoomManager, ServerSettings
from batteryland_server.rooms.room import ServerError

logger = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    """Convert a pydantic model or list of them into JSON-ready values."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _ok(data: Any, status: int = 200) -> JSONResponse:
    payload = Envelope[Any](data=_jsonable(data)).model_dump(mode="json")
    return JSONResponse(payload, status_code=status)


def _error(symbol: str, message: str | None = None, details: Any = None) -> JSONResponse:
    code, status, default_message = ERRORS.get(symbol, ERRORS["internal"])
    body = {
        "code": code,
        "message": message or default_message,
        "data": {"error": symbol, "details": _jsonable(details)},
    }
    return JSONResponse(body, status_code=status)


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.casefold() != "bearer":
        return None
    token = token.strip()
    return token or None


def create_app(settings: ServerSettings) -> FastAPI:
    """Build the application around one :class:`ServerSettings`."""
    manager = RoomManager(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await manager.aclose()

    app = FastAPI(
        title="BatteryLand federated server",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.manager = manager

    def require_operator(request: Request) -> None:
        token = _bearer(request)
        if token is None or not hmac.compare_digest(token, settings.operator_token):
            raise ServerError("unauthorized", "操作员令牌无效")

    def require_client(request: Request, room_id: str) -> str:
        room = manager.get(room_id)
        return room.authenticate(_bearer(request))

    # ---- client endpoints ----

    @app.post("/api/v1/rooms/{room_id}/join", status_code=201)
    async def join_room(room_id: str, request: JoinRequest) -> JSONResponse:
        room = manager.get(room_id)
        response = await room.join(request)
        return _ok(response, 201)

    @app.get("/api/v1/rooms/{room_id}/task")
    async def request_task(
        room_id: str,
        request: Request,
        wait_seconds: float = Query(default=0.0, ge=0),
    ) -> JSONResponse:
        client_name = require_client(request, room_id)
        room = manager.get(room_id)
        wait = max(0.0, min(wait_seconds, settings.max_poll_seconds))
        return _ok(await room.task(client_name, wait))

    @app.get("/api/v1/rooms/{room_id}/model")
    async def download_model(
        room_id: str,
        request: Request,
        version: int = Query(ge=0),
    ) -> Response:
        require_client(request, room_id)
        room = manager.get(room_id)
        return Response(
            content=room.model_bytes(version),
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{room_id}-{version}.safetensors"'
            },
        )

    @app.put("/api/v1/rooms/{room_id}/rounds/{round}/update")
    async def upload_update(
        room_id: str,
        round: int,
        request: Request,
        weights: Annotated[UploadFile, File()],
        meta: Annotated[str, Form()],
    ) -> JSONResponse:
        client_name = require_client(request, room_id)
        room = manager.get(room_id)
        data = await weights.read()
        response = room.upload(client_name, round, data, meta)
        return _ok(response)

    # ---- operator endpoints ----

    @app.post(
        "/api/v1/operator/rooms",
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    async def create_room(
        spec: Annotated[str, Form()],
        model: Annotated[UploadFile, File()],
    ) -> JSONResponse:
        try:
            raw = json.loads(spec)
            if not isinstance(raw, dict):
                raise ValueError("spec 必须是 JSON 对象")
            room_spec = RoomSpec.model_validate(raw)
        except (ValueError, ValidationError) as exc:
            raise ServerError(
                "invalid_input",
                "房间配置无效",
                {"errors": _validation_errors(exc)},
            ) from exc
        model_bytes = await model.read()
        created = await manager.create_room(room_spec, model_bytes)
        return _ok(created, 201)

    @app.get(
        "/api/v1/operator/rooms",
        dependencies=[Depends(require_operator)],
    )
    async def list_rooms() -> JSONResponse:
        return _ok(manager.list_rooms())

    @app.get(
        "/api/v1/operator/rooms/{room_id}",
        dependencies=[Depends(require_operator)],
    )
    async def room_progress(room_id: str) -> JSONResponse:
        return _ok(manager.get(room_id).progress())

    @app.get(
        "/api/v1/operator/rooms/{room_id}/result",
        dependencies=[Depends(require_operator)],
    )
    async def room_result(room_id: str) -> JSONResponse:
        return _ok(manager.get(room_id).result())

    @app.get(
        "/api/v1/operator/rooms/{room_id}/weights/best",
        dependencies=[Depends(require_operator)],
    )
    async def best_weights(room_id: str) -> Response:
        room = manager.get(room_id)
        return _weights_response(room.best_model_bytes(), room_id, "best")

    @app.get(
        "/api/v1/operator/rooms/{room_id}/weights/last",
        dependencies=[Depends(require_operator)],
    )
    async def last_weights(room_id: str) -> Response:
        room = manager.get(room_id)
        return _weights_response(room.last_model_bytes(), room_id, "last")

    @app.post(
        "/api/v1/operator/rooms/{room_id}/abort",
        dependencies=[Depends(require_operator)],
    )
    async def abort_room(room_id: str) -> JSONResponse:
        return _ok(manager.get(room_id).abort())

    # ---- error mapping ----

    @app.exception_handler(ServerError)
    async def server_error_handler(_request: Request, exc: ServerError) -> JSONResponse:
        return _error(exc.symbol, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        details = {
            "errors": [
                {
                    "loc": [str(item) for item in error.get("loc", ())],
                    "msg": error.get("msg", ""),
                    "type": error.get("type", ""),
                }
                for error in exc.errors()
            ]
        }
        return _error("invalid_input", "请求参数无效", details)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        if exc.status_code >= 500:
            symbol = "internal"
        else:
            symbol = {
                400: "invalid_input",
                401: "unauthorized",
                403: "unauthorized",
                404: "not_found",
                409: "conflict",
                422: "invalid_input",
            }.get(exc.status_code, "not_found")
        detail = exc.detail if isinstance(exc.detail, str) else None
        return _error(symbol, detail)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled server error", exc_info=exc)
        return _error("internal", "服务端内部错误")

    return app


def _weights_response(data: bytes, room_id: str, kind: str) -> Response:
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{room_id}-{kind}.safetensors"'},
    )


def _validation_errors(exc: Exception) -> list[dict[str, Any]]:
    if isinstance(exc, ValidationError):
        return [
            {
                "loc": [str(item) for item in error.get("loc", ())],
                "msg": error.get("msg", ""),
                "type": error.get("type", ""),
            }
            for error in exc.errors()
        ]
    return [{"msg": str(exc)}]


__all__ = ["create_app"]
