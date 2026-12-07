"""The ``batteryland-server`` console entry point.

Run uvicorn with the application built from command-line options and their
environment fallbacks.  When no operator token is supplied, one is generated and
printed exactly once; later operator requests must present it as a bearer token.

TLS can terminate in front of this process or here: pass ``--ssl-certfile`` and
``--ssl-keyfile`` to hand the certificate options to uvicorn.
"""

from __future__ import annotations

import argparse
import importlib
import os
import secrets
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from batteryland_server.rooms.evaluation import EvaluatorFactory, null_evaluator_factory
from batteryland_server.rooms.manager import ServerSettings
from batteryland_server.server.app import create_app

DEFAULT_HOST = "127.0.0.1"
# 8317 is this project's documented development port; it deliberately avoids
# BatteryLand's 8000/5173 and the common 8080.
DEFAULT_PORT = 8317
DEFAULT_ARTIFACT_ROOT = "var/rooms"
DEFAULT_MAX_POLL_SECONDS = 30.0


def load_evaluator_factory(specification: str) -> EvaluatorFactory:
    """Resolve ``module:factory`` into an evaluator factory.

    Args:
        specification: Importable module and factory attribute joined by ``:``.

    Raises:
        ValueError: The specification is not ``module:factory``, the module
            cannot be imported, or the attribute is not callable.
    """
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError("评估器必须是 module:factory 形式")
    try:
        module = importlib.import_module(module_name.strip())
    except ImportError as exc:
        raise ValueError(f"无法导入评估器模块 {module_name!r}：{exc}") from exc
    factory = getattr(module, attribute.strip(), None)
    if not callable(factory):
        raise ValueError(f"评估器模块 {module_name!r} 没有可调用的 {attribute!r}")
    return factory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="batteryland-server",
        description="BatteryLand federated learning coordination server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("BATTERYLAND_SERVER_HOST", DEFAULT_HOST),
        help=f"bind address (env BATTERYLAND_SERVER_HOST, default {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("BATTERYLAND_SERVER_PORT", str(DEFAULT_PORT))),
        help=f"bind port (env BATTERYLAND_SERVER_PORT, default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--operator-token",
        default=os.environ.get("BATTERYLAND_SERVER_OPERATOR_TOKEN"),
        help="operator bearer token (env BATTERYLAND_SERVER_OPERATOR_TOKEN)",
    )
    parser.add_argument(
        "--artifact-root",
        default=os.environ.get("BATTERYLAND_SERVER_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT),
        help=(
            "directory below which rooms write artefacts "
            f"(env BATTERYLAND_SERVER_ARTIFACT_ROOT, default {DEFAULT_ARTIFACT_ROOT})"
        ),
    )
    parser.add_argument(
        "--evaluator",
        default=os.environ.get("BATTERYLAND_SERVER_EVALUATOR", ""),
        help=(
            "evaluator factory as module:factory; the factory receives a room's "
            "evaluation spec and returns an object with evaluate(parameters, stage)"
        ),
    )
    parser.add_argument(
        "--max-poll-seconds",
        type=float,
        default=float(
            os.environ.get("BATTERYLAND_SERVER_MAX_POLL_SECONDS", str(DEFAULT_MAX_POLL_SECONDS))
        ),
        help="cap for a client's task long poll (env BATTERYLAND_SERVER_MAX_POLL_SECONDS)",
    )
    parser.add_argument(
        "--ssl-certfile",
        default=os.environ.get("BATTERYLAND_SERVER_SSL_CERTFILE"),
        help="TLS certificate file passed to uvicorn (env BATTERYLAND_SERVER_SSL_CERTFILE)",
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=os.environ.get("BATTERYLAND_SERVER_SSL_KEYFILE"),
        help="TLS private key file passed to uvicorn (env BATTERYLAND_SERVER_SSL_KEYFILE)",
    )
    return parser


def _settings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> ServerSettings:
    if args.port <= 0 or args.port > 65535:
        parser.error("--port 必须在 1 到 65535 之间")
    if args.max_poll_seconds < 0:
        parser.error("--max-poll-seconds 不能为负数")
    factory: EvaluatorFactory = null_evaluator_factory
    if args.evaluator:
        try:
            factory = load_evaluator_factory(args.evaluator)
        except ValueError as exc:
            parser.error(str(exc))
    operator_token = args.operator_token
    if not operator_token:
        operator_token = secrets.token_urlsafe(32)
        print(f"operator token: {operator_token}", flush=True)
    artifact_root = Path(args.artifact_root) if args.artifact_root else None
    return ServerSettings(
        operator_token=operator_token,
        artifact_root=artifact_root,
        max_poll_seconds=args.max_poll_seconds,
        evaluator_factory=factory,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and serve until interrupted."""
    parser = _parser()
    args = parser.parse_args(argv)
    settings = _settings(args, parser)
    app = create_app(settings)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        log_level="info",
    )


if __name__ == "__main__":
    sys.exit(main())
