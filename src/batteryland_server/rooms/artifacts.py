"""Atomic artefact writes below one configured root.

A room may only write below its own directory; every destination path is
resolved and checked against the root before the write.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class ArtifactStore:
    """Writes room artefacts atomically below one configured root.

    A room may only write below its own directory; the destination path is
    resolved and checked against the root before every write.
    """

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()

    def _write(self, relative: str, data: bytes) -> None:
        destination = (self.root / relative).resolve()
        try:
            destination.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"拒绝写入配置根目录之外的路径：{relative}") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=destination.parent,
            prefix=destination.name + ".",
            suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def write_round_model(self, room_id: str, round_number: int, data: bytes) -> None:
        """Write one aggregated round model."""
        self._write(
            f"{room_id}/rounds/round-{round_number:04d}/model.safetensors",
            data,
        )

    def write_rounds(self, room_id: str, payloads: list[dict[str, Any]]) -> None:
        """Rewrite ``rounds.jsonl`` with every finished round."""
        lines = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in payloads)
        self._write(f"{room_id}/rounds.jsonl", lines.encode("utf-8"))

    def write_best(self, room_id: str, data: bytes) -> None:
        """Write the best round's model."""
        self._write(f"{room_id}/best/model.safetensors", data)

    def write_last(self, room_id: str, data: bytes) -> None:
        """Write the last aggregated model."""
        self._write(f"{room_id}/last/model.safetensors", data)

    def write_result(self, room_id: str, payload: Mapping[str, Any]) -> None:
        """Write the room's result document."""
        data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        self._write(f"{room_id}/result.json", data)
