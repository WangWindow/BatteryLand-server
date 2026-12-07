"""Parameter codec, finiteness checks and wire encoding for strategy context.

Weights and strategy tensors travel as safetensors.  In a training environment
everything is encoded and decoded as torch tensors; a plain server without torch
uses NumPy arrays.  Strategy arithmetic duck-types both, so the same algorithm
implementation works on either backend.  Torch bfloat16 parameters are supported
by the torch codec; the NumPy path cannot represent that dtype and rejects it
with a clear message.
"""

from __future__ import annotations

import base64
import binascii
import importlib
import json
from typing import Any

import numpy as np

from batteryland_server.contract import Parameters, Record

_CONTEXT_VALUES = "values"
_CONTEXT_TENSORS = "tensors"
_CONTEXT_TENSOR_MARKER = "tensor"

# Safetensors widens a zero-dimensional array to shape (1,).  A model buffer
# such as BatchNorm's ``num_batches_tracked`` is zero-dimensional, so the codec
# stores the original scalar names in one reserved uint8 tensor and restores
# their shape on decode.  The name is reserved for this purpose.
_ZERO_DIM_KEY = "__batteryland_zero_dim_shapes__"


def _torch() -> Any | None:
    """Return the torch module when installed, without a static dependency."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _zero_dim_names(parameters: Parameters) -> list[str]:
    return [
        name
        for name, value in parameters.items()
        if getattr(value, "shape", None) is not None and tuple(value.shape) == ()
    ]


def _encode_numpy(parameters: Parameters, zero_dim: list[str]) -> bytes:
    from safetensors.numpy import save

    arrays: dict[str, np.ndarray] = {}
    for name, value in parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("参数名必须是非空字符串")
        arrays[name] = np.ascontiguousarray(np.asarray(value))
    if zero_dim:
        payload = json.dumps(zero_dim, ensure_ascii=False).encode("utf-8")
        arrays[_ZERO_DIM_KEY] = np.frombuffer(payload, dtype=np.uint8)
    return save(arrays)


def _encode_torch(parameters: Parameters, torch: Any, zero_dim: list[str]) -> bytes:
    from safetensors.torch import save

    tensors: dict[str, Any] = {}
    for name, value in parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("参数名必须是非空字符串")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu()
            # Safetensors refuses tensors that share storage; context entries may
            # legitimately alias, so give every encoded tensor its own buffer.
            tensors[name] = tensor.contiguous().clone()
        else:
            tensors[name] = torch.from_numpy(np.ascontiguousarray(np.asarray(value))).clone()
    if zero_dim:
        payload = json.dumps(zero_dim, ensure_ascii=False).encode("utf-8")
        tensors[_ZERO_DIM_KEY] = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    return save(tensors)


def encode(parameters: Parameters) -> bytes:
    """Encode a parameter mapping as safetensors bytes.

    Torch is used when it is installed; otherwise NumPy.  The mapping must not be
    empty so an empty file can never be mistaken for a valid model.
    """
    if not parameters:
        raise ValueError("参数映射为空，无法编码")
    if _ZERO_DIM_KEY in parameters:
        raise ValueError(f"参数名 {_ZERO_DIM_KEY!r} 为编解码器保留名称")
    zero_dim = _zero_dim_names(parameters)
    torch = _torch()
    if torch is not None:
        return _encode_torch(parameters, torch, zero_dim)
    return _encode_numpy(parameters, zero_dim)


def decode(data: bytes, *, prefer_torch: bool = True) -> dict[str, Any]:
    """Decode safetensors bytes into a parameter mapping.

    Args:
        data: Safetensors payload.
        prefer_torch: Use the torch codec when torch is installed.  Tests can
            request the NumPy path explicitly to exercise a plain server.

    Raises:
        ValueError: The payload is empty, malformed, or contains no parameter.
    """
    if not data:
        raise ValueError("模型文件为空")
    torch = _torch() if prefer_torch else None
    try:
        if torch is not None:
            from safetensors.torch import load

            parameters = load(data)
        else:
            from safetensors.numpy import load

            parameters = load(data)
    except Exception as exc:  # safetensors raises its own Rust exception type.
        raise ValueError(f"模型文件不是有效的 safetensors：{exc}") from exc
    zero_marker = parameters.pop(_ZERO_DIM_KEY, None)
    if zero_marker is not None:
        try:
            if torch is not None and isinstance(zero_marker, torch.Tensor):
                raw = bytes(zero_marker.to(torch.uint8).tolist())
            else:
                raw = np.asarray(zero_marker, dtype=np.uint8).tobytes()
            zero_dim = json.loads(raw.decode("utf-8"))
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            raise ValueError(f"模型文件包含无效的零维参数信息：{exc}") from exc
        if not isinstance(zero_dim, list) or any(not isinstance(item, str) for item in zero_dim):
            raise ValueError("模型文件包含无效的零维参数信息")
        for name in zero_dim:
            if name not in parameters:
                raise ValueError(f"零维参数 {name!r} 不在模型文件中")
            parameters[name] = parameters[name].reshape(())
    if not parameters:
        raise ValueError("模型文件不包含任何参数")
    return dict(parameters)


def non_finite(parameters: Parameters) -> tuple[str, ...]:
    """Return the names of parameters that contain NaN or infinity."""
    torch = _torch()
    offenders: list[str] = []
    for name, value in parameters.items():
        if torch is not None and isinstance(value, torch.Tensor):
            finite = bool(torch.isfinite(value).all())
        else:
            finite = bool(np.isfinite(np.asarray(value)).all())
        if not finite:
            offenders.append(name)
    return tuple(offenders)


def ensure_finite(parameters: Parameters) -> None:
    """Raise ``ValueError`` naming every non-finite parameter."""
    offenders = non_finite(parameters)
    if offenders:
        raise ValueError("参数包含非有限值：" + "、".join(offenders))


def _json_value(value: Any, name: str) -> Any:
    """Validate that a context value is JSON-encodable and finite."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"策略上下文 {name!r} 不是可序列化的 JSON：{exc}") from exc
    return value


def _collect_context(
    value: Any,
    path: str,
    tensors: dict[str, Any],
) -> Any:
    """Replace every array leaf with a marker and collect the array by name."""
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None:
        name = f"t{len(tensors)}"
        tensors[name] = value
        return {_CONTEXT_TENSOR_MARKER: name}
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"策略上下文 {path} 的键必须是非空字符串")
            result[key] = _collect_context(item, f"{path}.{key}", tensors)
        return result
    if isinstance(value, (list, tuple)):
        return [
            _collect_context(item, f"{path}[{index}]", tensors) for index, item in enumerate(value)
        ]
    return _json_value(value, path)


def _restore_context(value: Any, tensors: dict[str, Any], path: str) -> Any:
    """Invert :func:`_collect_context`."""
    if isinstance(value, dict):
        if set(value) == {_CONTEXT_TENSOR_MARKER}:
            name = value[_CONTEXT_TENSOR_MARKER]
            if not isinstance(name, str) or name not in tensors:
                raise ValueError(f"策略上下文 {path} 引用了不存在的张量")
            return tensors[name]
        return {
            str(key): _restore_context(item, tensors, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _restore_context(item, tensors, f"{path}[{index}]") for index, item in enumerate(value)
        ]
    return value


def encode_context(context: Parameters) -> Record:
    """Split a nested strategy context into a safetensors blob and JSON tree.

    The result has the shape ``{"tensors": "<base64>", "values": {...}}``.  Each
    array leaf becomes ``{"tensor": "<name>"}`` in the JSON tree and an entry in
    the binary blob; this keeps SCAFFOLD's nested control-variate mappings out
    of JSON number lists.  The context is embedded in task and update JSON
    documents.
    """
    tensors: dict[str, Any] = {}
    values = _collect_context(dict(context), "context", tensors)
    payload = base64.b64encode(encode(tensors)).decode("ascii") if tensors else ""
    return {_CONTEXT_TENSORS: payload, _CONTEXT_VALUES: values}


def decode_context(record: Record) -> dict[str, Any]:
    """Rebuild a strategy context from :func:`encode_context` output."""
    if not isinstance(record, dict):
        raise ValueError("策略上下文必须是对象")
    unknown = set(record) - {_CONTEXT_TENSORS, _CONTEXT_VALUES}
    if unknown:
        raise ValueError("策略上下文包含未知字段：" + "、".join(sorted(unknown)))
    raw_values = record.get(_CONTEXT_VALUES, {})
    if not isinstance(raw_values, dict):
        raise ValueError("策略上下文的 values 必须是对象")
    payload = record.get(_CONTEXT_TENSORS, "")
    if not isinstance(payload, str):
        raise ValueError("策略上下文的 tensors 必须是 base64 字符串")
    tensors: dict[str, Any] = {}
    if payload:
        try:
            data = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("策略上下文的 tensors 不是有效的 base64") from exc
        tensors = decode(data)
    restored = _restore_context(raw_values, tensors, "context")
    if not isinstance(restored, dict):
        raise ValueError("策略上下文必须是对象")
    return restored
