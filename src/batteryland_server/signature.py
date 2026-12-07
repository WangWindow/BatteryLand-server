"""Model signatures and their canonical fingerprint.

A signature is ``{name: {"shape": [...], "dtype": "float32"}}`` derived by duck
typing, so it works for NumPy arrays and torch tensors without importing torch.
A room derives its reference signature from the initial model at creation; a
client may only join when its reported signature equals that reference.
Comparing signatures before any data moves catches a wrong model, a different
framework dtype, and a missing or extra parameter with a readable explanation.

The client repository keeps a mirror of this module; the two must stay
mathematically identical.
"""

from __future__ import annotations

import hashlib
import json

from batteryland_server.contract import Parameters, Record

# Prefix torch adds to a dtype when it renders it as text.  Signatures store the
# framework-neutral name so a NumPy array and a torch tensor of the same kind
# compare equal.
_TORCH_PREFIX = "torch."


def _shape(value: object, name: str) -> list[int]:
    shape = getattr(value, "shape", None)
    if shape is None:
        raise ValueError(f"参数 {name!r} 没有形状，无法生成模型签名")
    try:
        return [int(dimension) for dimension in shape]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 {name!r} 的形状不是整数序列") from exc


def _dtype(value: object, name: str) -> str:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        raise ValueError(f"参数 {name!r} 没有数据类型，无法生成模型签名")
    name_attribute = getattr(dtype, "name", None)
    text = name_attribute if isinstance(name_attribute, str) else str(dtype)
    text = text.removeprefix(_TORCH_PREFIX)
    if not text:
        raise ValueError(f"参数 {name!r} 的数据类型为空")
    return text


def signature(parameters: Parameters) -> Record:
    """Return the signature of a parameter mapping.

    Raises:
        ValueError: A value has no shape or dtype, or the mapping is empty.
    """
    if not parameters:
        raise ValueError("模型没有参数，无法生成签名")
    result: Record = {}
    for name, value in parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("模型参数名必须是非空字符串")
        result[name] = {"shape": _shape(value, name), "dtype": _dtype(value, name)}
    return result


def canonical_json(value: object) -> str:
    """Encode a signature deterministically for hashing."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(model_signature: Record) -> str:
    """Return the SHA-256 of the canonical signature JSON."""
    return hashlib.sha256(canonical_json(model_signature).encode("utf-8")).hexdigest()


def _shape_text(shape: object) -> str:
    if not isinstance(shape, list):
        return repr(shape)
    return "[" + ", ".join(str(item) for item in shape) + "]"


def differences(reference: Record, candidate: Record) -> list[str]:
    """Return readable Chinese differences between two signatures.

    The list is empty when the signatures are equal.  It names missing and extra
    parameters first, then every shape or dtype difference.
    """
    messages: list[str] = []
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    if missing:
        messages.append("缺少参数：" + "、".join(missing))
    if extra:
        messages.append("多出参数：" + "、".join(extra))
    for name in sorted(set(reference) & set(candidate)):
        expected = reference[name]
        actual = candidate[name]
        if not isinstance(expected, dict) or not isinstance(actual, dict):
            messages.append(f"参数 {name!r} 的签名格式无效")
            continue
        if expected.get("shape") != actual.get("shape"):
            messages.append(
                f"参数 {name!r} 的形状不一致：期望 {_shape_text(expected.get('shape'))}，"
                f"实际 {_shape_text(actual.get('shape'))}"
            )
        if expected.get("dtype") != actual.get("dtype"):
            messages.append(
                f"参数 {name!r} 的数据类型不一致：期望 {expected.get('dtype')}，"
                f"实际 {actual.get('dtype')}"
            )
    return messages


def matches(reference: Record, candidate: Record) -> bool:
    """Whether two signatures describe the same parameters."""
    return not differences(reference, candidate)
