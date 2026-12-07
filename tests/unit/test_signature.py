"""Unit tests for model signatures and their differences."""

from __future__ import annotations

import numpy as np

from batteryland_server.signature import (
    canonical_json,
    differences,
    fingerprint,
    matches,
    signature,
)

REFERENCE = {
    "w": {"shape": [2, 3], "dtype": "float32"},
    "b": {"shape": [3], "dtype": "float32"},
}


def test_signature_uses_framework_neutral_dtype_names() -> None:
    result = signature(
        {
            "w": np.zeros((2, 3), dtype=np.float32),
            "b": np.zeros(3, dtype=np.float32),
        }
    )
    assert result == REFERENCE
    assert matches(REFERENCE, result)


def test_equal_signatures_have_no_differences() -> None:
    assert differences(REFERENCE, dict(REFERENCE)) == []
    assert matches(REFERENCE, dict(REFERENCE))


def test_missing_extra_shape_and_dtype_are_reported_in_chinese() -> None:
    candidate = {
        "w": {"shape": [2], "dtype": "float64"},
        "c": {"shape": [1], "dtype": "float32"},
    }
    messages = differences(REFERENCE, candidate)
    text = " ".join(messages)
    assert any("缺少参数" in message and "b" in message for message in messages)
    assert any("多出参数" in message and "c" in message for message in messages)
    assert "形状不一致" in text
    assert "数据类型不一致" in text
    assert not matches(REFERENCE, candidate)


def test_fingerprint_is_stable_and_order_independent() -> None:
    reordered = {"b": REFERENCE["b"], "w": REFERENCE["w"]}
    assert fingerprint(REFERENCE) == fingerprint(reordered)
    assert fingerprint(REFERENCE) != fingerprint({"w": REFERENCE["w"]})
    assert canonical_json(reordered) == canonical_json(REFERENCE)


def test_empty_or_anonymous_parameters_are_refused() -> None:
    for parameters in ({}, {"": np.zeros(1)}):
        try:
            signature(parameters)
        except ValueError as exc:
            assert "参数" in str(exc)
        else:
            raise AssertionError("invalid parameters should not produce a signature")
