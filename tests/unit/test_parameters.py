"""Unit tests for the safetensors parameter codec and strategy-context codec."""

from __future__ import annotations

import numpy as np
import pytest

from batteryland_server.parameters import (
    decode,
    decode_context,
    encode,
    encode_context,
    ensure_finite,
    non_finite,
)


def test_numpy_parameters_round_trip_exactly() -> None:
    parameters = {
        "w": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.linspace(-1.0, 1.0, 4, dtype=np.float32),
    }
    restored = decode(encode(parameters), prefer_torch=False)
    assert set(restored) == {"w", "b"}
    for name, value in parameters.items():
        np.testing.assert_array_equal(restored[name], value)
        assert restored[name].dtype == value.dtype


def test_zero_dimensional_parameters_keep_their_shape() -> None:
    parameters = {
        "w": np.zeros((2,), dtype=np.float32),
        "num_batches_tracked": np.array(7, dtype=np.int64),
    }
    restored = decode(encode(parameters), prefer_torch=False)
    assert restored["num_batches_tracked"].shape == ()
    assert int(restored["num_batches_tracked"]) == 7


def test_empty_and_reserved_models_are_refused() -> None:
    with pytest.raises(ValueError):
        encode({})
    with pytest.raises(ValueError):
        encode({"__batteryland_zero_dim_shapes__": np.zeros(1, dtype=np.uint8)})
    with pytest.raises(ValueError):
        decode(b"")


def test_non_finite_values_are_detected() -> None:
    parameters = {
        "good": np.array([1.0], dtype=np.float32),
        "nan": np.array([np.nan], dtype=np.float32),
        "inf": np.array([np.inf], dtype=np.float32),
    }
    assert set(non_finite(parameters)) == {"nan", "inf"}
    with pytest.raises(ValueError) as captured:
        ensure_finite(parameters)
    assert "nan" in str(captured.value)
    assert "inf" in str(captured.value)


def test_context_round_trip_preserves_nested_tensors_and_values() -> None:
    context = {
        "server_control": {
            "w": np.arange(3, dtype=np.float32),
            "b": np.zeros(1, dtype=np.float32),
        },
        "client_control": {"w": np.ones(3, dtype=np.float32)},
        "round": 2,
        "names": ["site-a", "site-b"],
        "nested": [{"value": 1.5, "tensor": np.zeros(2, dtype=np.float32)}],
    }
    payload = encode_context(context)
    assert set(payload) == {"tensors", "values"}
    assert payload["tensors"]
    restored = decode_context(payload)
    np.testing.assert_array_equal(restored["server_control"]["w"], context["server_control"]["w"])
    np.testing.assert_array_equal(restored["client_control"]["w"], context["client_control"]["w"])
    np.testing.assert_array_equal(restored["nested"][0]["tensor"], context["nested"][0]["tensor"])
    assert restored["round"] == 2
    assert restored["names"] == ["site-a", "site-b"]


def test_empty_context_and_unknown_fields() -> None:
    assert encode_context({}) == {"tensors": "", "values": {}}
    assert decode_context({"tensors": "", "values": {}}) == {}
    with pytest.raises(ValueError):
        decode_context({"tensors": "", "values": {}, "extra": 1})
