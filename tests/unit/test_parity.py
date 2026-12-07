"""Parity between this server's strategy halves and the client repository's.

The test runs only when ``BATTERYLAND_CLIENT_SRC`` points at the client
repository's ``src`` directory.  It feeds identical random NumPy tensors to both
implementations for all four algorithms and compares parameters, strategy state
and per-client contexts exactly.

The client repository must not be installed; this test only imports it from the
given source directory.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

CLIENT_SRC = os.environ.get("BATTERYLAND_CLIENT_SRC", "")

pytestmark = pytest.mark.skipif(
    not CLIENT_SRC,
    reason="set BATTERYLAND_CLIENT_SRC to the client repository's src directory",
)

ALGORITHMS = (
    ("fedavg", {}),
    ("fedprox", {"mu": 0.2}),
    ("fedopt", {"server_optimizer": "yogi", "server_lr": 0.05, "server_tau": 0.02}),
    ("scaffold", {"scaffold_server_lr": 0.7}),
)


def _client_modules() -> tuple[Any, Any, Any, Any]:
    source = Path(CLIENT_SRC).resolve()
    assert (source / "batteryland_federated").is_dir(), "BATTERYLAND_CLIENT_SRC is not src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    contract = importlib.import_module("batteryland_federated.contract")
    registry = importlib.import_module("batteryland_federated.strategies.registry")
    return contract.ClientUpdate, contract.FederatedClient, registry.create_strategy, source


def _assert_equal(left: Any, right: Any, path: str = "value") -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        assert set(left) == set(right), f"{path}: keys differ"
        for key in left:
            _assert_equal(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert len(left) == len(right), f"{path}: lengths differ"
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            _assert_equal(left_item, right_item, f"{path}[{index}]")
        return
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    assert left_array.dtype == right_array.dtype, f"{path}: dtypes differ"
    np.testing.assert_array_equal(left_array, right_array, err_msg=f"{path}: values differ")


def _values(rng: np.random.Generator, scale: float = 1.0) -> dict[str, np.ndarray]:
    return {
        "w": (rng.standard_normal((3, 2)) * scale).astype(np.float32),
        "b": (rng.standard_normal((2,)) * scale).astype(np.float32),
        "step": np.array([7], dtype=np.int64),
    }


@pytest.mark.parametrize(("name", "parameters"), ALGORITHMS)
def test_server_half_matches_client_repository(name: str, parameters: dict[str, Any]) -> None:
    ClientUpdate, ClientFederatedClient, client_create, _source = _client_modules()
    from batteryland_server.contract import ClientUpdate as ServerUpdate
    from batteryland_server.contract import FederatedClient as ServerClient
    from batteryland_server.strategies.registry import create_strategy as server_create

    reference_server, _client_half = client_create(name, parameters)
    server = server_create(name, parameters)

    rng = np.random.default_rng(20261208)
    initial = _values(rng)
    client_names = ["site-a", "site-b", "site-c"]
    client_clients = [ClientFederatedClient(client) for client in client_names]
    server_clients = [ServerClient(client) for client in client_names]

    config = {"round": 1, "rounds": 2}
    client_state = reference_server.initialize(initial, client_clients, config)
    server_state = server.initialize(initial, server_clients, config)
    _assert_equal(client_state, server_state, "initial state")

    for round_number in (1, 2):
        for index, client in enumerate(client_names):
            client_context = reference_server.client_context(client_state, client_clients[index])
            server_context = server.client_context(server_state, server_clients[index])
            _assert_equal(client_context, server_context, f"round {round_number} {client} context")

        client_updates = []
        server_updates = []
        for index, client in enumerate(client_names):
            local = _values(rng)
            samples = index + 2
            client_extra: dict[str, Any] = {}
            server_extra: dict[str, Any] = {}
            if name == "scaffold":
                controls = _values(rng, scale=0.1)
                del controls["step"]
                client_extra = {"client_control": controls}
                server_extra = {"client_control": controls}
            client_updates.append(
                ClientUpdate(
                    client=client,
                    parameters=local,
                    samples=samples,
                    metrics={"loss": float(index)},
                    state=client_extra,
                )
            )
            server_updates.append(
                ServerUpdate(
                    client=client,
                    parameters=local,
                    samples=samples,
                    metrics={"loss": float(index)},
                    state=server_extra,
                )
            )

        client_result = reference_server.aggregate(client_updates, client_state, config)
        server_result = server.aggregate(server_updates, server_state, config)
        _assert_equal(client_result.parameters, server_result.parameters, "aggregate parameters")
        _assert_equal(client_result.state, server_result.state, "aggregate state")

        client_state = client_result.state
        server_state = server_result.state

    round_trip = server.load_state(server.save_state(server_state))
    _assert_equal(round_trip, server_state, "save/load round trip")
