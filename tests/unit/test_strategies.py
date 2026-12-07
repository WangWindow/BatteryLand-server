"""Unit tests for the ported server strategy halves and the registry."""

from __future__ import annotations

import numpy as np
import pytest

from batteryland_server.contract import (
    AggregateResult,
    ClientUpdate,
    FederatedClient,
    ServerStrategy,
)
from batteryland_server.strategies import fedopt, fedprox, scaffold
from batteryland_server.strategies.base import FedAvgServer, weighted_average
from batteryland_server.strategies.registry import create_strategy, find_strategy

CLIENTS = [FederatedClient("site-a"), FederatedClient("site-b")]


def _updates(*, samples: tuple[int, int] = (1, 1)) -> list[ClientUpdate]:
    return [
        ClientUpdate(
            client="site-a",
            parameters={"w": np.array([2.0], dtype=np.float32)},
            samples=samples[0],
        ),
        ClientUpdate(
            client="site-b",
            parameters={"w": np.array([4.0], dtype=np.float32)},
            samples=samples[1],
        ),
    ]


def test_weighted_average_uses_sample_counts() -> None:
    averaged = weighted_average(_updates(samples=(1, 3)))
    np.testing.assert_allclose(averaged["w"], np.array([3.5], dtype=np.float32))


def test_weighted_average_refuses_empty_or_mismatched_updates() -> None:
    with pytest.raises(ValueError):
        weighted_average([])
    mismatched = _updates()
    mismatched[1] = ClientUpdate(
        client="site-b",
        parameters={"other": np.array([1.0], dtype=np.float32)},
        samples=1,
    )
    with pytest.raises(ValueError):
        weighted_average(mismatched)


def test_fedavg_has_no_context_and_averages() -> None:
    strategy = FedAvgServer()
    assert isinstance(strategy, ServerStrategy)
    state = strategy.initialize({"w": np.zeros(1, dtype=np.float32)}, CLIENTS, {})
    assert state == {}
    assert strategy.client_context(state, CLIENTS[0]) == {}
    result = strategy.aggregate(_updates(), state, {})
    np.testing.assert_allclose(result.parameters["w"], np.array([3.0], dtype=np.float32))
    assert strategy.load_state(strategy.save_state(state)) == state


def test_fedprox_validates_mu_and_aggregates_like_fedavg() -> None:
    with pytest.raises(ValueError):
        fedprox.FedProxServer(mu=-1.0)
    strategy = fedprox.FedProxServer(mu=0.2)
    state = strategy.initialize({"w": np.zeros(1, dtype=np.float32)}, CLIENTS, {})
    result = strategy.aggregate(_updates(), state, {})
    np.testing.assert_allclose(result.parameters["w"], np.array([3.0], dtype=np.float32))


def test_fedopt_adam_first_step_and_state_round_trip() -> None:
    strategy = fedopt.FedOptServer(
        server_optimizer="adam",
        server_lr=0.01,
        server_beta1=0.9,
        server_beta2=0.99,
        server_tau=0.01,
    )
    state = strategy.initialize({"w": np.zeros(1, dtype=np.float32)}, CLIENTS, {})
    result = strategy.aggregate(_updates(), state, {})
    assert result.state["t"] == 1
    expected = 0.01 * (3.0 / 3.01)
    np.testing.assert_allclose(
        result.parameters["w"], np.array([expected], dtype=np.float32), rtol=1e-6
    )
    restored = strategy.load_state(strategy.save_state(result.state))
    assert restored["t"] == 1
    np.testing.assert_array_equal(restored["parameters"]["w"], result.state["parameters"]["w"])


def test_fedopt_supports_every_server_optimizer() -> None:
    for name in ("adam", "sgd", "yogi", "adagrad"):
        strategy = fedopt.FedOptServer(server_optimizer=name)
        state = strategy.initialize({"w": np.zeros(1, dtype=np.float32)}, CLIENTS, {})
        result = strategy.aggregate(_updates(), state, {})
        assert np.isfinite(result.parameters["w"]).all()
        assert result.state["t"] == 1


def test_fedopt_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        fedopt.FedOptServer(server_optimizer="lbfgs")
    with pytest.raises(ValueError):
        fedopt.FedOptServer(server_lr=0)
    with pytest.raises(ValueError):
        fedopt.FedOptServer(server_beta1=1.0)


def test_scaffold_context_is_isolated_per_client() -> None:
    strategy = scaffold.ScaffoldServer(scaffold_server_lr=0.5)
    state = strategy.initialize(
        {"w": np.zeros(2, dtype=np.float32), "b": np.zeros(1, dtype=np.float32)},
        CLIENTS,
        {},
    )
    context = strategy.client_context(state, CLIENTS[0])
    assert set(context) == {"server_control", "client_control"}
    np.testing.assert_array_equal(context["client_control"]["w"], np.zeros(2))
    np.testing.assert_array_equal(context["server_control"]["w"], np.zeros(2))
    assert "site-b" not in str(context)


def test_scaffold_aggregation_moves_parameters_and_control_variates() -> None:
    strategy = scaffold.ScaffoldServer(scaffold_server_lr=0.5)
    initial = {"w": np.zeros(2, dtype=np.float32)}
    state = strategy.initialize(initial, CLIENTS, {})
    updates = [
        ClientUpdate(
            client="site-a",
            parameters={"w": np.array([1.0, 1.0], dtype=np.float32)},
            samples=1,
            state={"client_control": {"w": np.array([1.0, 1.0], dtype=np.float32)}},
        ),
        ClientUpdate(
            client="site-b",
            parameters={"w": np.array([3.0, 3.0], dtype=np.float32)},
            samples=1,
            state={"client_control": {"w": np.array([3.0, 3.0], dtype=np.float32)}},
        ),
    ]
    result = strategy.aggregate(updates, state, {})
    np.testing.assert_allclose(result.parameters["w"], np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(result.state["server_control"]["w"], np.array([2.0, 2.0]))
    np.testing.assert_allclose(
        result.state["client_controls"]["site-a"]["w"],
        np.array([1.0, 1.0], dtype=np.float32),
    )
    restored = strategy.load_state(strategy.save_state(result.state))
    np.testing.assert_array_equal(
        restored["server_control"]["w"],
        result.state["server_control"]["w"],
    )


def test_registry_resolves_names_and_validates_parameters() -> None:
    assert find_strategy("FedAvg") is not None
    assert isinstance(create_strategy("fedavg"), FedAvgServer)
    assert isinstance(create_strategy("fedprox", {"mu": 0.1}), fedprox.FedProxServer)
    assert isinstance(create_strategy("fedopt", {"server_optimizer": "sgd"}), fedopt.FedOptServer)
    assert isinstance(create_strategy("scaffold"), scaffold.ScaffoldServer)
    with pytest.raises(ValueError):
        create_strategy("unknown")
    with pytest.raises(ValueError):
        create_strategy("fedprox", {"mu": -1})
    with pytest.raises(ValueError):
        create_strategy("fedopt", {"unknown": 1})


def test_aggregate_result_is_a_record_with_parameters() -> None:
    result = AggregateResult(parameters={"w": np.zeros(1, dtype=np.float32)}, state={})
    assert set(result.parameters) == {"w"}
