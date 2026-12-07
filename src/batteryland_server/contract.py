"""The server-side federation contract.

This project owns the server half of a federated run: it joins a room, hands
each client only its own slice of the strategy state, validates uploads,
aggregates them and evaluates the resulting model.  The client repository owns
the client half and talks to this project only through HTTP.

The contract deliberately imports no training framework.  Parameters and
strategy state are opaque mappings from names to framework values: NumPy arrays
in this server, torch tensors when a test feeds torch values.  The helpers in
:mod:`batteryland_server.strategies.base` duck-type both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# A plain provider record: JSON-friendly values, or metrics from an evaluator.
type Record = dict[str, Any]

# A mapping of parameter name to a framework array.
type Parameters = Mapping[str, Any]
# Opaque strategy state.  Only the strategy that produced it may inspect it.
type StrategyState = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class FederatedClient:
    """One client of a federated run, identified by its chosen name."""

    name: str
    split_file: str = ""


@dataclass(frozen=True, slots=True)
class ClientUpdate:
    """One client's finished local training, as the server sees it.

    ``parameters`` is the client's full local parameter mapping (not a delta),
    so an aggregator can choose between parameter averaging (FedAvg, FedProx)
    and pseudo-gradient aggregation (FedOpt).  ``state`` is this client's
    contribution to the server strategy state, for example its next SCAFFOLD
    control variate.  ``client`` is filled from the authenticated identity by
    the server.
    """

    client: str
    parameters: Parameters
    samples: int
    metrics: Record = field(default_factory=dict)
    state: StrategyState = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AggregateResult:
    """The server's new global parameters and new strategy state."""

    parameters: Parameters
    state: StrategyState = field(default_factory=dict)


@runtime_checkable
class ServerStrategy(Protocol):
    """The server half of one federated algorithm.

    ``initialize`` runs once, after all clients joined and before round one.
    ``client_context`` produces the slice a single client is allowed to see.
    ``aggregate`` runs once per round on the server.  The state round-trips
    through ``save_state`` / ``load_state`` for a future resume.
    """

    def initialize(
        self,
        parameters: Parameters,
        clients: Sequence[FederatedClient],
        config: Record,
    ) -> StrategyState:
        """Return the algorithm state for a fresh run."""
        ...

    def client_context(
        self,
        state: StrategyState,
        client: FederatedClient,
    ) -> StrategyState:
        """Return only the state slice the named client needs this round."""
        ...

    def aggregate(
        self,
        updates: Sequence[ClientUpdate],
        state: StrategyState,
        config: Record,
    ) -> AggregateResult:
        """Combine client updates and advance the server state."""
        ...

    def save_state(self, state: StrategyState) -> Record:
        """Return a deeply copied, JSON-encodable payload for the state."""
        ...

    def load_state(self, payload: Record) -> StrategyState:
        """Rebuild the opaque state from a payload produced by ``save_state``."""
        ...
