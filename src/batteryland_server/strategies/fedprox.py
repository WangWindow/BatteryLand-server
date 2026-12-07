"""FedProx: FedAvg plus a per-step proximal term toward the global model.

Only the server half lives here.  The proximal term is applied by the client;
server-side aggregation is identical to FedAvg, so :class:`FedProxServer`
subclasses it and only stores the validated parameter for parity with the
client repository.
"""

from __future__ import annotations

import math

from batteryland_server.contract import Record
from batteryland_server.strategies.base import FedAvgServer


def _mu(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("FedProx 的 mu 必须是数字")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("FedProx 的 mu 必须是非负有限数字")
    return result


class FedProxServer(FedAvgServer):
    """FedAvg aggregation; the proximal term lives on the client."""

    def __init__(self, mu: float = 0.0) -> None:
        self.mu = _mu(mu)


def create(parameters: Record) -> FedProxServer:
    """Build the server half from one already-validated parameter mapping."""
    mu = parameters.get("mu", 0.0)
    return FedProxServer(mu=_mu(mu))
