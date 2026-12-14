"""Market-making strategies behind one interface.

A strategy sees an ``Observation`` (time, public reference price, inventory) and
returns the bid and ask it wants, in fractional ticks. The world rounds them
outward to whole ticks, applies the hard inventory limit and sends them through
the latency queue. Fills arrive through ``on_fill``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Observation:
    t: float
    horizon: float
    ref: float  # public reference price, already lagged
    inventory: int


@dataclass(frozen=True, slots=True)
class Fill:
    t: float
    side: int  # +1: the market maker bought, -1: it sold
    price: int
    qty: int

    @property
    def aggressor(self) -> int:
        """Sign of the trade from the taker's side (+1 = buyer-initiated)."""
        return -self.side


class Strategy(ABC):
    name = "strategy"

    def on_fill(self, fill: Fill) -> None:  # noqa: B027 - optional hook
        """Called for every fill of the market maker's quotes."""

    @abstractmethod
    def quotes(self, obs: Observation) -> tuple[float, float]:
        """Return (bid, ask) in ticks."""


class Naive(Strategy):
    """Fixed half-spread around the public reference price."""

    name = "naive"

    def __init__(self, half_spread: float) -> None:
        self.half_spread = half_spread

    def quotes(self, obs: Observation) -> tuple[float, float]:
        return obs.ref - self.half_spread, obs.ref + self.half_spread


class AvellanedaStoikov(Strategy):
    """Avellaneda & Stoikov (2008): skew around a reservation price.

    r = s - q * gamma * sigma^2 * (T - t)
    spread = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    """

    name = "avellaneda_stoikov"

    def __init__(self, gamma: float, sigma: float, k: float) -> None:
        self.gamma, self.sigma2, self.k = gamma, sigma * sigma, k

    def quotes(self, obs: Observation) -> tuple[float, float]:
        return self._around(obs.ref, obs, 1.0)

    def _around(self, mid: float, obs: Observation, widen: float) -> tuple[float, float]:
        risk = self.gamma * self.sigma2 * max(obs.horizon - obs.t, 0.0)
        reservation = mid - obs.inventory * risk
        spread = (risk + (2.0 / self.gamma) * math.log1p(self.gamma / self.k)) * widen
        return reservation - spread / 2, reservation + spread / 2


class FlowAwareAS(AvellanedaStoikov):
    """Avellaneda-Stoikov plus an order-flow signal.

    * ``flow`` is an exponentially decayed sum of signed trade size (+ for buys).
    * ``impact`` (Kyle-lambda style) is an online, exponentially weighted
      regression of the next change in the reference price on ``flow``.
    * Fair value is ``ref + impact * flow``; the spread is multiplied by
      ``1 + widen * imbalance^2``, where imbalance = |flow| / decayed volume.
    """

    name = "flow_aware"

    def __init__(self, gamma: float, sigma: float, k: float, flow_halflife: float = 2.0,
                 impact_halflife: float = 120.0, widen: float = 1.0,
                 sample_every: float = 1.0) -> None:
        super().__init__(gamma, sigma, k)
        self.decay = math.log(2) / flow_halflife
        self.forget = 0.5 ** (sample_every / impact_halflife)
        self.widen, self.sample_every = widen, sample_every
        self.flow = self.volume = self.impact = 0.0
        self._t = 0.0
        self._sxy, self._sxx = 0.0, 1.0  # ridge prior pulls impact towards 0
        self._last: tuple[float, float, float] | None = None  # (t, flow, ref) at last sample

    def _decay_to(self, t: float) -> None:
        f = math.exp(-self.decay * (t - self._t))
        self.flow *= f
        self.volume *= f
        self._t = t

    def on_fill(self, fill: Fill) -> None:
        self._decay_to(fill.t)
        self.flow += fill.aggressor * fill.qty
        self.volume += fill.qty

    def _update_impact(self, obs: Observation) -> None:
        if self._last is not None:
            t0, x, ref0 = self._last
            if obs.t - t0 < self.sample_every:
                return
            self._sxy = self.forget * self._sxy + x * (obs.ref - ref0)
            self._sxx = self.forget * self._sxx + x * x
            self.impact = max(self._sxy / self._sxx, 0.0)
        self._last = (obs.t, self.flow, obs.ref)

    def quotes(self, obs: Observation) -> tuple[float, float]:
        self._decay_to(obs.t)
        self._update_impact(obs)
        imbalance = abs(self.flow) / self.volume if self.volume > 1e-9 else 0.0
        fair = obs.ref + self.impact * self.flow
        return self._around(fair, obs, 1.0 + self.widen * imbalance**2)
