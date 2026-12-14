"""Event-driven market: true value, lagged public price, traders and a latent market maker.

The market maker is the only liquidity provider on the venue. Noise traders and
an informed trader arrive as Poisson processes and send immediate-or-cancel
orders. Every quote change the market maker decides on reaches the book only
``latency`` seconds later, so its old quotes can be picked off in between.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

import numpy as np

from .book import OrderBook, Side, Trade
from .strategies import Fill, Observation, Strategy

NOISE, INFORMED, TIMER, ACTION = range(4)
MM = "mm"


@dataclass(frozen=True)
class MarketConfig:
    horizon: float = 600.0  # seconds per run
    dt: float = 0.1  # grid step of the true-value path
    v0: float = 10_000.0  # ticks
    sigma: float = 8.0  # diffusion, ticks per sqrt(second)
    jump_rate: float = 0.05  # news events per second
    jump_std: float = 40.0  # ticks
    ref_delay: float = 2.0  # public price = true value this many seconds ago
    arrival_rate: float = 2.0  # all outside traders, per second
    informed_share: float = 0.2  # fraction of arrivals that are informed
    k: float = 0.1  # noise willingness to pay ~ Exponential(k), per tick
    latency: float = 0.25  # seconds from quote decision to quote in the book
    requote_interval: float = 1.0
    quote_size: int = 5  # lots the market maker shows on each side
    order_size: int = 1  # lots per outside trader order
    max_inventory: int = 10

    @property
    def total_sigma(self) -> float:
        """Volatility per sqrt(second) including jumps; what the strategies are told."""
        return math.sqrt(self.sigma**2 + self.jump_rate * self.jump_std**2)


class PricePath:
    """True value V on a grid: Brownian motion plus compound-Poisson jumps."""

    def __init__(self, cfg: MarketConfig, rng: np.random.Generator) -> None:
        n = round(cfg.horizon / cfg.dt)
        diffusion = rng.normal(0.0, cfg.sigma * math.sqrt(cfg.dt), n)
        counts = rng.poisson(cfg.jump_rate * cfg.dt, n)
        jumps = rng.normal(0.0, 1.0, n) * cfg.jump_std * np.sqrt(counts)
        self.v = cfg.v0 + np.concatenate(([0.0], np.cumsum(diffusion + jumps)))
        self.jump_times = (np.flatnonzero(counts) + 1) * cfg.dt
        self.dt, self.delay = cfg.dt, cfg.ref_delay

    def _index(self, t: float) -> int:
        return min(max(int(t / self.dt + 1e-9), 0), len(self.v) - 1)

    def value(self, t: float) -> float:
        return float(self.v[self._index(t)])

    def ref(self, t: float) -> float:
        return float(self.v[self._index(t - self.delay)])

    def ref_array(self, t: np.ndarray) -> np.ndarray:
        idx = np.clip(((t - self.delay) / self.dt + 1e-9).astype(int), 0, len(self.v) - 1)
        return self.v[idx]


@dataclass
class RunResult:
    cfg: MarketConfig
    strategy: str
    path: PricePath
    fills: list[tuple[float, int, int, int, bool]] = field(default_factory=list)
    # (t, side, price, qty, counterparty informed)
    samples: list[tuple[float, float, int]] = field(default_factory=list)  # (t, mtm pnl, inv)
    quotes: list[tuple[float, float, float]] = field(default_factory=list)  # (t, bid, ask)
    posted_qty: int = 0
    pnl: float = 0.0
    inventory: int = 0


class Simulation:
    def __init__(self, cfg: MarketConfig, strategy: Strategy, seed: int) -> None:
        path_seed, noise_seed, informed_seed = np.random.SeedSequence(seed).spawn(3)
        self.cfg, self.strategy = cfg, strategy
        self.path = PricePath(cfg, np.random.default_rng(path_seed))
        # separate streams: each seed gives every strategy the same market
        self.noise_rng = random.Random(int(noise_seed.generate_state(1)[0]))
        self.informed_rng = random.Random(int(informed_seed.generate_state(1)[0]))
        self.book = OrderBook(record_events=False)
        self.result = RunResult(cfg, strategy.name, self.path)
        self.inventory, self.cash = 0, 0.0
        self.live: list[int] = []
        self._events: list[tuple[float, int, int, tuple[float, float] | None]] = []
        self._seq = 0

    def _schedule(self, t: float, kind: int, data: tuple[float, float] | None = None) -> None:
        if t <= self.cfg.horizon:
            heapq.heappush(self._events, (t, self._seq, kind, data))
            self._seq += 1

    def run(self) -> RunResult:
        cfg = self.cfg
        noise_rate = (1 - cfg.informed_share) * cfg.arrival_rate
        informed_rate = cfg.informed_share * cfg.arrival_rate
        if noise_rate > 0:
            self._schedule(self.noise_rng.expovariate(noise_rate), NOISE)
        if informed_rate > 0:
            self._schedule(self.informed_rng.expovariate(informed_rate), INFORMED)
        self._schedule(0.0, TIMER)
        while self._events:
            t, _, kind, data = heapq.heappop(self._events)
            if kind == NOISE:
                self._noise(t)
                self._schedule(t + self.noise_rng.expovariate(noise_rate), NOISE)
            elif kind == INFORMED:
                self._informed(t)
                self._schedule(t + self.informed_rng.expovariate(informed_rate), INFORMED)
            elif kind == TIMER:
                self._sample(t)
                self._decide(t)
                self._schedule(t + cfg.requote_interval, TIMER)
            else:
                assert data is not None
                self._place(t, *data)
        self._sample(cfg.horizon)
        self.result.pnl = self.cash + self.inventory * self.path.ref(cfg.horizon)
        self.result.inventory = self.inventory
        return self.result

    # --- outside traders -------------------------------------------------------
    def _noise(self, t: float) -> None:
        """IOC order priced at ref +/- X with X ~ Exp(k).

        It reaches a quote delta ticks from ref only if X >= delta, which has
        probability exp(-k * delta): the Avellaneda-Stoikov fill assumption.
        """
        buy = self.noise_rng.random() < 0.5
        x = self.noise_rng.expovariate(self.cfg.k)
        ref, size = self.path.ref(t), self.cfg.order_size
        if buy:
            _, trades = self.book.limit(Side.BUY, math.floor(ref + x), size, "noise", t, ioc=True)
        else:
            _, trades = self.book.limit(Side.SELL, math.ceil(ref - x), size, "noise", t, ioc=True)
        self._on_trades(t, trades, informed=False)

    def _informed(self, t: float) -> None:
        """Sees the true value and takes any quote that is on the wrong side of it."""
        v = self.path.value(t)
        ask, bid = self.book.best_ask(), self.book.best_bid()
        size = self.cfg.order_size
        if ask is not None and ask < v:
            _, trades = self.book.limit(Side.BUY, math.floor(v), size, "informed", t, ioc=True)
        elif bid is not None and bid > v:
            _, trades = self.book.limit(Side.SELL, math.ceil(v), size, "informed", t, ioc=True)
        else:
            return
        self._on_trades(t, trades, informed=True)

    # --- market maker ----------------------------------------------------------
    def _on_trades(self, t: float, trades: list[Trade], informed: bool) -> None:
        for trade in trades:
            side = -int(trade.aggressor)
            self.inventory += side * trade.qty
            self.cash -= side * trade.qty * trade.price
            self.result.fills.append((t, side, trade.price, trade.qty, informed))
            self.strategy.on_fill(Fill(t, side, trade.price, trade.qty))
        if trades:
            self._decide(t)  # re-quote after every fill (subject to latency)

    def _decide(self, t: float) -> None:
        obs = Observation(t, self.cfg.horizon, self.path.ref(t), self.inventory)
        self._schedule(t + self.cfg.latency, ACTION, self.strategy.quotes(obs))

    def _place(self, t: float, bid: float, ask: float) -> None:
        """Cancel the old quotes and post new ones. Risk check uses the position now."""
        for oid in self.live:
            self.book.cancel(oid, t)
        self.live.clear()
        bid_px, ask_px = math.floor(bid), math.ceil(ask)
        if bid_px >= ask_px:
            ask_px = bid_px + 1
        # size is capped so that even if the whole quote fills, |inventory| <= max_inventory
        limit = self.cfg.max_inventory
        bid_size = min(self.cfg.quote_size, limit - self.inventory)
        ask_size = min(self.cfg.quote_size, limit + self.inventory)
        posted_bid = posted_ask = math.nan
        if bid_size > 0:
            oid, _ = self.book.limit(Side.BUY, bid_px, bid_size, MM, t)
            self.live.append(oid)
            posted_bid = bid_px
            self.result.posted_qty += bid_size
        if ask_size > 0:
            oid, _ = self.book.limit(Side.SELL, ask_px, ask_size, MM, t)
            self.live.append(oid)
            posted_ask = ask_px
            self.result.posted_qty += ask_size
        self.result.quotes.append((t, posted_bid, posted_ask))

    def _sample(self, t: float) -> None:
        mtm = self.cash + self.inventory * self.path.ref(t)
        self.result.samples.append((t, mtm, self.inventory))


def simulate(cfg: MarketConfig, strategy: Strategy, seed: int) -> RunResult:
    return Simulation(cfg, strategy, seed).run()
