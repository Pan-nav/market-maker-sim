"""Limit order book with price-time priority on integer ticks.

Each side keeps a dict of price levels (a FIFO deque of orders per price) and a
heap of level prices, so the best price is found in O(log n). Cancels are O(1):
the order is removed from the id index, marked dead (qty 0) and its quantity is
taken off the level total. Dead orders are skipped when they reach the front of
their queue, so time priority of the live orders is untouched.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1


@dataclass(slots=True)
class Order:
    order_id: int
    side: Side
    price: int
    qty: int  # remaining quantity; 0 means filled or cancelled
    owner: str
    ts: float


@dataclass(frozen=True, slots=True)
class Trade:
    ts: float
    price: int
    qty: int
    aggressor: Side
    maker_id: int
    taker_id: int
    maker_owner: str
    taker_owner: str


@dataclass(frozen=True, slots=True)
class QuoteEvent:
    """Top of book changed."""

    ts: float
    best_bid: int | None
    best_ask: int | None


Event = Trade | QuoteEvent


class _Levels:
    """One side of the book."""

    def __init__(self, side: Side) -> None:
        self.queues: dict[int, deque[Order]] = {}
        self.depth: dict[int, int] = {}  # live quantity per price
        self._heap: list[int] = []  # sign * price, so heap[0] is always the best
        self._sign = -1 if side is Side.BUY else 1

    def best(self) -> int | None:
        heap = self._heap
        while heap:
            price = heap[0] * self._sign
            if price in self.depth:
                return price
            heapq.heappop(heap)  # lazy deletion of emptied levels
        return None

    def push(self, order: Order) -> None:
        queue = self.queues.get(order.price)
        if queue is None:
            queue = self.queues[order.price] = deque()
            self.depth[order.price] = 0
            heapq.heappush(self._heap, self._sign * order.price)
            if len(self._heap) > 2 * len(self.depth) + 64:  # drop stale heap entries
                self._heap = [self._sign * p for p in self.depth]
                heapq.heapify(self._heap)
        queue.append(order)
        self.depth[order.price] += order.qty

    def reduce(self, price: int, qty: int) -> None:
        left = self.depth[price] - qty
        if left == 0:
            del self.depth[price]
            del self.queues[price]
        else:
            self.depth[price] = left


class OrderBook:
    """Price-time priority matching engine.

    ``limit`` and ``market`` return the trades they caused. If ``record_events`` is
    set, every trade and every change of the best bid/ask is appended to ``events``.
    """

    def __init__(self, record_events: bool = True) -> None:
        self.bids = _Levels(Side.BUY)
        self.asks = _Levels(Side.SELL)
        self.orders: dict[int, Order] = {}  # resting orders by id
        self.events: list[Event] = []
        self.record_events = record_events
        self._next_id = 1
        self._bbo: tuple[int | None, int | None] = (None, None)

    def best_bid(self) -> int | None:
        return self.bids.best()

    def best_ask(self) -> int | None:
        return self.asks.best()

    def depth(self, side: Side) -> list[tuple[int, int]]:
        """(price, live qty) per level, best first."""
        levels = self.bids if side is Side.BUY else self.asks
        return sorted(levels.depth.items(), reverse=side is Side.BUY)

    def limit(
        self, side: Side, price: int, qty: int, owner: str = "", ts: float = 0.0, ioc: bool = False
    ) -> tuple[int, list[Trade]]:
        """Submit a limit order. Any unfilled part rests, unless ``ioc`` is set."""
        order = self._new_order(side, price, qty, owner, ts)
        trades = self._match(order, price)
        if order.qty > 0 and not ioc:
            (self.bids if side is Side.BUY else self.asks).push(order)
            self.orders[order.order_id] = order
        self._emit(ts, trades)
        return order.order_id, trades

    def market(self, side: Side, qty: int, owner: str = "", ts: float = 0.0) -> list[Trade]:
        """Fill against the opposite side at any price; the unfilled part is dropped."""
        order = self._new_order(side, 0, qty, owner, ts)
        trades = self._match(order, None)
        self._emit(ts, trades)
        return trades

    def cancel(self, order_id: int, ts: float = 0.0) -> bool:
        order = self.orders.pop(order_id, None)
        if order is None:
            return False
        (self.bids if order.side is Side.BUY else self.asks).reduce(order.price, order.qty)
        order.qty = 0
        self._emit(ts, ())
        return True

    def _new_order(self, side: Side, price: int, qty: int, owner: str, ts: float) -> Order:
        if qty <= 0:
            raise ValueError("quantity must be positive")
        order = Order(self._next_id, Side(side), int(price), int(qty), owner, ts)
        self._next_id += 1
        return order

    def _match(self, taker: Order, limit: int | None) -> list[Trade]:
        buying = taker.side is Side.BUY
        book = self.asks if buying else self.bids
        trades: list[Trade] = []
        while taker.qty:
            price = book.best()
            if price is None:
                break
            if limit is not None and (price > limit if buying else price < limit):
                break
            queue = book.queues[price]
            filled = 0
            while taker.qty and queue:
                maker = queue[0]
                if maker.qty == 0:  # cancelled earlier
                    queue.popleft()
                    continue
                qty = min(maker.qty, taker.qty)
                maker.qty -= qty
                taker.qty -= qty
                filled += qty
                trades.append(
                    Trade(taker.ts, price, qty, taker.side, maker.order_id, taker.order_id,
                          maker.owner, taker.owner)
                )
                if maker.qty == 0:
                    queue.popleft()
                    del self.orders[maker.order_id]
            book.reduce(price, filled)
        return trades

    def _emit(self, ts: float, trades: list[Trade] | tuple[()]) -> None:
        if not self.record_events:
            return
        self.events.extend(trades)
        bbo = (self.best_bid(), self.best_ask())
        if bbo != self._bbo:
            self._bbo = bbo
            self.events.append(QuoteEvent(ts, *bbo))
