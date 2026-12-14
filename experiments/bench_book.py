"""Benchmark the order book on a random stream of limit, market and cancel orders."""

from __future__ import annotations

import random
import time

from mmsim.book import OrderBook, Side


def run(n_ops: int = 300_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    book = OrderBook(record_events=True)
    live: list[int] = []
    start = time.perf_counter()
    for i in range(n_ops):
        r = rng.random()
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        if r < 0.55:
            # passive orders around 10_000, a few marketable
            offset = rng.randint(-2, 12)
            price = 10_000 - offset if side is Side.BUY else 10_000 + offset
            oid, _ = book.limit(side, price, rng.randint(1, 10), ts=float(i))
            live.append(oid)
        elif r < 0.9 and live:
            j = rng.randrange(len(live))
            live[j], live[-1] = live[-1], live[j]
            book.cancel(live.pop(), ts=float(i))
        else:
            book.market(side, rng.randint(1, 20), ts=float(i))
    elapsed = time.perf_counter() - start
    return n_ops / elapsed, len(book.events) / elapsed


if __name__ == "__main__":
    ops, events = run()
    print(f"{ops:,.0f} orders/s, {events:,.0f} events/s (trades + top-of-book changes)")
