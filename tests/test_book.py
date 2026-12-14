from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from mmsim.book import OrderBook, QuoteEvent, Side, Trade


def test_resting_orders_and_best_prices() -> None:
    book = OrderBook()
    book.limit(Side.BUY, 99, 5)
    book.limit(Side.BUY, 100, 1)
    book.limit(Side.SELL, 102, 3)
    assert (book.best_bid(), book.best_ask()) == (100, 102)
    assert book.depth(Side.BUY) == [(100, 1), (99, 5)]


def test_partial_fill_walks_levels_at_maker_prices() -> None:
    book = OrderBook()
    book.limit(Side.SELL, 101, 2, owner="a")
    book.limit(Side.SELL, 102, 2, owner="b")
    _, trades = book.limit(Side.BUY, 102, 3, owner="t")
    assert [(t.price, t.qty, t.maker_owner) for t in trades] == [(101, 2, "a"), (102, 1, "b")]
    assert book.depth(Side.SELL) == [(102, 1)]
    assert book.best_bid() is None  # fully filled, nothing rests


def test_limit_remainder_rests_and_ioc_does_not() -> None:
    book = OrderBook()
    book.limit(Side.SELL, 101, 1)
    book.limit(Side.BUY, 101, 3)
    assert book.depth(Side.BUY) == [(101, 2)]
    book.limit(Side.SELL, 100, 5, ioc=True)
    assert book.best_bid() is None and book.best_ask() is None


def test_time_priority_within_level() -> None:
    book = OrderBook()
    first, _ = book.limit(Side.BUY, 100, 1, owner="first")
    book.limit(Side.BUY, 100, 1, owner="second")
    trades = book.market(Side.SELL, 1)
    assert trades[0].maker_id == first


def test_cancel_is_skipped_and_restores_priority() -> None:
    book = OrderBook()
    a, _ = book.limit(Side.SELL, 101, 1)
    b, _ = book.limit(Side.SELL, 101, 1)
    assert book.cancel(a)
    assert not book.cancel(a)
    assert book.market(Side.BUY, 5)[0].maker_id == b
    assert book.best_ask() is None


def test_events_have_timestamps() -> None:
    book = OrderBook()
    book.limit(Side.SELL, 101, 1, ts=1.0)
    book.market(Side.BUY, 1, ts=2.5)
    trades = [e for e in book.events if isinstance(e, Trade)]
    quotes = [e for e in book.events if isinstance(e, QuoteEvent)]
    assert trades[0].ts == 2.5
    assert [(q.ts, q.best_ask) for q in quotes] == [(1.0, 101), (2.5, None)]


# ---- property tests -----------------------------------------------------------

op = st.one_of(
    st.tuples(st.just("limit"), st.sampled_from([Side.BUY, Side.SELL]),
              st.integers(95, 105), st.integers(1, 5), st.booleans()),
    st.tuples(st.just("market"), st.sampled_from([Side.BUY, Side.SELL]), st.integers(1, 8)),
    st.tuples(st.just("cancel"), st.integers(0, 60)),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(op, max_size=60))
def test_book_invariants(ops: list[tuple]) -> None:
    book = OrderBook()
    submitted: dict[int, int] = {}  # limit order id -> quantity
    filled: dict[int, int] = {}
    cancelled: dict[int, int] = {}
    dropped: dict[int, int] = {}  # unfilled IOC remainder
    for i, item in enumerate(ops):
        trades: list[Trade] = []
        if item[0] == "limit":
            _, side, price, qty, ioc = item
            oid, trades = book.limit(side, price, qty, ts=float(i), ioc=ioc)
            submitted[oid] = qty
            if oid not in book.orders:
                dropped[oid] = qty - sum(t.qty for t in trades)
        elif item[0] == "market":
            _, side, qty = item
            trades = book.market(side, qty, ts=float(i))
            assert sum(t.qty for t in trades) <= qty
        elif submitted:
            oid = list(submitted)[item[1] % len(submitted)]
            left = book.orders[oid].qty if oid in book.orders else 0
            if book.cancel(oid):
                cancelled[oid] = left

        for t in trades:
            # time priority: no older live order rests at the maker's price and side
            maker_side = Side(-t.aggressor)
            assert not any(o.side is maker_side and o.price == t.price and o.order_id < t.maker_id
                           for o in book.orders.values())
            filled[t.maker_id] = filled.get(t.maker_id, 0) + t.qty
            filled[t.taker_id] = filled.get(t.taker_id, 0) + t.qty

        # never crossed after matching
        bid, ask = book.best_bid(), book.best_ask()
        assert bid is None or ask is None or bid < ask

    # conservation: each unit of a limit order is filled, cancelled, dropped or still resting
    for oid, qty in submitted.items():
        resting = book.orders[oid].qty if oid in book.orders else 0
        assert qty == filled.get(oid, 0) + cancelled.get(oid, 0) + dropped.get(oid, 0) + resting
    # level depth agrees with the resting orders
    for side in (Side.BUY, Side.SELL):
        for price, qty in book.depth(side):
            live = sum(o.qty for o in book.orders.values() if o.side is side and o.price == price)
            assert live == qty
