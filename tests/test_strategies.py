from __future__ import annotations

import math

import pytest

from mmsim.strategies import AvellanedaStoikov, Fill, FlowAwareAS, Naive, Observation


def test_naive_is_symmetric_around_reference() -> None:
    assert Naive(3.0).quotes(Observation(0.0, 10.0, 100.0, inventory=7)) == (97.0, 103.0)


def test_avellaneda_stoikov_matches_closed_form() -> None:
    gamma, sigma, k = 0.1, 2.0, 1.5
    bid, ask = AvellanedaStoikov(gamma, sigma, k).quotes(Observation(0.0, 1.0, 100.0, 2))
    r = 100.0 - 2 * gamma * sigma**2 * 1.0
    spread = gamma * sigma**2 * 1.0 + (2 / gamma) * math.log(1 + gamma / k)
    assert bid == pytest.approx(r - spread / 2)
    assert ask == pytest.approx(r + spread / 2)


def test_avellaneda_stoikov_skews_against_inventory_and_tightens_at_horizon() -> None:
    s = AvellanedaStoikov(0.01, 5.0, 0.2)
    flat = s.quotes(Observation(0.0, 100.0, 1000.0, 0))
    long = s.quotes(Observation(0.0, 100.0, 1000.0, 3))
    assert long[0] < flat[0] and long[1] < flat[1]  # long: quote lower to sell
    end = s.quotes(Observation(100.0, 100.0, 1000.0, 3))
    assert end[1] - end[0] == pytest.approx((2 / 0.01) * math.log(1 + 0.01 / 0.2))
    assert (end[0] + end[1]) / 2 == pytest.approx(1000.0)  # no skew left at T


def test_flow_aware_widens_on_one_sided_flow() -> None:
    plain = AvellanedaStoikov(0.01, 5.0, 0.2).quotes(Observation(1.0, 100.0, 1000.0, 0))
    s = FlowAwareAS(0.01, 5.0, 0.2, widen=1.0)
    for i in range(5):
        s.on_fill(Fill(0.1 * i, side=-1, price=1001, qty=1))  # aggressive buys
    bid, ask = s.quotes(Observation(1.0, 100.0, 1000.0, 0))
    assert ask - bid > plain[1] - plain[0]


def test_flow_aware_learns_positive_impact() -> None:
    s = FlowAwareAS(0.01, 5.0, 0.2, flow_halflife=1.0)
    ref = 1000.0
    for step in range(200):
        t = float(step)
        if s._last is not None:
            ref += 2.0 * s._last[1]  # the price follows last second's flow
        s.quotes(Observation(t, 1000.0, ref, 0))
        s.on_fill(Fill(t + 0.5, side=-1 if step % 3 else 1, price=int(ref), qty=1))
    assert s.impact == pytest.approx(2.0, rel=0.05)
