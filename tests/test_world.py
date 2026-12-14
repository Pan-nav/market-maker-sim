from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from mmsim.strategies import AvellanedaStoikov, Naive
from mmsim.world import MarketConfig, simulate

CFG = MarketConfig(horizon=120.0)


def test_same_seed_same_result_and_same_market_for_every_strategy() -> None:
    a = simulate(CFG, Naive(10), seed=3)
    b = simulate(CFG, Naive(10), seed=3)
    c = simulate(CFG, AvellanedaStoikov(1e-4, CFG.total_sigma, CFG.k), seed=3)
    assert a.pnl == b.pnl and a.fills == b.fills
    assert np.array_equal(a.path.v, c.path.v)


def test_public_price_lags_true_value() -> None:
    path = simulate(CFG, Naive(10), seed=1).path
    assert path.ref(50.0) == path.value(50.0 - CFG.ref_delay)
    assert path.ref(0.5) == path.v[0]


def test_pnl_equals_sum_of_fill_markouts_to_final_price() -> None:
    r = simulate(CFG, Naive(5), seed=2)
    end = r.path.ref(CFG.horizon)
    assert math.isclose(r.pnl, sum(s * q * (end - p) for _, s, p, q, _ in r.fills), abs_tol=1e-6)


def test_hard_inventory_limit_holds() -> None:
    cfg = replace(CFG, max_inventory=3, informed_share=0.5, latency=1.5)
    for seed in range(5):
        inventory = np.cumsum([s * q for _, s, _, q, _ in simulate(cfg, Naive(2), seed).fills])
        assert np.abs(inventory).max() <= 3


def test_quotes_take_effect_after_latency() -> None:
    cfg = replace(CFG, arrival_rate=0.0, latency=0.3)
    times = [q[0] for q in simulate(cfg, Naive(5), seed=0).quotes]
    assert np.allclose(times, np.arange(len(times)) + 0.3)


def test_noise_fill_probability_is_exp_minus_k_delta() -> None:
    # Constant value, no informed flow, no inventory limit: an ask delta ticks above
    # the reference should fill a fraction exp(-k * delta) of buyer arrivals.
    cfg = replace(CFG, sigma=0.0, jump_rate=0.0, informed_share=0.0, latency=0.0,
                  max_inventory=10**9, horizon=600.0)
    delta = 8
    asks = sum(sum(1 for f in simulate(cfg, Naive(delta), seed).fills if f[1] == -1)
               for seed in range(10))
    buyers = 10 * cfg.arrival_rate * cfg.horizon / 2
    assert abs(asks / buyers - math.exp(-cfg.k * delta)) < 0.03


def test_latency_lets_informed_trader_pick_off_more() -> None:
    def informed_fills(latency: float) -> int:
        cfg = replace(CFG, latency=latency)
        return sum(f[4] for seed in range(8) for f in simulate(cfg, Naive(10), seed).fills)

    assert informed_fills(2.0) > informed_fills(0.0)
