from __future__ import annotations

import math

import numpy as np
import pytest

from mmsim.metrics import aggregate, max_drawdown, mean_ci, paired_difference, run_metrics
from mmsim.strategies import FlowAwareAS, Naive
from mmsim.world import MarketConfig, simulate

CFG = MarketConfig(horizon=120.0)


def test_max_drawdown() -> None:
    assert max_drawdown(np.array([0.0, 5.0, 2.0, 7.0, 1.0, 3.0])) == 6.0
    assert max_drawdown(np.array([1.0, 2.0, 3.0])) == 0.0


def test_mean_ci() -> None:
    mean, half = mean_ci([1.0, 2.0, 3.0, 4.0])
    assert mean == 2.5
    assert half == pytest.approx(1.96 * np.std([1, 2, 3, 4], ddof=1) / 2)


def test_paired_difference_removes_common_noise() -> None:
    common = np.random.default_rng(0).normal(0, 100, 200)
    _, half = paired_difference(common + 1.0, common)
    assert half == pytest.approx(0.0, abs=1e-9)


def test_decomposition_adds_up_and_markout_at_zero_is_spread_capture() -> None:
    for seed in range(3):
        r = simulate(CFG, FlowAwareAS(1e-4, CFG.total_sigma, CFG.k), seed)
        m = run_metrics(r)
        parts = m["spread_capture"] + m["adverse_selection"] + m["inventory_pnl"]
        assert math.isclose(parts, m["pnl"], abs_tol=1e-6)
        lots = sum(f[3] for f in r.fills)
        assert m["markout_0"] == pytest.approx(m["spread_capture"] / lots)


def test_more_informed_flow_means_worse_markouts() -> None:
    def markout(share: float) -> float:
        cfg = MarketConfig(horizon=120.0, informed_share=share)
        return aggregate(run_metrics(simulate(cfg, Naive(10), s)) for s in range(10))[
            "markout_10"][0]

    assert markout(0.5) < markout(0.0)
