"""Per-run metrics, markouts, P&L decomposition and cross-seed aggregation.

"Mid" here is the public reference price, the mid an outside observer would see.
For a fill of signed size q (+ bought, - sold) at price p and time t:

    markout(h)        = q * (mid(t + h) - p)
    spread capture    = q * (mid(t) - p)
    adverse selection = q * (mid(t + H) - mid(t))       H = DECOMP_HORIZON
    inventory P&L     = total P&L - spread capture - adverse selection

Final P&L marks inventory at the final mid, so the three parts add up exactly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from .world import RunResult

HORIZONS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)  # seconds
DECOMP_HORIZON = 10.0
SHARPE_STEP = 10.0  # seconds per P&L increment in the per-run Sharpe


def max_drawdown(equity: np.ndarray) -> float:
    return float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0


def run_metrics(r: RunResult) -> dict[str, float]:
    cfg = r.cfg
    fills = np.asarray(r.fills, dtype=float).reshape(-1, 5)
    t, side, price, qty, informed = fills.T
    signed = side * qty
    lots = max(qty.sum(), 1.0)
    mid_now = r.path.ref_array(t)

    def mid_after(h: float) -> np.ndarray:
        return r.path.ref_array(np.minimum(t + h, cfg.horizon))

    samples = np.asarray(r.samples, dtype=float)
    equity, inventory = samples[:, 1], samples[:, 2]  # sampled every requote interval
    step = max(round(SHARPE_STEP / cfg.requote_interval), 1)
    increments = np.diff(equity[::step])
    sd = increments.std()
    quotes = np.asarray(r.quotes, dtype=float).reshape(-1, 3)
    two_sided = ~np.isnan(quotes[:, 1:]).any(axis=1)

    spread = float(np.sum(signed * (mid_now - price)))
    adverse = float(np.sum(signed * (mid_after(DECOMP_HORIZON) - mid_now)))
    out = {
        "pnl": r.pnl,
        "sharpe": float(increments.mean() / sd * math.sqrt(len(increments))) if sd > 0 else 0.0,
        "max_drawdown": max_drawdown(equity),
        "inventory_mean": float(inventory.mean()),
        "inventory_std": float(inventory.std()),
        "final_abs_inventory": float(abs(r.inventory)),
        "lots_per_minute": float(qty.sum() / (cfg.horizon / 60)),
        "fill_ratio": float(qty.sum() / r.posted_qty) if r.posted_qty else 0.0,
        "informed_fill_share": float(qty[informed > 0].sum() / lots),
        "quoted_spread": float(np.mean(quotes[two_sided, 2] - quotes[two_sided, 1]))
        if two_sided.any() else math.nan,
        "spread_capture": spread,
        "adverse_selection": adverse,
        "inventory_pnl": r.pnl - spread - adverse,
    }
    for h in HORIZONS:  # average markout per lot, in ticks
        out[f"markout_{h:g}"] = float(np.sum(signed * (mid_after(h) - price)) / lots)
    return out


def mean_ci(values: Sequence[float] | np.ndarray, z: float = 1.96) -> tuple[float, float]:
    """Mean and half-width of a normal-approximation 95% confidence interval."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else math.nan), math.nan
    return float(x.mean()), float(z * x.std(ddof=1) / math.sqrt(len(x)))


def aggregate(runs: Iterable[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Mean and 95% CI half-width of every metric across seeds."""
    runs = list(runs)
    return {key: mean_ci([r[key] for r in runs]) for key in runs[0]}


def paired_difference(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Mean and CI of a - b over the same seeds (common random numbers)."""
    return mean_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
