"""Monte Carlo experiments: every configuration over the same seeds, in parallel.

    python -m experiments.run_experiments            # full suite, 400 seeds
    python -m experiments.run_experiments --seeds 20 # quick check

Writes experiments/results/results.json and experiments/results/summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from mmsim.metrics import aggregate, paired_difference, run_metrics
from mmsim.strategies import AvellanedaStoikov, FlowAwareAS, Naive, Strategy
from mmsim.world import MarketConfig, simulate

RESULTS = Path(__file__).parent / "results"
BASE = MarketConfig()  # informed share 0.2, latency 0.25 s
GAMMA = 1e-4
STRATEGIES = ("naive", "avellaneda_stoikov", "flow_aware")
SHARES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
LATENCIES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
HALF_SPREADS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)
GAMMAS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def make_strategy(name: str, cfg: MarketConfig, **params: float) -> Strategy:
    if name == "naive":
        return Naive(params.get("half_spread", 1.0 / cfg.k))
    gamma = params.get("gamma", GAMMA)
    if name == "avellaneda_stoikov":
        return AvellanedaStoikov(gamma, cfg.total_sigma, cfg.k)
    if name == "flow_aware":
        return FlowAwareAS(gamma, cfg.total_sigma, cfg.k)
    raise ValueError(name)


def configurations() -> list[dict[str, Any]]:
    """Each entry: sweep name, market overrides, strategy and its parameters."""
    out: list[dict[str, Any]] = []
    for name in STRATEGIES:  # (b) + heatmap: informed share x latency
        for share in SHARES:
            for latency in LATENCIES:
                out.append({"sweep": "grid", "market": {"informed_share": share,
                            "latency": latency}, "strategy": name, "params": {}})
    for share in SHARES:  # (a) informed share x naive spread
        for h in HALF_SPREADS:
            out.append({"sweep": "spread", "market": {"informed_share": share},
                        "strategy": "naive", "params": {"half_spread": h}})
    for name in STRATEGIES[1:]:  # (c) risk aversion
        for gamma in GAMMAS:
            out.append({"sweep": "gamma", "market": {}, "strategy": name,
                        "params": {"gamma": gamma}})
    return out


def _run(job: tuple[int, dict[str, Any], int]) -> tuple[int, int, dict[str, float]]:
    index, conf, seed = job
    cfg = replace(BASE, **conf["market"])
    result = simulate(cfg, make_strategy(conf["strategy"], cfg, **conf["params"]), seed)
    return index, seed, run_metrics(result)


def summary_table(results: list[dict[str, Any]]) -> str:
    """Markdown table for the base case, plus paired P&L differences."""
    base = {r["strategy"]: r for r in results if r["sweep"] == "grid"
            and r["market"] == {"informed_share": BASE.informed_share, "latency": BASE.latency}}
    rows = [("Final P&L (ticks)", "pnl", 0), ("Per-run Sharpe", "sharpe", 2),
            ("Max drawdown", "max_drawdown", 0), ("Inventory mean", "inventory_mean", 2),
            ("Inventory std", "inventory_std", 2), ("Lots filled / min", "lots_per_minute", 1),
            ("Fill ratio", "fill_ratio", 3), ("Quoted spread (ticks)", "quoted_spread", 1),
            ("Informed share of fills", "informed_fill_share", 3),
            ("Spread capture", "spread_capture", 0),
            ("Adverse selection (10 s)", "adverse_selection", 0),
            ("Inventory P&L", "inventory_pnl", 0), ("Markout 10 s / lot", "markout_10", 2)]
    lines = ["| Metric | " + " | ".join(STRATEGIES) + " |", "|---" * 4 + "|"]
    for label, key, digits in rows:
        cells = []
        for name in STRATEGIES:
            mean, half = base[name]["metrics"][key]
            cells.append(f"{mean:,.{digits}f} ± {half:,.{digits}f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    pnl = {name: base[name]["pnl"] for name in STRATEGIES}
    lines.append("")
    lines.append("P&L std across seeds: " + ", ".join(
        f"{n} {np.std(pnl[n], ddof=1):,.0f}" for n in STRATEGIES))
    for a, b in [("flow_aware", "avellaneda_stoikov"), ("flow_aware", "naive"),
                 ("avellaneda_stoikov", "naive")]:
        mean, half = paired_difference(pnl[a], pnl[b])
        lines.append(f"\nPaired P&L difference {a} - {b}: {mean:,.0f} ± {half:,.0f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=400)
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    args = parser.parse_args()

    confs = configurations()
    jobs = [(i, c, seed) for i, c in enumerate(confs) for seed in range(args.seeds)]
    print(f"{len(confs)} configurations x {args.seeds} seeds = {len(jobs)} runs "
          f"on {args.workers} workers")
    start = time.perf_counter()
    per_conf: list[dict[int, dict[str, float]]] = [{} for _ in confs]
    with Pool(args.workers) as pool:
        for done, (i, seed, metrics) in enumerate(pool.imap_unordered(_run, jobs, 64), 1):
            per_conf[i][seed] = metrics
            if done % 5000 == 0:
                print(f"  {done}/{len(jobs)} runs, {time.perf_counter() - start:.0f} s")
    elapsed = time.perf_counter() - start

    results = []
    for conf, runs in zip(confs, per_conf, strict=True):
        ordered = [runs[s] for s in sorted(runs)]  # seed order, so seeds pair up
        results.append({**conf, "metrics": aggregate(ordered),
                        "pnl": [round(r["pnl"], 2) for r in ordered]})
    RESULTS.mkdir(exist_ok=True)
    payload = {"seeds": args.seeds, "runs": len(jobs), "workers": args.workers,
               "seconds": round(elapsed, 1), "base": asdict(BASE), "gamma": GAMMA,
               "results": results}
    (RESULTS / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    (RESULTS / "summary.md").write_text(
        f"# Base case: {args.seeds} seeds, mean ± 95% CI\n\n" + summary_table(results)
        + f"\nFull suite: {len(jobs)} runs in {elapsed:.1f} s on {args.workers} workers.\n",
        encoding="utf-8")
    print(f"done: {len(jobs)} runs in {elapsed:.1f} s")


if __name__ == "__main__":
    main()
