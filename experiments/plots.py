"""Plots from experiments/results/results.json into docs/img/.

    python -m experiments.plots
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from experiments.run_experiments import (
    BASE,
    GAMMAS,
    HALF_SPREADS,
    LATENCIES,
    RESULTS,
    SHARES,
    STRATEGIES,
    make_strategy,
)
from mmsim.metrics import HORIZONS
from mmsim.world import simulate

IMG = Path(__file__).parents[1] / "docs" / "img"
COLORS = {"naive": "#257de0", "avellaneda_stoikov": "#f47230", "flow_aware": "#00b894"}
LABELS = {"naive": "Naive", "avellaneda_stoikov": "Avellaneda-Stoikov",
          "flow_aware": "AS + flow"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "rb", ["#c0392b", "#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
BLUES = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight",
    "lines.linewidth": 2,
})


def find(results: list[dict[str, Any]], sweep: str, strategy: str | None = None,
         **match: float) -> dict[str, Any]:
    for r in results:
        if r["sweep"] != sweep or (strategy and r["strategy"] != strategy):
            continue
        fields = {**r["market"], **r["params"]}
        if all(abs(fields.get(k, -1) - v) < 1e-12 for k, v in match.items()):
            return r
    raise KeyError((sweep, strategy, match))


def base(results: list[dict[str, Any]], strategy: str) -> dict[str, Any]:
    return find(results, "grid", strategy, informed_share=BASE.informed_share,
                latency=BASE.latency)


def pnl_distributions(results: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    pnls = {s: np.array(base(results, s)["pnl"]) for s in STRATEGIES}
    bins = np.linspace(min(p.min() for p in pnls.values()), max(p.max() for p in pnls.values()), 60)
    for ax, s in zip(axes, STRATEGIES, strict=True):
        p = pnls[s]
        ax.hist(p, bins=bins, color=COLORS[s], edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.axvline(p.mean(), color=TEXT, linewidth=1.5, linestyle="--")
        ax.set_title(f"{LABELS[s]}: mean {p.mean():,.0f}, std {p.std(ddof=1):,.0f} ticks",
                     loc="left", fontsize=10)
        ax.set_ylabel("Runs")
    axes[-1].set_xlabel("Final P&L per run (ticks)")
    fig.suptitle(f"P&L distribution, base case ({len(pnls['naive'])} seeds; dashed = mean)",
                 x=0.01, ha="left")
    fig.savefig(IMG / "pnl_distributions.png")
    plt.close(fig)


def heatmap(results: list[dict[str, Any]]) -> None:
    grids = {s: np.array([[find(results, "grid", s, informed_share=a, latency=lat)
                           ["metrics"]["pnl"][0] for lat in LATENCIES] for a in SHARES])
             for s in STRATEGIES}
    bound = max(abs(g).max() for g in grids.values())
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, s in zip(axes, STRATEGIES, strict=True):
        g = grids[s]
        im = ax.imshow(g, cmap=DIVERGING, norm=norm, origin="lower", aspect="auto")
        for i in range(len(SHARES)):
            for j in range(len(LATENCIES)):
                ax.text(j, i, f"{g[i, j]:,.0f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(g[i, j]) > 0.55 * bound else TEXT)
        ax.set_xticks(range(len(LATENCIES)), [f"{x:g}" for x in LATENCIES])
        ax.set_yticks(range(len(SHARES)), [f"{x:.0%}" for x in SHARES])
        ax.set_xlabel("Quote latency (s)")
        ax.set_title(LABELS[s], loc="left")
        ax.grid(False)
    axes[0].set_ylabel("Informed share of arrivals")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Mean final P&L (ticks)")
    fig.suptitle("Mean P&L over informed share and latency (blue = profit, red = loss)",
                 x=0.01, ha="left")
    fig.savefig(IMG / "heatmap_pnl.png")
    plt.close(fig)


def markouts(results: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for s in STRATEGIES:
        m = base(results, s)["metrics"]
        mean = np.array([m[f"markout_{h:g}"][0] for h in HORIZONS])
        half = np.array([m[f"markout_{h:g}"][1] for h in HORIZONS])
        ax.plot(HORIZONS, mean, marker="o", markersize=5, color=COLORS[s], label=LABELS[s])
        ax.fill_between(HORIZONS, mean - half, mean + half, color=COLORS[s], alpha=0.15,
                        linewidth=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xticks(HORIZONS, [f"{h:g}" for h in HORIZONS])
    ax.set_xlabel("Horizon after fill (s)")
    ax.set_ylabel("Mean markout per lot (ticks)")
    ax.set_xlim(-0.05, HORIZONS[-1] * 1.1)
    ax.set_title(f"Markout curve, base case: edge falls until the public price catches up "
                 f"({BASE.ref_delay:g} s lag)", loc="left", fontsize=10)
    ax.legend()
    fig.savefig(IMG / "markouts.png")
    plt.close(fig)


def latency_pnl(results: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for s in STRATEGIES:
        stats = [find(results, "grid", s, informed_share=BASE.informed_share, latency=lat)
                 ["metrics"]["pnl"] for lat in LATENCIES]
        mean, half = np.array(stats).T
        ax.errorbar(LATENCIES, mean, yerr=half, marker="o", markersize=5, capsize=3,
                    color=COLORS[s], label=LABELS[s])
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Quote latency (s)")
    ax.set_ylabel("Mean final P&L (ticks, 95% CI)")
    ax.set_title(f"Latency vs P&L at {BASE.informed_share:.0%} informed share",
                 loc="left", fontsize=10)
    ax.legend()
    fig.savefig(IMG / "latency_pnl.png")
    plt.close(fig)


def spread_vs_informed(results: list[dict[str, Any]]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    best = []
    for a, color in zip(SHARES, BLUES, strict=True):
        pnl = np.array([find(results, "spread", informed_share=a, half_spread=h)
                        ["metrics"]["pnl"][0] for h in HALF_SPREADS])
        left.plot(HALF_SPREADS, pnl, marker="o", markersize=4, color=color, label=f"{a:.0%}")
        best.append(HALF_SPREADS[int(np.argmax(pnl))])
    left.axhline(0, color=MUTED, linewidth=1)
    left.set_xlabel("Naive half-spread (ticks)")
    left.set_ylabel("Mean final P&L (ticks)")
    left.set_title("Naive P&L by half-spread, one line per informed share", loc="left",
                   fontsize=10)
    left.legend(title="Informed share", ncols=2)
    right.plot(SHARES, best, marker="o", markersize=6, color=COLORS["naive"],
               label="Naive: P&L-maximising half-spread")
    for s in STRATEGIES[1:]:
        quoted = [find(results, "grid", s, informed_share=a, latency=BASE.latency)
                  ["metrics"]["quoted_spread"][0] / 2 for a in SHARES]
        right.plot(SHARES, quoted, marker="o", markersize=5, color=COLORS[s],
                   label=f"{LABELS[s]}: average quoted half-spread")
    right.set_xticks(SHARES, [f"{a:.0%}" for a in SHARES])
    right.set_xlabel("Informed share of arrivals")
    right.set_ylabel("Half-spread (ticks)")
    right.set_title("More informed flow needs a wider spread", loc="left", fontsize=10)
    right.legend()
    fig.savefig(IMG / "spread_vs_informed.png")
    plt.close(fig)


def gamma_tradeoff(results: list[dict[str, Any]]) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    for s in STRATEGIES[1:]:
        rows = [find(results, "gamma", s, gamma=g) for g in GAMMAS]
        inv = [r["metrics"]["inventory_std"][0] for r in rows]
        mean = [r["metrics"]["pnl"][0] for r in rows]
        sd = [np.std(r["pnl"], ddof=1) for r in rows]
        left.plot(GAMMAS, inv, marker="o", markersize=5, color=COLORS[s], label=LABELS[s])
        right.plot(sd, mean, marker="o", markersize=5, color=COLORS[s], label=LABELS[s])
        for g, x, y in zip(GAMMAS, sd, mean, strict=True):
            right.annotate(f"{g:.0e}", (x, y), textcoords="offset points", xytext=(4, 4),
                           fontsize=7, color=MUTED)
    naive = [find(results, "spread", informed_share=BASE.informed_share, half_spread=h)
             for h in HALF_SPREADS]
    xs = [np.std(r["pnl"], ddof=1) for r in naive]
    ys = [r["metrics"]["pnl"][0] for r in naive]
    right.scatter(xs, ys, marker="s", s=30, color=COLORS["naive"],
                  label="Naive (labels: half-spread)")
    for h, x, y in zip(HALF_SPREADS, xs, ys, strict=True):
        right.annotate(f"h={h:g}", (x, y), textcoords="offset points", xytext=(5, -3),
                       fontsize=7, color=MUTED)
    left.set_xscale("log")
    left.set_xlabel("Risk aversion gamma")
    left.set_ylabel("Inventory std (lots)")
    left.set_title("Higher gamma keeps inventory tighter", loc="left", fontsize=10)
    left.legend()
    right.set_xlabel("P&L std across seeds (ticks)")
    right.set_ylabel("Mean final P&L (ticks)")
    right.set_title("Risk vs return (labels: gamma)", loc="left", fontsize=10)
    right.legend()
    fig.savefig(IMG / "gamma_tradeoff.png")
    plt.close(fig)


def example_run(seed: int = 0, window: tuple[float, float] = (240.0, 300.0)) -> None:
    run = simulate(BASE, make_strategy("flow_aware", BASE), seed)
    path = run.path
    t = np.arange(len(path.v)) * path.dt
    quotes = np.array(run.quotes)
    fills = np.array(run.fills, dtype=float)
    samples = np.array(run.samples)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.5),
                                      gridspec_kw={"height_ratios": [3, 2]})
    lo, hi = window
    w = (t >= lo) & (t <= hi)
    top.plot(t[w], path.v[w], color=TEXT, linewidth=1.5, label="True value V")
    top.plot(t[w], path.ref_array(t[w]), color=MUTED, linewidth=1.5, linestyle="--",
             label=f"Public price (V lagged {BASE.ref_delay:g} s)")
    qw = (quotes[:, 0] >= lo - 5) & (quotes[:, 0] <= hi)
    top.step(quotes[qw, 0], quotes[qw, 1], where="post", color=COLORS["naive"],
             linewidth=1.5, label="Bid")
    top.step(quotes[qw, 0], quotes[qw, 2], where="post", color=COLORS["avellaneda_stoikov"],
             linewidth=1.5, label="Ask")
    fw = (fills[:, 0] >= lo) & (fills[:, 0] <= hi)
    for informed, marker in ((0, "o"), (1, "X")):
        sel = fw & (fills[:, 4] == informed)
        top.scatter(fills[sel, 0], fills[sel, 2], marker=marker, s=40, zorder=3,
                    color=COLORS["flow_aware"] if not informed else "#ec4647",
                    edgecolor="white", linewidth=0.8,
                    label="Informed fill" if informed else "Noise fill")
    top.set_xlim(lo, hi)
    top.set_ylabel("Price (ticks)")
    top.set_title(f"One run (AS + flow, seed {seed}): quotes vs value, {hi - lo:g} s window",
                  loc="left", fontsize=10)
    top.legend(ncols=3, fontsize=8, loc="best")
    bottom.step(samples[:, 0], samples[:, 2], where="post", color=COLORS["flow_aware"])
    bottom.axhline(0, color=MUTED, linewidth=1)
    bottom.axvspan(lo, hi, color=GRID, alpha=0.6, linewidth=0)
    bottom.set_xlabel("Time (s)")
    bottom.set_ylabel("Inventory (lots)")
    bottom.set_title("Inventory over the whole run (shaded: window above)", loc="left",
                     fontsize=10)
    fig.savefig(IMG / "example_run.png")
    plt.close(fig)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    results = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))["results"]
    pnl_distributions(results)
    heatmap(results)
    markouts(results)
    latency_pnl(results)
    spread_vs_informed(results)
    gamma_tradeoff(results)
    example_run()
    print(f"plots written to {IMG}")


if __name__ == "__main__":
    main()
