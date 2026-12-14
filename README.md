# market-maker-sim

[![tests](https://github.com/Pan-nav/market-maker-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/Pan-nav/market-maker-sim/actions/workflows/tests.yml)

An event-driven simulator of a single market maker quoting in a limit order book against noise traders and an informed trader. It is built to show the three things that decide whether market making makes money: **adverse selection** (trading with people who know more), **inventory risk** (holding a position while the price moves) and **latency** (quotes that are stale by the time they land).

It compares three strategies over the same 400 random markets: a naive fixed spread, Avellaneda-Stoikov (2008), and Avellaneda-Stoikov with an order-flow signal.

This is a toy model. The equations, assumptions and simplifications are in [docs/MODEL.md](docs/MODEL.md). An explainer of every concept, with interview questions, is in [docs/EXPLAINER.md](docs/EXPLAINER.md).

## How the pieces fit

```mermaid
flowchart LR
    V["True value V(t)<br/>random walk + news jumps"] -->|lag D = 2 s| R["Public price ref(t)"]
    V --> I["Informed trader<br/>hits quotes that are wrong vs V"]
    R --> N["Noise traders<br/>IOC at ref ± Exp(k)"]
    R --> S["Strategy<br/>naive / AS / AS + flow"]
    S -->|"cancel/replace<br/>after latency L"| B[("Order book<br/>price-time priority")]
    N --> B
    I --> B
    B -->|fills| S
    B -->|fills| M["Metrics<br/>P&L, markouts, decomposition"]
```

| Module | What it does |
|---|---|
| [`book.py`](src/mmsim/book.py) | Limit order book: integer ticks, price-time priority, limit / market / IOC / cancel, partial fills, a heap of price levels with a FIFO deque per level, O(1) cancel by id, timestamped trade and top-of-book events. |
| [`world.py`](src/mmsim/world.py) | Event-driven simulation on a global clock with a priority queue: value path, lagged public price, Poisson noise and informed arrivals, latency queue for quote updates, hard inventory limit. |
| [`strategies.py`](src/mmsim/strategies.py) | Common `Strategy` interface (`quotes(obs)`, `on_fill(fill)`) and the three strategies. A new strategy is one class with one method. |
| [`metrics.py`](src/mmsim/metrics.py) | P&L, per-run Sharpe, drawdown, inventory, fill rate, markouts at 0–60 s, P&L split into spread capture, adverse selection and inventory P&L, and 95% confidence intervals across seeds. |
| [`experiments/`](experiments) | Parallel Monte Carlo sweeps, plots and the order book benchmark. |

## Running it

Needs Python 3.11+.

```bash
python -m pip install -e ".[dev]"
make test     # 24 tests, including hypothesis property tests of the book
make run      # all sweeps, 400 seeds each -> experiments/results/
make plots    # figures -> docs/img/
make bench    # order book throughput
```

Without `make` (for example on Windows), run the commands directly: `python -m pytest`, `python -m experiments.run_experiments`, `python -m experiments.plots`, `python -m experiments.bench_book`. Every run is seeded, so the results below reproduce exactly.

## Results

All numbers come from `experiments/results/summary.md` and `results.json`, produced by one run of the full suite: **182 configurations × 400 seeds = 72,800 simulations in 236 s on 15 worker processes**. Each run is 600 simulated seconds. P&L is in ticks. "±" is a 95% confidence interval across seeds. Each seed gives all three strategies the same value path and the same trader arrivals, so strategy differences are reported as paired differences.

**Base case** (20% of arrivals informed, 0.25 s quote latency, 2 s public-price lag, γ = 1e-4):

| Metric | Naive | Avellaneda-Stoikov | AS + flow |
|---|---|---|---|
| Final P&L | 1,164 ± 177 | 1,171 ± 67 | **1,400 ± 62** |
| P&L std across seeds | 1,805 | 685 | **636** |
| Per-run Sharpe | 0.80 ± 0.11 | 2.16 ± 0.14 | **2.77 ± 0.15** |
| Max drawdown | 1,766 ± 85 | 548 ± 28 | **459 ± 24** |
| Inventory std (lots) | 5.30 ± 0.09 | 1.95 ± 0.03 | **1.72 ± 0.03** |
| Lots filled / min | **46.9 ± 0.3** | 44.7 ± 0.2 | 35.1 ± 0.3 |
| Fill ratio (filled / posted) | **0.051** | 0.043 | 0.037 |
| Avg quoted spread (ticks) | 21.0 | 25.3 | 31.8 ± 0.1 |
| Spread capture | **2,874 ± 27** | 2,665 ± 26 | 2,672 ± 28 |
| Adverse selection (10 s markout) | −1,800 ± 94 | −1,520 ± 69 | **−1,305 ± 57** |
| Inventory P&L | 90 ± 171 | 27 ± 52 | 33 ± 47 |
| Markout per lot at 10 s | 2.28 ± 0.21 | 2.57 ± 0.17 | **3.92 ± 0.19** |

Paired P&L differences over the 400 seeds: AS + flow − AS = **229 ± 29**; AS + flow − naive = 236 ± 159; AS − naive = 7 ± 160 (no significant difference in mean).

The order book alone handles about **185,000 orders/s (about 97,000 trade and top-of-book events/s)** on a random stream of 300,000 limit, market and cancel orders (`make bench`, pure Python, one core; two runs gave 189,526 and 182,041 orders/s).

### Three findings

**1. Avellaneda-Stoikov does not raise the mean P&L here; it cuts the risk.** In the base case AS and naive earn the same (difference 7 ± 160 ticks), but AS has 38% of naive's P&L standard deviation (685 vs 1,805), a third of its inventory swing and 2.7× its per-run Sharpe. Flow awareness then adds a real edge: +229 ± 29 ticks over AS on the same seeds. It quotes wider (31.8 vs 25.3 ticks) and trades 21% fewer lots, but loses 215 fewer ticks to adverse selection. **Naive wins when there is no informed flow**: at 0% informed and zero latency it makes 3,482 ± 164 against 3,223 ± 47 for AS (paired +259 ± 156), because AS gives up spread to control inventory risk that costs nothing in expectation.

![P&L distributions](docs/img/pnl_distributions.png)

**2. The spread must widen with informed flow, and the standard AS formula does not do it.** The fill probability e^(−kδ) alone would put the best naive half-spread at 1/k = 10 ticks. Here it is 15 ticks for up to 30% informed flow, 20 at 40% and 25 at 50%. At a fixed half-spread of 10, naive P&L falls from 2,873 at 0% informed to −1,240 at 50%. This is the Glosten-Milgrom result: the spread is the price of trading with people who may know more. The AS spread depends only on γ, σ, k and time left, so it stays at 25.3 ticks whatever the informed share. The flow-aware strategy is the only one still profitable at 50% informed with zero latency (339 ± 57 vs −740 ± 184 naive and −222 ± 73 AS).

![Spread vs informed share](docs/img/spread_vs_informed.png)

**3. Latency dominates everything else, and it hurts AS most.** At 20% informed, going from 0 to 2 s latency takes every strategy from profit to loss: naive 1,700 → −2,092, AS 1,889 → −4,035, AS + flow 1,947 → −2,461. Stale quotes are picked off: spread capture, measured against the mid at the moment of each fill, turns negative for all three. **At 2 s latency naive beats both model-based strategies in every informed-share row** (beating AS by 1,943 ± 141 ticks at 20% informed). AS skews its quotes on its inventory, but with 2 s latency that inventory has changed by the time the quote lands. The correction overshoots, AS trades more (55.3 lots/min vs 51.0 for naive) and its spread capture falls to −2,464 against −636 for naive. Across the 36 cells of the informed-share × latency grid, AS + flow has the highest mean P&L in 24, naive in 11 (all six zero-informed cells and all six 2-second cells; they share one), and AS in one.

![P&L heatmap](docs/img/heatmap_pnl.png)

### More plots

| | |
|---|---|
| ![Latency vs P&L](docs/img/latency_pnl.png) | ![Markout curve](docs/img/markouts.png) |
| Latency vs P&L at 20% informed. | Markouts per lot: the edge at the fill shrinks until the public price catches up after its 2 s lag, then stays flat. |
| ![Gamma trade-off](docs/img/gamma_tradeoff.png) | ![Example run](docs/img/example_run.png) |
| Raising γ from 1e-6 to 1e-3 cuts AS inventory std from 5.17 to 0.72 lots. Mean P&L is flat up to γ = 1e-4 and then falls (to −131 at 1e-3). Sharpe peaks at γ = 1e-4 for AS (2.16). | One run: quotes, true value, public price, fills and inventory. Around t = 284 s a +75-tick news jump leaves the ask far below true value until the public price catches up. |

## What I was unsure about

- **Environment calibration.** σ, the jump size and the 2 s public-price lag were set on development seeds (10,000+) so that the naive strategy breaks even inside the swept range of informed share. With a shorter lag, adverse selection is small and informed share barely matters. The *direction* of each finding is what to take away, not the magnitudes.
- **Quote size.** The market maker shows 5 lots against 1-lot trader orders. With 1-lot quotes, more latency *reduced* informed fills, because a filled quote left that side empty until the replacement arrived. A test caught this; see MODEL.md.
- **Flow-aware tuning.** Its two knobs (2 s flow half-life, widening factor 1) were chosen on the development seeds after looking at a handful of settings, not optimised. Reported seeds 0–399 were not used for tuning.

## References

- Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
- Glosten, L. R. and Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.
- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.

MIT licence.
