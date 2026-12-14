# The model

This is a toy model. It is built to show the forces a market maker deals with (adverse selection, inventory risk and latency) in a setting small enough to reason about. It makes no claim that any strategy here would be profitable in a real market.

All prices are in integer **ticks**; time is in **seconds**. The defaults below are `MarketConfig()` in [`src/mmsim/world.py`](../src/mmsim/world.py).

## 1. True value and public price

The true value follows a random walk with Poisson jumps, simulated on a grid of `dt = 0.1 s`:

$$V(t+dt) = V(t) + \sigma\sqrt{dt}\,Z + \sum_{i=1}^{N} J_i,\qquad Z\sim N(0,1),\; N\sim \text{Poisson}(\lambda_J\,dt),\; J_i\sim N(0,\sigma_J^2)$$

| Parameter | Default | Meaning |
|---|---|---|
| `v0` | 10,000 | starting value |
| `sigma` (σ) | 8 ticks/√s | diffusion |
| `jump_rate` (λ_J) | 0.05 /s | news events, about one every 20 s |
| `jump_std` (σ_J) | 40 ticks | news size |
| `ref_delay` (D) | 2 s | public price lag |

The **public reference price** is the true value `D` seconds ago: `ref(t) = V(t − D)`. Everyone except the informed trader sees only `ref`. It stands in for "the mid on the main exchange", which moves after the news that informed traders see first.

The strategies are told the total volatility, including jumps: σ_total = √(σ² + λ_J σ_J²) = √(64 + 80) = 12 ticks/√s.

## 2. Traders

Outside traders arrive as one Poisson process at `arrival_rate = 2 /s`. A fraction `informed_share` (default 0.2) are informed; the rest are noise traders. Every trader order is 1 lot and immediate-or-cancel (IOC): it never rests in the book.

**Noise traders.** A buyer or a seller with equal probability. Each draws a willingness to pay `X ~ Exponential(k)` with `k = 0.1` per tick, and sends an IOC limit order at `floor(ref + X)` (buy) or `ceil(ref − X)` (sell). A buyer hits an ask `δ` ticks above `ref` exactly when `X ≥ δ`, so

$$P(\text{fill} \mid \delta) = e^{-k\delta}.$$

This is the fill-intensity assumption behind Avellaneda-Stoikov, so the AS strategy is correctly calibrated by construction (`tests/test_world.py` checks it empirically). The integer rounding is exact: the ask is an integer, so `ask ≤ ref + X` if and only if `ask ≤ floor(ref + X)`.

**Informed trader.** It sees `V(t)` and nothing else. On arrival it buys 1 lot if the best ask is below `V`, or sells 1 lot if the best bid is above `V`; otherwise it does nothing. It never trades against a quote that is fair relative to `V`. This is a latency-arbitrage version of the informed trader in Glosten & Milgrom (1985): its information edge is that it sees the value `D` seconds before the public does.

## 3. The market maker and latency

The market maker (MM) is the only liquidity provider on the venue. It shows `quote_size = 5` lots on each side; trader orders are 1 lot, so one fill does not empty a quote. That matters for latency: a stale quote stays in the book and can be hit again and again until the MM's cancel arrives.

It decides on new quotes:
- on a timer, every `requote_interval = 1 s`, and
- straight after each of its fills.

Each decision is a cancel-and-replace that reaches the book `latency` seconds later (default 0.25 s). Until then, the old quotes stay live. The MM learns of its own fills immediately; only its outgoing messages are delayed.

**Hard inventory limit.** When a decision takes effect, the MM checks its position *at that moment* and posts at most `max_inventory − q` lots on the bid and `max_inventory + q` lots on the ask (`max_inventory = 10`). Even if the whole quote fills, |q| ≤ 10. All three strategies share this limit, so differences between them come from pricing, not from risk limits.

**Rounding.** A strategy returns fractional prices; the bid is rounded down and the ask up, so rounding can only widen the spread.

## 4. Strategies

**Naive.** `bid = ref − h`, `ask = ref + h`, with `h = 1/k = 10` ticks by default. That is the half-spread AS converges to as γ → 0, so the naive and AS strategies start from the same width.

**Avellaneda-Stoikov (2008).** With `s = ref`, inventory `q`, time left `τ = T − t`:

$$r = s - q\,\gamma\,\sigma^2\,\tau,\qquad \text{spread} = \gamma\sigma^2\tau + \frac{2}{\gamma}\ln\!\left(1+\frac{\gamma}{k}\right),\qquad \text{bid/ask} = r \mp \tfrac{1}{2}\text{spread}.$$

The default γ = 1e-4 per tick. At the start of a run (τ = 600 s) that gives γσ²τ = 1e-4 × 144 × 600 = 8.6 ticks: the reservation price moves 8.6 ticks per lot of inventory and the spread is 8.6 + 20.0 = 28.6 ticks. Both inventory terms fade to zero as t → T, because in the AS model inventory left at T is valued at the mid with no penalty. That is a known quirk of the finite-horizon formula, and here the hard limit is the backstop.

**AS + flow.** Same formulas, with two changes:
1. *Fair value shift.* `flow` is an exponentially decayed sum of signed trade size (+1 per lot bought by a taker; half-life 2 s). Every ~1 s the strategy regresses the next change in `ref` on `flow`, using exponentially weighted least squares (half-life 120 s, ridge prior towards 0, clipped at ≥ 0). The slope λ̂ is a predictive Kyle-lambda: ticks of future price move per lot of net flow. Quotes centre on `ref + λ̂ · flow` instead of `ref`.
2. *Widening.* `imbalance = |flow| / decayed volume`, between 0 and 1. The spread is multiplied by `1 + imbalance²`. One-sided flow is a sign of informed trading, so the strategy quotes wider when it sees it.

The flow parameters (half-life 2 s, widen 1) and the base γ were picked on development seeds 10,000–10,039. All reported results use seeds 0–399, which were not used for tuning.

## 5. Metrics

"Mid" in every metric means the public reference price. For a fill of signed size `q` (+ bought) at price `p` and time `t`:

| Quantity | Formula |
|---|---|
| Markout at horizon h | `q · (mid(t+h) − p)` (reported per lot) |
| Spread capture | `q · (mid(t) − p)` |
| Adverse selection | `q · (mid(t+10 s) − mid(t))` |
| Inventory P&L | total − spread capture − adverse selection |

Final P&L is cash plus inventory marked at the final mid, so `P&L = Σ q (mid(T) − p)` and the three parts add up exactly (tested). Horizons past `T` are clamped to `T`.

- **Per-run Sharpe**: mean / std of 10-second P&L increments × √(number of increments). It is a per-session figure, not annualised.
- **Max drawdown**: on the mark-to-market P&L sampled every second.
- **Fill ratio**: lots filled / lots posted, counting every repost.
- **Confidence intervals**: mean ± 1.96 · sd/√n across seeds. Each seed gives every strategy the same value path and the same trader arrivals (common random numbers), so strategy comparisons use paired differences, which are much tighter.

## 6. Simplifications, and why this is a toy

- **One venue, one liquidity provider.** There is no competing market maker, no queue position against other liquidity and no hidden liquidity. In reality the spread is set by competition, not by one firm's optimisation.
- **Exogenous price.** Trades do not move the true value; there is no permanent price impact. Flow only predicts `ref` because informed traders see `V` before the public does.
- **Known parameters.** σ and k are handed to the strategies. Real desks estimate them, and estimation error is a major cost.
- **Single-lot traders, fixed quote size, one price level.** There is no depth ladder, no order sizing and no partial cancels.
- **Latency is a constant.** Real latency has jitter and queueing, and the race against other fast traders is the real game.
- **No fees, rebates, tick-size constraints beyond integers, or hedging.** Inventory cannot be hedged in a correlated instrument; the only exits are the quotes.
- **Informed trader as pure latency arbitrage.** It trades only when a quote is already wrong relative to `V`, at most 1 lot per arrival. Glosten-Milgrom informed traders trade on a signal about the *final* value, which makes adverse selection unavoidable rather than avoidable by quoting faster.
- **Inventory in AS fades to zero weight at T**, as the closed form implies.
- **Value path on a 0.1 s grid.** V is piecewise constant between grid points.
- **Ambiguities resolved**: "mid N ticks after each fill" is read as N seconds of simulated time; the informed trader's "rate" is its Poisson arrival rate (`informed_share × arrival_rate`); the risk check happens when an order reaches the book, not when it is decided.

## References

- Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
- Glosten, L. R. and Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.
- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.
