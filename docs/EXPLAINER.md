# Explainer: every idea in this project, in plain words

This is written so you can explain the whole project out loud. Each section gives the idea, a worked example from this simulator, and where it lives in the code. Numbers come from the default config (`MarketConfig()`) and the 400-seed results in the README.

---

## 1. The order book

**Idea.** An exchange keeps two queues of resting limit orders: bids (people willing to buy) and asks (people willing to sell). An incoming order that crosses the other side *trades*; whatever is left rests. Priority is **price first** (best price trades first), then **time** (at the same price, first come first served). A **market maker** is someone who keeps a bid and an ask resting all the time and earns the gap between them, the **spread**.

**In this simulator.** [`book.py`](../src/mmsim/book.py). Each side is a dict `price → deque of orders`, plus a heap of prices so the best price is found fast. A cancel doesn't search the deque: it looks the order up by id in a dict, sets its quantity to 0 and subtracts it from the level's total. When the dead order later reaches the front of its queue it is skipped. That makes cancel O(1) and leaves the time order of everyone else untouched.

**Worked example** (this is `test_partial_fill_walks_levels_at_maker_prices`). Asks rest at 101 (2 lots) and 102 (2 lots). A buy limit for 3 lots at 102 arrives. It takes 2 lots at 101, then 1 lot at 102, and is done. Trades happen at the *resting* order's price. One lot is left at 102.

**How it is tested.** Hypothesis generates thousands of random sequences of limit, market, IOC and cancel orders and checks after every step that:
- the book is never crossed (best bid < best ask);
- every lot of every order is filled, cancelled, dropped (IOC) or still resting, never lost or created;
- when an order at price p is filled, no older order at p is still waiting.

Breaking FIFO on purpose (taking from the back of the deque) makes the time-priority test fail, so the tests do bite.

**Speed.** About 185,000 orders/s in pure Python (`make bench`).

---

## 2. Adverse selection

**Idea.** When someone trades with you, ask *why*. A noise trader trades for their own reasons (hedging, rebalancing), so on average you earn the spread. An informed trader trades because they know the price is about to move, so you lose. You cannot tell them apart at the time of the trade. You can only charge everyone a spread wide enough that the noise traders pay for the informed ones. That is Glosten & Milgrom (1985), and it is why spreads exist even with zero costs.

**In this simulator.** The true value V jumps on news (σ = 40 ticks, about every 20 s). The public price only shows V from 2 s ago. The informed trader sees V itself and buys whenever the ask is below V (or sells when the bid is above V).

**Worked example** (seed 0, AS + flow strategy, the window in `docs/img/example_run.png`). At t = 283.7 s a news jump moves V from about 9,769 to 9,843. The public price will not show this until t ≈ 285.7 s. At t = 284.25 s the market maker's new quote lands with the ask at **9,797**, set from the stale public price. That ask is 46 ticks below the true value. At t = 284.94 s someone buys a lot from it at 9,797; true value is then 9,833.7. Here it happened to be a noise buyer, but any informed trader arriving in that window would have taken it too. Across the base case, about 21% of the market maker's fills are with the informed trader.

**What the results say.** With a fixed 10-tick half-spread, naive P&L falls from 2,873 with no informed flow to −1,240 at 50% informed. The best fixed half-spread rises from 15 to 25 ticks as informed share rises.

---

## 3. Inventory risk

**Idea.** Every fill leaves you with a position. If you've just bought 5 lots and the price drops, you lose, however good the spread was. A market maker wants to stay near flat. The tool is **skew**: when long, lower both quotes, so you're more likely to sell and less likely to buy.

**In this simulator.** The naive strategy never skews, so its inventory wanders until it hits the ±10-lot hard limit. Its inventory standard deviation is 5.30 lots, against 1.95 for AS. The variance shows up in P&L: naive's P&L standard deviation across seeds is 1,805 ticks against 685 for AS, with the same mean.

**Hard limit.** Before posting, the world caps each side so that even if the whole quote fills, |inventory| ≤ 10 (`world.py`, `_place`). All strategies share this limit.

---

## 4. Avellaneda-Stoikov (2008)

**Idea.** A closed-form answer to "where should I quote, given my inventory and risk aversion?" Two pieces:

- **Reservation price** `r = s − q·γ·σ²·(T−t)`: the price at which you'd be indifferent to holding your inventory. Long (q > 0) means r sits below the mid. The more volatile the market (σ²), the more risk-averse you are (γ) and the longer you must hold (T − t), the bigger the shift.
- **Spread** `γσ²(T−t) + (2/γ)·ln(1 + γ/k)`. The first term is a risk premium. The second comes from the fill model: if a quote δ away fills with probability e^(−kδ), the expected profit δ·e^(−kδ) per arrival is maximised near δ = 1/k. For small γ, (2/γ)·ln(1+γ/k) → 2/k.

**Worked example** (`AvellanedaStoikov(γ=1e-4, σ=12, k=0.1)` at t = 300 s of 600, mid = 10,000):
- γσ²(T−t) = 1e-4 × 144 × 300 = 4.32 ticks.
- (2/γ)·ln(1 + γ/k) = 20,000 × ln(1.001) = 19.99 ticks.
- Flat (q = 0): bid 9,987.84, ask 10,012.16 (a spread of 24.3).
- Long 3 lots: r = 10,000 − 3 × 4.32 = 9,987.04, so bid 9,974.88, ask 9,999.20. The ask is now *below* the old mid: the strategy really wants to sell.

**Why the fill model matters.** AS assumes fill probability e^(−kδ). The noise traders here are built to make that exactly true: each draws a willingness to pay X ~ Exponential(k), and P(X ≥ δ) = e^(−kδ). A test checks it empirically (`test_noise_fill_probability_is_exp_minus_k_delta`).

**Quirk.** At t = T the inventory terms vanish, so AS stops caring about inventory right at the end. This comes from the model's assumption that leftover inventory is valued at the mid with no penalty.

---

## 5. Order flow and price impact (the third strategy)

**Idea.** If buyers keep hitting your ask, maybe they know something. Two responses: move your fair value up (Kyle's λ: price moves per unit of net order flow), and widen your spread while flow is one-sided.

**In this simulator.** [`FlowAwareAS`](../src/mmsim/strategies.py) keeps `flow`, a decaying sum of signed lots (half-life 2 s). About once a second it regresses the next change in the public price on `flow` (exponentially weighted least squares) to estimate λ̂, and centres its quotes on `ref + λ̂·flow`. On seeds 10,000–10,004, λ̂ ended between 0.9 and 3.0 ticks per lot. It also multiplies the spread by `1 + imbalance²`, where imbalance = |flow| / recent volume.

**What the results say.** It earns 229 ± 29 more ticks than plain AS on the same seeds. It trades fewer lots (35.1 vs 44.7 per minute) but loses 215 fewer ticks to adverse selection. It is the only strategy still profitable at 50% informed flow with zero latency.

---

## 6. Markouts and P&L decomposition

**Idea.** A **markout** asks: h seconds after a fill, how good was the fill? For a buy at p, markout(h) = mid(t+h) − p (for a sell, the negative). At h = 0 it is the spread you captured. As h grows it includes how the price moved against you. If markouts fall sharply with h, your counterparties were informed.

**Decomposition.** Total P&L = spread capture (markout at 0) + adverse selection (markout(10 s) − markout(0)) + inventory P&L (everything after 10 s). The parts add up exactly; a test checks it.

**Worked example.** The 9,797 sale from section 2, with mid = the public price:

| h (s) | mid(t+h) | markout = 9,797 − mid |
|---|---|---|
| 0 | 9,773.5 | **+23.5** (looks like a great trade) |
| 0.5 | 9,769.1 | +27.9 |
| 1 | 9,842.0 | −45.0 (the news reaches the public price) |
| 10 | 9,862.2 | −65.2 |

**What the results say.** In the base case (`docs/img/markouts.png`), the naive strategy's average markout per lot is +6.1 ticks at the fill and +2.4 ticks after 2 s. The drop happens between 1 and 2 s, exactly the public-price lag, and then the curve is flat. Over a run that is 2,874 ticks of spread capture against −1,800 of adverse selection.

---

## 7. Latency

**Idea.** Your view of the world and your orders both take time. While your cancel is in flight, your old quote is still live, and the fastest traders hit it. Latency turns adverse selection from a probability into a certainty.

**In this simulator.** Every quote decision reaches the book `latency` seconds later. The market maker shows 5 lots per side and traders send 1-lot orders, so a stale quote can be hit several times before it is replaced.

**What the results say.** At 20% informed, 0 → 2 s latency takes naive from +1,700 to −2,092 and AS from +1,889 to −4,035. AS suffers most because it skews on its inventory, and with 2 s latency that inventory is out of date by the time the quote lands. It over-corrects, trades more (55.3 vs 51.0 lots/min for naive) and buys and sells at bad prices; its spread capture is −2,464. This is a delayed feedback loop: a controller acting on stale state oscillates.

---

## 8. The Monte Carlo setup

- Each configuration runs over **seeds 0–399**. A seed fixes the value path and every trader arrival.
- **Common random numbers**: each strategy sees exactly the same market for a given seed, so differences between strategies come from the strategy alone. Paired differences have far smaller confidence intervals (AS + flow − AS: 229 ± 29, while each mean alone has ± 60–70).
- Confidence intervals are mean ± 1.96·sd/√n.
- Tuning used seeds 10,000+ only, to avoid fitting the reported results.
- The suite is 72,800 runs in 236 s using `multiprocessing.Pool` on 15 workers.

---

## 15 interview questions with model answers

**1. Why does a market maker quote a spread at all if there are no fees?**
To cover adverse selection and inventory risk. Some counterparties know more than you; the spread you earn from the uninformed has to pay for what you lose to the informed (Glosten-Milgrom). In my sim, with 20% informed flow the naive maker earns 2,874 ticks of spread but gives back 1,800 to adverse selection.

**2. What is adverse selection, in one sentence?**
The tendency for your fills to happen exactly when they are bad for you, because the people most eager to trade with you are the ones who know your price is wrong.

**3. How did you measure adverse selection?**
With markouts: the mid price h seconds after each fill compared with the fill price. Markout at 0 is the spread captured; the drop from 0 to 10 s is the adverse selection. The parts plus an inventory residual add up exactly to P&L.

**4. Walk me through the Avellaneda-Stoikov formulas.**
The reservation price r = s − qγσ²(T−t) shifts your centre away from your inventory. The spread γσ²(T−t) + (2/γ)ln(1+γ/k) is a risk premium plus the optimal markup given that fills decay as e^(−kδ). Long 3 lots at t = 300 s, my AS shifts its centre down 13 ticks, so its ask is below the mid.

**5. What does k mean, and how did you make sure it was right?**
k is how fast fill probability decays with distance from the mid. I built the noise traders so that it is exactly true: each draws a willingness to pay from Exponential(k), and P(X ≥ δ) = e^(−kδ). A test measures fill rates in the simulator and checks them against e^(−kδ).

**6. Did Avellaneda-Stoikov beat the naive strategy?**
Not on mean P&L in the base case: the difference is 7 ± 160 ticks. It cut P&L standard deviation from 1,805 to 685 and roughly tripled the Sharpe. With no informed flow, naive actually earned more (259 ± 156 ticks paired), because AS pays to reduce a risk that costs nothing in expectation.

**7. Why does latency hurt so much?**
Your quote is a free option for anyone faster. While your cancel is in flight, news has moved the value and your old price is wrong. At 2 s latency every strategy loses money in my sim, and spread capture itself goes negative.

**8. Why did AS do worse than naive at high latency?**
It skews on inventory, but with 2 s latency it is reacting to a position it no longer has. It over-corrects, trades more and at worse prices: a delayed feedback loop. Naive doesn't react to inventory, so it can't over-react. With 2 s latency naive beat AS by 1,943 ± 141 ticks at 20% informed.

**9. What is Kyle's lambda and how did you estimate it?**
It is price impact per unit of net order flow. I estimate it online by regressing the next one-second change in the public price on a decaying sum of signed trades, with exponential forgetting so it adapts. It came out at roughly 1–3 ticks per lot.

**10. Why widen when flow is one-sided?**
Noise flow is roughly balanced; a run of buys in a row is more likely to be someone who knows the price is going up. Widening raises the price of trading exactly when the odds of facing an informed trader are higher. It cost my strategy 21% of its volume but saved more in adverse selection.

**11. How do you know your results aren't noise?**
400 seeds per configuration, 95% confidence intervals, and common random numbers so strategies are compared on identical markets with paired differences. The flow-aware edge over AS is 229 ± 29, many standard errors from zero. I also tuned on separate seeds.

**12. What is the order book's time complexity?**
Insert is O(log L) for a new price level (heap push), otherwise O(1) append. Best price is amortised O(1) with lazy deletion from the heap. Cancel is O(1): dict lookup plus marking the order dead. Matching is O(number of orders touched).

**13. What invariants did you property-test, and why property tests?**
Never crossed after matching; every lot conserved (filled, cancelled, dropped or resting); time priority within a level; level totals match resting orders. Property tests generate thousands of random order sequences, which finds edge cases (cancel after partial fill, a level emptied and refilled) that hand-written tests miss.

**14. What's unrealistic about this model?**
One liquidity provider, so no competition sets the spread. Trades don't move the value. σ and k are given rather than estimated. Constant latency with no queue race. No fees, rebates or hedging. The informed trader only arbitrages stale quotes. The numbers are illustrations of the mechanisms, not predictions.

**15. If you had another week, what would you add?**
A second, faster market maker to compete on queue position and latency, so spreads come from competition. Parameter estimation for σ and k inside the strategy. A latency-aware AS that skews on *expected* inventory including in-flight orders, which should fix the overshoot at high latency. And a hedge instrument, so inventory risk can be offset rather than only skewed away.
