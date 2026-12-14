# Base case: 400 seeds, mean ± 95% CI

| Metric | naive | avellaneda_stoikov | flow_aware |
|---|---|---|---|
| Final P&L (ticks) | 1,164 ± 177 | 1,171 ± 67 | 1,400 ± 62 |
| Per-run Sharpe | 0.80 ± 0.11 | 2.16 ± 0.14 | 2.77 ± 0.15 |
| Max drawdown | 1,766 ± 85 | 548 ± 28 | 459 ± 24 |
| Inventory mean | 0.12 ± 0.27 | 0.01 ± 0.04 | 0.00 ± 0.04 |
| Inventory std | 5.30 ± 0.09 | 1.95 ± 0.03 | 1.72 ± 0.03 |
| Lots filled / min | 46.9 ± 0.3 | 44.7 ± 0.2 | 35.1 ± 0.3 |
| Fill ratio | 0.051 ± 0.000 | 0.043 ± 0.000 | 0.037 ± 0.000 |
| Quoted spread (ticks) | 21.0 ± 0.0 | 25.3 ± 0.0 | 31.8 ± 0.1 |
| Informed share of fills | 0.218 ± 0.002 | 0.214 ± 0.002 | 0.211 ± 0.002 |
| Spread capture | 2,874 ± 27 | 2,665 ± 26 | 2,672 ± 28 |
| Adverse selection (10 s) | -1,800 ± 94 | -1,520 ± 69 | -1,305 ± 57 |
| Inventory P&L | 90 ± 171 | 27 ± 52 | 33 ± 47 |
| Markout 10 s / lot | 2.28 ± 0.21 | 2.57 ± 0.17 | 3.92 ± 0.19 |

P&L std across seeds: naive 1,805, avellaneda_stoikov 685, flow_aware 636

Paired P&L difference flow_aware - avellaneda_stoikov: 229 ± 29

Paired P&L difference flow_aware - naive: 236 ± 159

Paired P&L difference avellaneda_stoikov - naive: 7 ± 160

Full suite: 72800 runs in 236.0 s on 15 workers.
