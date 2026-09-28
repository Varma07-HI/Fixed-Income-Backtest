# Systematic Fixed-Income Signal & Backtest Framework

End-to-end pipeline on 7 US bond ETFs (SHY, IEI, IEF, TLT, LQD, HYG, TIP): data ingestion (Yahoo Finance prices, FRED 10y-2y spread) -> signals -> portfolio construction -> backtest -> metrics.

## Method
- Signals: 12-1 month cross-sectional momentum, and a duration tilt based on 3-month change in the 10y-2y curve slope (hypothesis: curve flattening favours longer duration)
- Portfolio: inverse-volatility base weights (63-day vol) tilted by the combined signal, long-only
- Backtest: monthly rebalance, weights lagged one day (no look-ahead), 5bp transaction cost per unit of turnover

## Results ([START YEAR]-[END YEAR])

| | Ann. return | Ann. vol | Sharpe | Max drawdown | Turnover |
|---|---|---|---|---|---|
| Strategy | 2.5% | 3.6% | 0.685 | -13.4% | 1.24 |
| Inverse-vol benchmark | 2.4% | 3.5% | 0.687 | -13.0% | 0.71 |
| Equal weight | 3.4% | 5.6% | 0.612 | -18.5% | n/a |

![Equity curve](equity_curve.png)

## Findings
The signal tilts did not improve risk-adjusted returns net of costs: Sharpe is essentially unchanged versus the plain inverse-volatility portfolio, with higher turnover. The equal-weight portfolio earns more but with markedly higher volatility and drawdown.

## Limitations
- ETF proxies rather than futures or cash bonds; simple cost model
- Design choices (tilt strength, volatility window) were fixed in advance, not optimised, and no walk-forward selection was done
- Single strategy variant, single sample period; no statistical tests

## How to run
```
pip install -r requirements.txt
python backtest.py
```
Add `--synthetic` for a quick test on simulated data.