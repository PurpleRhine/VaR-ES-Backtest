# market-risk-engine

**Which Value-at-Risk / Expected Shortfall model would have survived a genuine out-of-sample test
through the dot-com crash, the financial crisis, COVID-19 and 2022?**

This project builds a small market-risk engine in Python: every model forecasts tomorrow's VaR and ES
using only data available today, and every forecast is backtested against the loss that actually
occurred. *Work in progress.*

![Rolling Gaussian 99% VaR/ES for the S&P 500](figures/gaussian_var_sp500.png)

## Current result: the Gaussian baseline fails in the tail

Rolling one-year Gaussian VaR on the S&P 500 (position USD 1m, 7,018 daily forecasts, 1999–2026):

| Level | Exceedances | Observed rate | Expected rate | Kupiec p-value |
|---|---|---|---|---|
| 95 % | 389 | 5.54 % | 5 % | 0.040 |
| 99 % | 172 | 2.45 % | 1 % | 6.6 × 10⁻²⁵ |

At 99 % the loss exceeds the Gaussian VaR **2.5 times as often as it should**, and the exceedances
cluster in crises (2008, 2020). Two reasons: daily returns have fatter tails than the normal
distribution, and a one-year window reacts too slowly to volatility shocks. The next models address
exactly these two weaknesses.

## Roadmap

- [x] Data pipeline, log-returns and loss operator
- [x] Rolling Gaussian VaR/ES (baseline), Kupiec and binomial backtests
- [ ] EWMA (RiskMetrics), historical and filtered historical simulation
- [ ] GARCH(1,1) estimated by maximum likelihood (normal and Student-t)
- [ ] Extreme value theory (POT/GPD) and GARCH-EVT, re-estimated out of sample
- [ ] Christoffersen independence test, Acerbi–Székely ES test, Basel traffic light
- [ ] Survivorship-bias-free US equity portfolio (Sharadar)
- [ ] Option-book risk: delta-normal vs. delta-gamma-vega vs. full revaluation

## Method

* Log-return on day *t*: X_t = log S_t − log S_{t−1}
* Loss of a position with constant value V: L_t = V (1 − e^{X_t})
* Forecast for day *t* uses only returns up to day *t−1* (tested in `tests/test_models.py`)
* Gaussian model: X ~ N(μ, σ²) with μ, σ from the last 252 trading days, so that
  VaR_α = V (1 − e^{μ − σ z_α}) and ES_α = V (1 − e^{μ + σ²/2} Φ(−z_α − σ) / (1 − α))

## Project structure

```
src/riskengine/   data.py, returns.py, models.py, backtest.py, plotting.py
tests/            pytest tests (formulas, no look-ahead, backtest statistics)
scripts/          run_gaussian_backtest.py, check_data.py
figures/          generated figures
data/             downloaded prices (not version-controlled)
```

## Reproduce

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
pytest
python scripts/run_gaussian_backtest.py
```

Data: daily S&P 500 index levels from Yahoo Finance (downloaded by the script, not redistributed).
