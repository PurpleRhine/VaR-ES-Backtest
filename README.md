# market-risk-engine

**Which Value-at-Risk / Expected Shortfall model would have survived a genuine out-of-sample test
through the dot-com bust, the financial crisis, COVID-19 and 2022?**

A market-risk engine in Python that forecasts tomorrow's VaR and ES with eight models, using only
data available today, and backtests every forecast against the loss that actually occurred:
25 years of S&P 500 data, 6,270 daily forecasts per model, four statistical backtests.
Seven models learn from past returns; the eighth uses the option market's own forecast (the VIX),
which links this project to its companion repo
[derivatives-pricing](https://github.com/PurpleRhine/derivatives-pricing).

![Gaussian vs. GARCH-EVT 99% VaR in the 2008 and 2020 crises](figures/crisis_zoom_var99.png)

## Key findings

1. **The textbook Gaussian model fails exactly when it matters.** Its 99% VaR is exceeded on
   2.6% of days instead of 1%, the exceedances cluster in crises, and 27% of all rolling
   250-day windows fall into the Basel *red* zone.
2. **Two ingredients fix most of it: fast-reacting volatility and fat tails.** Volatility alone
   (EWMA, GARCH-normal) or fat tails alone (historical simulation) are not enough. Combining a GARCH
   volatility forecast with the empirical residual distribution (filtered historical simulation) or
   an extreme-value tail (GARCH-EVT) brings the 99% exceedance rate down to 1.23% and 1.07%.
3. **At the regulatory 97.5% ES level, filtered HS and GARCH-EVT pass every test**: correct
   exceedance rate, independent exceedances and the Acerbi–Székely ES test.
4. **No model that learns only from past returns passes everything at 99%.** GARCH-EVT hits the
   target rate (Kupiec p = 0.59), passes the ES test and never enters the Basel red zone, but its
   exceedances still cluster on consecutive crash days (Christoffersen p = 0.006). Crashes like
   2008 and 2020 move faster than a daily volatility model can adapt.
5. **The option market's forecast passes at 99% - but it is expensive insurance.** A VaR built
   from nothing but the previous day's VIX passes all tests at 99% (0.77% exceedances, no
   clustering, conservative ES). At 95% it is far too cautious (3.0% instead of 5%), because the
   VIX contains the variance risk premium: it exceeded realised volatility on 83% of days.
6. **For an option position, the estimation window matters more than the Greeks.** Even exact
   full revaluation fails in stress periods when it uses unscaled historical scenarios. Scaling the
   scenarios by the current implied volatility fixes this (see *Option-book risk* below).

![Exceedance rates and backtest results per model](figures/backtest_heatmap.png)

## Results: 99% VaR / ES, S&P 500, 2001-12-27 to 2026-11-27

| Model | Exceedances | Rate (target 1 %) | Kupiec p | Christoffersen p | ES test Z2 | Basel red windows |
|:--|--:|--:|--:|--:|--:|--:|
| Gaussian (rolling 1 year) | 163 | 2.60 % | 2.8e-26 | 5.1e-06 | −2.27 | 27 % |
| EWMA (RiskMetrics, λ = 0.94) | 140 | 2.23 % | 3.1e-17 | 0.138 | −1.69 | 10 % |
| Historical simulation | 92 | 1.47 % | 5.1e-04 | 4.2e-04 | −0.69 | 7 % |
| GARCH(1,1), normal | 135 | 2.15 % | 1.8e-15 | 0.253 | −1.52 | 15 % |
| GARCH(1,1), Student-t | 102 | 1.63 % | 4.8e-06 | 0.032 | −0.75 | 2 % |
| **Filtered historical simulation** | 77 | **1.23 %** | 0.080 | 0.017 | **−0.27** | 4 % |
| **GARCH-EVT** | 67 | **1.07 %** | **0.589** | 0.006 | **−0.11** | **0 %** |
| **VIX-implied** (option market) | 48 | **0.77 %** | 0.052 | **0.057** | +0.16 | **0 %** |

Z2 is the Acerbi–Székely (2014) ES statistic: 0 is perfect, below about −0.70 the ES is rejected at
the 5% level. Full results for 95%, 97.5% and 99% are in [`results/backtest_summary.csv`](results/backtest_summary.csv).

<table>
<tr>
<td><img src="figures/qq_plots.png" alt="QQ plots"></td>
<td><img src="figures/tail_fit_evt.png" alt="Tail fit with extreme value theory"></td>
</tr>
<tr>
<td><img src="figures/garch_volatility.png" alt="GARCH volatility"></td>
<td><img src="figures/basel_traffic_light.png" alt="Basel traffic light"></td>
</tr>
</table>

* **QQ plots:** daily returns have far fatter tails than a normal distribution. GARCH removes most
  of this (volatility clustering), but the left tail of the residuals is still fat.
* **Tail fit:** above the 90% threshold a generalised Pareto distribution describes the residual
  losses well, while the normal distribution underestimates a 4-sigma day by orders of magnitude.
* **Volatility:** volatility clusters in crises; a shock decays over weeks, not days.
* **Basel traffic light:** share of rolling 250-day windows with 0–4 (green), 5–9 (yellow) or
  10+ (red) exceedances of the 99% VaR.

## Connection to option markets: risk-neutral (Q) vs. historical (P) forecasts

The seven historical models estimate tomorrow's risk from past returns (the real-world measure P).
Option prices contain a second, forward-looking forecast (the risk-neutral measure Q): the VIX is
the 30-day implied volatility of S&P 500 options. The companion repo
[derivatives-pricing](https://github.com/PurpleRhine/derivatives-pricing) extracts the full
risk-neutral distribution from SPX options and shows that the market prices a much fatter left
tail than the normal distribution; here the same information is used as a VaR model.

![Implied vs. forecast vs. realised volatility](figures/implied_vs_realised_vol.png)

*Top: the VIX (Q), the GARCH forecast from past returns (P) and the volatility actually realised
over the next 21 days. Bottom: the VIX was above realised volatility on 83% of days - the variance
risk premium that option sellers earn (in the companion repo, selling delta-hedged one-month calls
at the VIX earned 45 bp per month). Only at the start of crashes (2008, 2020, 2025) was realised
volatility higher than anyone expected.*

| VIX-implied VaR | 95 % | 97.5 % | 99 % |
|:--|--:|--:|--:|
| Exceedance rate (target) | 3.05 % (5 %) | 1.56 % (2.5 %) | 0.77 % (1 %) |
| Kupiec p | 2e-14 | 3e-07 | 0.052 |
| Christoffersen p | 0.62 | 0.09 | 0.057 |
| ES test Z2 | +0.36 | +0.33 | +0.16 |

*The market's forecast is too cautious in the body of the distribution but right in the far tail:
the risk premium inflates moderate quantiles, while extreme losses really are as likely as option
buyers fear. A positive Z2 means the ES is conservative, never too low.*

![Rolling one-year exceedance rate](figures/rolling_exceedance_rate.png)

*When do models fail? The Gaussian and historical-simulation VaR breach the Basel red zone (more
than 4% exceedances in 250 days) in every crisis because they react slowly; GARCH-EVT and the
VIX-implied model also see more exceedances in 2008 and 2020, but never enter the red zone.*

![Forecast loss distributions on two crash days](figures/crash_day_forecasts.png)

*What each model expected the evening before two of the worst days of the sample. On 15 October 2008
(loss USD 90k on USD 1m) and 16 March 2020 (USD 120k), the Gaussian model with one year of history
still expected a calm market. GARCH, the VIX and the filtered scenarios had already widened the
distribution after the first shocks: the realised losses are extreme for all of them, but no longer
impossible.*

## Option-book risk

How good are Greeks-based approximations for the risk of an option position? Position: a long
one-month at-the-money S&P 500 call (notional USD 1m), rolled monthly, valued with Black–Scholes.
The VIX serves as implied volatility, the 13-week T-bill yield as interest rate. Risk factors are
the log index level and the implied volatility, as in the variance-covariance method.

![Option risk](figures/option_risk.png)

| Method (99% one-day VaR) | All days | Stress days (VIX > 30) |
|:--|--:|--:|
| Delta-normal | 0.21 % | 0.47 % |
| Delta-vega normal (variance-covariance) | 0.83 % | 3.00 % |
| Delta-gamma-vega, historical scenarios | 1.68 % | 3.95 % |
| Full revaluation, historical scenarios | 1.44 % | 4.42 % |
| **Full revaluation, volatility-scaled scenarios** | **1.23 %** | 0.16 % |

* For a **long** call, delta-only VaR is too conservative: positive gamma dampens losses, which a
  linear model ignores.
* Adding gamma cuts the approximation error of the daily loss by roughly a factor of four far
  from expiry, but in the last two to three days before expiry both approximations break down.
* In stress periods every method based on an unscaled one-year window fails, even exact
  revaluation. Rescaling past index moves by today's implied volatility (Hull & White, 1998)
  passes the full-sample Kupiec test (p = 0.065) and turns conservative in stress periods.

Details: [`results/option_risk_summary.md`](results/option_risk_summary.md).

## Method

* Log-return X_t = log S_t − log S_{t−1}; loss of a position with constant value V:
  L_t = V (1 − e^{X_t}).
* **No look-ahead:** the forecast for day *t* uses only data up to day *t−1*. This is enforced by
  tests that put an artificial crash on day *k* and check that no forecast up to day *k* changes.
* **Gaussian:** X ~ N(μ, σ²) from the last 252 days; exact closed-form VaR and ES of L.
* **EWMA:** σ²_t = λσ²_{t−1} + (1 − λ)X²_{t−1}, λ = 0.94, normal innovations.
* **Historical simulation:** the last 252 returns are the scenarios; empirical quantile and tail mean.
* **GARCH(1,1):** σ²_t = ω + a ε²_{t−1} + b σ²_{t−1}, estimated by maximum likelihood (normal or
  standardised Student-t) on a rolling 1,000-day window and **re-estimated every 21 days**; between
  re-estimations σ_t is updated daily with fixed parameters.
* **Filtered HS:** scenarios μ + σ_t Z_i with the standardised GARCH residuals Z_i of the window.
* **GARCH-EVT** (McNeil & Frey, 2000): generalised Pareto distribution fitted by maximum likelihood
  to the 10% largest residual losses of each window; VaR and ES from the peaks-over-threshold formulas.
* **Backtests:** Kupiec proportion-of-failures (and exact binomial) test, Christoffersen
  independence test, Acerbi–Székely Z2 test for ES, Basel traffic light.

**Limitations.** A single index rather than a diversified portfolio; for the Student-t and EVT
models the ES is mapped through the loss operator, a slightly conservative approximation that is
negligible for daily returns; the option study uses the VIX as a proxy for the implied volatility
of a one-month at-the-money option and ignores dividends; the Acerbi–Székely critical value is the
approximate, distribution-robust value reported in their paper.

## Roadmap

- [x] Data pipeline, log-returns and loss operator
- [x] Gaussian, EWMA, historical simulation, GARCH-normal, GARCH-t, filtered HS, GARCH-EVT
- [x] Kupiec, Christoffersen, Acerbi–Székely, Basel traffic light
- [x] Option-book risk: delta-normal vs. delta-gamma-vega vs. full revaluation
- [x] Market-implied VaR from the VIX and implied vs. realised volatility
- [ ] Survivorship-bias-free US equity portfolio with Sharadar data (needs a data licence key)

## Project structure

```
src/riskengine/
    data.py       download and load prices (Yahoo Finance)
    returns.py    log-returns and loss operator
    garch.py      GARCH(1,1) maximum likelihood, rolling out-of-sample filtering
    models.py     the eight VaR/ES models (seven historical, one VIX-implied)
    backtest.py   Kupiec, Christoffersen, Acerbi-Szekely, Basel traffic light
    options.py    Black-Scholes, Greeks and option VaR methods
    plotting.py   shared style and all figures
scripts/
    run_model_comparison.py   all models, all backtests, README figures and tables
    run_option_risk.py        option-book study
    run_gaussian_backtest.py  minimal pipeline with the baseline model
tests/            25 pytest tests: formulas, parameter recovery, no look-ahead, test statistics
results/          generated tables
figures/          generated figures
```

## Reproduce

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
pytest
python scripts/run_model_comparison.py   # about one minute
python scripts/run_option_risk.py
```

Data: daily closing levels of the S&P 500 (^GSPC), VIX (^VIX) and 13-week T-bill yield (^IRX) from
Yahoo Finance, downloaded by the scripts and not redistributed.

## References

* Acerbi, C. & Székely, B. (2014). Backtesting Expected Shortfall. *Risk*.
* Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
* Hull, J. & White, A. (1998). Incorporating volatility updating into the historical simulation method for VaR. *Journal of Risk*.
* Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
* McNeil, A. & Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance*.
* McNeil, A., Frey, R. & Embrechts, P. (2015). *Quantitative Risk Management*. Princeton University Press.
