Long 1-month ATM S&P 500 call, rolled monthly, notional USD 1m, 99% one-day VaR, 1999-01-07 to 2026-11-27

| Method                            | Sample            |   Days | Exceedance rate   |   Kupiec p |
|:----------------------------------|:------------------|-------:|:------------------|-----------:|
| Delta-normal                      | all days          |   7008 | 0.21 %            |   1.04e-15 |
| Delta-normal                      | stress (VIX > 30) |    633 | 0.47 %            |   0.138    |
| Delta-vega normal                 | all days          |   7008 | 0.83 %            |   0.135    |
| Delta-vega normal                 | stress (VIX > 30) |    633 | 3.00 %            |   4.41e-05 |
| Delta-gamma-vega (HS)             | all days          |   7008 | 1.68 %            |   1.6e-07  |
| Delta-gamma-vega (HS)             | stress (VIX > 30) |    633 | 3.95 %            |   1.62e-08 |
| Full revaluation (HS)             | all days          |   7008 | 1.44 %            |   0.000497 |
| Full revaluation (HS)             | stress (VIX > 30) |    633 | 4.42 %            |   1.79e-10 |
| Full revaluation, vol-scaled (HS) | all days          |   7008 | 1.23 %            |   0.0649   |
| Full revaluation, vol-scaled (HS) | stress (VIX > 30) |    633 | 0.16 %            |   0.00808  |
