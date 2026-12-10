# BACKTEST-LIAR report: My Super Bot

```
Strategy: My Super Bot
Backtest Return: +79.6%
Backtest Sharpe: 0.97
Liar Score: 77/100
Verdict: OVERFITTED - DO NOT TRADE
Real Sharpe after correction: -0.51
```

Band: **OVERFITTED LIAR** (70-100). The score is the sum of the weighted failures below; the breakdown is in the appendix.

## Evidence

| Check | Measured | Threshold | Result | What it means |
| --- | --- | --- | --- | --- |
| Deflated Sharpe ratio (edge survives N trials) | 0.148 | 0.95 | **FAIL** | 900 trial(s) tried; expected best-of-N Sharpe with no edge = 1.48 |
| Out-of-sample Sharpe retention | 0.166 | 0.50 | **FAIL** | in-sample Sharpe 0.97; walk-forward out-of-sample 0.16 over 7 unseen windows |
| Probability of backtest overfitting (CSCV) | 0.750 | 0.50 | **FAIL** | 900 variants, 200 CSCV splits |
| Win rate on 1000 surrogate markets | 0.494 | 0.60 | **FAIL** | chance is 0.50; 1000 fake markets |
| Share of folds with a positive Sharpe | 1.000 | 0.60 | pass | 5 sequential folds |
| Enough data to conclude anything | 1050 | 250 | pass | 1050 observations, 864 bars with a position |
| Look-ahead leak (static scan + point-in-time probe) | 0 critical | 0 | pass | 0 critical finding(s), 2 warning(s); prefix stable on 5/5 cuts |

## The backtest as presented

- Observations: 1050 (864 with a position)
- Total return: +79.6%
- CAGR: +15.1%
- Annualised volatility: +15.7%
- Sharpe: 0.97  |  Sortino: 1.48  |  Calmar: 1.19
- Max drawdown: -12.7%
- Hit rate: +52.5%  |  Profit factor: 1.20
- Skew: 0.27  |  Kurtosis: 6.72  |  Lag-1 autocorrelation: 0.022
- t-statistic of the mean: 1.98

## Selection bias

- Variants tried: 900 (mode: select)
- Probabilistic Sharpe ratio (no selection correction): 0.977
- Deflated Sharpe ratio (corrected for 900 trials): 0.148
- Expected best-of-900 Sharpe with **no edge at all**: 1.48
- Real Sharpe after correction (observed minus that hurdle): **-0.51**
- Correction used: deflated Sharpe (Bailey & Lopez de Prado 2014): observed minus SR0

## Test 1: shuffle test (did it memorise the order?)

- Market shuffled, strategy re-run on 1000 shuffled price paths: original Sharpe 0.71, shuffled Sharpe 0.04 (95th percentile 0.69).
- Share of the original Sharpe that shuffling destroyed: 0.946.
- Own-returns shuffle: Sharpe is invariant there (0.71 vs shuffled mean 0.71), because a permutation keeps the mean and the standard deviation. That version of the test cannot kill anything, and this report says so instead of pretending it did.

## Test 2: Monte Carlo (was it luck?)

- 1000 surrogate markets: fresh price paths with the real market's own behaviour (annual volatility +17.8%, average autocorrelation over lags 1-10 -0.0112) and new noise. Drift neutralised: True.
- Method: simulated markets with the sample's own drift, volatility, average autocorrelation, fat tails and volatility clustering.
- Wins (positive Sharpe): **0.494** of them. Chance is 0.50.
- Surrogate Sharpe: median -0.00, 5th percentile -0.65, 95th percentile 0.65.
- Beat simply holding the market on 0.386 of the surrogates.

## Test 3: leak test (did it cheat with the future?)

- Static scan of `example_fake_strategy.py`: 0 critical finding(s), 2 warning(s) across 97 lines.
  - LEAK-005 (line 53, warning): .max() over a whole series is a full-sample statistic
  - LEAK-005 (line 54, warning): .min() over a whole series is a full-sample statistic
- Point-in-time probe: decisions identical on 5 of 5 cuts when future data is appended (1.000).
- One-bar delay: Sharpe 0.71 becomes 0.71 (retained 1.003).

## Out-of-sample

- In-sample: 1050 bars, Sharpe 0.97
- Out-of-sample: 449 bars, Sharpe 0.55, total return +16.6%, max drawdown -16.0%
- Retention (out-of-sample Sharpe / in-sample Sharpe): **0.56**

## Probability of backtest overfitting

- PBO: **0.750** over 200 combinatorially symmetric splits of 900 variants (1050 periods, 10 blocks).
- In-sample winner's mean Sharpe: 0.09, out of sample: -0.02.
- Performance degradation slope (out-of-sample on in-sample): -1.15. A negative slope means the better a variant looked in-sample, the worse it did out of sample.

## Stability and noise

- Fold Sharpes: 0.64, 1.71, 0.33, 1.60, 0.49 (1.000 positive)
- Block-bootstrap 95% interval on the Sharpe: [0.02, 1.82]
- Sign-permutation p-value for a positive mean: 0.019
- Observed max drawdown -12.7% sits at the 0.028 percentile of the same returns in random order

## What this report cannot tell you

- This tool judges a backtest. It cannot detect a strategy that is real today and stops working tomorrow, a leak in a data feed it never sees, or survivorship bias in a price history that was already filtered before it arrived.

## Thresholds used, and where each comes from

| Threshold | Value | Source |
| --- | --- | --- |
| deflated_sharpe_ratio | 0.95 | 5% significance level. Bailey & Lopez de Prado (2014) state the DSR as a probability; 0.95 is the conventional one-sided 5% bar, the same bar a t-test uses. Below it, the backtest cannot be told apart from the best of N zero-edge trials. |
| oos_retention | 0.5 | A convention of this tool, not a published law. Half the edge surviving a split is the point where a strategy still looks worth paper-trading. Below 0.5 the majority of what the backtest showed was the fitting. The number is reported alongside so a reader can apply their own bar. |
| pbo | 0.5 | Chance level. Bailey et al. (2014) define PBO so that a strategy with no edge scores about 0.5; above 0.5 the selection process is worse than a coin flip. |
| monte_carlo_win_rate | 0.6 | The design's own bar (60 to 70 percent). It sits above the 50 percent a strategy with no edge gets by construction, so passing it means beating a coin flip on markets the strategy was never fitted to. |
| stability | 0.6 | A convention of this tool. 0.6 means the edge has to show up in more than half of the sub-periods rather than living in one lucky stretch. |
| min_observations | 250 | One trading year. Below it the sampling error on the Sharpe ratio is larger than any plausible edge, so the other checks have nothing to work with. |
| min_active_observations | 30 | A convention of this tool: fewer than 30 active bars is not a track record. |

## How the score was built

| Component | Weight | Badness (0-1) | Points |
| --- | --- | --- | --- |
| deflated_sharpe | 20 | 0.844 | 16.9 |
| oos_retention | 30 | 0.668 | 20.0 |
| pbo | 20 | 1.000 | 20.0 |
| monte_carlo_win_rate | 20 | 1.000 | 20.0 |
| stability | 7 | 0.000 | 0.0 |
| sample_size | 3 | 0.000 | 0.0 |
| **total** | 100 | | **76.9** |
