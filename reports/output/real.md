# BACKTEST-LIAR report: Trend Follower

```
Strategy: Trend Follower
Backtest Return: +1606.0%
Backtest Sharpe: 1.54
Liar Score: 0/100
Verdict: LIKELY REAL - STILL VERIFY
Real Sharpe after correction: 1.54
```

Band: **LIKELY REAL** (0-34.99). The score is the sum of the weighted failures below; the breakdown is in the appendix.

## Evidence

| Check | Measured | Threshold | Result | What it means |
| --- | --- | --- | --- | --- |
| Deflated Sharpe ratio (edge survives N trials) | 1.000 | 0.95 | pass | 1 trial(s) tried; expected best-of-N Sharpe with no edge = 0.00 |
| Out-of-sample Sharpe retention | 1.053 | 0.50 | pass | in-sample Sharpe 1.54; walk-forward out-of-sample 1.62 over 8 unseen windows |
| Probability of backtest overfitting (CSCV) | 0.585 | 0.50 | pass | 16 variants, 200 CSCV splits -- reported for information, not scored: this run did not choose its parameters with a search, so there is no selection process to judge |
| Win rate on 1000 surrogate markets | 0.996 | 0.60 | pass | chance is 0.50; 1000 fake markets |
| Share of folds with a positive Sharpe | 0.800 | 0.60 | pass | 5 sequential folds |
| Enough data to conclude anything | 2800 | 250 | pass | 2800 observations, 2581 bars with a position |
| Look-ahead leak (static scan + point-in-time probe) | 0 critical | 0 | pass | 0 critical finding(s), 0 warning(s); prefix stable on 5/5 cuts |

## The backtest as presented

- Observations: 2800 (2581 with a position)
- Total return: +1606.0%
- CAGR: +29.1%
- Annualised volatility: +17.6%
- Sharpe: 1.54  |  Sortino: 2.34  |  Calmar: 0.63
- Max drawdown: -46.0%
- Hit rate: +55.5%  |  Profit factor: 1.31
- Skew: 0.01  |  Kurtosis: 6.05  |  Lag-1 autocorrelation: 0.041
- t-statistic of the mean: 5.12

## Selection bias

- Variants tried: 1 (mode: sensitivity)
- Probabilistic Sharpe ratio (no selection correction): 1.000
- Deflated Sharpe ratio (corrected for 1 trials): 1.000
- Expected best-of-1 Sharpe with **no edge at all**: 0.00
- Real Sharpe after correction (observed minus that hurdle): **1.54**
- Correction used: deflated Sharpe (Bailey & Lopez de Prado 2014): observed minus SR0

## Test 1: shuffle test (did it memorise the order?)

- Market shuffled, strategy re-run on 1000 shuffled price paths: original Sharpe 1.56, shuffled Sharpe 0.15 (95th percentile 0.49).
- Share of the original Sharpe that shuffling destroyed: 0.905.
- Own-returns shuffle: Sharpe is invariant there (1.56 vs shuffled mean 1.56), because a permutation keeps the mean and the standard deviation. That version of the test cannot kill anything, and this report says so instead of pretending it did.

## Test 2: Monte Carlo (was it luck?)

- 1000 surrogate markets: fresh price paths with the real market's own behaviour (annual volatility +18.2%, average autocorrelation over lags 1-10 0.0571) and new noise. Drift neutralised: True.
- Method: simulated markets with the sample's own drift, volatility, average autocorrelation, fat tails and volatility clustering.
- Wins (positive Sharpe): **0.996** of them. Chance is 0.50.
- Surrogate Sharpe: median 1.52, 5th percentile 0.66, 95th percentile 2.44.
- Beat simply holding the market on 0.940 of the surrogates.

## Test 3: leak test (did it cheat with the future?)

- Static scan of `example_real_strategy.py`: 0 critical finding(s), 0 warning(s) across 34 lines.
- Point-in-time probe: decisions identical on 5 of 5 cuts when future data is appended (1.000).
- One-bar delay: Sharpe 1.56 becomes 1.57 (retained 1.006).

## Out-of-sample

- In-sample: 2800 bars, Sharpe 1.54
- Out-of-sample: 1199 bars, Sharpe 1.63, total return +272.1%, max drawdown -34.0%
- Retention (out-of-sample Sharpe / in-sample Sharpe): **1.06**

## Probability of backtest overfitting

- PBO: **0.585** over 200 combinatorially symmetric splits of 16 variants (2800 periods, 10 blocks).
- In-sample winner's mean Sharpe: 0.11, out of sample: 0.09.
- Performance degradation slope (out-of-sample on in-sample): -0.98. A negative slope means the better a variant looked in-sample, the worse it did out of sample.

## Stability and noise

- Fold Sharpes: 0.37, 0.54, 2.61, 4.58, -0.60 (0.800 positive)
- Block-bootstrap 95% interval on the Sharpe: [0.77, 2.28]
- Sign-permutation p-value for a positive mean: 0.001
- Observed max drawdown -46.0% sits at the 1.000 percentile of the same returns in random order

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
| deflated_sharpe | 20 | 0.000 | 0.0 |
| oos_retention | 30 | 0.000 | 0.0 |
| pbo | 20 | n/a | 0.0 |
| monte_carlo_win_rate | 20 | 0.000 | 0.0 |
| stability | 7 | 0.000 | 0.0 |
| sample_size | 3 | 0.000 | 0.0 |
| **total** | 100 | | **0.0** |
