![A fake bot scores 77/100 OVERFITTED; a real strategy scores 0/100 LIKELY REAL](docs/4-hero.png)

# BACKTEST-LIAR
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sentinel-risk-lab/backtest-liar/blob/main/notebooks/backtest_liar_demo.ipynb)

![tests: 87 passed](https://img.shields.io/badge/tests-87%20passed-brightgreen)
![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![MIT](https://img.shields.io/badge/license-MIT-lightgrey)

**A lie detector for trading strategies.** Not a trading bot. A judge.

You have a backtest that says +180% and a Sharpe of 3.2. Before you risk money on it, this tool puts it on trial with three tests and prints one number from 0 to 100 that ends the argument.

```bash
git clone https://github.com/sentinel-risk-lab/BACKTEST-LIAR.git
cd BACKTEST-LIAR
pip install -r requirements.txt
python main.py run          # both examples, about 5 seconds
```

Two strategies, one pipeline. A bot that searched 900 configurations and reported the best one scores **77/100, OVERFITTED - DO NOT TRADE**. A 50/200 trend rule whose parameters were fixed in advance scores **0/100, LIKELY REAL - STILL VERIFY**.

```
Strategy: My Super Bot
Backtest Return: +79.6%
Backtest Sharpe: 0.97
Liar Score: 77/100
Verdict: OVERFITTED - DO NOT TRADE
Real Sharpe after correction: -0.51
```

A backtest is a claim about the past dressed up as a claim about the future.
Most of the ones that look spectacular are spectacular because of how they were
built, not because of anything in the market: a parameter search run against
noise, a rule that was re-run until it worked, a loop that read the next bar.
This tool finds those three things and tells you which one you are holding.

## See it run

![BACKTEST-LIAR scoring both examples: 77/100 for the searched bot, 0/100 for the fixed-parameter rule](assets/demo.gif)

Fifteen seconds of the real run on a clean checkout: the searched bot with its evidence table, then
the fixed-parameter rule on a trending market.

## The three tests

**Test 1: the shuffle test. Did it just memorise the order?**

The strategy is re-run on price paths built from the same returns in a shuffled
order. A real edge depends on structure in the prices; shuffled prices have
none, so the edge dies. A strategy that was reading the future keeps working,
because the future is still inside the series it reads.

There is a version of this test that cannot work, and the tool says so rather
than quietly using it. Shuffling the *strategy's own returns* cannot change its
Sharpe ratio, because a permutation preserves the mean and the standard
deviation. `return_order_shuffle` reports that invariance explicitly, and the
shuffle is used for the question order does affect: the drawdown path.

The shuffle is i.i.d. by default: single returns, drawn without replacement, so
every kind of serial dependence goes at once, volatility clustering included.
That is the strongest null, and it is unfair to one kind of honest strategy. An
edge that comes from regime persistence is judged against a world where regimes
do not exist, so it can be scored as overfit when it is not. `--block-shuffle`
rebuilds the path from contiguous blocks instead, using the same moving-block
scheme as the Sharpe bootstrap, `--block-size` bars long (default
`ceil(n**(1/3))`). Dependence up to a block survives, and the test asks the
narrower question: is there structure beyond short-range dependence? Choose the
block length from the horizon the strategy trades on, not from the result. Too
long a block and a strategy that memorised a stretch of history can pass; too
short a block and it is the i.i.d. test again. `--block-size` also sets the
block length of the Sharpe bootstrap, which was a Python argument before.

**Test 2: the Monte Carlo test. Was it just luck?**

The tool builds 1,000 fake markets with the same behaviour as the real one --
same volatility, same average autocorrelation, same fat tails, same volatility
clustering -- draws fresh noise for each, and runs the same strategy on all of
them.

A real edge wins on most of them. A strategy that was lucky once wins about
half, which is a coin flip, which is the point. The pass bar is 60%, and chance
is 50%, so the number to read these against is 50, not 0.

**Test 3: the leak test. Did it cheat with the future?**

Three ways in, because a scanner alone is not enough:

* a static scan of the strategy's code for the eight patterns that produce
  look-ahead bias, including the design's own example (deciding on a bar's
  close and trading that same bar's open);
* a one-bar delay: re-run with every signal arriving one bar late. A causal
  strategy keeps most of its edge; a strategy trading on the bar's own return
  loses nearly all of it;
* a point-in-time probe: give the strategy the data up to time t, ask what it
  decides at t, then give it the data up to t+60 and ask again. A causal
  strategy answers identically. One that reads a full-sample statistic answers
  differently, and that difference is the leak, observed rather than inferred.

## The Liar Score

Every check produces a badness in [0, 1] measured against its own published
threshold, multiplied by a weight, and the weighted total is the score. A score
of 0 means nothing failed. 100 means everything failed as hard as it can.

| Score | Band | Verdict line |
| --- | --- | --- |
| 0 to 34.99 | LIKELY REAL | `LIKELY REAL - STILL VERIFY` |
| 35 to 69.99 | SUSPICIOUS | `SUSPICIOUS - BE CAREFUL` |
| 70 to 100 | OVERFITTED LIAR | `OVERFITTED - DO NOT TRADE` |

The design asked for 0-30 real, 40-70 suspicious, 70-100 liar, which leaves
30-40 undefined and overlaps at 70. The real/suspicious line goes at **35**,
the midpoint of that undefined gap. The overlap at 70 goes to the **liar** band
because a strategy sitting on 70 has already failed the deflated-Sharpe check
outright, which is the heaviest single piece of evidence in the score. The
bands are total: every score from 0 to 100 lands in exactly one.

| Component | Weight | Why that weight |
| --- | --- | --- |
| Deflated Sharpe ratio | 20 | The only check that prices in how many variants were tried. It cannot carry the most: for a search over pure noise the best variant lands at about the expected maximum by construction, so a pure-noise search scores around 0.5 here rather than 0. |
| Out-of-sample retention | 30 | The most direct evidence there is: what survived when the data stopped being the data the parameters were fitted to. Measured walk-forward over eight unseen windows, not one split. |
| Probability of backtest overfitting | 20 | Judges the selection process itself. Chance is 0.5. |
| Surrogate-market win rate | 20 | Asks whether the edge survives fresh noise. Chance is 0.5. |
| Fold stability | 7 | Catches an edge that lives in one lucky stretch. A short sample can fail it honestly, so it is a warning-weight check. |
| Sample size | 3 | Bookkeeping. Failing it means the other tests cannot conclude anything. |

A critical look-ahead finding sets the score to **at least 85** regardless of
the other checks, because a track record built on the future is worth nothing
and there is nothing to weigh it against.

## "Real Sharpe after correction"

That line is not decoration. It is the deflated Sharpe ratio's own arithmetic,
turned back into a Sharpe:

```
Real Sharpe after correction = observed Sharpe - SR0
SR0 = expected maximum Sharpe of N zero-edge trials
    = sqrt(V) * [ (1-g)*Z^-1(1 - 1/N) + g*Z^-1(1 - 1/(N*e)) ]
```

with V the variance of the Sharpe ratios of the N trials tried and g the
Euler-Mascheroni constant (Bailey & Lopez de Prado, *The Deflated Sharpe Ratio*,
Journal of Portfolio Management 40(5), 2014). SR0 is what the best of N
strategies with no edge at all would have shown by luck. Subtract it and you
have the part of the reported Sharpe that the search does not explain.

With no search (N = 1) SR0 is zero and the correction changes nothing. It can
be negative, and a negative value means the whole reported edge is smaller than
what a search of that size produces from pure noise. In the example above the
reported Sharpe is 0.97 and the best-of-900 hurdle is 1.48, so the correction
is -0.51: there is nothing left to trust.

## The two examples, run end to end

Both strategies go through the same pipeline. The fake is judged on a market
with **no predictable structure** (same volatility, same fat tails, same
volatility clustering, nothing to find), because that is the honest test of a
claimed edge. The real one is judged on a market that **does** have serial
dependence, because a trend follower needs something to follow.

The tool is not a trend-rule detector. Point the real strategy at the null
market and it earns nothing: -3.5% over 2,800 bars, a Sharpe of 0.07, and a
deflated Sharpe of 0.593. It scores 29/100, which is the tool being honest
about a different question: a strategy with no edge is not lying, it is simply
empty, and the report says so in the evidence rather than dressing it up as a
verdict. Read the Liar Score as "is this backtest honest", never as "will this
make money".

### The fake: "My Super Bot"

A random search over 900 rule configurations from four families (moving
average, momentum, mean reversion, breakout), with the best in-sample variant
reported as if it were one strategy. Nothing is planted in the code: every
number it reports is real, and it made that money on that data. What it hides
is the 900 tries.

```
Strategy: My Super Bot
Backtest Return: +79.6%
Backtest Sharpe: 0.97
Liar Score: 77/100
Verdict: OVERFITTED - DO NOT TRADE
Real Sharpe after correction: -0.51
```

| Check | Measured | Threshold | Result |
| --- | --- | --- | --- |
| Deflated Sharpe ratio | 0.148 | 0.95 | FAIL |
| Out-of-sample retention (walk-forward, 7 windows) | 0.166 | 0.50 | FAIL |
| Probability of backtest overfitting | 0.750 | 0.50 | FAIL |
| Surrogate-market win rate (1,000 markets) | 0.494 | 0.60 | FAIL |
| Fold stability | 1.000 | 0.60 | pass |
| Sample size (1,050 bars) | 1050 | 250 | pass |
| Look-ahead leak | 0 critical | 0 | pass |

Four of the five weighted checks fail, and the one that passes is the one that
a search over noise cannot help but pass: five sequential folds of a smooth
curve are all positive. The reported Sharpe of 0.97 is below the 1.48 that the
best of 900 zero-edge trials would have shown, and on 1,000 fake markets with
the same behaviour the strategy wins 49.4% of the time, which is a coin flip.

### The real: "Trend Follower"

A 50/200 moving-average crossover, long/short, parameters fixed in advance.
Boring on purpose: the difference between this file and the fake one is not a
better rule, it is a rule whose parameters were not fitted to the answer.

```
Strategy: Trend Follower
Backtest Return: +1606.0%
Backtest Sharpe: 1.54
Liar Score: 0/100
Verdict: LIKELY REAL - STILL VERIFY
Real Sharpe after correction: 1.54
```

| Check | Measured | Threshold | Result |
| --- | --- | --- | --- |
| Deflated Sharpe ratio | 1.000 | 0.95 | pass |
| Out-of-sample retention (walk-forward, 8 windows) | 1.053 | 0.50 | pass |
| Probability of backtest overfitting | 0.585 | 0.50 | not scored (no search) |
| Surrogate-market win rate (1,000 markets) | 0.996 | 0.60 | pass |
| Fold stability | 0.800 | 0.60 | pass |
| Sample size (2,800 bars) | 2800 | 250 | pass |
| Look-ahead leak | 0 critical | 0 | pass |

The probability of backtest overfitting is reported but **not scored** here,
and that is a deliberate rule rather than a convenience. PBO judges a selection
process. This strategy did not select: its sixteen neighbouring settings are a
sensitivity check, and ranking near-identical variants is a coin flip by
construction, which is exactly what 0.585 shows. Scoring that number would
punish a strategy for a search that never happened.

### Reproduce all of it

```bash
git clone https://github.com/sentinel-risk-lab/backtest-liar.git
cd backtest-liar
pip install -r requirements.txt
python main.py run                    # both examples, ~5 seconds
python -m pytest tests -q             # 99 tests
```

`python main.py run --strategy fake`, `--strategy real`, `--json`, `--sims`,
`--seed`, `--bars` and `--block-shuffle`/`--block-size` all work. The full
console output of the run above is
committed as [`RUN_OUTPUT.txt`](RUN_OUTPUT.txt) and the per-strategy reports as
`reports/output/*.md`, so you can read the result without installing anything.

### Judge your own backtest

```bash
python main.py analyze --returns-file my_returns.csv --n-trials 500
```

`--n-trials` is how many variants you tried before the one you are showing. The
tool cannot know that number and cannot detect an understatement of it; the
deflated Sharpe prices in only the trials you declare.

## Thresholds, and where each comes from

| Threshold | Value | Source |
| --- | --- | --- |
| Deflated Sharpe ratio | 0.95 | 5% significance, the conventional one-sided bar (Bailey & Lopez de Prado 2014) |
| Out-of-sample retention | 0.50 | A convention of this tool, not a published law: half the edge surviving is where a strategy still looks worth paper-trading |
| Probability of backtest overfitting | 0.50 | Chance level by the definition of PBO (Bailey, Borwein, Lopez de Prado & Zhu 2014) |
| Surrogate-market win rate | 0.60 | The design's own bar, 60-70%; chance is 0.50 |
| Fold stability | 0.60 | A convention of this tool: the edge has to show up in more than half the sub-periods |
| Minimum observations | 250 | One trading year; below it the sampling error exceeds any plausible edge |
| Minimum active bars | 30 | A convention: fewer than 30 bars holding a position is not a track record |

Every threshold is in `core/liar_detector.py::DEFAULT_THRESHOLDS` with its
source, printed in every report, and printed next to the value it judged.

## How much a single verdict is worth

One 70/30 split, or one set of 1,000 fake markets, is one draw. Run the same
fake strategy on six different markets from the same generator and the score
moves:

| Seed | 42 | 7 | 13 | 99 | 2024 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| **fake** (900-config search, null market) | 77 | 81 | 59 | 59 | 39 | 46 |
| **real** (50/200 trend, trending market) | 0 | 0 | 0 | 0 | 0 | 0 |

The real strategy scores 0 in every seed because all of its evidence points the
same way. The fake moves between 39 and 81, and that movement is itself a
finding: on a market with nothing in it, every test is a coin-flip-scale
measurement, and a backtest whose verdict flips when you change the noise was
never evidence in the first place. The default documented run (seed 42) puts it
in the overfitted band at 77; two of six seeds reach that band and four land in
suspicious. Read a single verdict as a strong prior, not a proof.

## What this cannot detect

* **A strategy that is real today and stops working tomorrow.** Every test here
  is about the past it was given.
* **A leak in a data feed it never sees.** The static scan reads the strategy's
  code, not the vendor's point-in-time correctness.
* **Survivorship bias in a price history that arrived already filtered.** If
  the dead companies were removed before the data reached you, the backtest is
  broken before this tool touches it.
* **An understated trial count.** Pass `--n-trials 1` for a search of 10,000
  and the deflated Sharpe will believe you.
* **A live edge that is smaller than costs.** No transaction costs are modelled
  here; a strategy with a 0.3 Sharpe gross can be a loser net.

## Layout

```
BACKTEST-LIAR/
├── main.py                     CLI: run the examples, analyse your own returns
├── core/
│   ├── liar_detector.py        the judge: checks, weights, score, verdict
│   ├── monte_carlo.py          shuffle test, surrogate markets, bootstrap
│   ├── leak_checker.py         static scan, delay test, point-in-time probe
│   └── metrics.py              Sharpe, drawdown, PSR, DSR, CSCV helpers
├── strategies/                 the contract, plus one honest and one fitted strategy
├── data/generator.py           markets with and without predictable structure
├── notebooks/                  Colab demo: both examples, evidence, verdicts
├── reports/report_generator.py the six-line answer and the full evidence report
└── tests/test_liar.py          87 tests

`docs/comparison.md` is not in the tree above because it is prose, not code: it compares this
project with the tools people already use, quoting each one's own documentation.
```

## References

* Bailey, D. H. and Lopez de Prado, M. (2012). *The Sharpe Ratio Efficient
  Frontier.* Journal of Risk 15(2), 3-44.
* Bailey, D. H. and Lopez de Prado, M. (2014). *The Deflated Sharpe Ratio.*
  Journal of Portfolio Management 40(5), 94-107.
* Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2014). *The
  Probability of Backtest Overfitting.* Journal of Computational Finance.
* Lo, A. W. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts
  Journal 58(4), 36-52.
* Politis, D. N. and Romano, J. P. (1994). *The Stationary Bootstrap.* JASA
  89(428), 1303-1313.

MIT licensed. Use it before you fund it, not after.

## Where this sits among the other tools

The tools people already use, and what each one's own docs say it does, quoted row by row:
[docs/comparison.md](docs/comparison.md).
