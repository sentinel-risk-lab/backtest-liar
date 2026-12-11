# Where BACKTEST-LIAR sits among the tools you probably already use

Every row below quotes the project's own README, docs or licence file. Where a row says a tool does
not do something, it means that project's own documentation does not describe it. That is a statement
about the docs, not a claim that the project is worse: most of these tools are better than
BACKTEST-LIAR at what they were built for.

| Tool | Licence | What its own docs say it does | Does its own documentation describe a test for overfitting or selection bias? |
| --- | --- | --- | --- |
| BACKTEST-LIAR | MIT | Three tests (shuffle, Monte Carlo over surrogate markets, leak scan with a one-bar delay test), one score from 0 to 100, and a Sharpe deflated for the number of trials you declare | Yes, that is the whole tool |
| MlFinLab (Hudson & Thames) | "all rights reserved" | A toolbox "starting from data structures generation and finishing with backtest statistics", with a "Backtest Overfitting Tools" module | Yes, a module by that name |
| vectorbt | Apache 2.0 with Commons Clause | "Robustness testing: Run walk-forward optimization and generate labels for machine learning workflows" | Describes walk-forward optimisation, not a correction for the number of trials |
| backtesting.py | AGPL-3.0 | A backtesting engine with a "built-in optimizer ... based on SAMBO"; its Quick Start says of an optimised strategy that "in real life optimization, however, do take steps to avoid overfitting" | Warns about it; no test is described |
| QuantStats | Apache-2.0 | "metrics reports, batch plotting, and creating tear sheets that can be saved as an HTML file", with 7 report tearsheets | No |
| pyfolio | Apache-2.0 | "a Python library for performance and risk analysis of financial portfolios ... works well with the Zipline open source backtesting library" | No |

## How to read this table

The column on the right is the only one that separates these tools, and it separates them by question,
not by quality. A backtesting engine answers "what would this rule have done". A tearsheet answers
"how did this series behave". Neither answers "was this series chosen because it behaved", which is
the question a deflated Sharpe ratio and a surrogate-market test are for.

If you already run vectorbt or backtesting.py, the useful thing BACKTEST-LIAR adds is not another
engine: export the returns of the portfolio you selected, tell it how many variants you tried, and it
will tell you how much of that result survives the question.

## Sources

- BACKTEST-LIAR: [README](../README.md), [the three tests](../README.md#the-three-tests), [LICENSE](../LICENSE)
- MlFinLab: [README](https://github.com/hudson-and-thames/mlfinlab) (module list and licence line)
- vectorbt: [README, "Robustness testing"](https://github.com/polakowo/vectorbt#readme), [LICENSE](https://github.com/polakowo/vectorbt/blob/master/LICENSE.md)
- backtesting.py: [README](https://github.com/kernc/backtesting.py#readme), [Quick Start User Guide, "Strategy optimization"](https://kernc.github.io/backtesting.py/doc/examples/Quick%20Start%20User%20Guide.html)
- QuantStats: [README](https://github.com/ranaroussi/quantstats#readme)
- pyfolio: [README](https://github.com/quantopian/pyfolio#readme)

Star counts and activity are deliberately left out: they change weekly and say nothing about whether
a test is the right test.
