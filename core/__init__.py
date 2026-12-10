"""Core statistical engine of BACKTEST-LIAR."""

from .liar_detector import BacktestResult, LiarDetector, Verdict, DEFAULT_THRESHOLDS
from .metrics import (
    deflated_sharpe_ratio,
    expected_maximum_sharpe,
    max_drawdown,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)
from .monte_carlo import MonteCarlo
from .leak_checker import LeakChecker

__all__ = [
    "BacktestResult",
    "LiarDetector",
    "Verdict",
    "DEFAULT_THRESHOLDS",
    "MonteCarlo",
    "LeakChecker",
    "sharpe_ratio",
    "max_drawdown",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "expected_maximum_sharpe",
]
