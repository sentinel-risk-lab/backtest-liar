"""
strategies.example_fake_strategy
================================

A strategy that is not a lie about its own arithmetic and is a lie about its
future. Every number it reports is real: it made that money on that data. What
it hides is how many times it was re-run before it did.

It is a random search over 900 rule configurations drawn from four families --
moving-average crossovers, momentum, mean reversion and breakouts -- with the
best in-sample variant reported as "the strategy". Nothing is planted in the
code to make it fail. Take the search away, fix the parameters in advance, and
the same machinery is an ordinary trading rule.

This is the shape of most strategies sold on trading forums and Discord: a real
rule, a real backtest, and a parameter choice that was never disclosed. The
search is not a detail of the method, it *is* the method, and it is the reason
the reported Sharpe cannot be read as a claim about the future.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from . import BaseStrategy, sma

__all__ = ["ExampleFakeStrategy"]

#: How many configurations the search tries. Large enough to look like an
#: automated strategy search, which is what it is.
N_CONFIGS = 900


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling standard deviation, NaN until the window is full."""
    v = np.asarray(values, dtype=float).ravel()
    out = np.full(v.size, np.nan)
    if v.size < window:
        return out
    csum = np.cumsum(np.insert(v, 0, 0.0))
    csum2 = np.cumsum(np.insert(v * v, 0, 0.0))
    n = float(window)
    mean = (csum[window:] - csum[:-window]) / n
    var = np.maximum((csum2[window:] - csum2[:-window]) / n - mean ** 2, 0.0)
    out[window - 1:] = np.sqrt(var)
    return out


class ExampleFakeStrategy(BaseStrategy):
    """Best of 900 randomly drawn rules, reported as if it were one strategy."""

    name = "My Super Bot"
    description = ("random search over 900 rule configurations (moving average, momentum, "
                   "mean reversion, breakout), best in-sample variant reported")
    default_params: Dict[str, Any] = {
        "family": "ma", "p1": 20, "p2": 100, "sign": 1, "threshold": 0.0,
    }
    selection_mode = "select"

    # -- the rule itself ---------------------------------------------------
    def generate_signals(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        p = np.asarray(prices, dtype=float).ravel()
        family = self._params["family"]
        p1 = int(self._params["p1"])
        p2 = int(self._params["p2"])
        sign = 1.0 if self._params.get("sign", 1) >= 0 else -1.0
        threshold = float(self._params.get("threshold", 0.0))

        logp = np.log(p)
        ret = np.zeros(p.size)
        ret[1:] = np.diff(logp)

        if family == "ma":
            fast, slow = sma(p, p1), sma(p, p2)
            ready = np.isfinite(fast) & np.isfinite(slow)
            raw = np.zeros(p.size)
            raw[ready & (fast > slow)] = 1.0
            raw[ready & (fast <= slow)] = -1.0
        elif family == "momentum":
            window = int(p1)
            cum = np.full(p.size, np.nan)
            if p.size > window:
                cum[window:] = logp[window:] - logp[:-window]
            raw = np.sign(np.nan_to_num(cum, nan=0.0))
            raw[: window] = 0.0
        elif family == "reversion":
            window = int(p1)
            mean = sma(logp, window)
            sd = _rolling_std(logp, window)
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.where((sd > 0) & np.isfinite(sd), (logp - mean) / sd, 0.0)
            raw = np.zeros(p.size)
            raw[z > threshold] = -1.0
            raw[z < -threshold] = 1.0
            raw[: window] = 0.0
        elif family == "breakout":
            window = int(p1)
            raw = np.zeros(p.size)
            if p.size > window + 1:
                view = np.lib.stride_tricks.sliding_window_view(p[:-1], window)
                roll_max = view.max(axis=1)
                roll_min = view.min(axis=1)
                here = p[window:]
                raw[window:][here > roll_max] = 1.0
                raw[window:][here < roll_min] = -1.0
        else:
            raise ValueError(f"unknown family: {family}")

        pos = sign * raw
        if lag:
            lag = int(lag)
            if lag >= p.size:
                return np.zeros(p.size)
            pos = np.concatenate([np.zeros(lag), pos[:-lag]])
        return pos

    # -- the search --------------------------------------------------------
    def param_grid(self) -> List[Dict[str, Any]]:
        """900 configurations, drawn from a fixed seed so the run reproduces.

        This is the search that was run before the reported variant was
        picked, listed in full. Declaring it is the whole point: the number of
        things tried is the thing the backtest hides.
        """
        rng = np.random.default_rng(20261210)
        grid: List[Dict[str, Any]] = []
        for i in range(N_CONFIGS):
            family = ("ma", "momentum", "reversion", "breakout")[i % 4]
            sign = 1 if rng.random() < 0.5 else -1
            if family == "ma":
                p1 = int(rng.integers(2, 61))
                p2 = int(rng.integers(p1 + 5, 251))
                grid.append({"family": family, "p1": p1, "p2": p2,
                             "sign": sign, "threshold": 0.0})
            elif family == "momentum":
                grid.append({"family": family, "p1": int(rng.integers(3, 121)),
                             "p2": 0, "sign": sign, "threshold": 0.0})
            elif family == "reversion":
                grid.append({"family": family, "p1": int(rng.integers(5, 121)),
                             "p2": 0, "sign": sign,
                             "threshold": float(rng.uniform(0.5, 2.5))})
            else:
                grid.append({"family": family, "p1": int(rng.integers(10, 201)),
                             "p2": 0, "sign": sign, "threshold": 0.0})
        return grid
