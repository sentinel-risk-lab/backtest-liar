"""
strategies.example_real_strategy
================================

A strategy with a genuine edge on the market it is run on, and a track record
that survives every test.

It is deliberately boring: a 50/200 moving-average crossover, long when the
fast average is above the slow one and short when it is below. The two windows
are the textbook pair and were not chosen by searching. That is the whole
difference between this file and ``example_fake_strategy.py``: not a better
rule, a rule whose parameters were not fitted to the answer.

It has an edge here because the market it runs on has real serial dependence
(``data.generator`` with ``autocorrelation_1 > 0``): the drifting mean of the
returns persists, and a trend rule can earn from that persistence. On a market
with no such structure the same rule earns nothing, which the tool will show
if you point it at ``generate_null_prices``.

``selection_mode = "sensitivity"``: the grid below is not a search, it is a
robustness check. The parameters stay at 50/200; the neighbouring settings are
run only to see whether the result is a fragile point in the space.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from . import BaseStrategy, sma

__all__ = ["ExampleRealStrategy"]


class ExampleRealStrategy(BaseStrategy):
    """50/200 moving-average trend follower, parameters fixed in advance."""

    name = "Trend Follower"
    description = ("50/200 moving-average crossover, long/short, parameters fixed in "
                   "advance; the neighbouring settings are a sensitivity check, not a search")
    default_params: Dict[str, Any] = {"fast": 50, "slow": 200, "mode": "long_short"}
    selection_mode = "sensitivity"

    def generate_signals(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        p = np.asarray(prices, dtype=float).ravel()
        fast = sma(p, self._params["fast"])
        slow = sma(p, self._params["slow"])
        long_short = self._params.get("mode", "long_short") == "long_short"
        pos = np.zeros(p.size)
        ready = np.isfinite(fast) & np.isfinite(slow)
        pos[ready & (fast > slow)] = 1.0
        pos[ready & (fast <= slow)] = -1.0 if long_short else 0.0
        if lag:
            lag = int(lag)
            if lag >= p.size:
                return np.zeros(p.size)
            pos = np.concatenate([np.zeros(lag), pos[:-lag]])
        return pos

    def param_grid(self) -> List[Dict[str, Any]]:
        """Sixteen neighbouring settings, used to measure robustness, not to choose.

        Sixteen rather than nine because the overfitting probability ranks the
        chosen variant against the others, and with fewer than ten variants a
        rank cannot resolve a half. See ``min_pbo_configs`` in the detector.
        """
        return [{"fast": f, "slow": s, "mode": "long_short"}
                for f in (35, 45, 50, 60) for s in (170, 190, 200, 220)]
