"""
strategies
==========

The contract a strategy has to satisfy to go on trial.

A strategy is causal by construction: ``generate_signals`` returns one position
per bar, where ``positions[i]`` is the position held from the close of bar i to
the close of bar i + 1. ``run`` multiplies the position by the return that
follows it, so the return at bar i+1 can only be earned by a decision made at
bar i. That single convention is what makes the one-bar delay test meaningful:
``lag=1`` moves every decision one bar later and nothing else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np

__all__ = ["BaseStrategy", "simple_returns", "sma"]


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Simple period returns, length n - 1."""
    p = np.asarray(prices, dtype=float).ravel()
    if p.size < 2:
        raise ValueError("need at least two prices")
    return np.diff(p) / p[:-1]


def sma(values: np.ndarray, window: int) -> np.ndarray:
    """Causal simple moving average; NaN until the window is full.

    Uses a cumulative sum, so a 720-configuration sweep over 2800 bars stays
    fast enough to run in a second or two.
    """
    v = np.asarray(values, dtype=float).ravel()
    window = int(window)
    if window < 1:
        raise ValueError("window must be >= 1")
    out = np.full(v.size, np.nan)
    if v.size < window:
        return out
    csum = np.cumsum(np.insert(v, 0, 0.0))
    out[window - 1:] = (csum[window:] - csum[:-window]) / window
    return out


class BaseStrategy(ABC):
    """Base class for anything that can be put on trial.

    Subclasses set ``name``, ``description``, ``default_params`` and implement
    ``generate_signals``. ``param_grid`` is optional: return an empty list for
    a strategy with parameters fixed in advance, which is the honest default.

    ``selection_mode`` says what a non-empty grid means:

    * ``"select"``      -- the grid was searched and the best variant kept.
                           This is what overfitting looks like, and the
                           detector prices it in.
    * ``"sensitivity"`` -- the parameters stay fixed; the grid only measures
                           whether the result is a fragile point in the space
                           around it.
    """

    name: str = "unnamed strategy"
    description: str = ""
    default_params: Dict[str, Any] = {}
    selection_mode: str = "select"

    def __init__(self, **params: Any) -> None:
        self._params = dict(self.default_params)
        if params:
            self.set_params(params)

    # -- parameters -------------------------------------------------------
    def get_params(self) -> Dict[str, Any]:
        return dict(self._params)

    def set_params(self, params: Dict[str, Any]) -> "BaseStrategy":
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
        self._params.update(params)
        return self

    def param_grid(self) -> List[Dict[str, Any]]:
        """Variants to try. Empty by default: no search, nothing to deflate."""
        return []

    # -- the contract -----------------------------------------------------
    @abstractmethod
    def generate_signals(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        """One position per bar, decided with data up to and including that bar."""

    def run(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        """Returns earned by the positions, one per price step."""
        p = np.asarray(prices, dtype=float).ravel()
        positions = np.asarray(self.generate_signals(p, lag=lag), dtype=float)
        if positions.size != p.size:
            raise ValueError("generate_signals must return one position per price")
        positions = np.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        return positions[:-1] * simple_returns(p)

    # -- convenience ------------------------------------------------------
    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in sorted(self._params.items()))
        return f"{type(self).__name__}({params})"
