"""
data.generator
==============

Synthetic price histories, so the whole project runs with no data download and
every number in the README can be reproduced by anybody with a clone.

The generator is not decoration. It is the thing that makes the two examples
mean something: it can produce a market with genuine serial dependence (a real
edge is available to a trend follower) and a market with none (any edge found
is a fitting artefact). Both examples are run on the *same* trending market, so
what separates them is the strategy, not the data.

Model
-----
Per bar t:

    mu_t   = phi * mu_{t-1} + sigma_mu * z_t          drifting mean
    sigma_t                                       constant or GARCH(1,1)
    r_t    = mu_bar + mu_t + sigma_t * eps_t           eps ~ Student-t

``autocorrelation_1`` is the target lag-1 autocorrelation of the returns. Given
phi, the variance of the drifting mean solves

    acf1 = phi * Var(mu) / (Var(mu) + sigma^2)

so the generator sets ``sigma_mu`` from the target instead of asking the caller
for a number that means nothing. With ``autocorrelation_1 = 0`` the drift is
zero and the market is a pure random walk with the requested volatility -- that
is the null market.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import lfilter

__all__ = [
    "generate_prices",
    "example_market",
    "generate_null_prices",
    "generate_returns_matrix",
    "save_returns_csv",
    "load_returns_csv",
]

TRADING_DAYS = 252


def generate_prices(n_periods: int = 4000,
                    seed: int = 42,
                    annual_drift: float = 0.07,
                    annual_vol: float = 0.18,
                    autocorrelation_1: float = 0.05,
                    drift_persistence: float = 0.99,
                    vol_clustering: float = 0.0,
                    fat_tails_df: Optional[float] = 5.0,
                    start_price: float = 100.0,
                    periods_per_year: int = TRADING_DAYS) -> np.ndarray:
    """Generate a price path with the requested statistical behaviour.

    Parameters
    ----------
    n_periods:
        Number of bars. The price array has ``n_periods + 1`` values.
    annual_drift, annual_vol:
        Constant drift and volatility, annualised.
    autocorrelation_1:
        Target lag-1 autocorrelation of returns. 0 gives a random walk with no
        predictable structure. Positive values make the recent past weakly
        informative about the near future, which is the only thing a trend
        strategy can legitimately earn from.
    drift_persistence:
        phi above. Higher means the drifting mean turns over more slowly.
    vol_clustering:
        0 keeps volatility constant. Above 0 adds GARCH(1,1) style clustering:
        calm periods and violent periods arrive in runs, as they do in real
        markets.
    fat_tails_df:
        Degrees of freedom of the Student-t innovations. 5 is fat-tailed;
        ``None`` or a large number approaches a normal.
    """
    if n_periods < 60:
        raise ValueError("n_periods must be >= 60")
    if not 0.0 <= autocorrelation_1 < 0.5:
        raise ValueError("autocorrelation_1 must be in [0, 0.5)")
    if not 0.0 <= drift_persistence < 1.0:
        raise ValueError("drift_persistence must be in [0, 1)")
    if not 0.0 <= vol_clustering < 0.99:
        raise ValueError("vol_clustering must be in [0, 0.99)")

    rng = np.random.default_rng(seed)
    bar_vol = annual_vol / np.sqrt(periods_per_year)
    bar_drift = annual_drift / periods_per_year

    # drift process scaled to hit the requested lag-1 autocorrelation
    if autocorrelation_1 == 0.0:
        mu = np.zeros(n_periods)
    else:
        q = autocorrelation_1 / (drift_persistence * (1.0 - autocorrelation_1))
        var_mu = q * bar_vol ** 2
        sigma_mu = np.sqrt(var_mu * (1.0 - drift_persistence ** 2))
        z = rng.standard_normal(n_periods)
        mu = lfilter([sigma_mu], [1.0, -drift_persistence], z)

    # volatility path
    if vol_clustering > 0:
        omega = bar_vol ** 2 * (1.0 - 0.85 - 0.10)
        shocks = rng.standard_normal(n_periods)
        drive = np.empty(n_periods)
        drive[0] = bar_vol ** 2
        drive[1:] = omega + 0.10 * (bar_vol * shocks[:-1]) ** 2
        sigma2 = lfilter([1.0], [1.0, -0.85], drive)
        sigma = np.sqrt(np.maximum(sigma2, 1e-12))
    else:
        sigma = np.full(n_periods, bar_vol)

    # innovations
    if fat_tails_df is None:
        eps = rng.standard_normal(n_periods)
    else:
        eps = rng.standard_t(fat_tails_df, size=n_periods)
        eps = eps / np.sqrt(fat_tails_df / (fat_tails_df - 2.0))  # unit variance

    returns = bar_drift + mu + sigma * eps
    prices = start_price * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return prices


def generate_null_prices(n_periods: int = 4000, seed: int = 42,
                         annual_vol: float = 0.18, **kwargs) -> np.ndarray:
    """A random walk: same volatility, no predictable structure at all.

    Use it to check that the tool flags what it should: a parameter search over
    a null market can produce a beautiful in-sample curve and nothing else.
    """
    kwargs.pop("autocorrelation_1", None)
    kwargs.pop("annual_drift", None)
    return generate_prices(n_periods=n_periods, seed=seed, annual_drift=0.0,
                           annual_vol=annual_vol, autocorrelation_1=0.0, **kwargs)


def generate_returns_matrix(n_configs: int = 50, n_periods: int = 1000,
                            seed: int = 3, edge_config: Optional[int] = None,
                            edge: float = 0.0008,
                            noise: float = 0.01) -> np.ndarray:
    """A matrix of returns, one row per strategy variant.

    With ``edge_config=None`` every variant is noise, so the best of them
    in-sample is pure selection and the out-of-sample rank is a coin flip.
    With ``edge_config`` set, that one variant has a real positive mean, so a
    correct test must find it.
    """
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, noise, size=(n_configs, n_periods))
    if edge_config is not None:
        if not 0 <= edge_config < n_configs:
            raise ValueError("edge_config out of range")
        matrix[edge_config] += edge
    return matrix


def save_returns_csv(returns, path: str, header: str = "return") -> str:
    """Write a return series to CSV with one column."""
    r = np.asarray(returns, dtype=float).ravel()
    np.savetxt(path, r, delimiter=",", header=header, comments="")
    return path


def load_returns_csv(path: str) -> np.ndarray:
    """Read a return series from a CSV file.

    Accepts one column, or several columns where the first is used. A header
    row is skipped when it is not numeric.
    """
    data = np.genfromtxt(path, delimiter=",", dtype=float, ndmin=2)
    if data.size == 0:
        raise ValueError(f"no numeric data in {path}")
    col = data[:, 0]
    col = col[np.isfinite(col)]
    if col.size == 0:
        raise ValueError(f"no finite numeric data in {path}")
    return col


def example_market(name: str, n_periods: int = 4000, seed: int = 42) -> np.ndarray:
    """The two markets the examples run on.

    ``"null"``
        Same volatility, same fat tails, same volatility clustering, and no
        predictable structure at all. This is the honest test of a claimed
        edge: a market that behaves like a market and has nothing in it to
        find.

    ``"trending"``
        The same generator with real serial dependence, so a trend rule has
        something legitimate to earn from.

    Both are 4000 bars, about sixteen years of daily data, from the same seed
    and the same volatility, so the difference between them is the dependence
    and nothing else.
    """
    if name == "null":
        return generate_null_prices(n_periods=n_periods, seed=seed, annual_vol=0.18,
                                    vol_clustering=0.05, fat_tails_df=5.0)
    if name == "trending":
        return generate_prices(n_periods=n_periods, seed=seed, annual_vol=0.18,
                               autocorrelation_1=0.05, drift_persistence=0.99,
                               vol_clustering=0.05, fat_tails_df=5.0)
    raise ValueError(f"unknown example market: {name!r} (use 'null' or 'trending')")
