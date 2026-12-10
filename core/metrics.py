"""
core.metrics
============

Statistical primitives used by BACKTEST-LIAR.

Every formula is implemented from its published definition, and the source is
named in the docstring of the function that uses it. No function in this module
makes a judgement: thresholds live in :mod:`core.liar_detector`, next to the
check that uses them, so the number that decides a verdict is always visible.

Conventions
-----------
* ``returns`` is a 1-D array of simple period returns (0.01 = +1%).
* ``periods_per_year`` defaults to 252 (daily bars).
* Sharpe ratios are annualised by multiplying the per-observation ratio by
  ``sqrt(periods_per_year)``.
* Kurtosis is Pearson kurtosis (normal = 3.0), not excess kurtosis.

References
----------
Lo, A. W. (2002). "The Statistics of Sharpe Ratios". Financial Analysts
Journal 58(4), 36-52.

Bailey, D. H. and Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient
Frontier". Journal of Risk 15(2), 3-44.  -- Probabilistic Sharpe Ratio.

Bailey, D. H. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality".
Journal of Portfolio Management 40(5), 94-107.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import numpy as np
from scipy import stats

__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "EULER_GAMMA",
    "as_returns",
    "equity_curve",
    "total_return",
    "cagr",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "MaxDrawdown",
    "max_drawdown",
    "calmar_ratio",
    "hit_rate",
    "profit_factor",
    "skewness",
    "kurtosis",
    "autocorrelation",
    "t_statistic",
    "probabilistic_sharpe_ratio",
    "expected_maximum_sharpe",
    "deflated_sharpe_ratio",
    "sharpe_standard_error",
    "minimum_track_record_length",
]

TRADING_DAYS_PER_YEAR = 252
EULER_GAMMA = 0.5772156649015329  # Euler-Mascheroni constant, used by DSR


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------
def as_returns(returns) -> np.ndarray:
    """Validate and flatten a return series.

    Rejects NaN/inf because every statistic downstream silently becomes NaN
    when one value is missing, and a tool whose job is to catch broken
    backtests must not itself produce a silent NaN verdict.
    """
    arr = np.asarray(returns, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("return series is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("return series contains NaN or infinite values")
    return arr


def equity_curve(returns, initial: float = 1.0) -> np.ndarray:
    """Compounded equity from simple returns.

    The starting value is included, so the array has ``len(returns) + 1``
    entries and index ``i`` is the equity *before* return ``i``.
    """
    r = as_returns(returns)
    return initial * np.concatenate([[1.0], np.cumprod(1.0 + r)])


def total_return(returns) -> float:
    """Compounded return over the whole series."""
    return float(equity_curve(returns)[-1] - 1.0)


def cagr(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate implied by the series."""
    r = as_returns(returns)
    growth = float(np.prod(1.0 + r))
    years = r.size / float(periods_per_year)
    if years <= 0:
        raise ValueError("series too short for CAGR")
    if growth <= 0:
        return -1.0
    return growth ** (1.0 / years) - 1.0


def annualized_volatility(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Sample standard deviation of returns, scaled by sqrt(periods_per_year)."""
    r = as_returns(returns)
    if r.size < 2:
        return float("nan")
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


# ---------------------------------------------------------------------------
# risk adjusted performance
# ---------------------------------------------------------------------------
def sharpe_ratio(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR,
                 risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio.

    ``risk_free`` is an *annual* rate, converted to a per-period simple rate.

    Edge cases are reported honestly rather than smoothed over:

    * a series with zero dispersion and zero mean has an undefined ratio and
      returns ``0.0`` (nothing was risked, nothing was earned);
    * a series with zero dispersion and a non-zero mean returns +/-``inf``,
      which is the mathematical limit. A strategy that never has a losing
      period is a data error or a leak, never a real track record, and the
      detector treats an infinite Sharpe as a critical finding.
    """
    r = as_returns(returns)
    if r.size < 2:
        return float("nan")
    rf_per_period = (1.0 + risk_free) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_per_period
    sd = float(np.std(excess, ddof=1))
    mean = float(np.mean(excess))
    if sd == 0.0:
        if mean == 0.0:
            return 0.0
        return float("inf") if mean > 0 else float("-inf")
    return float(mean / sd * np.sqrt(periods_per_year))


def sortino_ratio(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR,
                  target: float = 0.0) -> float:
    """Annualised Sortino ratio: excess mean over downside deviation.

    Downside deviation is the root mean square of the negative deviations from
    ``target`` over *all* observations (the standard definition), not only the
    losing ones, so the denominator is not biased by how many losses happened
    to occur.
    """
    r = as_returns(returns)
    if r.size < 2:
        return float("nan")
    excess = r - target
    downside = np.minimum(excess, 0.0)
    dd = float(np.sqrt(np.mean(downside ** 2)))
    if dd == 0.0:
        return float("inf") if np.mean(excess) > 0 else 0.0
    return float(np.mean(excess) / dd * np.sqrt(periods_per_year))


class MaxDrawdown(NamedTuple):
    """Peak-to-trough drawdown of the compounded equity curve."""

    magnitude: float          # positive number, 0.25 == a 25% drawdown
    peak_index: int           # index into the return series of the peak
    trough_index: int
    peak_equity: float
    trough_equity: float


def max_drawdown(returns) -> MaxDrawdown:
    """Largest peak-to-trough fall of the compounded equity curve.

    ``magnitude`` is expressed as a positive fraction of the peak equity.
    Indices refer to the return series: ``peak_index`` is the last return
    before the equity peak, ``trough_index`` the return that reached the low.
    """
    r = as_returns(returns)
    curve = equity_curve(r)
    running_max = np.maximum.accumulate(curve)
    # avoid division by zero if equity ever reaches exactly zero
    safe = np.where(running_max == 0.0, np.nan, running_max)
    drawdown = (curve - running_max) / safe
    trough = int(np.nanargmin(drawdown))
    peak = int(np.nanargmax(curve[: trough + 1]))
    magnitude = float(-drawdown[trough])
    if not np.isfinite(magnitude):
        magnitude = 1.0
    return MaxDrawdown(
        magnitude=magnitude,
        peak_index=peak - 1 if peak > 0 else 0,
        trough_index=max(trough - 1, 0),
        peak_equity=float(curve[peak]),
        trough_equity=float(curve[trough]),
    )


def calmar_ratio(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """CAGR divided by max drawdown magnitude."""
    dd = max_drawdown(returns).magnitude
    if dd == 0.0:
        return float("inf")
    return float(cagr(returns, periods_per_year) / dd)


def hit_rate(returns) -> float:
    """Fraction of periods with a strictly positive return.

    Zero-return periods (flat, no position) are excluded from the
    denominator, because counting them as losses misreports a strategy that
    simply traded less.
    """
    r = as_returns(returns)
    active = r[r != 0.0]
    if active.size == 0:
        return float("nan")
    return float(np.mean(active > 0.0))


def profit_factor(returns) -> float:
    """Gross gains divided by gross losses."""
    r = as_returns(returns)
    gains = float(np.sum(r[r > 0.0]))
    losses = float(-np.sum(r[r < 0.0]))
    if losses == 0.0:
        return float("inf") if gains > 0 else 1.0
    return float(gains / losses)


def skewness(returns) -> float:
    """Sample skewness (bias-corrected)."""
    r = as_returns(returns)
    if r.size < 3:
        return float("nan")
    return float(stats.skew(r, bias=False))


def kurtosis(returns) -> float:
    """Pearson kurtosis (normal = 3.0), bias-corrected."""
    r = as_returns(returns)
    if r.size < 4:
        return float("nan")
    return float(stats.kurtosis(r, fisher=False, bias=False))


def autocorrelation(returns, lag: int = 1) -> float:
    """Sample autocorrelation of returns at ``lag``.

    A strongly negative lag-1 autocorrelation on a strategy's own returns is a
    classic symptom of an equity curve that is smoother than the trades that
    produced it, which is what a look-ahead leak looks like after the fact.
    """
    r = as_returns(returns)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    if r.size <= lag + 2:
        return float("nan")
    a, b = r[:-lag], r[lag:]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def t_statistic(returns) -> float:
    """t-statistic of the mean return being different from zero."""
    r = as_returns(returns)
    if r.size < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd == 0.0:
        return float("inf") if np.mean(r) > 0 else 0.0
    return float(np.mean(r) / (sd / np.sqrt(r.size)))


def sharpe_standard_error(returns, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Standard error of the *per-observation* Sharpe ratio, ~sqrt((1+SR^2/2)/n).

    Lo (2002), iid case. Returned per-observation, not annualised, because it
    is combined with per-observation ratios below.
    """
    r = as_returns(returns)
    n = r.size
    sr = sharpe_ratio(r, periods_per_year=1)
    if not np.isfinite(sr):
        return float("nan")
    return float(np.sqrt((1.0 + 0.5 * sr * sr) / n))


# ---------------------------------------------------------------------------
# selection-bias corrections
# ---------------------------------------------------------------------------
def _psr_from_moments(sr: float, n: int, skew: float, kurt: float,
                      benchmark_sr: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio from already-computed moments.

    PSR(SR*) = Phi[ (SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + ((g4-1)/4)*SR^2) ]

    with SR, SR* per-observation, g3 the skewness and g4 the Pearson kurtosis
    of the returns. Bailey & Lopez de Prado (2012), eq. for PSR.

    Returns ``nan`` when the denominator is not positive. That happens only
    for pathological moment combinations; it is reported as nan rather than
    clipped to 0 or 1 so the detector can flag it instead of inventing a
    number.
    """
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    z = (sr - benchmark_sr) * np.sqrt(n - 1) / np.sqrt(denom)
    return float(stats.norm.cdf(z))


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0,
                               periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Probability that the true Sharpe ratio exceeds ``benchmark_sr``.

    ``benchmark_sr`` is an *annualised* number (0.0 = "better than nothing").
    Internally converted to per-observation units.

    This is the answer to "given the length, skew and fat tails of this track
    record, how sure am I that the edge is positive?" -- and it is the only
    one of these numbers that is a probability about the strategy rather than
    a description of the sample.
    """
    r = as_returns(returns)
    if r.size < 3:
        return float("nan")
    sr = sharpe_ratio(r, periods_per_year=1)
    if not np.isfinite(sr):
        return float("nan")
    bench = benchmark_sr / np.sqrt(periods_per_year)
    return _psr_from_moments(sr, r.size, skewness(r), kurtosis(r), bench)


def expected_maximum_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum per-observation Sharpe of ``n_trials`` zero-edge trials.

    SR0 = sqrt(V) * [ (1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)) ]

    with V the variance of the trial Sharpe ratios and g the Euler-Mascheroni
    constant. Bailey & Lopez de Prado (2014).

    Reading it: run N strategies that have no edge at all, and the *best* of
    them will still show roughly this Sharpe. Any backtest chosen as the
    winner of N trials has to beat this number before it says anything.

    Assumption: the N trials are independent. Correlated trials make the true
    expected maximum smaller, so the number returned here is on the high side,
    which makes the resulting Deflated Sharpe Ratio conservative -- it
    understates significance rather than overstating it.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if sr_variance < 0:
        raise ValueError("sr_variance must be >= 0")
    if n_trials == 1:
        return 0.0
    v = float(sr_variance)
    if v == 0.0:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(v) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))


def deflated_sharpe_ratio(returns, n_trials: int = 1,
                          trial_sharpes: Optional[Sequence[float]] = None,
                          sr_variance: Optional[float] = None,
                          periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Probability the edge survives the fact that ``n_trials`` were tried.

    DSR = Phi[ (SR - SR0) * sqrt(n - 1) / sqrt(1 - g3*SR + ((g4-1)/4)*SR^2) ]

    where SR0 is :func:`expected_maximum_sharpe`. With ``n_trials == 1`` there
    was no selection, SR0 is 0, and DSR equals the Probabilistic Sharpe Ratio.

    ``sr_variance`` is the variance of the *per-observation* Sharpe ratios of
    the trials. Pass ``trial_sharpes`` (annualised or per-observation, this
    function normalises them) and it is computed for you. If neither is given
    and ``n_trials > 1``, the variance is estimated as ``1/n`` -- the variance
    of the Sharpe estimator when the true Sharpe is zero and returns are iid
    normal. That fallback is stated here because it changes the answer, and a
    caller who knows the real spread of their trials should pass it.
    """
    r = as_returns(returns)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if r.size < 3:
        return float("nan")
    sr = sharpe_ratio(r, periods_per_year=1)
    if not np.isfinite(sr):
        return float("nan")

    if sr_variance is None and trial_sharpes is not None:
        ts = np.asarray(list(trial_sharpes), dtype=float)
        ts = ts[np.isfinite(ts)]
        if ts.size >= 2:
            sr_variance = float(np.var(ts / np.sqrt(periods_per_year), ddof=1))
    if sr_variance is None:
        sr_variance = 1.0 / r.size

    sr0 = expected_maximum_sharpe(n_trials, sr_variance)
    return _psr_from_moments(sr, r.size, skewness(r), kurtosis(r), sr0)


def minimum_track_record_length(returns, target_sr: float = 0.0,
                                confidence: float = 0.95,
                                periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Observations needed before ``target_sr`` could be called significant.

    MinTRL = 1 + (1 - g3*SR + ((g4-1)/4)*SR^2) * (Z_conf / (SR - SR*))^2

    Bailey & Lopez de Prado (2012). Returns ``inf`` when the observed Sharpe
    does not exceed the benchmark, because no sample length makes a
    non-existent edge significant.
    """
    r = as_returns(returns)
    sr = sharpe_ratio(r, periods_per_year=1)
    bench = target_sr / np.sqrt(periods_per_year)
    if not np.isfinite(sr) or sr <= bench:
        return float("inf")
    g3, g4 = skewness(r), kurtosis(r)
    var_term = 1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr * sr
    z = stats.norm.ppf(confidence)
    return float(1.0 + var_term * (z / (sr - bench)) ** 2)
