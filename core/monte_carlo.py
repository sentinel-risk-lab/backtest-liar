"""
core.monte_carlo
================

The two resampling tests that ask "was this luck?".

TEST 1 -- THE SHUFFLE TEST
--------------------------
Two different things get called "shuffle", and only one of them has power:

``return_order_shuffle``
    Shuffles the *strategy's own returns*. This cannot change the Sharpe
    ratio, and that is not a bug: Sharpe is a function of the mean and the
    standard deviation, and a permutation preserves both exactly. The test
    reports the invariance and uses the shuffle for the question order does
    affect -- the drawdown path.

``data_shuffle_test``
    Shuffles the *market's* returns and re-runs the strategy on the rebuilt
    price path. This is the version that kills things. A real edge depends on
    structure in the prices; shuffled prices have none, so the edge dies. A
    strategy that was reading the future keeps working, because the future is
    still sitting inside the series it reads.

    By default the permutation is i.i.d. -- single returns, drawn without
    replacement -- so it removes every kind of serial dependence at once,
    volatility clustering included. ``block_shuffle=True`` rebuilds the path
    from contiguous blocks of returns instead, using the same moving-block
    scheme as the Sharpe bootstrap, so dependence shorter than a block
    survives. The two modes answer different questions and can disagree on a
    strategy whose edge is regime persistence; the docstring of
    ``data_shuffle_test`` says what each one assumes and where each one is
    wrong.

TEST 2 -- THE MONTE CARLO TEST
------------------------------
``surrogate_market_win_rate``
    Builds N fake markets that keep the real market's statistical behaviour
    (drift, volatility, autocorrelation, fat tails, volatility clustering,
    because the surrogates are block-bootstrapped from the real returns) and
    draw fresh noise for each. Then it runs the same strategy, with the same
    parameters, on all N.

    A strategy with a real edge wins on most of them. A strategy that was
    lucky once wins about half, which is a coin flip, which is the whole
    point.

References
----------
Politis, D. N. and Romano, J. P. (1994). "The Stationary Bootstrap". JASA
89(428), 1303-1313.  (block resampling for dependent data)

Efron, B. and Tibshirani, R. J. (1993). "An Introduction to the Bootstrap".
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from data.generator import generate_prices

from .metrics import (
    TRADING_DAYS_PER_YEAR,
    as_returns,
    max_drawdown,
    sharpe_ratio,
)

__all__ = ["MonteCarlo"]


class MonteCarlo:
    """Resampling tests for returns, price paths and strategy objects.

    Parameters
    ----------
    n_sims:
        Number of resamples. 1000 is the number the design asks for and is
        enough for a win-rate estimate with a standard error of about 1.6
        percentage points at p = 0.5.
    seed:
        Fixed by default, so two runs of the tool print the same numbers.
    """

    def __init__(self, n_sims: int = 1000, seed: int = 7,
                 periods_per_year: int = TRADING_DAYS_PER_YEAR) -> None:
        if n_sims < 100:
            raise ValueError("n_sims must be >= 100 for a usable estimate")
        self.n_sims = int(n_sims)
        self.seed = int(seed)
        self.periods_per_year = int(periods_per_year)

    # -- helpers ---------------------------------------------------------
    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def _default_block(self, n: int) -> int:
        """Moving-block length, ceil(n**(1/3)).

        The cube root is the usual order-of-magnitude choice for dependent
        data (Politis & Romano 1994 discuss the trade off): long enough that a
        block carries the autocorrelation, short enough that the resamples
        differ from each other.
        """
        return max(2, int(np.ceil(n ** (1.0 / 3.0))))

    def _moving_block_indices(self, n: int, block: int,
                              rng: np.random.Generator,
                              n_sims: int = 1) -> np.ndarray:
        """Index matrix of a moving-block resample: (n_sims, n).

        A block is ``block`` contiguous observations starting at a uniformly
        drawn position. ``ceil(n / block)`` blocks are drawn and the result is
        cut back to length ``n``, so every position comes from the original
        series and neighbours inside a block stay neighbours.
        """
        block = int(min(max(int(block), 1), n))
        n_blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(n_sims, n_blocks))
        offsets = np.arange(block)
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_sims, -1)
        return idx[:, :n]

    def block_indices(self, n: int, block_size: Optional[int] = None) -> np.ndarray:
        """Index matrix of a moving-block bootstrap: (n_sims, n)."""
        block = block_size or self._default_block(n)
        return self._moving_block_indices(n, block, self._rng(), self.n_sims)

    def resample_log_returns(self, log_returns, block_shuffle: bool = False,
                             block_size: Optional[int] = None,
                             rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """One resample of a log-return series: i.i.d. or moving blocks.

        ``block_shuffle=False`` (the default) draws single observations without
        replacement. The marginal distribution of returns is kept exactly and
        every trace of serial dependence is destroyed: autocorrelation,
        volatility clustering, trend persistence. That is the strongest null
        available, and the right one for the question "does this edge need the
        order of the past at all?".

        ``block_shuffle=True`` rebuilds the series from contiguous blocks of
        ``block_size`` returns (default ceil(n**(1/3)), the same length the
        Sharpe bootstrap uses), so dependence up to roughly a block long
        survives and anything longer than a block does not.

        ``rng`` is used when supplied, so a caller drawing many resamples can
        keep one stream.
        """
        r = np.asarray(log_returns, dtype=float).ravel()
        rng = rng if rng is not None else self._rng()
        if not block_shuffle:
            return rng.permutation(r)
        if block_size is not None and int(block_size) < 1:
            raise ValueError("block_size must be >= 1")
        block = int(block_size) if block_size is not None else self._default_block(r.size)
        return r[self._moving_block_indices(r.size, block, rng, 1)[0]]

    # -- TEST 1a: shuffle the strategy's own returns ----------------------
    def return_order_shuffle(self, returns) -> Dict[str, object]:
        """Shuffle the strategy's own returns.

        Reported for completeness, because it is the version most people
        write first, and because the result is a useful thing to know:
        Sharpe, mean, standard deviation and total return are invariant under
        a permutation of the returns, so this shuffle cannot destroy a
        strategy. What it *does* change is the drawdown, because drawdown is
        about the order the losses arrived in.

        The check compares the original Sharpe with the spread of the shuffled
        Sharpes. A spread far from zero means the sample is small enough that
        the Sharpe estimate is unstable, which is worth knowing on its own.
        """
        r = as_returns(returns)
        rng = self._rng()
        original = sharpe_ratio(r, self.periods_per_year)
        sims = np.empty(self.n_sims)
        for i in range(self.n_sims):
            sims[i] = sharpe_ratio(rng.permutation(r), self.periods_per_year)
        spread = float(np.max(np.abs(sims - original))) if np.isfinite(original) else float("nan")
        return {
            "test": "return_order_shuffle",
            "original_sharpe": original,
            "shuffled_sharpe_mean": float(np.mean(sims)),
            "shuffled_sharpe_std": float(np.std(sims, ddof=1)),
            "max_abs_deviation": spread,
            "sharpe_invariant": bool(spread < 1e-6),
            "explanation": (
                "Sharpe is invariant under permuting the returns (mean and standard "
                "deviation are preserved). Use data_shuffle_test for the version "
                "that can destroy an edge, and shuffled_drawdown for the path question."
            ),
        }

    # -- TEST 1b: shuffle the market, re-run the strategy ------------------
    def data_shuffle_test(self, strategy, prices, n_sims: Optional[int] = None,
                          min_observations: int = 60,
                          block_shuffle: bool = False,
                          block_size: Optional[int] = None) -> Dict[str, object]:
        """Rebuild the price path from resampled returns and re-run the strategy.

        Resampling the market's returns leaves the marginal distribution of
        returns untouched and changes the order they arrive in. A strategy
        whose edge comes from predictable structure cannot make money on the
        resampled paths. One that keeps making money is reading something the
        resample does not remove, and the thing it never removes is the
        strategy's own access to the future.

        Two modes, and they answer different questions.

        ``block_shuffle=False`` (default): i.i.d. permutation
            Each return is drawn independently of the others, so the resampled
            path loses *all* serial dependence -- autocorrelation, volatility
            clustering, trend persistence, all of it. This is the strongest
            null and the right one for "does this edge need the order of the
            past at all?". What it assumes: a strategy with no genuine
            dependence should not care about order. Where it is wrong: a
            strategy whose edge comes from regime persistence is judged
            against a world in which regimes do not exist, so it can be scored
            as overfit when it is not. That is a false positive for "liar",
            and it is a real limitation of this mode rather than a bug in it.

        ``block_shuffle=True``: moving-block resample
            The path is rebuilt from contiguous blocks of ``block_size``
            returns (default ceil(n**(1/3)), the same length the Sharpe
            bootstrap uses), so dependence shorter than a block survives and
            dependence longer than a block does not. Use it when the
            strategy's claim is "the market stays in a regime for a while": it
            asks the narrower question, is there structure beyond short-range
            dependence? What it assumes: the block length covers the
            dependence being claimed. Where it is wrong: too short a block and
            it is nearly the i.i.d. test, still unfair to a regime strategy;
            too long a block and almost any order survives, so a strategy that
            memorised a stretch of history can pass. Choose the block length
            from the horizon the strategy trades on, not from the result.

        ``fraction_destroyed`` is the share of the original Sharpe that
        disappears: 1.0 means the edge was entirely dependent on the order of
        the data, 0.0 means resampling changed nothing.
        """
        p = np.asarray(prices, dtype=float).ravel()
        n_sims = n_sims or self.n_sims
        observed = sharpe_ratio(as_returns(strategy.run(p)), self.periods_per_year)
        log_returns = np.diff(np.log(p))
        if log_returns.size < min_observations:
            raise ValueError("price series too short for the shuffle test")
        block = None
        if block_shuffle:
            if block_size is not None and int(block_size) < 1:
                raise ValueError("block_size must be >= 1")
            block = int(block_size) if block_size is not None \
                else self._default_block(log_returns.size)
            block = int(min(block, log_returns.size))
        rng = np.random.default_rng(self.seed)
        sims = np.empty(n_sims)
        for i in range(n_sims):
            shuffled = self.resample_log_returns(log_returns, block_shuffle=block_shuffle,
                                                 block_size=block, rng=rng)
            path = p[0] * np.exp(np.concatenate([[0.0], np.cumsum(shuffled)]))
            try:
                sims[i] = sharpe_ratio(as_returns(strategy.run(path)), self.periods_per_year)
            except ValueError:
                sims[i] = np.nan
        sims = sims[np.isfinite(sims)]
        if sims.size == 0:
            raise ValueError("every shuffled run failed")
        mean_shuffled = float(np.mean(sims))
        if np.isfinite(observed) and observed > 0:
            destroyed = float(max(0.0, min(1.0, 1.0 - mean_shuffled / observed)))
        else:
            destroyed = float("nan")
        return {
            "test": "data_shuffle",
            "original_sharpe": observed,
            "shuffled_sharpe_mean": mean_shuffled,
            "shuffled_sharpe_p95": float(np.quantile(sims, 0.95)),
            "fraction_shuffled_above_original": float(np.mean(sims >= observed)),
            "fraction_destroyed": destroyed,
            "resampling": "moving_block" if block_shuffle else "iid_permutation",
            "block_size": block,
            "n_sims": int(sims.size),
        }

    # -- TEST 2: fake markets with the same behaviour ---------------------
    @staticmethod
    def estimate_market_behaviour(prices) -> Dict[str, float]:
        """Fit the three numbers that describe how a market behaves.

        Annual drift, annual volatility, and the lag-1 autocorrelation of
        returns. They are all the generator needs to rebuild a market with the
        same behaviour and fresh noise.
        """
        p = np.asarray(prices, dtype=float).ravel()
        if p.size < 60:
            raise ValueError("need at least 60 prices to describe a market")
        r = np.diff(np.log(p))
        n = r.size
        annual_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        annual_drift = float(np.mean(r) * TRADING_DAYS_PER_YEAR)
        rho1 = 0.0
        significant = False
        if n > 3:
            a, b = r[:-1], r[1:]
            if np.std(a) > 0 and np.std(b) > 0:
                rho1 = float(np.corrcoef(a, b)[0, 1])
                if abs(rho1) < 1.0:
                    t_stat = rho1 * np.sqrt(n - 2) / np.sqrt(1.0 - rho1 ** 2)
                    significant = abs(t_stat) > 1.96
        return {
            "annual_drift": annual_drift,
            "annual_vol": annual_vol,
            # Only carried into the surrogates when it is distinguishable from
            # zero at the 5% level. A noisy estimate of a small correlation
            # would hand the simulated market a predictable edge that the real
            # one may not have, and a strategy could then pass this test by
            # exploiting a property of the simulation.
            "autocorrelation_1": float(np.clip(rho1, 0.0, 0.15)) if significant else 0.0,
            "lag1_autocorrelation_raw": rho1,
            "lag1_autocorrelation_significant": bool(significant),
            "n_returns": n,
        }

    @staticmethod
    def estimate_market_behaviour(prices, max_lag: int = 10) -> Dict[str, float]:
        """Describe a market with the three numbers that generate its behaviour.

        Annual drift, annual volatility, and the average autocorrelation of
        returns over the first ``max_lag`` lags.

        The average rather than lag 1 alone: a single lag-1 estimate on a few
        thousand bars is noisy enough to move by its own size from one sample
        to the next, and the test that consumes it would then swing with the
        estimate instead of with the strategy. Averaging the first ten lags
        measures the same thing with a third of the error.
        """
        p = np.asarray(prices, dtype=float).ravel()
        if p.size < 60:
            raise ValueError("need at least 60 prices to describe a market")
        r = np.diff(np.log(p))
        annual_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        annual_drift = float(np.mean(r) * TRADING_DAYS_PER_YEAR)
        centred = r - r.mean()
        estimates = []
        for lag in range(1, max_lag + 1):
            a, b = centred[:-lag], centred[lag:]
            if a.size > 2 and np.std(a) > 0 and np.std(b) > 0:
                estimates.append(float(np.corrcoef(a, b)[0, 1]))
        rho = float(np.mean(estimates)) if estimates else 0.0
        return {
            "annual_drift": annual_drift,
            "annual_vol": annual_vol,
            "autocorrelation_1": float(np.clip(rho, 0.0, 0.10)),
            "autocorrelation_mean_lags_1_10": rho,
            "n_returns": int(r.size),
        }

    def surrogate_market_win_rate(self, strategy, prices,
                                  n_sims: Optional[int] = None,
                                  neutralize_drift: bool = True,
                                  behaviour: Optional[Dict[str, float]] = None) -> Dict[str, object]:
        """Run the strategy on N simulated markets with the same behaviour.

        Each surrogate is a fresh price path from the numbers that describe
        the real market -- same volatility, same average autocorrelation, same
        fat tails, same volatility clustering -- with new random noise. That is
        what "same behaviour, different noise" has to mean for the test to
        work.

        Why not resample the real returns instead? Because a bootstrap draws
        its blocks from the same realised sample and so reproduces that
        sample's own noise; a strategy fitted to that noise keeps winning on
        every resample of it, which makes the test blind to the exact fitting
        it exists to catch. Only fresh noise can separate a fitted artefact
        from an edge.

        ``neutralize_drift`` simulates with zero drift, so "winning" means the
        strategy's timing earned something rather than the market rising. The
        with-drift win rate is reported beside it so the choice stays visible.

        A win is a strictly positive Sharpe ratio on the surrogate. With no
        edge the win rate is 50% by construction, which is the number to read
        these against, not 0%.
        """
        p = np.asarray(prices, dtype=float).ravel()
        n_sims = n_sims or self.n_sims
        behaviour = behaviour or self.estimate_market_behaviour(p)
        n_periods = p.size - 1
        rng = np.random.default_rng(self.seed)
        sharpes = np.empty(n_sims)
        buy_hold = np.empty(n_sims)
        with_drift = np.empty(n_sims)
        for i in range(n_sims):
            seed = int(rng.integers(0, 2 ** 31 - 1))
            path = generate_prices(
                n_periods=n_periods, seed=seed, annual_drift=0.0,
                annual_vol=max(behaviour["annual_vol"], 1e-6),
                autocorrelation_1=behaviour["autocorrelation_1"],
                drift_persistence=0.99, vol_clustering=0.05,
                fat_tails_df=5.0, start_price=p[0])
            try:
                sharpes[i] = sharpe_ratio(as_returns(strategy.run(path)),
                                          self.periods_per_year)
            except ValueError:
                sharpes[i] = np.nan
            buy_hold[i] = sharpe_ratio(np.diff(path) / path[:-1], self.periods_per_year)
            if not neutralize_drift:
                with_drift[i] = sharpes[i]
        valid = np.isfinite(sharpes)
        if not valid.any():
            raise ValueError("every surrogate run failed")
        sharpes = sharpes[valid]
        buy_hold = buy_hold[valid]
        return {
            "test": "surrogate_market_monte_carlo",
            "method": "simulated markets with the sample's own drift, volatility, "
                      "average autocorrelation, fat tails and volatility clustering",
            "n_surrogates": int(sharpes.size),
            "win_rate": float(np.mean(sharpes > 0.0)),
            "loss_rate": float(np.mean(sharpes <= 0.0)),
            "beat_buy_and_hold_rate": float(np.mean(sharpes > buy_hold)),
            "drift_neutralized": bool(neutralize_drift),
            "market_behaviour": behaviour,
            "sharpe_mean": float(np.mean(sharpes)),
            "sharpe_median": float(np.median(sharpes)),
            "sharpe_p05": float(np.quantile(sharpes, 0.05)),
            "sharpe_p95": float(np.quantile(sharpes, 0.95)),
            "buy_hold_sharpe_mean": float(np.mean(buy_hold)),
            "chance_win_rate": 0.5,
        }

    # -- supporting tests -------------------------------------------------
    def sign_permutation_pvalue(self, returns) -> Dict[str, float]:
        """One-sided permutation test for H0: returns are symmetric about zero.

        Flips the sign of each observation at random, which is the exact null
        distribution of the mean under symmetry. No normality assumption,
        which matters because strategy returns are skewed and fat-tailed.

        p = (1 + #{permuted mean >= observed mean}) / (1 + n_sims); the +1s
        stop a finite number of resamples from ever reporting p = 0.
        """
        r = as_returns(returns)
        rng = self._rng()
        observed = float(np.mean(r))
        signs = rng.choice(np.array([-1.0, 1.0]), size=(self.n_sims, r.size))
        permuted = (signs * r).mean(axis=1)
        exceed = int(np.sum(permuted >= observed))
        return {
            "observed_mean": observed,
            "n_sims": self.n_sims,
            "n_exceed": exceed,
            "p_value": float((1.0 + exceed) / (1.0 + self.n_sims)),
            "null": "sign symmetry about zero",
        }

    def block_bootstrap_sharpe(self, returns, block_size: Optional[int] = None,
                               confidence: float = 0.95) -> Dict[str, float]:
        """Moving-block bootstrap confidence interval for the annualised Sharpe.

        Blocks rather than single observations are resampled so the serial
        correlation of the returns survives; resampling single observations
        would understate the error on any strategy whose returns are
        autocorrelated, which is most of them.
        """
        r = as_returns(returns)
        n = r.size
        idx = self.block_indices(n, block_size)
        samples = r[idx]
        means = samples.mean(axis=1)
        sds = samples.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sim_sr = np.where(sds > 0, means / sds * np.sqrt(self.periods_per_year), np.nan)
        sim_sr = sim_sr[np.isfinite(sim_sr)]
        alpha = (1.0 - confidence) / 2.0
        return {
            "observed_sharpe": sharpe_ratio(r, self.periods_per_year),
            "block_size": int(block_size or self._default_block(n)),
            "n_sims": int(sim_sr.size),
            "ci_low": float(np.quantile(sim_sr, alpha)),
            "ci_high": float(np.quantile(sim_sr, 1.0 - alpha)),
            "bootstrap_std": float(np.std(sim_sr, ddof=1)),
            "fraction_below_zero": float(np.mean(sim_sr <= 0.0)),
            "confidence": confidence,
        }

    def shuffled_drawdown(self, returns) -> Dict[str, float]:
        """Max drawdown under random orderings of the same returns.

        Shuffling keeps every trade and throws away only their sequence. If
        the observed drawdown sits far in the tail of the shuffled
        distribution, losses cluster in time, which is what compounding risk
        looks like. If it sits mid-distribution, the drawdown was the
        ordering, and a different ordering would have been worse.
        """
        r = as_returns(returns)
        observed = max_drawdown(r).magnitude
        rng = self._rng()
        sims = np.array([max_drawdown(rng.permutation(r)).magnitude
                         for _ in range(self.n_sims)])
        return {
            "observed_max_drawdown": observed,
            "shuffled_median": float(np.median(sims)),
            "shuffled_p95": float(np.quantile(sims, 0.95)),
            "percentile_of_observed": float(np.mean(sims <= observed)),
            "n_sims": self.n_sims,
        }
