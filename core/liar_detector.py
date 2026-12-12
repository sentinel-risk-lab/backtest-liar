"""
core.liar_detector
==================

The judge. It puts a strategy on trial with three tests, converts the
evidence into one number from 0 to 100, and says what it found.

The three tests
---------------
1. Shuffle test   -- did it just memorise the order of the past?
2. Monte Carlo    -- was it luck? Run it on 1000 fake markets with the same
                     behaviour and fresh noise.
3. Leak test      -- did it cheat with the future?

The score
---------
Every check produces a *badness* in [0, 1] measured against its own published
threshold, is multiplied by a weight, and the weighted badness is the Liar
Score. So a score of 0 means nothing failed; a score of 100 means everything
failed as hard as it can. The weights are in ``LIAR_SCORE_WEIGHTS`` and the
reason for each is in ``WEIGHT_RATIONALE``, because a number that decides
whether somebody risks money has to show its arithmetic.

The bands are in ``liar_band`` and the README explains where the boundaries
sit and why.

References
----------
Bailey, D. H. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality".
Journal of Portfolio Management 40(5), 94-107.

Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2014). "The
Probability of Backtest Overfitting". Journal of Computational Finance,
forthcoming.  (CSCV, used by ``probability_of_backtest_overfitting``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .leak_checker import LeakChecker
from .metrics import (
    TRADING_DAYS_PER_YEAR,
    annualized_volatility,
    as_returns,
    autocorrelation,
    cagr,
    calmar_ratio,
    deflated_sharpe_ratio,
    expected_maximum_sharpe,
    hit_rate,
    kurtosis,
    max_drawdown,
    probabilistic_sharpe_ratio,
    profit_factor,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    t_statistic,
    total_return,
)
from .monte_carlo import MonteCarlo

__all__ = [
    "BacktestResult",
    "Verdict",
    "LiarDetector",
    "DEFAULT_THRESHOLDS",
    "LIAR_SCORE_WEIGHTS",
    "WEIGHT_RATIONALE",
    "liar_band",
]

#: Every threshold the verdict depends on, with where the number comes from.
#: Nothing in this tool compares against a number that is not listed here.
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "deflated_sharpe_ratio": {
        "value": 0.95,
        "meaning": "probability that the edge survives selection, after correcting for N trials",
        "source": ("5% significance level. Bailey & Lopez de Prado (2014) state the DSR as a "
                   "probability; 0.95 is the conventional one-sided 5% bar, the same bar a "
                   "t-test uses. Below it, the backtest cannot be told apart from the best of N "
                   "zero-edge trials."),
    },
    "oos_retention": {
        "value": 0.50,
        "meaning": "out-of-sample Sharpe divided by in-sample Sharpe",
        "source": ("A convention of this tool, not a published law. Half the edge surviving a "
                   "split is the point where a strategy still looks worth paper-trading. Below "
                   "0.5 the majority of what the backtest showed was the fitting. The number is "
                   "reported alongside so a reader can apply their own bar."),
    },
    "pbo": {
        "value": 0.50,
        "meaning": "probability of backtest overfitting (CSCV): chance the in-sample winner lands below the median out of sample",
        "source": ("Chance level. Bailey et al. (2014) define PBO so that a strategy with no edge "
                   "scores about 0.5; above 0.5 the selection process is worse than a coin flip."),
    },
    "monte_carlo_win_rate": {
        "value": 0.60,
        "meaning": "fraction of 1000 surrogate markets, same behaviour and fresh noise, where the strategy still wins",
        "source": ("The design's own bar (60 to 70 percent). It sits above the 50 percent a "
                   "strategy with no edge gets by construction, so passing it means beating a "
                   "coin flip on markets the strategy was never fitted to."),
    },
    "stability": {
        "value": 0.60,
        "meaning": "fraction of sequential folds of the backtest with a positive Sharpe",
        "source": ("A convention of this tool. 0.6 means the edge has to show up in more than half "
                   "of the sub-periods rather than living in one lucky stretch."),
    },
    "min_observations": {
        "value": 250,
        "meaning": "minimum number of return observations in the backtest",
        "source": ("One trading year. Below it the sampling error on the Sharpe ratio is larger "
                   "than any plausible edge, so the other checks have nothing to work with."),
    },
    "min_active_observations": {
        "value": 30,
        "meaning": "minimum number of bars where the strategy actually held a position",
        "source": "A convention of this tool: fewer than 30 active bars is not a track record.",
    },
}

#: Weights of the Liar Score, summing to 100. A critical leak finding
#: overrides the total (see ``liar_score``).
LIAR_SCORE_WEIGHTS: Dict[str, int] = {
    "deflated_sharpe": 20,
    "oos_retention": 30,
    "pbo": 20,
    "monte_carlo_win_rate": 20,
    "stability": 7,
    "sample_size": 3,
}

#: Why each weight is what it is. Selection bias and out-of-sample decay are
#: weighted heaviest because they are the two ways a backtest lies about the
#: future while every number inside it stays true.
WEIGHT_RATIONALE: Dict[str, str] = {
    "deflated_sharpe": (
        "The only check that prices in how many variants were tried. It carries real weight, "
        "but it cannot carry the most: for a search over pure noise the best variant lands at "
        "about the expected maximum by construction, so a pure-noise search scores around 0.5 "
        "here rather than 0. A 0.5 is damning when read as 'a coin flip that your edge is real', "
        "and useless as a way to separate one liar from another."
    ),
    "oos_retention": (
        "The most direct evidence there is: what survived when the data stopped being the data "
        "the parameters were fitted to. Nothing downstream can argue with it, so it carries the "
        "heaviest weight."
    ),
    "pbo": (
        "The probability of backtest overfitting judges the selection process itself rather than "
        "the chosen strategy, and it needs a grid of variants to say anything. Chance is 0.5, so "
        "it separates a fitting artefact from a search that works, which earns it heavy weight."
    ),
    "monte_carlo_win_rate": (
        "The surrogate-market test asks whether the edge survives fresh noise, with the market's "
        "own behaviour held fixed. Chance is 0.5, so a win rate at chance is a complete failure "
        "of the claim, which earns it heavy weight."
    ),
    "stability": (
        "Fold consistency catches an edge that lives in one lucky stretch. Useful, but a short "
        "sample can fail it for honest reasons, so it stays a warning-weight check."
    ),
    "sample_size": (
        "Bookkeeping. Failing it does not mean the strategy is a lie, it means the other tests "
        "cannot conclude anything, which is its own warning."
    ),
}


def liar_band(score: float) -> Dict[str, str]:
    """Map a Liar Score to a band.

    The bands are total and non-overlapping:

    ===========  ==============  =========================================
    score        band            verdict line
    ===========  ==============  =========================================
    0 to <35     LIKELY REAL     LIKELY REAL - STILL VERIFY
    35 to <70    SUSPICIOUS      SUSPICIOUS - BE CAREFUL
    70 to 100    OVERFITTED      OVERFITTED - DO NOT TRADE
    ===========  ==============  =========================================

    The design asked for 0-30 real, 40-70 suspicious, 70-100 liar, which
    leaves 30-40 undefined and overlaps at 70. The line between real and
    suspicious is put at 35, the midpoint of that undefined gap, and the
    overlap at 70 goes to the liar band because a strategy sitting on 70 has
    already failed the deflated-Sharpe check outright -- the heaviest single
    piece of evidence in the score.
    """
    if score < 0 or score > 100:
        raise ValueError("Liar Score must be between 0 and 100")
    if score < 35:
        return {"band": "LIKELY REAL", "verdict": "LIKELY REAL - STILL VERIFY",
                "range": "0-34.99"}
    if score < 70:
        return {"band": "SUSPICIOUS", "verdict": "SUSPICIOUS - BE CAREFUL",
                "range": "35-69.99"}
    return {"band": "OVERFITTED LIAR", "verdict": "OVERFITTED - DO NOT TRADE",
            "range": "70-100"}


@dataclass
class BacktestResult:
    """What a strategy hands the judge.

    ``returns`` is the series the strategy is presenting as its track record.
    ``n_trials`` is how many variants were tried before this one was picked;
    leave it at 1 if the parameters were fixed in advance. ``trial_matrix`` is
    the returns of every variant over the same period, which is what the
    probability of backtest overfitting needs.
    """

    strategy_name: str
    returns: np.ndarray
    n_trials: int = 1
    trial_sharpes: Optional[np.ndarray] = None
    trial_matrix: Optional[np.ndarray] = None
    params: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.returns = as_returns(self.returns)
        if self.n_trials < 1:
            raise ValueError("n_trials must be >= 1")
        if self.trial_sharpes is not None:
            self.trial_sharpes = np.asarray(self.trial_sharpes, dtype=float).ravel()
        if self.trial_matrix is not None:
            self.trial_matrix = np.atleast_2d(np.asarray(self.trial_matrix, dtype=float))

    @property
    def n_observations(self) -> int:
        return int(self.returns.size)


@dataclass
class Verdict:
    """The output of the trial."""

    strategy_name: str
    backtest_return: float
    backtest_sharpe: float
    liar_score: float
    band: str
    verdict: str
    real_sharpe_after_correction: float
    evidence: List[Dict[str, Any]]
    tests: Dict[str, Any]
    caveats: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy_name,
            "backtest_return": self.backtest_return,
            "backtest_sharpe": self.backtest_sharpe,
            "liar_score": self.liar_score,
            "band": self.band,
            "verdict": self.verdict,
            "real_sharpe_after_correction": self.real_sharpe_after_correction,
            "evidence": self.evidence,
            "tests": self.tests,
            "caveats": self.caveats,
        }


class LiarDetector:
    """The judge: three tests, one score, one verdict."""

    def __init__(self, periods_per_year: int = TRADING_DAYS_PER_YEAR,
                 n_sims: int = 1000, seed: int = 42,
                 thresholds: Optional[Dict[str, Any]] = None,
                 is_fraction: float = 0.70,
                 n_folds: int = 8,
                 block_shuffle: bool = False,
                 block_size: Optional[int] = None) -> None:
        self.periods_per_year = int(periods_per_year)
        self.n_sims = int(n_sims)
        self.seed = int(seed)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds:
            for key, value in thresholds.items():
                if isinstance(value, dict) and "value" in value:
                    self.thresholds[key] = value
                else:
                    self.thresholds[key] = {"value": value, "meaning": "overridden",
                                            "source": "caller override"}
        if not 0.1 <= is_fraction <= 0.95:
            raise ValueError("is_fraction must be between 0.1 and 0.95")
        self.is_fraction = float(is_fraction)
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        self.n_folds = int(n_folds)
        if block_size is not None and int(block_size) < 1:
            raise ValueError("block_size must be >= 1")
        #: Shuffle test mode: i.i.d. permutation by default, moving blocks on
        #: request. ``block_size`` also sets the block length of the Sharpe
        #: bootstrap, which is why it is here rather than only on the test.
        self.block_shuffle = bool(block_shuffle)
        self.block_size = int(block_size) if block_size is not None else None
        self.mc = MonteCarlo(n_sims=self.n_sims, seed=self.seed,
                             periods_per_year=self.periods_per_year)
        self.leaks = LeakChecker(periods_per_year=self.periods_per_year, seed=self.seed)

    def _thr(self, key: str) -> float:
        return float(self.thresholds[key]["value"])

    # ------------------------------------------------------------------
    # metrics
    # ------------------------------------------------------------------
    def sharpe_ratio(self, returns, risk_free: float = 0.0) -> float:
        """Annualised Sharpe ratio of a return series."""
        return sharpe_ratio(returns, self.periods_per_year, risk_free)

    def max_drawdown(self, returns) -> float:
        """Largest peak-to-trough fall, as a positive fraction (0.25 = -25%)."""
        return max_drawdown(returns).magnitude

    def total_return(self, returns) -> float:
        return total_return(returns)

    def cagr(self, returns) -> float:
        return cagr(returns, self.periods_per_year)

    def sortino_ratio(self, returns) -> float:
        return sortino_ratio(returns, self.periods_per_year)

    def calmar_ratio(self, returns) -> float:
        return calmar_ratio(returns, self.periods_per_year)

    def volatility(self, returns) -> float:
        return annualized_volatility(returns, self.periods_per_year)

    # ------------------------------------------------------------------
    # selection-bias corrections
    # ------------------------------------------------------------------
    def expected_maximum_sharpe(self, n_trials: int,
                                trial_sharpes: Optional[Sequence[float]] = None,
                                sr_variance: Optional[float] = None) -> float:
        """Annualised Sharpe the best of ``n_trials`` zero-edge trials would show."""
        if sr_variance is None:
            if trial_sharpes is not None:
                ts = np.asarray(list(trial_sharpes), dtype=float)
                ts = ts[np.isfinite(ts)]
                if ts.size >= 2:
                    sr_variance = float(np.var(ts / np.sqrt(self.periods_per_year), ddof=1))
        if sr_variance is None:
            if n_trials <= 1:
                return 0.0
            raise ValueError("need trial_sharpes or sr_variance for n_trials > 1")
        return float(expected_maximum_sharpe(n_trials, sr_variance)
                     * np.sqrt(self.periods_per_year))

    def deflated_sharpe_ratio(self, returns, n_trials: int = 1,
                              trial_sharpes: Optional[Sequence[float]] = None) -> float:
        """Probability the edge is real after correcting for ``n_trials``."""
        return deflated_sharpe_ratio(returns, n_trials=n_trials,
                                     trial_sharpes=trial_sharpes,
                                     periods_per_year=self.periods_per_year)

    def probabilistic_sharpe_ratio(self, returns, benchmark_sr: float = 0.0) -> float:
        """Probability the true Sharpe exceeds ``benchmark_sr`` (no selection correction)."""
        return probabilistic_sharpe_ratio(returns, benchmark_sr, self.periods_per_year)

    def selection_adjusted_sharpe(self, returns, n_trials: int = 1,
                                  trial_sharpes: Optional[Sequence[float]] = None) -> Dict[str, float]:
        """The reported Sharpe minus the best-of-N luck it is entitled to.

        correction: SR_adjusted = SR_observed - SR0, where SR0 is the expected
        maximum annualised Sharpe of ``n_trials`` trials with no edge
        (Bailey & Lopez de Prado 2014). With no search (N = 1) SR0 is zero and
        the correction changes nothing.

        This is the number printed as "Real Sharpe after correction". It is
        not a forecast: it is the part of the reported Sharpe that the
        selection process does not explain. It can be negative, and a negative
        value means the whole reported edge is smaller than what a search of
        that size would have produced from pure noise.
        """
        observed = self.sharpe_ratio(returns)
        sr0 = self.expected_maximum_sharpe(n_trials, trial_sharpes=trial_sharpes)
        return {
            "observed_sharpe": observed,
            "selection_hurdle_sharpe": sr0,
            "adjusted_sharpe": observed - sr0,
            "n_trials": int(n_trials),
            "correction": "deflated Sharpe (Bailey & Lopez de Prado 2014): observed minus SR0",
        }

    # ------------------------------------------------------------------
    # probability of backtest overfitting (CSCV)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_sharpes(matrix: np.ndarray) -> np.ndarray:
        means = matrix.mean(axis=1)
        sds = matrix.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sr = np.where(sds > 0, means / sds, 0.0)
        return np.nan_to_num(sr, nan=0.0, posinf=0.0, neginf=0.0)

    def probability_of_backtest_overfitting(self, matrix, n_blocks: int = 10,
                                            max_combinations: int = 200,
                                            seed: Optional[int] = None) -> Dict[str, Any]:
        """CSCV probability of backtest overfitting.

        ``matrix`` is configurations x periods: the returns of every variant
        that was tried, over the same window. The periods are cut into
        ``n_blocks`` contiguous slices. For every way of choosing half the
        slices as in-sample, the best configuration in-sample is found and its
        rank is taken out-of-sample. If the in-sample winner keeps landing
        below the median out of sample, the search was fitting noise.

        PBO is the fraction of splits where that happens. 0.5 is chance: the
        definition puts a no-edge strategy at about a half.
        """
        m = np.atleast_2d(np.asarray(matrix, dtype=float))
        if m.ndim != 2:
            raise ValueError("matrix must be 2-D (configurations x periods)")
        n_configs, n_periods = m.shape
        if n_configs < 2:
            raise ValueError("need at least 2 configurations to judge a selection")
        if n_blocks % 2 != 0:
            raise ValueError("n_blocks must be even")
        if n_blocks < 4:
            raise ValueError("n_blocks must be >= 4")
        if n_blocks > n_periods:
            raise ValueError("n_blocks cannot exceed the number of periods")

        usable = (n_periods // n_blocks) * n_blocks
        trimmed = m[:, :usable]
        block_len = usable // n_blocks
        blocks = trimmed.reshape(n_configs, n_blocks, block_len)

        all_splits = list(combinations(range(n_blocks), n_blocks // 2))
        rng = np.random.default_rng(self.seed if seed is None else seed)
        if len(all_splits) > max_combinations:
            pick = rng.choice(len(all_splits), size=max_combinations, replace=False)
            all_splits = [all_splits[i] for i in sorted(pick)]

        logits: List[float] = []
        is_scores: List[float] = []
        oos_scores: List[float] = []
        for split in all_splits:
            is_idx = list(split)
            oos_idx = [i for i in range(n_blocks) if i not in split]
            is_data = blocks[:, is_idx, :].reshape(n_configs, -1)
            oos_data = blocks[:, oos_idx, :].reshape(n_configs, -1)
            sr_is = self._row_sharpes(is_data)
            sr_oos = self._row_sharpes(oos_data)
            best = int(np.argmax(sr_is))
            rank = int(np.sum(sr_oos <= sr_oos[best]))  # 1 = worst
            omega = rank / (n_configs + 1.0)
            omega = min(max(omega, 1e-6), 1.0 - 1e-6)
            logits.append(float(np.log(omega / (1.0 - omega))))
            is_scores.append(float(sr_is[best]))
            oos_scores.append(float(sr_oos[best]))

        logits_arr = np.asarray(logits)
        pbo = float(np.mean(logits_arr <= 0.0))
        slope = float("nan")
        if len(is_scores) >= 3 and np.std(is_scores) > 0:
            slope = float(np.polyfit(is_scores, oos_scores, 1)[0])
        return {
            "test": "probability_of_backtest_overfitting",
            "pbo": pbo,
            "n_configs": int(n_configs),
            "n_periods": int(usable),
            "n_blocks": int(n_blocks),
            "n_combinations": len(all_splits),
            "mean_is_sharpe_of_winner": float(np.mean(is_scores)),
            "mean_oos_sharpe_of_winner": float(np.mean(oos_scores)),
            "performance_degradation_slope": slope,
            "chance_level": 0.5,
        }

    # ------------------------------------------------------------------
    # stability
    # ------------------------------------------------------------------
    def rolling_stability(self, returns, n_folds: int = 5) -> Dict[str, Any]:
        """Sharpe in each sequential fold, and the fraction that is positive."""
        r = as_returns(returns)
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if r.size < n_folds * 20:
            raise ValueError("series too short for that many folds")
        folds = np.array_split(r, n_folds)
        sharpes = [sharpe_ratio(f, self.periods_per_year) for f in folds]
        finite = [s for s in sharpes if np.isfinite(s)]
        return {
            "test": "rolling_stability",
            "n_folds": int(n_folds),
            "fold_sharpes": [float(s) for s in sharpes],
            "positive_fraction": float(np.mean([s > 0 for s in finite])) if finite else 0.0,
            "median_fold_sharpe": float(np.median(finite)) if finite else float("nan"),
            "worst_fold_sharpe": float(np.min(finite)) if finite else float("nan"),
        }

    # ------------------------------------------------------------------
    # the three tests
    # ------------------------------------------------------------------
    def shuffle_test(self, strategy, prices) -> Dict[str, Any]:
        """Test 1. Shuffle the market, re-run the strategy, see what dies.

        The mode is the detector's (``block_shuffle``, ``block_size``): i.i.d.
        permutation by default, moving blocks when asked, so a run that does
        not opt in behaves exactly as it did before the option existed.
        """
        shuffled = self.mc.data_shuffle_test(strategy, prices,
                                             block_shuffle=self.block_shuffle,
                                             block_size=self.block_size)
        own = self.mc.return_order_shuffle(as_returns(strategy.run(prices)))
        return {"data_shuffle": shuffled, "return_order_shuffle": own}

    def monte_carlo_test(self, strategy, prices) -> Dict[str, Any]:
        """Test 2. Run the strategy on 1000 fake markets with the same behaviour."""
        return self.mc.surrogate_market_win_rate(strategy, prices)

    def leak_test(self, strategy, prices) -> Dict[str, Any]:
        """Test 3. Scan the code and probe the data plumbing for look-ahead."""
        return self.leaks.run_all(strategy, prices)

    # ------------------------------------------------------------------
    # the score
    # ------------------------------------------------------------------
    @staticmethod
    def _badness(value: float, threshold: float, higher_is_better: bool = True,
                 floor: Optional[float] = None) -> float:
        """Map a value to a badness in [0, 1] relative to its threshold.

        ``threshold`` is the pass line: badness is 0 on the passing side of it.
        ``floor`` is the value at which the check has failed as completely as
        it can, where badness reaches 1. Between the two it is linear.

        * higher is better (a probability, a retention ratio): floor is the
          bottom, default 0.
        * lower is better (an overfitting probability, a decay): floor is the
          top. For the probability of backtest overfitting the pass line is
          0.5, which is chance, and the floor is 0.75, well past the point
          where the search is worse than a coin flip.

        A non-finite value returns 1.0: a check that could not be computed is
        not evidence in the strategy's favour.
        """
        if not np.isfinite(value):
            return 1.0
        if higher_is_better:
            lo = 0.0 if floor is None else floor
            if threshold == lo:
                return 0.0 if value >= threshold else 1.0
            return float(np.clip((threshold - value) / (threshold - lo), 0.0, 1.0))
        hi = threshold * 1.5 if floor is None else floor
        if hi == threshold:
            return 0.0 if value <= threshold else 1.0
        return float(np.clip((value - threshold) / (hi - threshold), 0.0, 1.0))

    def liar_score(self, checks: Dict[str, float], leak_critical: bool = False) -> Dict[str, Any]:
        """Turn the checks into a 0-100 Liar Score.

        Each check contributes ``weight * badness``. A critical leak finding is
        not a matter of degree -- a track record built on the future is worth
        nothing at all -- so it sets the score to at least 85 regardless of
        what the other checks say.
        """
        components = []
        total = 0.0
        for key, weight in LIAR_SCORE_WEIGHTS.items():
            badness = checks.get(key)
            if badness is None:
                components.append({"check": key, "weight": weight, "badness": None,
                                   "points": 0.0, "applicable": False})
                continue
            badness = float(np.clip(badness, 0.0, 1.0))
            points = weight * badness
            total += points
            components.append({"check": key, "weight": weight, "badness": badness,
                               "points": points, "applicable": True})
        raw = float(np.clip(total, 0.0, 100.0))
        score = raw
        override_applied = False
        if leak_critical and score < 85.0:
            score = 85.0
            override_applied = True
        return {"score": float(np.clip(score, 0.0, 100.0)), "raw_score": raw,
                "components": components, "leak_override_applied": override_applied}

    # ------------------------------------------------------------------
    # the trial
    # ------------------------------------------------------------------
    def out_of_sample_split(self, strategy, prices,
                            is_fraction: Optional[float] = None,
                            warmup: int = 250) -> Dict[str, Any]:
        """Split the price history and return in-sample and out-of-sample returns.

        The out-of-sample run starts ``warmup`` bars before the split so the
        strategy's own indicators are warm, and those warm-up bars are then
        dropped from the reported out-of-sample returns. Without that, the
        first out-of-sample months would be a strategy with no history
        deciding, which is a different strategy.
        """
        p = np.asarray(prices, dtype=float).ravel()
        frac = self.is_fraction if is_fraction is None else float(is_fraction)
        split = int(round(p.size * frac))
        if split < 60 or p.size - split < 30:
            raise ValueError("price series too short to split")
        warm = int(min(warmup, split - 1))
        is_prices = p[:split]
        oos_prices = p[split - warm:]
        is_returns = as_returns(strategy.run(is_prices))
        oos_returns = as_returns(strategy.run(oos_prices))[warm:]
        return {
            "split_index": int(split),
            "is_prices": is_prices,
            "oos_prices": oos_prices,
            "is_returns": is_returns,
            "oos_returns": oos_returns,
            "is_fraction": frac,
            "warmup": warm,
        }

    def walk_forward(self, strategy, prices, n_folds: Optional[int] = None,
                     min_train: int = 250, warmup: int = 250) -> Dict[str, Any]:
        """Re-select on the past, then trade the next unseen block, ``n_folds`` times.

        This is the honest way to measure what a strategy would have done
        live. At each fold the search sees only data up to that point, picks
        its parameters, and then trades a block it has never seen. The
        out-of-sample returns from all folds are joined, so the retention
        figure rests on several unseen windows instead of one, which is the
        difference between a measurement and a coin flip.

        A strategy with parameters fixed in advance skips the selection step
        at each fold and simply trades each unseen block, so its walk-forward
        result is the same rule evaluated forward.
        """
        p = np.asarray(prices, dtype=float).ravel()
        n = p.size
        n_folds = self.n_folds if n_folds is None else int(n_folds)
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        step = n // (n_folds + 1)
        if step <= 0 or step < 30:
            raise ValueError("price series too short for walk-forward evaluation")
        if step * (n_folds + 1) > n:
            raise ValueError("series too short for that many folds")

        grid = list(strategy.param_grid() or [])
        selection_mode = getattr(strategy, "selection_mode", "select")
        original = strategy.get_params()
        pieces: List[np.ndarray] = []
        folds: List[Dict[str, Any]] = []
        try:
            for i in range(1, n_folds + 1):
                train_end = i * step
                test_end = min((i + 1) * step, n)
                if train_end < min_train:
                    continue
                chosen = dict(original)
                if grid and selection_mode == "select":
                    res = self._run_grid(strategy, p[:train_end], grid)
                    chosen = dict(grid[int(np.nanargmax(res["sharpes"]))])
                    strategy.set_params(chosen)
                warm = int(min(warmup, train_end - 1))
                test_prices = p[train_end - warm:test_end]
                returns = as_returns(strategy.run(test_prices))
                length = test_end - train_end
                piece = returns[-length:] if returns.size >= length else returns
                pieces.append(piece)
                folds.append({
                    "fold": i,
                    "train_bars": int(train_end),
                    "test_bars": int(length),
                    "params": chosen,
                    "sharpe": float(sharpe_ratio(piece, self.periods_per_year)),
                    "total_return": float(total_return(piece)),
                })
        finally:
            strategy.set_params(original)
        if not pieces:
            raise ValueError("no walk-forward folds could be evaluated")
        combined = np.concatenate(pieces)
        fold_sharpes = [f["sharpe"] for f in folds]
        return {
            "test": "walk_forward",
            "n_folds": len(folds),
            "oos_observations": int(combined.size),
            "oos_sharpe": float(sharpe_ratio(combined, self.periods_per_year)),
            "oos_total_return": float(total_return(combined)),
            "oos_max_drawdown": float(max_drawdown(combined).magnitude),
            "positive_fold_fraction": float(np.mean([s > 0 for s in fold_sharpes])),
            "folds": folds,
            "oos_returns": combined,
        }

    def _run_grid(self, strategy, prices, grid: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Run every parameter variant over ``prices``; return the matrix and sharpes."""
        rows: List[np.ndarray] = []
        sharpes: List[float] = []
        for params in grid:
            strategy.set_params(dict(params))
            try:
                r = as_returns(strategy.run(prices))
            except ValueError:
                r = np.zeros(len(prices) - 1)
            if r.size != len(prices) - 1:
                raise ValueError("strategy.run must return one return per price step")
            rows.append(r)
            sharpes.append(sharpe_ratio(r, self.periods_per_year))
        return {"matrix": np.vstack(rows), "sharpes": np.asarray(sharpes, dtype=float)}

    def put_on_trial(self, strategy, prices,
                     n_sims: Optional[int] = None,
                     run_monte_carlo: bool = True,
                     run_leak_tests: bool = True) -> Dict[str, Any]:
        """The whole pipeline: split, select, test, score, verdict.

        Order matters and is the honest one:

        1. split the history before anything else;
        2. if the strategy has a parameter grid, run the search on the
           in-sample part only and keep the winner;
        3. run the winner on the out-of-sample part, which no parameter has
           ever seen;
        4. compute the deflated Sharpe with the number of trials the search
           actually used;
        5. run the three tests;
        6. score and judge.
        """
        p = np.asarray(prices, dtype=float).ravel()
        split = self.out_of_sample_split(strategy, p)
        grid = list(strategy.param_grid() or [])
        selection_mode = getattr(strategy, "selection_mode", "select")

        trial_matrix = None
        trial_sharpes = None
        best_params: Dict[str, Any] = {}
        n_trials = 1
        if grid:
            grid_result = self._run_grid(strategy, split["is_prices"], grid)
            trial_matrix = grid_result["matrix"]
            trial_sharpes = grid_result["sharpes"]
            if selection_mode == "select":
                best_idx = int(np.nanargmax(trial_sharpes))
                best_params = dict(grid[best_idx])
                strategy.set_params(best_params)
                n_trials = len(grid)
            else:
                # sensitivity sweep: parameters stay fixed, the grid only
                # measures whether the result is a fragile point in the space
                best_params = dict(strategy.get_params())
                n_trials = 1

        is_returns = as_returns(strategy.run(split["is_prices"]))
        oos_returns = split["oos_returns"]

        walk_forward = None
        try:
            walk_forward = self.walk_forward(strategy, p, n_folds=self.n_folds)
        except ValueError as exc:
            walk_forward = {"test": "walk_forward", "error": str(exc)}

        result = BacktestResult(
            strategy_name=getattr(strategy, "name", type(strategy).__name__),
            returns=is_returns,
            n_trials=n_trials,
            trial_sharpes=trial_sharpes,
            trial_matrix=trial_matrix,
            params=best_params,
        )
        return self.analyze(result, oos_returns=oos_returns, strategy=strategy,
                            prices=p, n_sims=n_sims, run_monte_carlo=run_monte_carlo,
                            run_leak_tests=run_leak_tests,
                            selection_mode=selection_mode,
                            grid_size=len(grid), walk_forward=walk_forward)

    def analyze(self, result: BacktestResult, oos_returns: Optional[Sequence[float]] = None,
                strategy: Any = None, prices: Optional[Sequence[float]] = None,
                n_sims: Optional[int] = None,
                run_monte_carlo: bool = True,
                run_leak_tests: bool = True,
                selection_mode: str = "select",
                grid_size: int = 0,
                walk_forward: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Judge one backtest.

        ``oos_returns`` is optional: without it the tool can still deflate the
        Sharpe, measure stability and score the result, but it cannot run the
        out-of-sample test or the two strategy-level tests, and it says so in
        the report instead of quietly skipping them.
        """
        r = as_returns(result.returns)
        mc = MonteCarlo(n_sims=n_sims or self.n_sims, seed=self.seed,
                        periods_per_year=self.periods_per_year)

        sharpe = sharpe_ratio(r, self.periods_per_year)
        ret = total_return(r)
        active = int(np.sum(r != 0.0))
        n_obs = int(r.size)

        dsr = deflated_sharpe_ratio(r, n_trials=result.n_trials,
                                    trial_sharpes=result.trial_sharpes,
                                    periods_per_year=self.periods_per_year)
        psr = probabilistic_sharpe_ratio(r, 0.0, self.periods_per_year)
        adjusted = self.selection_adjusted_sharpe(r, result.n_trials,
                                                  result.trial_sharpes)

        tests: Dict[str, Any] = {
            "metrics": {
                "n_observations": n_obs,
                "active_observations": active,
                "total_return": ret,
                "cagr": cagr(r, self.periods_per_year),
                "annualized_volatility": annualized_volatility(r, self.periods_per_year),
                "sharpe": sharpe,
                "sortino": sortino_ratio(r, self.periods_per_year),
                "calmar": calmar_ratio(r, self.periods_per_year),
                "max_drawdown": max_drawdown(r).magnitude,
                "hit_rate": hit_rate(r),
                "profit_factor": profit_factor(r),
                "skew": skewness(r),
                "kurtosis": kurtosis(r),
                "autocorrelation_1": autocorrelation(r, 1),
                "t_statistic": t_statistic(r),
            },
            "selection_bias": {
                "n_trials": int(result.n_trials),
                "selection_mode": selection_mode,
                "grid_size": int(grid_size),
                "probabilistic_sharpe_ratio": psr,
                "deflated_sharpe_ratio": dsr,
                "expected_maximum_sharpe_of_n_trials": adjusted["selection_hurdle_sharpe"],
                "selection_adjusted_sharpe": adjusted["adjusted_sharpe"],
                "correction": adjusted["correction"],
            },
        }

        # probability of backtest overfitting
        if result.trial_matrix is not None and result.trial_matrix.shape[0] >= 2:
            try:
                tests["probability_of_backtest_overfitting"] = \
                    self.probability_of_backtest_overfitting(result.trial_matrix)
            except ValueError as exc:
                tests["probability_of_backtest_overfitting"] = {
                    "test": "probability_of_backtest_overfitting",
                    "pbo": float("nan"),
                    "error": str(exc),
                }
        else:
            tests["probability_of_backtest_overfitting"] = {
                "test": "probability_of_backtest_overfitting",
                "pbo": float("nan"),
                "error": "no trial matrix: no search was recorded, so there is no selection process to judge",
            }

        # stability
        tests["rolling_stability"] = self.rolling_stability(r)

        # walk-forward: several unseen windows rather than one
        if walk_forward is None:
            tests["walk_forward"] = {"test": "walk_forward", "error": "not run"}
        else:
            wf = dict(walk_forward)
            wf.pop("oos_returns", None)
            tests["walk_forward"] = wf

        # out-of-sample
        oos_sharpe = float("nan")
        retention = float("nan")
        if oos_returns is not None and len(np.asarray(oos_returns).ravel()) >= 30:
            oos = as_returns(oos_returns)
            oos_sharpe = sharpe_ratio(oos, self.periods_per_year)
            if np.isfinite(sharpe) and sharpe > 0:
                retention = oos_sharpe / sharpe
            tests["out_of_sample"] = {
                "test": "out_of_sample_split",
                "is_fraction": self.is_fraction,
                "oos_observations": int(oos.size),
                "oos_sharpe": oos_sharpe,
                "oos_total_return": total_return(oos),
                "oos_max_drawdown": max_drawdown(oos).magnitude,
                "retention": retention,
                "sharpe_decay": (sharpe - oos_sharpe) if np.isfinite(sharpe) else float("nan"),
            }
        else:
            tests["out_of_sample"] = {
                "test": "out_of_sample_split",
                "oos_sharpe": float("nan"),
                "retention": float("nan"),
                "note": "no out-of-sample series supplied: this test did not run",
            }

        # monte carlo on returns (always available) and on the strategy (when given)
        tests["monte_carlo_returns"] = {
            "sign_permutation": mc.sign_permutation_pvalue(r),
            "sharpe_bootstrap": mc.block_bootstrap_sharpe(r, block_size=self.block_size),
            "drawdown_shuffle": mc.shuffled_drawdown(r),
        }
        if strategy is not None and prices is not None:
            if run_monte_carlo:
                tests["monte_carlo_strategy"] = self.monte_carlo_test(strategy, prices)
                tests["shuffle_test"] = self.shuffle_test(strategy, prices)
            else:
                tests["monte_carlo_strategy"] = {"skipped": True}
                tests["shuffle_test"] = {"skipped": True}
            if run_leak_tests:
                tests["leak_test"] = self.leak_test(strategy, prices)
            else:
                tests["leak_test"] = {"skipped": True}
        else:
            tests["monte_carlo_strategy"] = {
                "skipped": True,
                "note": "no strategy object supplied: run it from the strategy to get this test",
            }
            tests["shuffle_test"] = {"skipped": True}
            tests["leak_test"] = {"skipped": True}

        # ---- retention: walk-forward when available, single split otherwise
        wf = tests.get("walk_forward", {})
        wf_sharpe = wf.get("oos_sharpe", float("nan")) if "oos_sharpe" in wf else float("nan")
        retention_source = "single out-of-sample split"
        if np.isfinite(wf_sharpe) and np.isfinite(sharpe) and sharpe > 0:
            retention = float(wf_sharpe / sharpe)
            retention_source = "walk-forward, " + str(wf.get("n_folds", 0)) + " unseen windows"
            tests["out_of_sample"]["retention_walk_forward"] = retention
            tests["out_of_sample"]["retention_source"] = retention_source

        # ---- checks -> score -------------------------------------------
        thr = self.thresholds
        pbo_value = tests["probability_of_backtest_overfitting"].get("pbo", float("nan"))
        pbo_configs = int(tests["probability_of_backtest_overfitting"].get("n_configs", 0) or 0)
        mc_strategy = tests["monte_carlo_strategy"]
        win_rate = float(mc_strategy.get("win_rate", float("nan")))
        stability = tests["rolling_stability"]["positive_fraction"]
        leak = tests["leak_test"]
        leak_critical = bool(leak.get("any_critical_leak", False))

        checks: Dict[str, Optional[float]] = {
            "deflated_sharpe": self._badness(dsr, self._thr("deflated_sharpe_ratio")),
            "oos_retention": self._badness(retention, self._thr("oos_retention"))
            if np.isfinite(retention) else 1.0,
            "pbo": self._badness(pbo_value, self._thr("pbo"),
                                 higher_is_better=False, floor=0.75)
            if np.isfinite(pbo_value) and pbo_configs >= 10
            and selection_mode == "select" else None,
            "monte_carlo_win_rate": self._badness(win_rate,
                                                  self._thr("monte_carlo_win_rate"),
                                                  floor=0.50)
            if np.isfinite(win_rate) else None,
            "stability": self._badness(stability, self._thr("stability")),
            "sample_size": 0.0 if (n_obs >= self._thr("min_observations")
                                   and active >= self._thr("min_active_observations")) else 1.0,
        }
        score = self.liar_score(checks, leak_critical=leak_critical)
        band = liar_band(score["score"])
        verdict_text = band["verdict"]
        if leak_critical:
            verdict_text = "LOOK-AHEAD LEAK - DO NOT TRADE"

        evidence = self._build_evidence(checks, tests, dsr, retention, pbo_value,
                                        win_rate, stability, leak, n_obs, active,
                                        selection_mode=selection_mode)
        caveats = self._caveats(tests, strategy, oos_returns)

        verdict = Verdict(
            strategy_name=result.strategy_name,
            backtest_return=ret,
            backtest_sharpe=sharpe,
            liar_score=score["score"],
            band=band["band"],
            verdict=verdict_text,
            real_sharpe_after_correction=adjusted["adjusted_sharpe"],
            evidence=evidence,
            tests=tests,
            caveats=caveats,
        )
        report = verdict.to_dict()
        report["liar_score_components"] = score
        report["band_range"] = band["range"]
        report["thresholds"] = thr
        report["params"] = result.params
        return report

    # ------------------------------------------------------------------
    def _build_evidence(self, checks, tests, dsr, retention, pbo_value, win_rate,
                        stability, leak, n_obs, active,
                        selection_mode: str = "select") -> List[Dict[str, Any]]:
        """One row per check: what was measured, against what, and the verdict."""
        rows: List[Dict[str, Any]] = []

        def row(key, label, value, threshold, passed, note):
            rows.append({
                "check": key, "label": label,
                "value": None if value is None else float(value),
                "threshold": float(threshold),
                "passed": bool(passed), "note": note,
                "badness": checks.get(key),
            })

        row("deflated_sharpe", "Deflated Sharpe ratio (edge survives N trials)",
            dsr, self._thr("deflated_sharpe_ratio"),
            np.isfinite(dsr) and dsr >= self._thr("deflated_sharpe_ratio"),
            f"{int(tests['selection_bias']['n_trials'])} trial(s) tried; "
            f"expected best-of-N Sharpe with no edge = "
            f"{tests['selection_bias']['expected_maximum_sharpe_of_n_trials']:.2f}")

        wf_info = tests.get("walk_forward", {})
        oos_note = (f"in-sample Sharpe {tests['metrics']['sharpe']:.2f}; "
                    f"walk-forward out-of-sample {wf_info.get('oos_sharpe', float('nan')):.2f} "
                    f"over {wf_info.get('n_folds', 0)} unseen windows"
                    if np.isfinite(wf_info.get("oos_sharpe", float("nan")))
                    else f"in-sample Sharpe {tests['metrics']['sharpe']:.2f}; "
                         f"single split out-of-sample "
                         f"{tests['out_of_sample']['oos_sharpe']:.2f}")
        row("oos_retention", "Out-of-sample Sharpe retention",
            retention, self._thr("oos_retention"),
            np.isfinite(retention) and retention >= self._thr("oos_retention"),
            oos_note)

        pbo_note = (f"{tests['probability_of_backtest_overfitting'].get('n_configs', 0)} "
                    f"variants, {tests['probability_of_backtest_overfitting'].get('n_combinations', 0)} "
                    f"CSCV splits")
        if not np.isfinite(pbo_value):
            pbo_note = tests["probability_of_backtest_overfitting"].get("error", pbo_note)
        pbo_scored = (selection_mode == "select"
                      and int(tests["probability_of_backtest_overfitting"].get("n_configs", 0) or 0) >= 10)
        if not pbo_scored:
            pbo_note += (" -- reported for information, not scored: this run did not choose its "
                         "parameters with a search, so there is no selection process to judge")
        row("pbo", "Probability of backtest overfitting (CSCV)",
            pbo_value if np.isfinite(pbo_value) else None, self._thr("pbo"),
            (pbo_value <= self._thr("pbo")) if pbo_scored else True, pbo_note)

        row("monte_carlo_win_rate", "Win rate on 1000 surrogate markets",
            win_rate if np.isfinite(win_rate) else None,
            self._thr("monte_carlo_win_rate"),
            np.isfinite(win_rate) and win_rate >= self._thr("monte_carlo_win_rate"),
            "chance is 0.50; " + ("test did not run" if not np.isfinite(win_rate)
                                  else f"{int(tests['monte_carlo_strategy'].get('n_surrogates', 0))} fake markets"))

        row("stability", "Share of folds with a positive Sharpe", stability,
            self._thr("stability"), stability >= self._thr("stability"),
            f"{tests['rolling_stability']['n_folds']} sequential folds")

        sample_ok = (n_obs >= self._thr("min_observations")
                     and active >= self._thr("min_active_observations"))
        row("sample_size", "Enough data to conclude anything", float(n_obs),
            self._thr("min_observations"), sample_ok,
            f"{n_obs} observations, {active} bars with a position")

        if leak and not leak.get("skipped"):
            static = leak.get("static_scan", {})
            prefix = leak.get("prefix_stability", {})
            rows.append({
                "check": "leak",
                "label": "Look-ahead leak (static scan + point-in-time probe)",
                "value": float(static.get("critical_count", 0)),
                "threshold": 0.0,
                "passed": not leak.get("any_critical_leak", False),
                "note": (f"{static.get('critical_count', 0)} critical finding(s), "
                         f"{static.get('warning_count', 0)} warning(s); "
                         f"prefix stable on {prefix.get('n_stable', 0)}/"
                         f"{prefix.get('cut_points_checked', 0)} cuts"),
                "badness": 1.0 if leak.get("any_critical_leak") else 0.0,
            })
        return rows

    def _caveats(self, tests, strategy, oos_returns) -> List[str]:
        """What this run could not establish. Printed with every verdict."""
        caveats: List[str] = []
        if strategy is None:
            caveats.append(
                "No strategy object was supplied, so the shuffle test, the surrogate-market "
                "test and the leak test did not run. A returns series alone cannot prove a "
                "strategy is clean, only that its numbers are weak.")
        if oos_returns is None:
            caveats.append(
                "No out-of-sample series was supplied, so the retention check was scored as a "
                "failure. Pass the out-of-sample part of the history, or run the strategy "
                "through put_on_trial, to have it measured.")
        if not np.isfinite(tests["probability_of_backtest_overfitting"].get("pbo", float("nan"))):
            caveats.append(
                "No parameter search was recorded, so the probability of backtest overfitting "
                "could not be measured. The deflated Sharpe still prices in the number of "
                "trials you declared, so declare it honestly.")
        caveats.append(
            "This tool judges a backtest. It cannot detect a strategy that is real today and "
            "stops working tomorrow, a leak in a data feed it never sees, or survivorship bias "
            "in a price history that was already filtered before it arrived.")
        return caveats
