"""
tests/test_liar.py
==================

The tests are the argument that the tool works, so they are written to fail if
the statistics are wrong, not just if the code crashes.

Run them with:  python -m pytest tests -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.leak_checker import STATIC_RULES, LeakChecker
from core.liar_detector import (
    DEFAULT_THRESHOLDS,
    LIAR_SCORE_WEIGHTS,
    WEIGHT_RATIONALE,
    BacktestResult,
    LiarDetector,
    liar_band,
)
from core.metrics import (
    annualized_volatility,
    as_returns,
    autocorrelation,
    cagr,
    calmar_ratio,
    deflated_sharpe_ratio,
    equity_curve,
    expected_maximum_sharpe,
    hit_rate,
    kurtosis,
    max_drawdown,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    profit_factor,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    t_statistic,
    total_return,
)
from core.monte_carlo import MonteCarlo
from data.generator import (
    example_market,
    generate_null_prices,
    generate_prices,
    generate_returns_matrix,
    load_returns_csv,
    save_returns_csv,
)
from reports.report_generator import render_markdown, summary_block
from strategies import BaseStrategy
from strategies.example_fake_strategy import ExampleFakeStrategy
from strategies.example_real_strategy import ExampleRealStrategy
from main import build_parser


# ---------------------------------------------------------------------------
# helpers: strategies that are wrong in specific, known ways
# ---------------------------------------------------------------------------
class PeekingStrategy(BaseStrategy):
    """Buys when the next bar goes up. The leak is the whole strategy."""

    name = "peeker"
    default_params: dict = {}

    def generate_signals(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        p = np.asarray(prices, dtype=float).ravel()
        pos = np.zeros(p.size)
        if p.size > 1:
            pos[:-1] = np.sign(np.diff(p))
        if lag:
            pos = np.concatenate([np.zeros(lag), pos[:-lag]]) if lag < p.size else np.zeros(p.size)
        return pos


class SeriesLengthLeak(BaseStrategy):
    """A decision that depends on how much data there is.

    Contrived on purpose: it is the clearest possible case of a decision at
    time t that changes when data after t arrives, which is what the
    point-in-time probe is built to find. Real leaks look like this in the
    data plumbing -- a normalisation, a ranking, a resampling step that
    quietly uses the whole series.
    """

    name = "series length leak"
    default_params: dict = {}

    def generate_signals(self, prices: np.ndarray, lag: int = 0) -> np.ndarray:
        p = np.asarray(prices, dtype=float).ravel()
        pos = np.where(np.arange(p.size) > p.size - 5, 1.0, -1.0)
        if lag:
            pos = np.concatenate([np.zeros(lag), pos[:-lag]]) if lag < p.size else np.zeros(p.size)
        return pos


@pytest.fixture(scope="module")
def trending_prices():
    return example_market("trending", n_periods=2000, seed=42)


@pytest.fixture(scope="module")
def null_prices():
    return example_market("null", n_periods=1200, seed=42)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_as_returns_flattens_and_casts():
    out = as_returns([[0.01], [0.02]])
    assert out.shape == (2,)
    assert out.dtype == float


def test_as_returns_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        as_returns([0.01, np.nan, 0.02])


def test_as_returns_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        as_returns([])


def test_sharpe_matches_its_definition():
    r = np.array([0.01, -0.005, 0.02, 0.0, 0.015])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_of_constant_positive_returns_is_infinite():
    assert sharpe_ratio(np.full(50, 0.001)) == float("inf")


def test_sharpe_of_constant_zero_returns_is_zero():
    assert sharpe_ratio(np.zeros(50)) == 0.0


def test_sharpe_needs_two_points():
    assert np.isnan(sharpe_ratio([0.01]))


def test_equity_curve_compounds():
    r = np.array([0.10, -0.10])
    assert equity_curve(r)[-1] == pytest.approx(1.1 * 0.9)


def test_total_return_matches_equity_curve():
    r = np.array([0.05, 0.05])
    assert total_return(r) == pytest.approx(1.05 ** 2 - 1)


def test_max_drawdown_known_case():
    r = np.array([0.10, -0.50, 0.10])
    dd = max_drawdown(r)
    assert dd.magnitude == pytest.approx(0.5, abs=1e-12)


def test_max_drawdown_of_a_rising_series_is_zero():
    assert max_drawdown(np.full(20, 0.01)).magnitude == pytest.approx(0.0, abs=1e-12)


def test_max_drawdown_reports_indices():
    r = np.array([0.10, -0.50, 0.10])
    dd = max_drawdown(r)
    assert dd.trough_index == 1


def test_cagr_of_a_year_of_daily_returns():
    r = np.full(252, 0.0005)
    assert cagr(r) == pytest.approx((1.0005 ** 252) - 1, rel=1e-9)


def test_annualized_volatility_scales_by_root_periods():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 1000)
    assert annualized_volatility(r) == pytest.approx(r.std(ddof=1) * np.sqrt(252))


def test_sortino_is_above_sharpe_when_downside_is_small():
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.01, 500)
    assert sortino_ratio(r) > sharpe_ratio(r)


def test_hit_rate_ignores_flat_periods():
    r = np.array([0.01, 0.0, -0.01, 0.02, 0.0])
    assert hit_rate(r) == pytest.approx(2 / 3)


def test_profit_factor_known_case():
    r = np.array([0.02, -0.01, 0.03])
    assert profit_factor(r) == pytest.approx(0.05 / 0.01)


def test_skewness_and_kurtosis_of_normal_sample():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 1, 20000)
    assert abs(skewness(r)) < 0.1
    assert abs(kurtosis(r) - 3.0) < 0.2


def test_autocorrelation_recovers_ar1_coefficient():
    rng = np.random.default_rng(3)
    phi, n = 0.6, 20000
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + rng.normal(0, 1)
    assert autocorrelation(r, 1) == pytest.approx(phi, abs=0.03)


def test_t_statistic_matches_manual():
    r = np.array([0.01, 0.02, -0.01, 0.03])
    assert t_statistic(r) == pytest.approx(r.mean() / (r.std(ddof=1) / np.sqrt(4)))


def test_calmar_is_cagr_over_drawdown():
    r = np.array([0.01, -0.20, 0.02, 0.03])
    assert calmar_ratio(r) == pytest.approx(cagr(r) / max_drawdown(r).magnitude)


# ---------------------------------------------------------------------------
# selection-bias corrections
# ---------------------------------------------------------------------------
def test_expected_maximum_sharpe_of_one_trial_is_zero():
    assert expected_maximum_sharpe(1, 0.001) == 0.0


def test_expected_maximum_sharpe_grows_with_trials():
    small = expected_maximum_sharpe(10, 1e-4)
    large = expected_maximum_sharpe(10000, 1e-4)
    assert large > small > 0


def test_expected_maximum_sharpe_grows_with_trial_variance():
    assert expected_maximum_sharpe(100, 4e-4) > expected_maximum_sharpe(100, 1e-4)


def test_expected_maximum_sharpe_rejects_bad_input():
    with pytest.raises(ValueError):
        expected_maximum_sharpe(0, 0.001)
    with pytest.raises(ValueError):
        expected_maximum_sharpe(10, -1.0)


def test_psr_rises_with_the_sharpe():
    rng = np.random.default_rng(4)
    weak = rng.normal(0.0002, 0.01, 1000)
    strong = rng.normal(0.0015, 0.01, 1000)
    assert probabilistic_sharpe_ratio(strong) > probabilistic_sharpe_ratio(weak)


def test_psr_rises_with_sample_length():
    rng = np.random.default_rng(5)
    long_series = rng.normal(0.0008, 0.01, 4000)
    assert probabilistic_sharpe_ratio(long_series) > probabilistic_sharpe_ratio(long_series[:500])


def test_psr_of_a_strong_positive_series_exceeds_95_percent():
    rng = np.random.default_rng(6)
    r = rng.normal(0.0015, 0.01, 2000)
    assert probabilistic_sharpe_ratio(r) > 0.95


def test_dsr_with_one_trial_equals_psr():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0008, 0.01, 1000)
    assert deflated_sharpe_ratio(r, n_trials=1) == pytest.approx(
        probabilistic_sharpe_ratio(r))


def test_dsr_falls_as_more_trials_are_declared():
    rng = np.random.default_rng(8)
    r = rng.normal(0.0008, 0.01, 1000)
    one = deflated_sharpe_ratio(r, n_trials=1)
    many = deflated_sharpe_ratio(r, n_trials=5000)
    assert many < one


def test_dsr_uses_the_spread_of_the_trials_when_given():
    rng = np.random.default_rng(9)
    r = rng.normal(0.0008, 0.01, 1000)
    tight = deflated_sharpe_ratio(r, n_trials=100, trial_sharpes=np.linspace(-0.05, 0.05, 100))
    wide = deflated_sharpe_ratio(r, n_trials=100, trial_sharpes=np.linspace(-3.0, 3.0, 100))
    assert wide < tight


def test_minimum_track_record_length_is_infinite_without_an_edge():
    rng = np.random.default_rng(10)
    r = rng.normal(-0.0002, 0.01, 500)
    assert minimum_track_record_length(r) == float("inf")


def test_minimum_track_record_length_shrinks_with_a_bigger_sharpe():
    rng = np.random.default_rng(11)
    weak = minimum_track_record_length(rng.normal(0.0004, 0.01, 1000))
    strong = minimum_track_record_length(rng.normal(0.0012, 0.01, 1000))
    assert strong < weak


# ---------------------------------------------------------------------------
# the shuffle test and the Monte Carlo test
# ---------------------------------------------------------------------------
def test_shuffling_own_returns_cannot_change_the_sharpe():
    rng = np.random.default_rng(12)
    r = rng.normal(0.0005, 0.01, 400)
    out = MonteCarlo(n_sims=100, seed=1).return_order_shuffle(r)
    assert out["sharpe_invariant"] is True
    assert out["shuffled_sharpe_mean"] == pytest.approx(out["original_sharpe"], abs=1e-9)


def test_data_shuffle_destroys_a_real_edge():
    prices = example_market("trending", n_periods=4000, seed=42)
    mc = MonteCarlo(n_sims=100, seed=1)
    out = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100)
    assert out["original_sharpe"] > 0.8
    assert out["fraction_destroyed"] > 0.5


def test_data_shuffle_cannot_kill_a_peeking_strategy(trending_prices):
    mc = MonteCarlo(n_sims=100, seed=1)
    out = mc.data_shuffle_test(PeekingStrategy(), trending_prices, n_sims=100)
    assert out["original_sharpe"] > 1.0
    assert out["shuffled_sharpe_mean"] > 1.0


# ---------------------------------------------------------------------------
# block shuffle: the option that keeps short-range dependence
# ---------------------------------------------------------------------------
def _ar1_returns(n: int = 2000, phi: float = 0.6, seed: int = 3) -> np.ndarray:
    """A return series with real lag-1 dependence, for the resampling tests."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 0.01, n)
    r = np.empty(n)
    r[0] = eps[0]
    for i in range(1, n):
        r[i] = phi * r[i - 1] + eps[i]
    return r


def _lag1(x) -> float:
    a, b = x[:-1] - x.mean(), x[1:] - x.mean()
    return float(np.corrcoef(a, b)[0, 1])


def test_iid_shuffle_removes_serial_dependence():
    r = _ar1_returns()
    mc = MonteCarlo(n_sims=100, seed=1)
    rng = np.random.default_rng(5)
    assert _lag1(r) > 0.5
    shuffled = [_lag1(mc.resample_log_returns(r, rng=rng)) for _ in range(30)]
    assert abs(float(np.mean(shuffled))) < 0.1


def test_block_shuffle_keeps_serial_dependence():
    r = _ar1_returns()
    mc = MonteCarlo(n_sims=100, seed=1)
    rng = np.random.default_rng(5)
    shuffled = [_lag1(mc.resample_log_returns(r, block_shuffle=True, block_size=20, rng=rng))
                for _ in range(30)]
    kept = float(np.mean(shuffled))
    assert kept > 0.4
    assert kept < _lag1(r) + 0.1


def test_block_shuffle_of_one_is_the_iid_shuffle():
    r = _ar1_returns()
    mc = MonteCarlo(n_sims=100, seed=1)
    rng = np.random.default_rng(5)
    shuffled = [_lag1(mc.resample_log_returns(r, block_shuffle=True, block_size=1, rng=rng))
                for _ in range(30)]
    assert abs(float(np.mean(shuffled))) < 0.1


def test_a_block_as_long_as_the_series_leaves_it_unchanged():
    r = _ar1_returns(n=400)
    mc = MonteCarlo(n_sims=100, seed=1)
    out = mc.resample_log_returns(r, block_shuffle=True, block_size=r.size,
                                  rng=np.random.default_rng(5))
    assert np.allclose(out, r)


def test_block_size_must_be_positive():
    r = _ar1_returns(n=200)
    mc = MonteCarlo(n_sims=100, seed=1)
    with pytest.raises(ValueError):
        mc.resample_log_returns(r, block_shuffle=True, block_size=0,
                                rng=np.random.default_rng(5))
    with pytest.raises(ValueError):
        LiarDetector(n_sims=100, block_size=0)


def test_shuffle_test_default_is_still_the_iid_permutation():
    prices = example_market("trending", n_periods=4000, seed=42)
    mc = MonteCarlo(n_sims=100, seed=1)
    default = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100)
    explicit = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100,
                                   block_shuffle=False)
    assert default["resampling"] == "iid_permutation"
    assert default["block_size"] is None
    assert default == explicit
    # The number a default run printed before the option existed: opting out
    # has to leave every existing report exactly as it was.
    assert default["shuffled_sharpe_mean"] == pytest.approx(0.12393657929075641, rel=1e-9)


def test_block_shuffle_keeps_more_of_a_trend_edge_than_iid():
    prices = example_market("trending", n_periods=4000, seed=42)
    mc = MonteCarlo(n_sims=100, seed=1)
    iid = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100)
    blocked = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100,
                                   block_shuffle=True, block_size=50)
    assert blocked["resampling"] == "moving_block"
    assert blocked["block_size"] == 50
    assert blocked["shuffled_sharpe_mean"] > iid["shuffled_sharpe_mean"]
    assert blocked["fraction_destroyed"] < iid["fraction_destroyed"]


def test_block_shuffle_default_block_is_the_cube_root():
    prices = example_market("trending", n_periods=4000, seed=42)
    mc = MonteCarlo(n_sims=100, seed=1)
    out = mc.data_shuffle_test(ExampleRealStrategy(), prices, n_sims=100, block_shuffle=True)
    assert out["block_size"] == mc._default_block(prices.size - 1) == 16


def test_detector_wires_the_block_option_into_the_shuffle_test():
    prices = example_market("trending", n_periods=600, seed=42)
    detector = LiarDetector(n_sims=100, seed=1, block_shuffle=True, block_size=25)
    out = detector.shuffle_test(ExampleRealStrategy(), prices)
    assert out["data_shuffle"]["resampling"] == "moving_block"
    assert out["data_shuffle"]["block_size"] == 25


def test_detector_block_size_reaches_the_sharpe_bootstrap():
    rng = np.random.default_rng(21)
    returns = rng.normal(0.0005, 0.01, 600)
    detector = LiarDetector(n_sims=100, seed=1, block_size=30)
    report = detector.analyze(BacktestResult(strategy_name="t", returns=returns))
    bootstrap = report["tests"]["monte_carlo_returns"]["sharpe_bootstrap"]
    assert bootstrap["block_size"] == 30


def test_cli_accepts_the_block_flags():
    parser = build_parser()
    run = parser.parse_args(["run", "--block-shuffle", "--block-size", "20"])
    assert run.block_shuffle is True
    assert run.block_size == 20
    default = parser.parse_args(["run"])
    assert default.block_shuffle is False
    assert default.block_size is None
    analyse = parser.parse_args(["analyze", "--returns-file", "r.csv", "--block-size", "10"])
    assert analyse.block_size == 10


def test_cli_run_with_block_shuffle_end_to_end():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "main.py", "run", "--strategy", "real", "--bars", "600",
         "--sims", "100", "--no-write", "--block-shuffle", "--block-size", "20"],
        cwd=root, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    assert "moving blocks of returns (20 bars)" in proc.stdout


def test_surrogate_win_rate_is_about_half_for_a_fitted_rule_on_noise(null_prices):
    strategy = ExampleFakeStrategy()
    best, best_sharpe = None, -np.inf
    is_prices = null_prices[: int(null_prices.size * 0.7)]
    for params in strategy.param_grid():
        strategy.set_params(params)
        sr = sharpe_ratio(strategy.run(is_prices))
        if sr > best_sharpe:
            best, best_sharpe = dict(params), sr
    strategy.set_params(best)
    assert best_sharpe > 0.5  # it looks good in sample, which is the point
    out = MonteCarlo(n_sims=200, seed=3).surrogate_market_win_rate(strategy, null_prices)
    assert 0.30 <= out["win_rate"] <= 0.70


def test_surrogate_win_rate_is_high_for_a_real_edge(trending_prices):
    out = MonteCarlo(n_sims=100, seed=3).surrogate_market_win_rate(
        ExampleRealStrategy(), trending_prices)
    assert out["win_rate"] >= 0.60


def test_sign_permutation_p_value_is_small_for_a_positive_mean():
    rng = np.random.default_rng(13)
    out = MonteCarlo(n_sims=500, seed=4).sign_permutation_pvalue(rng.normal(0.002, 0.01, 500))
    assert out["p_value"] < 0.01


def test_sign_permutation_p_value_is_large_for_a_zero_mean():
    rng = np.random.default_rng(14)
    out = MonteCarlo(n_sims=500, seed=4).sign_permutation_pvalue(rng.normal(0.0, 0.01, 500))
    assert out["p_value"] > 0.05


def test_block_bootstrap_interval_contains_the_observed_sharpe():
    rng = np.random.default_rng(15)
    r = rng.normal(0.0006, 0.01, 1000)
    out = MonteCarlo(n_sims=300, seed=5).block_bootstrap_sharpe(r)
    assert out["ci_low"] < out["observed_sharpe"] < out["ci_high"]


def test_shuffled_drawdown_percentile_is_a_probability():
    rng = np.random.default_rng(16)
    out = MonteCarlo(n_sims=100, seed=6).shuffled_drawdown(rng.normal(0.0005, 0.01, 400))
    assert 0.0 <= out["percentile_of_observed"] <= 1.0


def test_estimate_market_behaviour_recovers_volatility():
    rng = np.random.default_rng(17)
    r = rng.normal(0.0, 0.01, 2000)
    prices = 100 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    behaviour = MonteCarlo.estimate_market_behaviour(prices)
    assert behaviour["annual_vol"] == pytest.approx(0.01 * np.sqrt(252), rel=0.1)


# ---------------------------------------------------------------------------
# the leak test
# ---------------------------------------------------------------------------
def test_static_scan_flags_a_negative_shift():
    out = LeakChecker().scan_source("def f(df):\n    return df['close'].shift(-1)\n")
    assert any(f["rule"] == "LEAK-001" for f in out["findings"])
    assert out["passed"] is False


def test_static_scan_flags_a_centred_window():
    out = LeakChecker().scan_source("def f(df):\n    return df['close'].rolling(20, center=True).mean()\n")
    assert any(f["rule"] == "LEAK-003" for f in out["findings"])


def test_static_scan_flags_backfill():
    out = LeakChecker().scan_source("def f(df):\n    return df['close'].fillna(method='bfill')\n")
    assert any(f["rule"] == "LEAK-004" for f in out["findings"])


def test_static_scan_flags_a_negative_roll():
    out = LeakChecker().scan_source("import numpy as np\ndef f(x):\n    return np.roll(x, shift=-1)\n")
    assert any(f["rule"] == "LEAK-008" for f in out["findings"])


def test_static_scan_flags_index_arithmetic_into_the_future():
    out = LeakChecker().scan_source("def f(prices, i):\n    return prices[i + 1]\n")
    assert any(f["rule"] == "LEAK-002" for f in out["findings"])


def test_static_scan_flags_a_shuffled_split():
    out = LeakChecker().scan_source(
        "from sklearn.model_selection import train_test_split\n"
        "def f(X, y):\n    return train_test_split(X, y, shuffle=True)\n")
    assert any(f["rule"] == "LEAK-006" for f in out["findings"])


def test_static_scan_warns_about_a_whole_series_statistic():
    out = LeakChecker().scan_source("def f(x):\n    return x.mean()\n")
    assert any(f["rule"] == "LEAK-005" for f in out["findings"])
    assert out["passed"] is True  # a warning, not a critical finding


def test_static_scan_does_not_flag_a_rolling_mean():
    out = LeakChecker().scan_source("def f(x):\n    return x.rolling(20).mean()\n")
    assert out["critical_count"] == 0


def test_static_scan_passes_a_clean_strategy():
    out = LeakChecker().scan_strategy(ExampleRealStrategy())
    assert out["critical_count"] == 0
    assert out["passed"] is True


def test_every_static_rule_has_a_severity_and_a_description():
    for rule, (severity, description) in STATIC_RULES.items():
        assert severity in {"critical", "warning"}
        assert description


def test_prefix_stability_passes_a_causal_strategy(trending_prices):
    out = LeakChecker().prefix_stability(ExampleRealStrategy(), trending_prices)
    assert out["stable_fraction"] == 1.0
    assert out["passed"] is True


def test_prefix_stability_catches_a_decision_that_uses_later_data(trending_prices):
    out = LeakChecker().prefix_stability(SeriesLengthLeak(), trending_prices)
    assert out["passed"] is False
    assert out["mismatches"]


def test_prefix_stability_catches_a_peeker(trending_prices):
    out = LeakChecker().prefix_stability(PeekingStrategy(), trending_prices)
    assert out["passed"] is False


def test_future_shift_keeps_most_of_a_causal_edge(trending_prices):
    out = LeakChecker().future_shift(ExampleRealStrategy(), trending_prices)
    assert out["retention"] > 0.5


def test_future_shift_wrecks_a_peeker(trending_prices):
    out = LeakChecker().future_shift(PeekingStrategy(), trending_prices)
    assert out["sharpe_original"] > 1.0
    assert out["retention"] < 0.5


# ---------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------
def test_bands_are_total_and_do_not_overlap():
    assert liar_band(0)["band"] == "LIKELY REAL"
    assert liar_band(34.99)["band"] == "LIKELY REAL"
    assert liar_band(35)["band"] == "SUSPICIOUS"
    assert liar_band(69.99)["band"] == "SUSPICIOUS"
    assert liar_band(70)["band"] == "OVERFITTED LIAR"
    assert liar_band(100)["band"] == "OVERFITTED LIAR"


def test_bands_reject_impossible_scores():
    with pytest.raises(ValueError):
        liar_band(-1)
    with pytest.raises(ValueError):
        liar_band(101)


def test_weights_sum_to_one_hundred_and_are_all_explained():
    assert sum(LIAR_SCORE_WEIGHTS.values()) == 100
    assert set(WEIGHT_RATIONALE) == set(LIAR_SCORE_WEIGHTS)


def test_score_is_zero_when_nothing_fails():
    detector = LiarDetector(n_sims=100)
    out = detector.liar_score({key: 0.0 for key in LIAR_SCORE_WEIGHTS})
    assert out["score"] == 0.0


def test_score_is_one_hundred_when_everything_fails():
    detector = LiarDetector(n_sims=100)
    out = detector.liar_score({key: 1.0 for key in LIAR_SCORE_WEIGHTS})
    assert out["score"] == 100.0


def test_a_leak_sets_the_score_to_at_least_85():
    detector = LiarDetector(n_sims=100)
    out = detector.liar_score({key: 0.0 for key in LIAR_SCORE_WEIGHTS}, leak_critical=True)
    assert out["score"] == 85.0
    assert out["leak_override_applied"] is True


def test_missing_checks_are_not_counted_as_failures():
    detector = LiarDetector(n_sims=100)
    out = detector.liar_score({"deflated_sharpe": 0.0})
    assert out["score"] == 0.0
    assert any(not c["applicable"] for c in out["components"])


def test_badness_is_zero_at_or_beyond_the_threshold():
    assert LiarDetector._badness(0.99, 0.95) == 0.0
    assert LiarDetector._badness(0.0, 0.95) == 1.0


def test_badness_handles_a_lower_is_better_check():
    assert LiarDetector._badness(0.4, 0.5, higher_is_better=False, floor=0.75) == 0.0
    assert LiarDetector._badness(0.75, 0.5, higher_is_better=False, floor=0.75) == 1.0
    assert LiarDetector._badness(0.625, 0.5, higher_is_better=False, floor=0.75) == 0.5


def test_pbo_of_pure_noise_is_near_a_half():
    matrix = generate_returns_matrix(n_configs=40, n_periods=2000, seed=5)
    out = LiarDetector().probability_of_backtest_overfitting(matrix, max_combinations=100)
    assert 0.25 <= out["pbo"] <= 0.75


def test_pbo_is_low_when_one_configuration_really_works():
    matrix = generate_returns_matrix(n_configs=40, n_periods=2000, seed=5,
                                     edge_config=7, edge=0.0015)
    out = LiarDetector().probability_of_backtest_overfitting(matrix, max_combinations=100)
    assert out["pbo"] < 0.25


def test_pbo_needs_at_least_two_configurations():
    with pytest.raises(ValueError):
        LiarDetector().probability_of_backtest_overfitting(np.zeros((1, 100)))


def test_pbo_needs_an_even_number_of_blocks():
    with pytest.raises(ValueError):
        LiarDetector().probability_of_backtest_overfitting(np.zeros((4, 100)), n_blocks=5)


def test_rolling_stability_counts_positive_folds():
    rng = np.random.default_rng(18)
    out = LiarDetector().rolling_stability(rng.normal(0.001, 0.01, 1000), n_folds=5)
    assert out["n_folds"] == 5
    assert 0.0 <= out["positive_fraction"] <= 1.0


def test_out_of_sample_split_keeps_the_oos_length_honest(trending_prices):
    detector = LiarDetector(is_fraction=0.7)
    split = detector.out_of_sample_split(ExampleRealStrategy(), trending_prices)
    expected = trending_prices.size - split["split_index"] - 1
    assert split["oos_returns"].size == expected
    assert split["is_returns"].size == split["split_index"] - 1


def test_walk_forward_returns_one_entry_per_fold(trending_prices):
    out = LiarDetector(n_folds=4).walk_forward(ExampleRealStrategy(), trending_prices)
    assert out["n_folds"] == 4
    assert len(out["folds"]) == 4
    assert out["oos_observations"] > 100


def test_backtest_result_rejects_bad_input():
    with pytest.raises(ValueError):
        BacktestResult(strategy_name="x", returns=np.zeros(10), n_trials=0)
    with pytest.raises(ValueError):
        BacktestResult(strategy_name="x", returns=[0.1, np.nan])


def test_analyze_without_a_strategy_says_which_tests_did_not_run():
    rng = np.random.default_rng(19)
    result = BacktestResult(strategy_name="csv only", returns=rng.normal(0.0005, 0.01, 800))
    report = LiarDetector(n_sims=100).analyze(result)
    assert report["tests"]["leak_test"]["skipped"] is True
    assert any("No strategy object" in caveat for caveat in report["caveats"])
    assert 0 <= report["liar_score"] <= 100


def test_analyze_flags_an_insufficient_sample():
    rng = np.random.default_rng(20)
    result = BacktestResult(strategy_name="tiny", returns=rng.normal(0.001, 0.01, 120))
    report = LiarDetector(n_sims=100).analyze(result)
    sample_check = [e for e in report["evidence"] if e["check"] == "sample_size"][0]
    assert sample_check["passed"] is False


def test_the_fake_strategy_is_flagged_and_the_real_one_is_not(null_prices, trending_prices):
    detector = LiarDetector(n_sims=200, seed=42)
    fake = detector.put_on_trial(ExampleFakeStrategy(), null_prices)
    real = detector.put_on_trial(ExampleRealStrategy(), trending_prices)
    assert fake["liar_score"] > real["liar_score"]
    assert fake["band"] in {"SUSPICIOUS", "OVERFITTED LIAR"}
    assert real["band"] == "LIKELY REAL"
    assert real["liar_score"] < 35
    assert fake["verdict"] != real["verdict"]


def test_the_real_strategy_fails_when_pointed_at_a_market_with_no_edge(null_prices):
    report = LiarDetector(n_sims=200, seed=42).put_on_trial(ExampleRealStrategy(), null_prices)
    assert report["liar_score"] > 35


def test_every_evidence_row_states_a_threshold_and_a_reason(null_prices):
    report = LiarDetector(n_sims=150, seed=42).put_on_trial(ExampleFakeStrategy(), null_prices)
    for row in report["evidence"]:
        assert "threshold" in row and "note" in row and row["note"]
        assert row["check"] in {"deflated_sharpe", "oos_retention", "pbo",
                                "monte_carlo_win_rate", "stability", "sample_size", "leak"}


# ---------------------------------------------------------------------------
# reports and data
# ---------------------------------------------------------------------------
def test_summary_block_has_the_six_required_lines(null_prices):
    report = LiarDetector(n_sims=150, seed=42).put_on_trial(ExampleFakeStrategy(), null_prices)
    block = summary_block(report).splitlines()
    assert len(block) == 6
    assert block[0].startswith("Strategy: ")
    assert block[1].startswith("Backtest Return: ")
    assert block[2].startswith("Backtest Sharpe: ")
    assert block[3].startswith("Liar Score: ") and "/100" in block[3]
    assert block[4].startswith("Verdict: ")
    assert block[5].startswith("Real Sharpe after correction: ")


def test_markdown_report_contains_the_evidence(null_prices):
    report = LiarDetector(n_sims=150, seed=42).put_on_trial(ExampleFakeStrategy(), null_prices)
    text = render_markdown(report)
    for section in ("## Evidence", "## Test 1", "## Test 2", "## Test 3",
                    "## Out-of-sample", "## Thresholds used",
                    "## What this report cannot tell you"):
        assert section in text
    assert "Deflated Sharpe" in text


def test_generators_are_deterministic():
    a = generate_prices(500, seed=11)
    b = generate_prices(500, seed=11)
    assert np.allclose(a, b)


def test_null_market_has_no_autocorrelation():
    prices = generate_null_prices(4000, seed=3)
    r = np.diff(np.log(prices))
    assert abs(autocorrelation(r, 1)) < 0.05


def test_trending_market_has_positive_autocorrelation():
    prices = example_market("trending", n_periods=4000, seed=42)
    r = np.diff(np.log(prices))
    assert autocorrelation(r, 1) > 0


def test_unknown_market_name_raises():
    with pytest.raises(ValueError):
        example_market("sideways")


def test_returns_csv_round_trip(tmp_path):
    r = np.linspace(-0.01, 0.01, 50)
    path = save_returns_csv(r, str(tmp_path / "r.csv"))
    assert np.allclose(load_returns_csv(path), r)
