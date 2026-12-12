"""
reports.report_generator
========================

Turns the verdict dictionary into the two things a person actually reads: the
six-line block that answers the question, and a markdown report that shows the
work behind every line of it.

The six-line block is the design's own output format. The report is the
evidence, printed in full, because a score that cannot be audited is just
another number to trust on faith -- which is the exact thing this project
exists to stop.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "summary_block",
    "evidence_table",
    "render_markdown",
    "save_markdown",
    "save_all",
    "plot_equity",
]


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def fmt_pct(value: Optional[float], digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value * 100:+.{digits}f}%"


def fmt_num(value: Optional[float], digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_prob(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.3f}"


# ---------------------------------------------------------------------------
# the six-line answer
# ---------------------------------------------------------------------------
def summary_block(report: Dict[str, Any]) -> str:
    """The design's output format: strategy, return, Sharpe, score, verdict, correction."""
    lines = [
        f"Strategy: {report['strategy']}",
        f"Backtest Return: {fmt_pct(report['backtest_return'])}",
        f"Backtest Sharpe: {fmt_num(report['backtest_sharpe'])}",
        f"Liar Score: {report['liar_score']:.0f}/100",
        f"Verdict: {report['verdict']}",
        f"Real Sharpe after correction: {fmt_num(report['real_sharpe_after_correction'])}",
    ]
    return "\n".join(lines)


def evidence_table(report: Dict[str, Any]) -> str:
    """One markdown table row per check: measured, threshold, outcome, why."""
    rows = ["| Check | Measured | Threshold | Result | What it means |",
            "| --- | --- | --- | --- | --- |"]
    for item in report["evidence"]:
        value = item["value"]
        if item["check"] == "sample_size":
            measured = fmt_num(value, 0)
            threshold = fmt_num(item["threshold"], 0)
        elif item["check"] in {"monte_carlo_win_rate", "stability", "oos_retention"}:
            measured = fmt_num(value, 3)
            threshold = fmt_num(item["threshold"], 2)
        elif item["check"] == "leak":
            measured = f"{int(value)} critical"
            threshold = "0"
        else:
            measured = fmt_prob(value)
            threshold = fmt_num(item["threshold"], 2)
        result = "pass" if item["passed"] else "**FAIL**"
        rows.append(f"| {item['label']} | {measured} | {threshold} | {result} | {item['note']} |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# full report
# ---------------------------------------------------------------------------
def render_markdown(report: Dict[str, Any]) -> str:
    """A complete report: the answer first, then every number behind it."""
    t = report["tests"]
    m = t["metrics"]
    sb = t["selection_bias"]
    oos = t["out_of_sample"]
    pbo = t["probability_of_backtest_overfitting"]
    stab = t["rolling_stability"]
    mc_returns = t["monte_carlo_returns"]
    mc_strategy = t["monte_carlo_strategy"]
    shuffle = t.get("shuffle_test", {})
    leak = t.get("leak_test", {})

    parts: List[str] = []
    parts.append(f"# BACKTEST-LIAR report: {report['strategy']}\n")
    parts.append("```")
    parts.append(summary_block(report))
    parts.append("```\n")
    parts.append(f"Band: **{report['band']}** ({report['band_range']}). The score is the sum of "
                 f"the weighted failures below; the breakdown is in the appendix.\n")

    parts.append("## Evidence\n")
    parts.append(evidence_table(report))
    parts.append("")

    parts.append("## The backtest as presented\n")
    parts.append(f"- Observations: {m['n_observations']} "
                 f"({m['active_observations']} with a position)")
    parts.append(f"- Total return: {fmt_pct(m['total_return'])}")
    parts.append(f"- CAGR: {fmt_pct(m['cagr'])}")
    parts.append(f"- Annualised volatility: {fmt_pct(m['annualized_volatility'])}")
    parts.append(f"- Sharpe: {fmt_num(m['sharpe'])}  |  Sortino: {fmt_num(m['sortino'])}  "
                 f"|  Calmar: {fmt_num(m['calmar'])}")
    parts.append(f"- Max drawdown: {fmt_pct(-m['max_drawdown'])}")
    parts.append(f"- Hit rate: {fmt_pct(m['hit_rate'])}  |  Profit factor: "
                 f"{fmt_num(m['profit_factor'])}")
    parts.append(f"- Skew: {fmt_num(m['skew'])}  |  Kurtosis: {fmt_num(m['kurtosis'])}  "
                 f"|  Lag-1 autocorrelation: {fmt_num(m['autocorrelation_1'], 3)}")
    parts.append(f"- t-statistic of the mean: {fmt_num(m['t_statistic'])}\n")

    parts.append("## Selection bias\n")
    parts.append(f"- Variants tried: {sb['n_trials']} (mode: {sb['selection_mode']})")
    parts.append(f"- Probabilistic Sharpe ratio (no selection correction): "
                 f"{fmt_prob(sb['probabilistic_sharpe_ratio'])}")
    parts.append(f"- Deflated Sharpe ratio (corrected for {sb['n_trials']} trials): "
                 f"{fmt_prob(sb['deflated_sharpe_ratio'])}")
    parts.append(f"- Expected best-of-{sb['n_trials']} Sharpe with **no edge at all**: "
                 f"{fmt_num(sb['expected_maximum_sharpe_of_n_trials'])}")
    parts.append(f"- Real Sharpe after correction (observed minus that hurdle): "
                 f"**{fmt_num(sb['selection_adjusted_sharpe'])}**")
    parts.append(f"- Correction used: {sb['correction']}\n")

    parts.append("## Test 1: shuffle test (did it memorise the order?)\n")
    if shuffle.get("skipped"):
        parts.append("Did not run: no strategy object was supplied.\n")
    else:
        ds = shuffle["data_shuffle"]
        ro = shuffle["return_order_shuffle"]
        parts.append(f"- Market shuffled, strategy re-run on {ds['n_sims']} shuffled price "
                     f"paths: original Sharpe {fmt_num(ds['original_sharpe'])}, shuffled "
                     f"Sharpe {fmt_num(ds['shuffled_sharpe_mean'])} "
                     f"(95th percentile {fmt_num(ds['shuffled_sharpe_p95'])}).")
        parts.append(f"- Share of the original Sharpe that shuffling destroyed: "
                     f"{fmt_prob(ds['fraction_destroyed'])}.")
        if ds.get("resampling") == "moving_block":
            parts.append(f"- Resampling mode: moving blocks of {ds['block_size']} returns, so "
                         f"dependence shorter than a block survives. Read the destroyed share as "
                         f"'structure beyond a {ds['block_size']}-bar block', not as 'structure of "
                         f"any kind'. A block that is too long lets a memorised stretch of "
                         f"history pass; one that is too short is close to the i.i.d. test.")
        parts.append(f"- Own-returns shuffle: Sharpe is invariant there "
                     f"({fmt_num(ro['original_sharpe'])} vs shuffled mean "
                     f"{fmt_num(ro['shuffled_sharpe_mean'])}), because a permutation keeps the "
                     f"mean and the standard deviation. That version of the test cannot kill "
                     f"anything, and this report says so instead of pretending it did.\n")

    parts.append("## Test 2: Monte Carlo (was it luck?)\n")
    if mc_strategy.get("skipped"):
        parts.append("Did not run: no strategy object was supplied.\n")
    else:
        behaviour = mc_strategy.get("market_behaviour", {})
        parts.append(f"- {mc_strategy['n_surrogates']} surrogate markets: fresh price paths with "
                     f"the real market's own behaviour "
                     f"(annual volatility {fmt_pct(behaviour.get('annual_vol'))}, average "
                     f"autocorrelation over lags 1-10 "
                     f"{fmt_num(behaviour.get('autocorrelation_mean_lags_1_10'), 4)}) and new "
                     f"noise. Drift neutralised: "
                     f"{mc_strategy.get('drift_neutralized')}.")
        parts.append(f"- Method: {mc_strategy.get('method', 'simulated markets')}.")
        parts.append(f"- Wins (positive Sharpe): **{fmt_prob(mc_strategy['win_rate'])}** of them. "
                     f"Chance is 0.50.")
        parts.append(f"- Surrogate Sharpe: median {fmt_num(mc_strategy['sharpe_median'])}, "
                     f"5th percentile {fmt_num(mc_strategy['sharpe_p05'])}, "
                     f"95th percentile {fmt_num(mc_strategy['sharpe_p95'])}.")
        parts.append(f"- Beat simply holding the market on "
                     f"{fmt_prob(mc_strategy['beat_buy_and_hold_rate'])} of the surrogates.\n")

    parts.append("## Test 3: leak test (did it cheat with the future?)\n")
    if leak.get("skipped"):
        parts.append("Did not run: no strategy object was supplied.\n")
    else:
        static = leak["static_scan"]
        prefix = leak["prefix_stability"]
        shift = leak["future_shift"]
        parts.append(f"- Static scan of `{os.path.basename(str(static.get('filename', '')))}`: "
                     f"{static['critical_count']} critical finding(s), "
                     f"{static['warning_count']} warning(s) across "
                     f"{static['lines_scanned']} lines.")
        for finding in static.get("findings", [])[:8]:
            parts.append(f"  - {finding['rule']} (line {finding['line']}, "
                         f"{finding['severity']}): {finding['detail']}")
        parts.append(f"- Point-in-time probe: decisions identical on {prefix['n_stable']} of "
                     f"{prefix['cut_points_checked']} cuts when future data is appended "
                     f"({fmt_prob(prefix['stable_fraction'])}).")
        retention = shift.get("retention")
        parts.append(f"- One-bar delay: Sharpe {fmt_num(shift['sharpe_original'])} becomes "
                     f"{fmt_num(shift['sharpe_lagged_one_bar'])} (retained "
                     f"{fmt_prob(retention)}).")
        if retention is not None and np.isfinite(retention) and retention < 0.5:
            parts.append("  - A causal strategy keeps most of its edge when every signal arrives "
                         "one bar late. Losing it is the signature of trading on the bar's own "
                         "return.")
        parts.append("")

    parts.append("## Out-of-sample\n")
    if not np.isfinite(oos.get("oos_sharpe", float("nan"))):
        parts.append(f"{oos.get('note', 'did not run')}\n")
    else:
        parts.append(f"- In-sample: {m['n_observations']} bars, Sharpe {fmt_num(m['sharpe'])}")
        parts.append(f"- Out-of-sample: {oos['oos_observations']} bars, Sharpe "
                     f"{fmt_num(oos['oos_sharpe'])}, total return "
                     f"{fmt_pct(oos['oos_total_return'])}, max drawdown "
                     f"{fmt_pct(-oos['oos_max_drawdown'])}")
        parts.append(f"- Retention (out-of-sample Sharpe / in-sample Sharpe): "
                     f"**{fmt_num(oos['retention'])}**\n")

    parts.append("## Probability of backtest overfitting\n")
    if not np.isfinite(pbo.get("pbo", float("nan"))):
        parts.append(f"{pbo.get('error', 'not measurable')}\n")
    else:
        parts.append(f"- PBO: **{fmt_prob(pbo['pbo'])}** over {pbo['n_combinations']} "
                     f"combinatorially symmetric splits of {pbo['n_configs']} variants "
                     f"({pbo['n_periods']} periods, {pbo['n_blocks']} blocks).")
        parts.append(f"- In-sample winner's mean Sharpe: "
                     f"{fmt_num(pbo['mean_is_sharpe_of_winner'])}, out of sample: "
                     f"{fmt_num(pbo['mean_oos_sharpe_of_winner'])}.")
        parts.append(f"- Performance degradation slope (out-of-sample on in-sample): "
                     f"{fmt_num(pbo['performance_degradation_slope'])}. A negative slope means "
                     f"the better a variant looked in-sample, the worse it did out of sample.\n")

    parts.append("## Stability and noise\n")
    parts.append(f"- Fold Sharpes: {', '.join(fmt_num(s) for s in stab['fold_sharpes'])} "
                 f"({fmt_prob(stab['positive_fraction'])} positive)")
    bs = mc_returns["sharpe_bootstrap"]
    parts.append(f"- Block-bootstrap 95% interval on the Sharpe: "
                 f"[{fmt_num(bs['ci_low'])}, {fmt_num(bs['ci_high'])}]")
    perm = mc_returns["sign_permutation"]
    parts.append(f"- Sign-permutation p-value for a positive mean: {fmt_prob(perm['p_value'])}")
    dd = mc_returns["drawdown_shuffle"]
    parts.append(f"- Observed max drawdown {fmt_pct(-dd['observed_max_drawdown'])} sits at the "
                 f"{fmt_prob(dd['percentile_of_observed'])} percentile of the same returns in "
                 f"random order\n")

    parts.append("## What this report cannot tell you\n")
    for caveat in report["caveats"]:
        parts.append(f"- {caveat}")
    parts.append("")

    parts.append("## Thresholds used, and where each comes from\n")
    parts.append("| Threshold | Value | Source |")
    parts.append("| --- | --- | --- |")
    for key, info in report["thresholds"].items():
        parts.append(f"| {key} | {info['value']} | {info['source']} |")
    parts.append("")

    parts.append("## How the score was built\n")
    parts.append("| Component | Weight | Badness (0-1) | Points |")
    parts.append("| --- | --- | --- | --- |")
    for comp in report["liar_score_components"]["components"]:
        badness = "n/a" if comp["badness"] is None else fmt_num(comp["badness"], 3)
        parts.append(f"| {comp['check']} | {comp['weight']} | {badness} | "
                     f"{fmt_num(comp['points'], 1)} |")
    comps = report["liar_score_components"]
    parts.append(f"| **total** | 100 | | **{fmt_num(comps['raw_score'], 1)}** |")
    if comps["leak_override_applied"]:
        parts.append("")
        parts.append("A critical look-ahead finding set the score to at least 85, because a track "
                     "record built on information from the future is worth nothing regardless of "
                     "the other checks.")
    parts.append("")
    return "\n".join(parts)


def save_markdown(report: Dict[str, Any], path: str) -> str:
    """Write one markdown report and return the path."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(render_markdown(report))
    return path


def plot_equity(returns: Sequence[float], oos_returns: Optional[Sequence[float]],
                title: str, path: str) -> Optional[str]:
    """Equity curves for the in-sample and out-of-sample parts, if matplotlib exists."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - optional dependency
        return None
    r = np.asarray(returns, dtype=float).ravel()
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    ax.plot(np.cumprod(1.0 + r), label="in-sample (the backtest)", color="#1f4e79")
    if oos_returns is not None and len(np.asarray(oos_returns).ravel()) > 1:
        o = np.asarray(oos_returns, dtype=float).ravel()
        ax.plot(np.arange(r.size, r.size + o.size), np.cumprod(1.0 + o),
                label="out-of-sample (never fitted)", color="#c00000")
    ax.set_title(title)
    ax.set_xlabel("bars")
    ax.set_ylabel("equity, starting at 1")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_all(reports: Dict[str, Dict[str, Any]], outdir: str = "reports/output") -> Dict[str, str]:
    """Write one report per strategy plus a summary, and return the paths."""
    os.makedirs(outdir, exist_ok=True)
    written: Dict[str, str] = {}
    for name, report in reports.items():
        written[name] = save_markdown(report, os.path.join(outdir, f"{name}.md"))
    lines = ["# BACKTEST-LIAR: two strategies, one tool\n",
             "Both strategies were run through the same pipeline, on the market each one claims "
             "to work in. See the README for why the fake runs on a market with no predictable "
             "structure and the real one on a market that has some.\n"]
    for name, report in reports.items():
        lines.append(f"## {report['strategy']}\n")
        lines.append("```")
        lines.append(summary_block(report))
        lines.append("```\n")
    summary_path = os.path.join(outdir, "SUMMARY.md")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    written["summary"] = summary_path
    return written
