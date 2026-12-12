#!/usr/bin/env python3
"""
BACKTEST-LIAR
=============

A lie detector for trading strategies. You give it a strategy and it puts it on
trial with three tests, then prints one number from 0 to 100.

    python main.py run                      # both example strategies
    python main.py run --strategy fake      # just the overfitted one
    python main.py analyze --returns-file my_returns.csv --n-trials 500

Exit code is 0 whenever the tool ran, whatever the verdict. This is a reporting
tool, not a gate; add ``--fail-on-liar`` if you want CI to fail on a liar score
of 70 or more.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from core.liar_detector import BacktestResult, LiarDetector
from data.generator import example_market, load_returns_csv
from reports.report_generator import plot_equity, save_all, save_markdown, summary_block
from strategies.example_fake_strategy import ExampleFakeStrategy
from strategies.example_real_strategy import ExampleRealStrategy

#: The two examples, and the market each one is judged on.
#:
#: The fake runs on the null market: same volatility, same fat tails, same
#: volatility clustering, and no predictable structure at all. That is the
#: honest test of a claimed edge -- a market that behaves like a market and has
#: nothing in it to find. Its 720-way parameter search then has only noise to
#: fit, which is what most published backtests do without saying so.
#:
#: The real one runs on the trending market, because a trend follower needs
#: something to follow. Point it at the null market instead and the tool flags
#: it too (``python main.py run --strategy real --market null``), which is the
#: proof that the tool is not simply rewarding trend rules.
EXAMPLES: Dict[str, Dict[str, Any]] = {
    "fake": {
        "strategy": ExampleFakeStrategy,
        "market": "null",
        "bars": 1500,
        "why": ("900 rule configurations searched and the best in-sample one reported as 'the "
                "strategy'; judged on a market with no predictable structure"),
    },
    "real": {
        "strategy": ExampleRealStrategy,
        "market": "trending",
        "bars": 4000,
        "why": ("a textbook 50/200 trend rule with parameters fixed in advance; judged on a "
                "market that does have serial dependence"),
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="BACKTEST-LIAR: is this backtest real, or is it lying?")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="put an example strategy on trial")
    run.add_argument("--strategy", default="all", choices=["fake", "real", "all"])
    run.add_argument("--market", default=None, choices=["null", "trending"],
                     help="override the market the example normally uses")
    run.add_argument("--bars", type=int, default=None,
                     help="override the length of the price history")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--sims", type=int, default=1000,
                     help="surrogate markets and shuffles per test")
    run.add_argument("--block-shuffle", action="store_true",
                     help="resample blocks of returns in the shuffle test instead of permuting "
                          "single returns, so short-range dependence survives; use it when the "
                          "strategy's edge is regime persistence")
    run.add_argument("--block-size", type=int, default=None,
                     help="block length in bars for --block-shuffle and for the Sharpe "
                          "bootstrap (default ceil(n**(1/3)))")
    run.add_argument("--outdir", default="reports/output")
    run.add_argument("--json", action="store_true", help="print the full report as JSON")
    run.add_argument("--no-write", action="store_true", help="do not write report files")
    run.add_argument("--fail-on-liar", action="store_true",
                     help="exit 1 when a strategy scores 70 or more")

    analyse = sub.add_parser("analyze", help="judge a return series you already have")
    analyse.add_argument("--returns-file", required=True,
                         help="CSV with one return per row (simple returns, 0.01 = +1%)")
    analyse.add_argument("--oos-file", default=None,
                         help="optional CSV with the out-of-sample part of the same series")
    analyse.add_argument("--trial-matrix-file", default=None,
                         help="optional CSV, one row per variant, for the overfitting probability")
    analyse.add_argument("--n-trials", type=int, default=1,
                         help="how many variants were tried before this one was picked")
    analyse.add_argument("--name", default=None, help="label for the report")
    analyse.add_argument("--sims", type=int, default=1000)
    analyse.add_argument("--block-size", type=int, default=None,
                         help="block length in bars for the Sharpe bootstrap "
                              "(default ceil(n**(1/3)))")
    analyse.add_argument("--seed", type=int, default=42)
    analyse.add_argument("--outdir", default="reports/output")
    analyse.add_argument("--json", action="store_true")
    analyse.add_argument("--no-write", action="store_true")
    analyse.add_argument("--fail-on-liar", action="store_true")
    return parser


def _print_report(report: Dict[str, Any], out_path: Optional[str]) -> None:
    print("=" * 78)
    print(summary_block(report))
    print("-" * 78)
    for item in report["evidence"]:
        value = item["value"]
        shown = "n/a" if value is None else f"{value:.3f}"
        mark = "pass" if item["passed"] else "FAIL"
        print(f"  [{mark}] {item['label']}: {shown} (threshold {item['threshold']:.2f})")
        if item["note"]:
            print(f"         {item['note']}")
    print("-" * 78)
    for caveat in report["caveats"]:
        print(f"  note: {caveat}")
    if out_path:
        print(f"\nFull report: {out_path}")
    print()


def cmd_run(args: argparse.Namespace) -> int:
    names = list(EXAMPLES) if args.strategy == "all" else [args.strategy]
    detector = LiarDetector(n_sims=args.sims, seed=args.seed,
                            block_shuffle=args.block_shuffle,
                            block_size=args.block_size)
    reports: Dict[str, Dict[str, Any]] = {}
    print(f"BACKTEST-LIAR: seed {args.seed}, {args.sims} simulations per test\n")
    if args.block_shuffle:
        print("shuffle test: moving blocks of returns"
              + (f" ({args.block_size} bars)" if args.block_size else " (default block length)")
              + ", so short-range dependence survives the resample\n")
    for name in names:
        spec = EXAMPLES[name]
        market_name = args.market or spec["market"]
        bars = args.bars or spec["bars"]
        prices = example_market(market_name, n_periods=bars, seed=args.seed)
        strategy = spec["strategy"]()
        print(f"[{name}] {strategy.name} on the '{market_name}' market, {bars} bars: {spec['why']}")
        report = detector.put_on_trial(strategy, prices)
        report["market"] = market_name
        reports[name] = report
        out_path = None
        if not args.no_write:
            os.makedirs(args.outdir, exist_ok=True)
            out_path = os.path.join(args.outdir, f"{name}.md")
            save_markdown(report, out_path)
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            _print_report(report, out_path)
    if not args.no_write:
        written = save_all(reports, args.outdir)
        print("Files written:")
        for key, path in written.items():
            print(f"  {key}: {path}")
    if args.fail_on_liar and any(r["liar_score"] >= 70 for r in reports.values()):
        return 1
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    returns = load_returns_csv(args.returns_file)
    oos = load_returns_csv(args.oos_file) if args.oos_file else None
    matrix = None
    if args.trial_matrix_file:
        matrix = np.genfromtxt(args.trial_matrix_file, delimiter=",", ndmin=2)
        matrix = matrix[np.all(np.isfinite(matrix), axis=1)]
    result = BacktestResult(
        strategy_name=args.name or os.path.basename(args.returns_file),
        returns=returns,
        n_trials=args.n_trials,
        trial_matrix=matrix,
    )
    detector = LiarDetector(n_sims=args.sims, seed=args.seed,
                            block_size=args.block_size)
    report = detector.analyze(result, oos_returns=oos)
    out_path = None
    if not args.no_write:
        os.makedirs(args.outdir, exist_ok=True)
        out_path = save_markdown(report, os.path.join(
            args.outdir, f"analyze-{result.strategy_name.replace(' ', '-').lower()}.md"))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_report(report, out_path)
    if args.fail_on_liar and report["liar_score"] >= 70:
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "analyze":
        return cmd_analyze(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
