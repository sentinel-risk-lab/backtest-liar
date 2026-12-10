"""
core.leak_checker
=================

TEST 3 -- THE LEAK TEST: did the strategy cheat with the future?

A strategy that trades on information it could not have had is not
overfitted. It is broken, and no amount of out-of-sample testing will show it,
because the leak works out of sample too. So the leak test does not look at
the returns at all. It looks at the strategy.

Three ways in, weakest to strongest:

``scan_source`` -- static scan of the strategy's code for the patterns that
    produce look-ahead bias. The design's own example -- deciding with the
    close of the candle you then buy at the open of -- is rule LEAK-007. A
    static scan sees what a return series cannot, but it also cannot see
    everything, so it is never the only check.

``future_shift`` -- delay every signal by one bar and re-run. A strategy that
    needs the bar's own return loses almost all of it. This catches the leak
    that is invisible to a scanner because it happens in the data plumbing.

``prefix_stability`` -- the strongest. Give the strategy the data up to time
    t, ask what it decides at t. Give it the data up to t + k, ask again. A
    causal strategy answers identically. A strategy that reads a full-sample
    statistic answers differently, and that difference is the leak, observed
    rather than inferred.

A strategy here is any object with ``generate_signals(prices, lag=0)`` and
``run(prices, lag=0)``. See ``strategies.BaseStrategy``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Dict, List, Optional, Sequence

import numpy as np

from .metrics import TRADING_DAYS_PER_YEAR, as_returns, sharpe_ratio

__all__ = ["LeakChecker", "STATIC_RULES"]

#: Every static rule, what it catches, and how bad it is. Kept as data so the
#: README and the report can print the same list the scanner uses.
STATIC_RULES = {
    "LEAK-001": ("critical", "negative .shift(), i.e. reading a future row"),
    "LEAK-002": ("critical", "index arithmetic that reaches the next bar, e.g. prices[i + 1]"),
    "LEAK-003": ("critical", "rolling/expanding window centred on the bar, center=True"),
    "LEAK-004": ("critical", "back-filling missing values from the future (bfill/backfill)"),
    "LEAK-005": ("warning", "a whole-series mean/std/max/min/quantile used inside signal code"),
    "LEAK-006": ("critical", "shuffled train/test split on time-ordered data"),
    "LEAK-007": ("warning", "decides on a bar's close and trades that same bar's open"),
    "LEAK-008": ("critical", "np.roll with a negative shift"),
}

_FULL_SAMPLE_FUNCS = {"mean", "std", "var", "max", "min", "quantile", "median", "sum"}
_WINDOWED = {"rolling", "expanding", "ewm", "groupby", "resample", "apply"}


class LeakChecker:
    """Static and dynamic look-ahead checks."""

    def __init__(self, periods_per_year: int = TRADING_DAYS_PER_YEAR,
                 tolerance: float = 1e-9, seed: int = 11) -> None:
        self.periods_per_year = int(periods_per_year)
        self.tolerance = float(tolerance)
        self.seed = int(seed)

    # ------------------------------------------------------------------
    # static scan
    # ------------------------------------------------------------------
    def scan_source(self, source: str, filename: str = "<strategy>") -> Dict[str, object]:
        """Scan strategy source for look-ahead patterns.

        Returns every finding with its rule id, line number, severity and the
        reason it was raised, plus counts. ``passed`` is true when there is no
        critical finding; warnings are surfaced but do not fail the scan,
        because each of them has legitimate uses that a scanner cannot rule
        out.
        """
        text = textwrap.dedent(source)
        tree = ast.parse(text)
        findings: List[Dict[str, object]] = []

        def add(rule: str, node: ast.AST, detail: str) -> None:
            severity, description = STATIC_RULES[rule]
            findings.append({
                "rule": rule,
                "severity": severity,
                "line": getattr(node, "lineno", 0),
                "description": description,
                "detail": detail,
            })

        def chain_names(node: ast.AST) -> List[str]:
            """Attribute/call names along a value chain, outermost first."""
            names: List[str] = []
            cur = node
            while cur is not None:
                if isinstance(cur, ast.Call):
                    if isinstance(cur.func, ast.Attribute):
                        names.append(cur.func.attr)
                        cur = cur.func.value
                    elif isinstance(cur.func, ast.Name):
                        names.append(cur.func.id)
                        cur = None
                    else:
                        cur = None
                elif isinstance(cur, ast.Attribute):
                    names.append(cur.attr)
                    cur = cur.value
                else:
                    break
            return names

        for node in ast.walk(tree):
            # LEAK-001 negative shift
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "shift":
                period = None
                if node.args:
                    period = node.args[0]
                for kw in node.keywords:
                    if kw.arg == "periods":
                        period = kw.value
                if isinstance(period, ast.UnaryOp) and isinstance(period.op, ast.USub):
                    add("LEAK-001", node, "shift(periods=-n) moves future rows backwards")
                elif isinstance(period, ast.Constant) and isinstance(period.value, int) \
                        and period.value < 0:
                    add("LEAK-001", node, f"shift({period.value}) reads the future")

            # LEAK-002 index arithmetic reaching the next bar
            if isinstance(node, ast.Subscript):
                sl = node.slice
                if isinstance(sl, ast.BinOp) and isinstance(sl.op, ast.Add):
                    if isinstance(sl.right, ast.Constant) and isinstance(sl.right.value, int) \
                            and sl.right.value >= 1:
                        add("LEAK-002", node, f"index i + {sl.right.value} reaches a later bar")
                    elif isinstance(sl.left, ast.Constant) and isinstance(sl.left.value, int) \
                            and sl.left.value >= 1:
                        add("LEAK-002", node, f"index {sl.left.value} + i reaches a later bar")
                if isinstance(sl, ast.BinOp) and isinstance(sl.op, ast.Sub):
                    if isinstance(sl.right, ast.UnaryOp) and isinstance(sl.right.op, ast.USub):
                        add("LEAK-002", node, "index i - (-n) is an index into the future")

            # LEAK-003 centred window
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in {"rolling", "expanding"}:
                for kw in node.keywords:
                    if kw.arg == "center" and isinstance(kw.value, ast.Constant) \
                            and kw.value.value is True:
                        add("LEAK-003", node, f"{node.func.attr}(center=True) averages in future bars")

            # LEAK-004 back-fill
            if isinstance(node, ast.Call):
                fname = None
                if isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fname = node.func.id
                if fname in {"bfill", "backfill"}:
                    add("LEAK-004", node, f"{fname}() fills a gap with a later value")
                if fname in {"fillna", "interpolate"}:
                    for kw in node.keywords:
                        if kw.arg == "method" and isinstance(kw.value, ast.Constant) \
                                and str(kw.value.value).lower() in {"bfill", "backfill"}:
                            add("LEAK-004", node, "fillna(method='bfill') fills from the future")
                        if kw.arg == "limit_direction" and isinstance(kw.value, ast.Constant) \
                                and str(kw.value.value).lower() in {"backward", "both"}:
                            add("LEAK-004", node, "interpolate backwards fills from the future")

            # LEAK-005 whole-series statistic
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in _FULL_SAMPLE_FUNCS:
                names = set(chain_names(node.func.value))
                if not names & _WINDOWED:
                    add("LEAK-005", node,
                        f".{node.func.attr}() over a whole series is a full-sample statistic")

            # LEAK-006 shuffled split
            if isinstance(node, ast.Call):
                fname = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
                if "split" in str(fname):
                    for kw in node.keywords:
                        if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) \
                                and kw.value.value is True:
                            add("LEAK-006", node, f"{fname}(shuffle=True) mixes future rows into training")

            # LEAK-008 np.roll negative
            if isinstance(node, ast.Call):
                fname = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
                if fname == "roll":
                    for kw in node.keywords:
                        if kw.arg == "shift":
                            v = kw.value
                            if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.USub):
                                add("LEAK-008", node, "np.roll(shift=-n) shifts the future into place")
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.UnaryOp) \
                            and isinstance(node.args[1].op, ast.USub):
                        add("LEAK-008", node, "np.roll(..., -n) shifts the future into place")

        # LEAK-007 open + close in the same decision (the design's own example)
        lower = text.lower()
        if ("open" in lower and "close" in lower
                and "shift" not in lower and "lag" not in lower):
            findings.append({
                "rule": "LEAK-007",
                "severity": STATIC_RULES["LEAK-007"][0],
                "line": 0,
                "description": STATIC_RULES["LEAK-007"][1],
                "detail": ("source references both open and close with no shift: if the "
                           "decision uses this bar's close to trade this bar's open, it is "
                           "trading on information it did not have"),
            })

        findings.sort(key=lambda f: (f["severity"] != "critical", f["line"]))
        critical = [f for f in findings if f["severity"] == "critical"]
        warnings = [f for f in findings if f["severity"] != "critical"]
        return {
            "check": "static_scan",
            "filename": filename,
            "lines_scanned": len(text.splitlines()),
            "findings": findings,
            "critical_count": len(critical),
            "warning_count": len(warnings),
            "passed": len(critical) == 0,
        }

    def scan_strategy(self, strategy) -> Dict[str, object]:
        """Static scan of the strategy's own class source."""
        cls = type(strategy)
        try:
            source = inspect.getsource(cls)
            filename = inspect.getsourcefile(cls) or cls.__name__
        except (OSError, TypeError) as exc:
            return {
                "check": "static_scan",
                "filename": cls.__name__,
                "lines_scanned": 0,
                "findings": [],
                "critical_count": 0,
                "warning_count": 0,
                "passed": True,
                "skipped_reason": f"source not available: {exc}",
            }
        result = self.scan_source(source, filename=filename)
        result["strategy"] = cls.__name__
        return result

    # ------------------------------------------------------------------
    # dynamic: one-bar delay
    # ------------------------------------------------------------------
    def future_shift(self, strategy, prices, min_observations: int = 60) -> Dict[str, object]:
        """Re-run with every signal delayed by one bar.

        A causal strategy loses a little to the delay. A strategy trading on
        the bar's own return loses essentially everything, because the delay
        removes exactly the information it was using.
        """
        p = np.asarray(prices, dtype=float).ravel()
        base = as_returns(strategy.run(p))
        if base.size < min_observations:
            raise ValueError("price series too short for the delay test")
        lagged = as_returns(strategy.run(p, lag=1))
        sr_base = sharpe_ratio(base, self.periods_per_year)
        sr_lag = sharpe_ratio(lagged, self.periods_per_year)
        if not np.isfinite(sr_base) or sr_base <= 0:
            retention = float("nan")
        else:
            retention = float(sr_lag / sr_base) if np.isfinite(sr_lag) else float("nan")
        return {
            "check": "future_shift",
            "sharpe_original": sr_base,
            "sharpe_lagged_one_bar": sr_lag,
            "retention": retention,
            "note": "retention is undefined when the original Sharpe is not positive",
        }

    # ------------------------------------------------------------------
    # dynamic: point-in-time causality
    # ------------------------------------------------------------------
    def prefix_stability(self, strategy, prices,
                         cut_points: Optional[Sequence[int]] = None,
                         extension: int = 60, warmup: int = 250) -> Dict[str, object]:
        """Does the decision at time t depend on data after time t?

        For each cut point the strategy is asked twice: with prices up to the
        cut, and with ``extension`` more bars appended. The decision for the
        last bar of the short history must be identical in both runs. Any
        difference means information from the future reached the decision.

        ``warmup`` skips the start of the series where a strategy's own
        moving averages are not yet defined -- not a leak, just an indicator
        that legitimately changes its mind once it has history.
        """
        p = np.asarray(prices, dtype=float).ravel()
        n = p.size
        if cut_points is None:
            lo = max(warmup, 10)
            hi = n - extension - 1
            if hi <= lo:
                raise ValueError(
                    "price series too short for the prefix test: need more than "
                    f"{lo + extension + 1} bars, got {n}")
            cut_points = np.linspace(lo, hi, 5).astype(int).tolist()
        mismatches: List[Dict[str, float]] = []
        checked = 0
        for cut in cut_points:
            cut = int(cut)
            if cut < 2 or cut + extension > n:
                continue
            short = np.asarray(strategy.generate_signals(p[:cut]), dtype=float)
            longer = np.asarray(strategy.generate_signals(p[: cut + extension]), dtype=float)
            if short.size != cut or longer.size < cut:
                raise ValueError("generate_signals must return one value per price")
            a, b = short[-1], longer[cut - 1]
            checked += 1
            if not (np.isfinite(a) and np.isfinite(b)) or abs(a - b) > self.tolerance:
                mismatches.append({"index": cut - 1,
                                   "with_short_history": float(a),
                                   "with_more_history": float(b)})
        if checked == 0:
            raise ValueError("no valid cut points for the prefix test")
        stable = checked - len(mismatches)
        return {
            "check": "prefix_stability",
            "cut_points_checked": checked,
            "n_stable": stable,
            "stable_fraction": stable / checked,
            "mismatches": mismatches[:10],
            "passed": stable == checked,
        }

    # ------------------------------------------------------------------
    def run_all(self, strategy, prices,
                cut_points: Optional[Sequence[int]] = None) -> Dict[str, object]:
        """Run every leak check and summarise."""
        static = self.scan_strategy(strategy)
        prefix = self.prefix_stability(strategy, prices, cut_points=cut_points)
        shift = self.future_shift(strategy, prices)
        critical = (not static["passed"]) or (not prefix["passed"])
        return {
            "static_scan": static,
            "prefix_stability": prefix,
            "future_shift": shift,
            "any_critical_leak": critical,
        }
