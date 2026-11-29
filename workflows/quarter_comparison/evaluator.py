# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/evaluator.py

Scores a quarter-comparison answer against the task's answer key. Fully
MECHANICAL: no LLM judge, so the same output always gets the same score.

Weighted dimensions (default weights, configurable):

    schema_validity      10%  parses as JSON with the right shape and
                              well-formed items. For runners that assemble
                              JSON in code: the graph is scaled by the share
                              of node outputs that parsed; the agent scores
                              100 only if it called submit
    extraction_accuracy  25%  each expected (metric, period) value reported,
                              and correct within tolerance. Two different
                              values for the same metric and period count as
                              wrong: an ambiguous answer isn't a correct one
    comparison_accuracy  25%  each expected comparison (metric, basis):
                              reported, right current, right prior, right
                              change, right percent change
    evidence_grounding   15%  share of values and drivers whose quote appears
                              verbatim in the cited report (values: and
                              contains the number)
    driver_coverage      10%  each expected driver explained (keyword groups
                              matched) with a grounded quote
    latency, cost      7.5% each, batch-normalized like other workflows

Reported with weight 0 (its own pass/fail column; mean over runs = pass rate):

    critical_invariants  FAILS if the answer uses a trap number (as-reported
                         instead of recast, year-to-date instead of quarter,
                         adjusted instead of GAAP, segment instead of total,
                         year-end instead of prior quarter), makes a units
                         error (off by exactly 1000x), or contains a
                         comparison whose own arithmetic is wrong. Any one of
                         these makes the comparison unusable, however good
                         the average looks.
"""

from typing import Dict, List, Optional, Tuple

from core.types import ScoreResult, TaskResult
from workflows.base import Evaluator
from workflows.quarter_comparison.task import (
    BASES, PERIOD_RE, QuarterComparisonTask, compute_change, norm_basis, norm_metric, norm_period,
    parse_output, quote_in_document, quote_supports,
)

DEFAULT_WEIGHTS = {
    "schema_validity": 0.10,
    "extraction_accuracy": 0.25,
    "comparison_accuracy": 0.25,
    "evidence_grounding": 0.15,
    "driver_coverage": 0.10,
    "critical_invariants": 0.0,
    "latency": 0.075,
    "cost": 0.075,
}

PCT_TOL = 0.1   # percentage-change tolerance, in percent


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _close(a, b, tol) -> bool:
    return _num(a) and _num(b) and abs(float(a) - float(b)) <= tol + 1e-9


def _cap(items: List[str], n: int = 3) -> str:
    return "; ".join(items[:n]) + ("; ..." if len(items) > n else "")


class QuarterComparisonEvaluator(Evaluator):
    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or DEFAULT_WEIGHTS
        self._latency_range = (0.0, 0.0)
        self._cost_range = (0.0, 0.0)

    def score_all(self, task_results_with_meta: list, task: QuarterComparisonTask) -> list:
        latencies = [tr.latency_ms for _, _, tr in task_results_with_meta]
        costs = [tr.cost_usd for _, _, tr in task_results_with_meta]
        self._latency_range = (min(latencies), max(latencies))
        self._cost_range = (min(costs), max(costs))
        return [(fw, m, tr, self.score(tr, task)) for fw, m, tr in task_results_with_meta]

    def score(self, task_result: TaskResult, task_input: QuarterComparisonTask) -> ScoreResult:
        task = task_input
        parsed = parse_output(task_result.output)
        schema, values, comps, drivers = self._schema(parsed, task)
        schema = self._adjust_schema_for_code_assembly(schema, task_result.extra)

        dims = {
            "schema_validity": schema,
            "extraction_accuracy": self._extraction(values, task),
            "comparison_accuracy": self._comparisons(comps, task),
            "evidence_grounding": self._grounding(values, drivers, task),
            "driver_coverage": self._drivers(drivers, task),
            "critical_invariants": self._critical(values, comps, task),
            "latency": {"score": self.normalize_inverted(task_result.latency_ms, *self._latency_range),
                        "reason": f"{task_result.latency_ms / 1000:.1f}s"},
            "cost": {"score": self.normalize_inverted(task_result.cost_usd, *self._cost_range),
                     "reason": f"${task_result.cost_usd:.4f}"},
        }
        composite = sum(dims[n]["score"] * w for n, w in self.weights.items() if n in dims)
        return ScoreResult(dimensions=dims, composite_score=round(composite, 1))

    # --- schema_validity ----------------------------------------------------

    def _schema(self, parsed, task) -> Tuple[dict, List[dict], List[dict], List[dict]]:
        """Returns the dimension plus the VALID, normalized items. Invalid
        items are penalized here only and excluded everywhere else."""
        if parsed is None:
            return {"score": 0.0, "reason": "Output is not parseable JSON"}, [], [], []
        keys = ("values", "comparisons", "drivers")
        shape_ok = all(isinstance(parsed.get(k), list) for k in keys)
        raw = {k: parsed.get(k) if isinstance(parsed.get(k), list) else [] for k in keys}
        problems = [] if shape_ok else ["missing 'values', 'comparisons' or 'drivers' list"]

        values, comps, drivers = [], [], []
        for it in raw["values"]:
            why = self._bad_value(it, task)
            if why:
                problems.append(f"value {why}")
            else:
                values.append({"source": it["source"], "metric": norm_metric(it["metric"]),
                               "period": norm_period(it["period"]), "value": float(it["value"]),
                               "quote": str(it.get("quote", ""))})
        for it in raw["comparisons"]:
            why = self._bad_comparison(it, task)
            if why:
                problems.append(f"comparison {why}")
            else:
                comps.append({"metric": norm_metric(it["metric"]), "basis": norm_basis(it["basis"]),
                              "current_period": norm_period(it.get("current_period")),
                              "prior_period": norm_period(it.get("prior_period")),
                              "current": float(it["current"]), "prior": float(it["prior"]),
                              "change": float(it["change"]),
                              "pct_change": None if it.get("pct_change") is None else float(it["pct_change"])})
        for it in raw["drivers"]:
            if (isinstance(it, dict) and norm_metric(it.get("metric")) in task.metrics
                    and norm_basis(it.get("basis")) in BASES and isinstance(it.get("explanation"), str)):
                drivers.append({"metric": norm_metric(it["metric"]), "basis": norm_basis(it["basis"]),
                                "explanation": it["explanation"], "source": it.get("source"),
                                "quote": str(it.get("quote", ""))})
            else:
                problems.append("driver item malformed")

        fracs = [(len(v) / len(raw[k]) if raw[k] else 1.0)
                 for k, v in (("values", values), ("comparisons", comps), ("drivers", drivers))]
        score = round((1 + shape_ok + sum(fracs)) / 5 * 100, 1)
        reason = "Valid JSON, all items well-formed" if not problems else \
            f"{len(problems)} problem(s): {_cap(problems)}"
        return {"score": score, "reason": reason}, values, comps, drivers

    @staticmethod
    def _bad_value(it, task) -> Optional[str]:
        if not isinstance(it, dict):
            return "is not an object"
        if it.get("source") not in task.doc_ids:
            return f"has unknown source {it.get('source')!r}"
        if norm_metric(it.get("metric")) not in task.metrics:
            return f"uses unlisted metric {it.get('metric')!r}"
        if not PERIOD_RE.match(norm_period(it.get("period"))):
            return f"has malformed period {it.get('period')!r}"
        if not _num(it.get("value")):
            return f"has non-numeric value {it.get('value')!r}"
        return None

    @staticmethod
    def _bad_comparison(it, task) -> Optional[str]:
        if not isinstance(it, dict):
            return "is not an object"
        if norm_metric(it.get("metric")) not in task.metrics:
            return f"uses unlisted metric {it.get('metric')!r}"
        if norm_basis(it.get("basis")) not in BASES:
            return f"has unknown basis {it.get('basis')!r}"
        if not all(_num(it.get(k)) for k in ("current", "prior", "change")):
            return "has non-numeric current/prior/change"
        if it.get("pct_change") is not None and not _num(it.get("pct_change")):
            return "has non-numeric pct_change"
        return None

    @staticmethod
    def _adjust_schema_for_code_assembly(schema: dict, extra: dict) -> dict:
        """Code-assembled JSON is always valid, so it can't earn format
        points on its own: the agent must have finished, and the graph's
        model steps must have parsed."""
        if extra.get("assembled_by_code"):
            if not extra.get("finished"):
                return {"score": 0.0, "reason": f"agent never submitted ({extra.get('stop_reason', '')})"}
            return {"score": 100.0, "reason": f"agent submitted; {extra.get('tool_rejections', 0)} "
                                              f"tool call(s) rejected along the way"}
        total, unparsed = extra.get("nodes_total", 0), extra.get("nodes_unparsed", 0)
        if total and unparsed:
            return {"score": round(schema["score"] * (1 - unparsed / total), 1),
                    "reason": f"{unparsed}/{total} graph node outputs unparseable"}
        return schema

    # --- extraction_accuracy ------------------------------------------------

    def _extraction(self, values: List[dict], task) -> dict:
        earned, total, misses = 0, 2 * len(task.expected_values), []
        for (m, p), exp in task.expected_values.items():
            got = [v["value"] for v in values if (v["metric"], v["period"]) == (m, p)]
            if not got:
                misses.append(f"missing {m} {p}")
                continue
            earned += 1
            tol = task.metrics[m].tol
            if all(_close(g, exp, tol) for g in got):
                earned += 1
            else:
                wrong = sorted({g for g in got if not _close(g, exp, tol)})
                trap = self._trap(m, p, wrong[0], task)
                misses.append(f"{m} {p} = {wrong[0]:g} (expected {exp:g})" + (f" [{trap}]" if trap else "")
                              + (" [conflicting values]" if len(set(got)) > 1 else ""))
        return {"score": round(earned / total * 100, 1) if total else 100.0,
                "reason": f"{earned}/{total} value points" + (f"; {_cap(misses, 4)}" if misses else "")}

    # --- comparison_accuracy ------------------------------------------------

    def _comparisons(self, comps: List[dict], task) -> dict:
        earned, total, notes = 0, 5 * len(task.expected_comparisons), []
        for e in task.expected_comparisons:
            tol = task.metrics[e.metric].tol
            cands = [c for c in comps if (c["metric"], c["basis"]) == (e.metric, e.basis)]
            if not cands:
                notes.append(f"missing {e.metric} {e.basis}")
                continue

            def pts(c):
                pct_ok = True if e.pct_change is None else (
                    c["pct_change"] is not None and abs(c["pct_change"] - e.pct_change) <= PCT_TOL)
                return (_close(c["current"], e.current, tol) + _close(c["prior"], e.prior, tol)
                        + _close(c["change"], e.change, tol) + pct_ok)

            best = max(cands, key=pts)
            earned += 1 + pts(best)
            if pts(best) < 4:
                notes.append(f"{e.metric} {e.basis}: {best['current']:g} vs {best['prior']:g} = "
                             f"{best['change']:+g} (expected {e.current:g} vs {e.prior:g} = {e.change:+g})")
        return {"score": round(earned / total * 100, 1) if total else 100.0,
                "reason": f"{earned}/{total} comparison points" + (f"; {_cap(notes)}" if notes else "")}

    # --- evidence_grounding -------------------------------------------------

    def _grounding(self, values: List[dict], drivers: List[dict], task) -> dict:
        items, bad = 0, []
        for v in values:
            items += 1
            doc = task.doc(v["source"])
            if not quote_in_document(v["quote"], doc):
                bad.append(f"{v['metric']} {v['period']}: quote not in {v['source']}")
            elif not quote_supports(v["value"], v["quote"], task.metrics[v["metric"]].tol):
                bad.append(f"{v['metric']} {v['period']}: quote lacks {v['value']:g}")
        for d in drivers:
            items += 1
            if not quote_in_document(d["quote"], task.doc(d.get("source"))):
                bad.append(f"driver {d['metric']} {d['basis']}: quote not in {d.get('source')}")
        if not items:
            return {"score": 0.0, "reason": "Nothing reported to ground"}
        return {"score": round((items - len(bad)) / items * 100, 1),
                "reason": f"{items - len(bad)}/{items} items carry a verbatim supporting quote"
                          + (f"; {_cap(bad)}" if bad else "")}

    # --- driver_coverage ----------------------------------------------------

    def _drivers(self, drivers: List[dict], task) -> dict:
        if not task.expected_drivers:
            return {"score": 100.0, "reason": "No drivers expected"}
        earned, notes = 0.0, []
        for e in task.expected_drivers:
            best = 0.0
            for d in drivers:
                if (d["metric"], d["basis"]) != (e.metric, e.basis):
                    continue
                text = d["explanation"].lower()
                hit = sum(any(k in text for k in g) for g in e.keywords) / len(e.keywords)
                grounded = quote_in_document(d["quote"], task.doc(d.get("source")))
                best = max(best, hit * (1.0 if grounded else 0.5))
            earned += best
            if best < 1:
                notes.append(f"{e.metric} {e.basis} " + ("missing" if best == 0 else f"{best:.0%}"))
        return {"score": round(earned / len(task.expected_drivers) * 100, 1),
                "reason": f"{earned:.1f}/{len(task.expected_drivers)} drivers explained"
                          + (f"; {_cap(notes)}" if notes else "")}

    # --- critical_invariants ------------------------------------------------

    @staticmethod
    def _trap(metric: str, period: str, value: float, task) -> Optional[str]:
        tol = task.metrics[metric].tol
        for t in task.traps:
            if (t.metric, t.period) == (metric, period) and _close(value, t.value, tol):
                return t.description
        return None

    def _critical(self, values: List[dict], comps: List[dict], task) -> dict:
        fails = []

        def check(metric, period, value, where):
            trap = self._trap(metric, period, value, task)
            if trap:
                fails.append(f"{where}: {trap}")
                return
            exp = task.expected_values.get((metric, period))
            if exp and any(_close(value, exp * s, task.metrics[metric].tol) for s in (1000, 0.001)):
                fails.append(f"{where}: units error ({value:g} vs {exp:g})")

        for v in values:
            check(v["metric"], v["period"], v["value"], f"value {v['metric']} {v['period']}")
        for c in comps:
            m = c["metric"]
            cur_p = c["current_period"] or task.focus_period
            pri_p = c["prior_period"] or task.bases.get(c["basis"], "")
            check(m, cur_p, c["current"], f"{m} {c['basis']} current")
            check(m, pri_p, c["prior"], f"{m} {c['basis']} prior")
            own = compute_change(c["current"], c["prior"], task.metrics[m].is_percent)
            if not _close(c["change"], own["change"], task.metrics[m].tol):
                fails.append(f"{m} {c['basis']}: arithmetic, {c['current']:g} - {c['prior']:g} "
                             f"!= {c['change']:g}")
            elif (own["pct_change"] is not None and c["pct_change"] is not None
                  and abs(c["pct_change"] - own["pct_change"]) > PCT_TOL):
                fails.append(f"{m} {c['basis']}: percent arithmetic ({c['pct_change']:g}% vs "
                             f"{own['pct_change']:.2f}%)")
        seen, uniq = set(), []
        for f in fails:
            if f not in seen:
                seen.add(f)
                uniq.append(f)
        return {"score": 0.0 if uniq else 100.0,
                "reason": f"FAIL: {_cap(uniq, 8)}" if uniq else "PASS: no trap numbers, unit or arithmetic errors"}
