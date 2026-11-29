# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/runner_langgraph.py   (--frameworks langgraph)

GRAPH-DRIVEN: a LangGraph-style explicit state graph where the model only
reads and explains, and code does everything else:

    extract_node (one per report)  -> model: values + verbatim quotes
    resolve_node                   -> code: drop ungrounded values, then for
                                      each (metric, period) keep the value
                                      from the LATEST report that states it
                                      (so a recast prior period wins over the
                                      original filing)
    compute_node                   -> code: every change and percentage
    drivers_node                   -> model: explanations + quotes
    assemble_node                  -> code: final JSON

"Latest report wins" is a domain rule written in code rather than left to
the model. That's the kind of choice this benchmark exists to measure.

Because assembly is code, the final JSON is always valid. To keep that from
earning free schema points, unparseable node outputs are counted in
extra["nodes_unparsed"] and the evaluator scales schema_validity by them.
"""

import json
from typing import Dict, List

from core.model_router import ModelRouter
from core.types import TaskResult
from workflows.base import Workflow
from workflows.quarter_comparison.task import (
    PERIOD_RE, RULES, QuarterComparisonTask, compute_change, documents_block, metrics_block,
    norm_metric, norm_period, parse_output, plan_block, quote_in_document, quote_supports,
)

MAX_TOKENS = 4000

EXTRACT_PROMPT = """You are a financial analyst extracting figures from ONE quarterly report.
Company: {company}

METRICS
{metrics}

{rules}

Extract every listed metric for every QUARTER this report states it for
(including prior-year comparative columns), with a verbatim quote.

REPORT
{document}

Respond with ONLY a JSON object, no prose and no Markdown fences:
{{"values": [{{"source": "{doc_id}", "metric": "<metric>", "period": "<period>",
              "value": <number>, "quote": "<verbatim text from the report>"}}]}}"""

DRIVERS_PROMPT = """You are a financial analyst explaining why a company's results changed.
Company: {company}

{rules}

REPORTS (earliest first)
{documents}

COMPUTED COMPARISONS
{comparisons}

For each comparison the reports explain, give the main driver in one or two
sentences with a verbatim supporting quote. Skip comparisons the reports
don't explain.

Respond with ONLY a JSON object, no prose and no Markdown fences:
{{"drivers": [{{"metric": "<metric>", "basis": "QoQ" or "YoY", "explanation": "<text>",
               "source": "<document id>", "quote": "<verbatim text>"}}]}}"""


class QuarterComparisonLangGraphRunner(Workflow):
    def __init__(self, router: ModelRouter):
        self.router = router

    def run(self, model_id: str, task_input: QuarterComparisonTask) -> TaskResult:
        task = task_input
        state = {"model_id": model_id, "raw_values": [], "values": [], "comparisons": [], "drivers": [],
                 "raw_steps": [], "nodes_unparsed": 0, "dropped": [],
                 "input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0, "cost_usd": 0.0}

        for doc in task.documents:
            self._extract_node(state, task, doc.id)
        self._resolve_node(state, task)
        self._compute_node(state, task)
        self._drivers_node(state, task)
        output = json.dumps({"values": state["values"], "comparisons": state["comparisons"],
                             "drivers": state["drivers"]}, indent=2)

        return TaskResult(
            output=output,
            input_tokens=state["input_tokens"], output_tokens=state["output_tokens"],
            latency_ms=state["latency_ms"], cost_usd=state["cost_usd"],
            extra={"node_outputs": state["raw_steps"], "nodes_total": len(state["raw_steps"]),
                   "nodes_unparsed": state["nodes_unparsed"], "dropped_values": state["dropped"],
                   "pattern": "graph, code resolves + computes"},
        )

    def _call(self, state, prompt: str) -> str:
        r = self.router.call(state["model_id"], prompt, max_tokens=MAX_TOKENS)
        state["raw_steps"].append(r.text)
        state["input_tokens"] += r.input_tokens
        state["output_tokens"] += r.output_tokens
        state["latency_ms"] += r.latency_ms
        state["cost_usd"] += r.cost_usd
        return r.text

    def _extract_node(self, state, task: QuarterComparisonTask, doc_id: str):
        text = self._call(state, EXTRACT_PROMPT.format(
            company=task.company, metrics=metrics_block(task), rules=RULES,
            document=documents_block(task, [doc_id]), doc_id=doc_id))
        items = (parse_output(text) or {}).get("values")
        if isinstance(items, list):
            state["raw_values"].extend(dict(i, source=doc_id) for i in items if isinstance(i, dict))
        else:
            state["nodes_unparsed"] += 1

    def _resolve_node(self, state, task: QuarterComparisonTask):
        """Code only. Documents are listed earliest first, so iterating in
        order and overwriting means the latest report's figure wins."""
        order = {d: i for i, d in enumerate(task.doc_ids)}
        best: Dict[tuple, dict] = {}
        for v in sorted(state["raw_values"], key=lambda v: order.get(v.get("source"), -1)):
            m, p = norm_metric(v.get("metric")), norm_period(v.get("period"))
            val = v.get("value")
            ok = (m in task.metrics and PERIOD_RE.match(p) and isinstance(val, (int, float))
                  and not isinstance(val, bool)
                  and quote_in_document(v.get("quote", ""), task.doc(v["source"]))
                  and quote_supports(float(val), v.get("quote", ""), task.metrics[m].tol))
            if not ok:
                state["dropped"].append(v)
                continue
            best[(m, p)] = {"source": v["source"], "metric": m, "period": p,
                            "value": float(val), "quote": v["quote"]}
        state["values"] = list(best.values())

    def _compute_node(self, state, task: QuarterComparisonTask):
        vals = {(v["metric"], v["period"]): v["value"] for v in state["values"]}
        out: List[dict] = []
        for m, b, prior_p in task.required_comparisons():
            cur, pri = vals.get((m, task.focus_period)), vals.get((m, prior_p))
            if cur is None or pri is None:
                continue
            c = compute_change(cur, pri, task.metrics[m].is_percent)
            out.append({"metric": m, "basis": b, "current_period": task.focus_period, "prior_period": prior_p,
                        "current": cur, "prior": pri, "change": c["change"],
                        "pct_change": None if c["pct_change"] is None else round(c["pct_change"], 2)})
        state["comparisons"] = out

    def _drivers_node(self, state, task: QuarterComparisonTask):
        text = self._call(state, DRIVERS_PROMPT.format(
            company=task.company, rules=RULES, documents=documents_block(task),
            comparisons=json.dumps(state["comparisons"], indent=2)))
        items = (parse_output(text) or {}).get("drivers")
        if isinstance(items, list):
            state["drivers"] = [i for i in items if isinstance(i, dict)]
        else:
            state["nodes_unparsed"] += 1
