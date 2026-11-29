# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/workbench.py

The agent's tools, as plain Python with no framework imports, so the same
toolbox can be wrapped for LangGraph, AutoGen, or an MCP server.

DESIGN RULE: THE MODEL READS AND EXPLAINS, CODE CHECKS AND COMPUTES.
  - record_value() refuses a figure unless its quote appears verbatim in
    the cited report AND contains the number. A fabricated or mis-copied
    figure never enters the working set; the agent gets the reason back and
    has to fix it.
  - compare() does the subtraction and the percentage in code
    (task.compute_change), from figures that already passed record_value().
    The model never does arithmetic.
  - add_driver() applies the same verbatim-quote check to explanations.
  - submit() ends the run. The final JSON is assembled from this state, so
    it is always well-formed; the evaluator scores whether the agent
    finished, not whether code can print JSON.

Every call, accepted or rejected, is appended to `self.log`, so a run's
trace shows exactly where an agent struggled.
"""

from typing import Dict, List, Optional

from workflows.quarter_comparison.task import (
    PERIOD_RE, QuarterComparisonTask, compute_change, norm_basis, norm_metric, norm_period,
    page_of, quote_in_document, quote_supports, search_passages,
)

# A report longer than this isn't returned whole by read_document: a real
# 10-Q is 40-60k tokens, and the agent re-sends its whole conversation on
# every step, so reading three in full multiplies the cost of every call.
# The agent searches instead, and reads single pages when it needs context.
FULL_READ_CHARS = 20_000


class Workbench:
    def __init__(self, task: QuarterComparisonTask):
        self.task = task
        self.values: Dict[tuple, dict] = {}       # (metric, period) -> value record
        self.comparisons: Dict[tuple, dict] = {}  # (metric, basis) -> comparison
        self.drivers: List[dict] = []
        self.finished = False
        self.log: List[dict] = []

    def _done(self, tool: str, args: dict, ok: bool, result: str) -> str:
        self.log.append({"tool": tool, "args": args, "ok": ok, "result": result})
        return result if ok else f"REJECTED: {result}"

    # --- reading -----------------------------------------------------------

    def list_documents(self) -> str:
        lines = [f"{d.id}: {d.label}" for d in self.task.documents]
        return self._done("list_documents", {}, True, "\n".join(lines))

    def read_document(self, doc_id: str, page: Optional[int] = None) -> str:
        args = {"doc_id": doc_id, "page": page}
        doc = self.task.doc(doc_id)
        if not doc:
            return self._done("read_document", args, False,
                              f"unknown document {doc_id!r}; ids: {self.task.doc_ids}")
        if page is not None:
            if not doc.pages or not 1 <= int(page) <= len(doc.pages):
                n = len(doc.pages) if doc.pages else 1
                return self._done("read_document", args, False, f"{doc_id} has pages 1-{n}")
            return self._done("read_document", args, True, f"[{doc_id} page {page}]\n{doc.pages[int(page) - 1]}")
        if len(doc.text) <= FULL_READ_CHARS:
            return self._done("read_document", args, True, doc.text)
        outline = []
        for i, p in enumerate(doc.pages or [], 1):
            first = next((ln.strip() for ln in p.splitlines() if ln.strip()), "")
            outline.append(f"  page {i}: {first[:90]}")
        return self._done("read_document", args, True,
                          f"{doc_id} is long ({len(doc.pages or [])} pages), so it isn't returned whole. "
                          f"Use search_document to find figures, and read_document with a page "
                          f"number for context. Pages:\n" + "\n".join(outline))

    def search_document(self, query: str, doc_id: Optional[str] = None) -> str:
        args = {"query": query, "doc_id": doc_id}
        docs = [self.task.doc(doc_id)] if doc_id else self.task.documents
        if doc_id and not docs[0]:
            return self._done("search_document", args, False,
                              f"unknown document {doc_id!r}; ids: {self.task.doc_ids}")
        out = []
        for d in docs:
            for hit in search_passages(d, query, max_results=6 if doc_id else 3):
                where = f"{d.id}" + (f" page {hit['page']}" if hit["page"] else "")
                out.append(f"[{where}]\n{hit['text']}")
        return self._done("search_document", args, True, "\n\n".join(out) or "no matches")

    # --- recording ---------------------------------------------------------

    def record_value(self, source: str, metric: str, period: str, value: float, quote: str) -> str:
        args = {"source": source, "metric": metric, "period": period, "value": value, "quote": quote}
        m, p = norm_metric(metric), norm_period(period)
        if m not in self.task.metrics:
            return self._done("record_value", args, False,
                              f"unknown metric {metric!r}; use one of {list(self.task.metrics)}")
        if not PERIOD_RE.match(p):
            return self._done("record_value", args, False, f"period {period!r} must look like Q3FY2026")
        doc = self.task.doc(source)
        if not doc:
            return self._done("record_value", args, False, f"unknown source {source!r}")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return self._done("record_value", args, False, f"value {value!r} is not a number")
        if not quote_in_document(quote, doc):
            return self._done("record_value", args, False,
                              f"quote not found verbatim in {source}; copy the exact text")
        if not quote_supports(value, quote, self.task.metrics[m].tol):
            return self._done("record_value", args, False,
                              f"the quote does not contain {value} (in {self.task.metrics[m].unit}); "
                              f"quote the text that states it")
        replaced = (m, p) in self.values
        self.values[(m, p)] = {"source": source, "metric": m, "period": p, "value": value, "quote": quote,
                               "page": page_of(quote, doc)}
        return self._done("record_value", args, True,
                          f"{'replaced' if replaced else 'recorded'} {m} {p} = {value}")

    def compare(self, metric: str, basis: str) -> str:
        args = {"metric": metric, "basis": basis}
        m, b = norm_metric(metric), norm_basis(basis)
        if m not in self.task.metrics or b not in self.task.bases:
            return self._done("compare", args, False,
                              f"unknown metric or basis; bases: {list(self.task.bases)}")
        cur_p, pri_p = self.task.focus_period, self.task.bases[b]
        missing = [p for p in (cur_p, pri_p) if (m, p) not in self.values]
        if missing:
            return self._done("compare", args, False,
                              f"record {m} for {', '.join(missing)} first (record_value)")
        cur, pri = self.values[(m, cur_p)]["value"], self.values[(m, pri_p)]["value"]
        c = compute_change(cur, pri, self.task.metrics[m].is_percent)
        self.comparisons[(m, b)] = {"metric": m, "basis": b, "current_period": cur_p, "prior_period": pri_p,
                                    "current": cur, "prior": pri, "change": c["change"],
                                    "pct_change": None if c["pct_change"] is None else round(c["pct_change"], 2)}
        pct = "" if c["pct_change"] is None else f" ({c['pct_change']:+.2f}%)"
        return self._done("compare", args, True, f"{m} {b}: {cur} vs {pri} = {c['change']:+g}{pct}")

    def add_driver(self, metric: str, basis: str, explanation: str, source: str, quote: str) -> str:
        args = {"metric": metric, "basis": basis, "explanation": explanation, "source": source, "quote": quote}
        m, b = norm_metric(metric), norm_basis(basis)
        if m not in self.task.metrics or b not in self.task.bases:
            return self._done("add_driver", args, False, "unknown metric or basis")
        if not quote_in_document(quote, self.task.doc(source)):
            return self._done("add_driver", args, False,
                              f"quote not found verbatim in {source!r}; copy the exact text")
        self.drivers.append({"metric": m, "basis": b, "explanation": explanation,
                             "source": source, "quote": quote, "page": page_of(quote, self.task.doc(source))})
        return self._done("add_driver", args, True, f"driver added for {m} {b}")

    def submit(self) -> str:
        todo = [(m, b) for m, b, _ in self.task.required_comparisons() if (m, b) not in self.comparisons]
        self.finished = True
        note = f"; NOTE: no comparison for {todo}" if todo else ""
        return self._done("submit", {}, True, "report submitted" + note)

    # --- output ------------------------------------------------------------

    def report(self) -> dict:
        return {"values": list(self.values.values()),
                "comparisons": list(self.comparisons.values()),
                "drivers": self.drivers}


def tool_specs(bench: Workbench) -> list:
    """(name, function, docstring) triples. Frameworks wrap these; the
    docstrings are what the model sees, so they carry the rules."""

    def list_documents() -> str:
        """List the quarterly reports available, with their ids."""
        return bench.list_documents()

    def read_document(doc_id: str, page: Optional[int] = None) -> str:
        """Return one report's text. Short reports come back whole; long ones return
        a page list, and `page` returns a single page."""
        return bench.read_document(doc_id, page)

    def search_document(query: str, doc_id: Optional[str] = None) -> str:
        """Keyword search for passages (e.g. 'diluted earnings per share',
        'cash and cash equivalents'). Searches every report unless `doc_id` is given.
        Returns matching lines with their report id and page."""
        return bench.search_document(query, doc_id)

    def record_value(source: str, metric: str, period: str, value: float, quote: str) -> str:
        """Record one metric value for one period (e.g. Q3FY2026), in the metric's unit.
        `quote` must be text copied verbatim from report `source` that contains the
        number (a table row or sentence). Rejected otherwise. Recording the same
        metric and period again replaces the earlier value."""
        return bench.record_value(source, metric, period, value, quote)

    def compare(metric: str, basis: str) -> str:
        """Compute the change for `metric` between the focus quarter and the basis
        period ('QoQ' or 'YoY') from recorded values. Arithmetic is done for you."""
        return bench.compare(metric, basis)

    def add_driver(metric: str, basis: str, explanation: str, source: str, quote: str) -> str:
        """Record the main driver of a change, as stated in a report. `quote` must be
        verbatim text from report `source` supporting the explanation."""
        return bench.add_driver(metric, basis, explanation, source, quote)

    def submit() -> str:
        """Finish. Call once every required comparison and driver is recorded."""
        return bench.submit()

    return [list_documents, read_document, search_document, record_value, compare, add_driver, submit]


def agent_system_prompt(task: QuarterComparisonTask) -> str:
    from workflows.quarter_comparison.task import RULES, metrics_block, plan_block
    return f"""You are a financial analyst agent comparing a company's quarterly reports.
Company: {task.company}

{plan_block(task)}

METRICS
{metrics_block(task)}

{RULES}

HOW TO WORK
1. list_documents, then read each report. Long reports return a page list:
   use search_document to find each figure (search for the line item name)
   and read_document with a page number when you need the column headers.
2. For each metric, record_value for the focus quarter and each basis period it
   needs. If a tool rejects a value, read the reason and fix it.
3. compare each metric on each of its bases (the tool does the arithmetic).
4. add_driver for every change the reports explain.
5. submit."""
