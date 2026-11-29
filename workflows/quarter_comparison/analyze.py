# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/analyze.py

PRODUCTION MODE: run the quarter-comparison agent on a customer's own
reports, with no answer key. This is the function a hosted service, a
notebook, or the `smartwrappeross-compare` command calls.

    from workflows.quarter_comparison.analyze import load_documents, run_comparison

    docs = load_documents(["q3_2025.pdf", "q2_2026.pdf", "q3_2026.pdf"])
    result = run_comparison(
        docs, focus_period="Q3FY2026", bases={"QoQ": "Q2FY2026", "YoY": "Q3FY2025"},
        model_id="claude-sonnet-5-5",
        model_config={"provider": "anthropic", "api_key": "..."},
        max_cost_usd=1.00,
    )
    result["report"]["comparisons"]   # every change, computed in code
    result["report"]["values"]        # every figure, with quote + page

The agent and its tools are exactly the ones the benchmark scores
(runner_langgraph_agent.py + workbench.py), so published benchmark results
describe the thing customers actually run.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

from core.model_router import ModelRouter
from workflows.quarter_comparison.task import (
    BASES, PERIOD_RE, Document, Metric, QuarterComparisonTask, norm_basis, norm_metric, norm_period,
)

# Used when the caller doesn't pass its own metric list. Same definitions
# as the benchmark, so benchmark scores apply.
DEFAULT_METRICS = {
    "revenue": {"unit": "USD millions", "tol": 0.5,
                "description": "Total company revenue for the three-month period (GAAP)"},
    "gross_margin": {"unit": "percent", "tol": 0.05,
                     "description": "Gross profit as a percent of revenue for the three-month period"},
    "operating_income": {"unit": "USD millions", "tol": 0.5,
                         "description": "Operating income for the three-month period (GAAP)"},
    "net_income": {"unit": "USD millions", "tol": 0.5,
                   "description": "Net income for the three-month period (GAAP)"},
    "diluted_eps": {"unit": "USD", "tol": 0.005,
                    "description": "GAAP diluted earnings per share for the three-month period"},
    "cash_and_equivalents": {"unit": "USD millions", "tol": 0.5, "bases": ["QoQ"],
                             "description": "Cash and cash equivalents at the end of the quarter (balance sheet)"},
}


def _doc_id(name: str, taken: set) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", Path(name).stem.lower()).strip("_") or "report"
    doc_id, n = base, 2
    while doc_id in taken:
        doc_id, n = f"{base}_{n}", n + 1
    taken.add(doc_id)
    return doc_id


def load_documents(paths: List[str], labels: Optional[List[str]] = None) -> List[Document]:
    """Load PDF / DOCX / TXT reports, keeping PDF pages. Ids come from the
    file names; labels default to the file names (the agent reads each
    report to work out which quarter it covers, so a descriptive file name
    like 'northwind_10q_q3_2026.pdf' helps)."""
    from ingestion.document_loader import DocumentLoader
    loader, taken, docs = DocumentLoader(), set(), []
    for i, path in enumerate(paths):
        pages = loader.load_pages(path)
        if not any(p.strip() for p in pages):
            raise ValueError(f"{path}: no text found (a scanned PDF needs OCR first)")
        label = labels[i] if labels and i < len(labels) else Path(path).name
        docs.append(Document.from_pages(_doc_id(Path(path).name, taken), label, pages))
    return docs


def build_task(documents: List[Document], focus_period: str, bases: Dict[str, str],
               metrics: Optional[dict] = None, company: str = "") -> QuarterComparisonTask:
    """A task with no answer key: the same shape the benchmark uses."""
    if len(documents) < 2:
        raise ValueError("need at least two reports to compare")
    focus = norm_period(focus_period)
    bases = {norm_basis(k): norm_period(v) for k, v in bases.items() if v}
    for p in [focus, *bases.values()]:
        if not PERIOD_RE.match(p):
            raise ValueError(f"period {p!r} must look like Q3FY2026")
    if not bases or any(b not in BASES for b in bases):
        raise ValueError(f"bases must be one or more of {list(BASES)}")
    out = {}
    for name, m in (metrics or DEFAULT_METRICS).items():
        mb = [norm_basis(b) for b in m.get("bases", list(bases)) if norm_basis(b) in bases]
        if mb:
            out[norm_metric(name)] = Metric(norm_metric(name), m["unit"], float(m.get("tol", 0)),
                                            m.get("description", ""), mb)
    if not out:
        raise ValueError("no metric applies to the requested bases")
    return QuarterComparisonTask(task_id="production", company=company, documents=documents,
                                 focus_period=focus, bases=bases, metrics=out, expected_values={},
                                 expected_comparisons=[], expected_drivers=[], traps=[])


def run_comparison(documents: List[Document], focus_period: str, bases: Dict[str, str],
                   model_id: str, model_config: dict, metrics: Optional[dict] = None,
                   company: str = "", max_cost_usd: Optional[float] = None,
                   model_factory=None) -> dict:
    """Run the agent once and return a JSON-safe result:

        report               {"values", "comparisons", "drivers"} (each value
                             and driver has source, quote and page)
        finished             the agent called submit
        stop_reason          "finished", or why it stopped (cost cap, step
                             limit, provider error)
        missing_comparisons  requested comparisons the agent didn't produce;
                             show these to the reviewer, never hide them
        cost_usd, usage      what this run spent
        tool_log             every tool call, accepted or rejected: the
                             audit trail
    """
    from workflows.quarter_comparison.runner_langgraph_agent import QuarterComparisonLangGraphAgentRunner
    import json

    task = build_task(documents, focus_period, bases, metrics, company)
    router = ModelRouter([{**model_config, "id": model_id}])
    runner = QuarterComparisonLangGraphAgentRunner(router, model_factory=model_factory,
                                                   max_cost_usd=max_cost_usd)
    tr = runner.run(model_id, task)
    report = json.loads(tr.output)
    have = {(c["metric"], c["basis"]) for c in report["comparisons"]}
    missing = [f"{m} {b}" for m, b, _ in task.required_comparisons() if (m, b) not in have]
    return {
        "report": report,
        "finished": tr.extra["finished"],
        "stop_reason": tr.extra["stop_reason"],
        "missing_comparisons": missing,
        "focus_period": task.focus_period,
        "bases": task.bases,
        "metrics": {m.name: {"unit": m.unit, "bases": m.bases} for m in task.metrics.values()},
        "documents": [{"id": d.id, "label": d.label, "pages": len(d.pages or [])} for d in documents],
        "model_id": model_id,
        "cost_usd": tr.cost_usd,
        "usage": {"input_tokens": tr.input_tokens, "output_tokens": tr.output_tokens,
                  "cache_read_tokens": tr.extra.get("cache_read_tokens", 0),
                  "cache_write_tokens": tr.extra.get("cache_write_tokens", 0),
                  "model_calls": tr.extra.get("model_calls", 0), "latency_ms": round(tr.latency_ms)},
        "tool_log": tr.extra["tool_log"],
        "framework_version": tr.extra.get("framework_version"),
    }


# --- Draft benchmarks from real reports --------------------------------------

class _Block(str):
    pass


def write_draft_benchmark(result: dict, documents: List[Document], path: str, company: str = "") -> None:
    """Turn a production run into a DRAFT benchmark YAML: the reports'
    text, the metric list, and the agent's values as a starting answer key,
    each with its quote and page so a person can check it against the
    report. The file is marked `draft: true`, and load_task() refuses it
    until a person has verified every value and deleted that line, so an
    unchecked model answer can never become the key it's scored against."""
    import yaml

    class Dumper(yaml.SafeDumper):
        pass

    Dumper.add_representer(_Block, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|"))
    vals = sorted(result["report"]["values"], key=lambda v: (v["metric"], v["period"]))
    data = {
        "draft": True,
        "task_id": f"quarter_comparison_{re.sub(r'[^a-z0-9]+', '_', (company or 'company').lower())}_"
                   f"{result['focus_period'].lower()}",
        "company": company,
        "documents": [{"id": d.id, "label": d.label, "text": _Block(d.text.rstrip() + "\n")} for d in documents],
        "focus_period": result["focus_period"],
        "bases": result["bases"],
        "metrics": {name: {"unit": m["unit"], "tol": DEFAULT_METRICS.get(name, {}).get("tol", 0.5),
                           "description": DEFAULT_METRICS.get(name, {}).get("description", name),
                           **({"bases": m["bases"]} if m["bases"] != list(result["bases"]) else {})}
                    for name, m in result["metrics"].items()},
        "expected_values": [{"metric": v["metric"], "period": v["period"], "value": v["value"],
                             "check_source": v["source"], "check_page": v.get("page"),
                             "check_quote": v["quote"]} for v in vals],
        "expected_drivers": [],
        "traps": [],
    }
    header = (
        "# DRAFT BENCHMARK - generated from one agent run, NOT verified.\n"
        "#\n"
        "# Before this file can be used:\n"
        "#   1. Check every expected_values entry against the report (check_page /\n"
        "#      check_quote say where to look). Fix wrong values; add missing ones.\n"
        "#   2. Add expected_drivers (see the Northwind example) and traps: the\n"
        "#      year-to-date, adjusted, segment or as-originally-reported numbers in\n"
        "#      these reports that a careless model would pick instead.\n"
        "#   3. Delete the `draft: true` line.\n"
        "#\n"
        "# Real filings are public, but check the source's terms before publishing\n"
        "# their text in a benchmark.\n\n")
    with open(path, "w") as f:
        f.write(header + yaml.dump(data, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=100))
