# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
testing/smoke_test_compare_reports.py

No-API-key check of PRODUCTION MODE (workflows/quarter_comparison/analyze.py):
load reports from files, run the real LangGraph agent loop with a scripted
model, get a result with quotes, pages, cost and an audit trail, and turn
it into a draft benchmark that the loader refuses until it's verified.

Run from the project root:
    python testing/smoke_test_compare_reports.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from smoke_test_quarter_comparison import agent_script, perfect_answer, scripted_chat_model  # noqa: E402
from workflows.quarter_comparison.analyze import (  # noqa: E402
    build_task, load_documents, run_comparison, write_draft_benchmark,
)
from workflows.quarter_comparison.task import load_task  # noqa: E402

TASK = "benchmarks/quarter_comparison/northwind_q3_fy2026.yaml"


def main():
    failures = []

    def expect(cond, msg):
        if not cond:
            failures.append(msg)

    bench = load_task(TASK)
    with tempfile.TemporaryDirectory() as tmp:
        # Customer files, named so their ids match the benchmark's.
        paths = []
        for d in bench.documents:
            path = os.path.join(tmp, f"{d.id}.txt")
            with open(path, "w") as f:
                f.write(d.text)
            paths.append(path)
        docs = load_documents(paths)
        expect([d.id for d in docs] == bench.doc_ids, f"doc ids from file names: {[d.id for d in docs]}")

        script = agent_script(perfect_answer(bench), bench)
        result = run_comparison(
            docs, "Q3 FY2026", {"QoQ": "Q2FY2026", "YoY": "Q3FY2025"},
            model_id="claude-sonnet-5-5",
            model_config={"provider": "anthropic", "api_key": "not-used"},
            company="Northwind Devices", max_cost_usd=5.0,
            model_factory=lambda m, c: scripted_chat_model(script))

        expect(result["finished"] and result["stop_reason"] == "finished", f"status: {result['stop_reason']}")
        expect(len(result["report"]["comparisons"]) == 11, "expected 11 comparisons")
        expect(result["missing_comparisons"] == [], f"missing: {result['missing_comparisons']}")
        expect(all("quote" in v for v in result["report"]["values"]), "every value needs a quote")
        expect(result["cost_usd"] > 0 and result["usage"]["model_calls"] == 6, f"usage: {result['usage']}")
        expect(any(not e["ok"] for e in result["tool_log"]), "audit trail should include the rejected call")
        import json
        json.dumps(result)  # must be JSON-safe for a hosted service

        # Bad input fails loudly.
        for bad in (lambda: build_task(docs[:1], "Q3FY2026", {"QoQ": "Q2FY2026"}),
                    lambda: build_task(docs, "third quarter", {"QoQ": "Q2FY2026"}),
                    lambda: build_task(docs, "Q3FY2026", {"MoM": "Q2FY2026"})):
            try:
                bad()
                failures.append("build_task accepted bad input")
            except ValueError:
                pass

        # Draft benchmark: refused while draft, loads once verified.
        draft = os.path.join(tmp, "draft.yaml")
        write_draft_benchmark(result, docs, draft, company="Northwind Devices")
        try:
            load_task(draft)
            failures.append("loader accepted a draft benchmark")
        except ValueError as e:
            expect("unverified draft" in str(e), f"draft refusal message: {e}")
        text = open(draft).read().replace("draft: true\n", "")
        verified = os.path.join(tmp, "verified.yaml")
        with open(verified, "w") as f:
            f.write(text)
        t = load_task(verified)
        expect(len(t.expected_values) == 17 and len(t.expected_comparisons) == 11,
               f"verified draft: {len(t.expected_values)} values, {len(t.expected_comparisons)} comparisons")
        expect(t.documents[0].text.strip() == bench.documents[0].text.strip(), "draft should keep report text")

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("All compare-reports (production mode) smoke checks passed.")


if __name__ == "__main__":
    main()
