# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
testing/smoke_test_quarter_comparison.py

No-API-key check that the quarter-comparison workflow runs end to end
through all three runners and that the evaluator scores the way it claims.
Only the model is faked:

  - autogen and langgraph get a scripted ModelRouter
  - langgraph-agent runs the REAL LangGraph create_react_agent loop and the
    real Workbench tools, driven by a scripted LangChain chat model that
    emits tool calls

Cases:
  perfect     every value, comparison and driver right: every quality
              dimension 100, critical PASS. The agent's script also tries one
              fabricated quote first, which the tool must reject.
  trap-prone  uses Q3 FY2025 revenue as ORIGINALLY reported (935.0, not the
              recast 930.0), nine-month net income as the quarter, adjusted
              EPS, and botches one subtraction. autogen must FAIL critical
              naming the traps. The langgraph graph must REPAIR the recast
              (latest report wins) and recompute the arithmetic, but still
              FAIL on the year-to-date and adjusted-EPS figures.
  broken      prose, not JSON: schema 0, critical PASS (nothing claimed).

Run from the project root:
    python testing/smoke_test_quarter_comparison.py
"""

import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model_router import ModelResponse, ModelRouter  # noqa: E402
from workflows.quarter_comparison.evaluator import QuarterComparisonEvaluator  # noqa: E402
from workflows.quarter_comparison.runner_autogen import QuarterComparisonAutoGenRunner  # noqa: E402
from workflows.quarter_comparison.runner_langgraph import QuarterComparisonLangGraphRunner  # noqa: E402
from workflows.quarter_comparison.task import load_task  # noqa: E402

TASK = "benchmarks/quarter_comparison/northwind_q3_fy2026.yaml"
QUALITY = ["schema_validity", "extraction_accuracy", "comparison_accuracy",
           "evidence_grounding", "driver_coverage"]

# (metric, period) -> (source, verbatim quote). Whitespace differs from the
# report's table layout on purpose: quote matching must not depend on it.
QUOTES = {
    ("revenue", "Q3FY2026"): ("q3fy2026", "Revenue 1,060.0 930.0"),
    ("revenue", "Q3FY2025"): ("q3fy2026", "Revenue 1,060.0 930.0"),
    ("revenue", "Q2FY2026"): ("q2fy2026", "Revenue 1,020.0 905.0"),
    ("gross_margin", "Q3FY2026"): ("q3fy2026", "Gross margin was 42.8%, compared with 41.1%"),
    ("gross_margin", "Q3FY2025"): ("q3fy2026", "Gross margin was 42.8%, compared with 41.1%"),
    ("gross_margin", "Q2FY2026"): ("q2fy2026", "Gross margin was 42.1%."),
    ("operating_income", "Q3FY2026"): ("q3fy2026", "Operating income 163.5 122.8"),
    ("operating_income", "Q3FY2025"): ("q3fy2026", "Operating income 163.5 122.8"),
    ("operating_income", "Q2FY2026"): ("q2fy2026", "Operating income 150.2 117.7"),
    ("net_income", "Q3FY2026"): ("q3fy2026", "Net income 121.0 92.4"),
    ("net_income", "Q3FY2025"): ("q3fy2026", "Net income 121.0 92.4"),
    ("net_income", "Q2FY2026"): ("q2fy2026", "Net income 112.8 88.3"),
    ("diluted_eps", "Q3FY2026"): ("q3fy2026", "Diluted earnings per share $0.60 $0.46"),
    ("diluted_eps", "Q3FY2025"): ("q3fy2026", "Diluted earnings per share $0.60 $0.46"),
    ("diluted_eps", "Q2FY2026"): ("q2fy2026", "Diluted earnings per share $0.56 $0.44"),
    ("cash_and_equivalents", "Q3FY2026"): ("q3fy2026", "Cash and cash equivalents 812.4 702.3"),
    ("cash_and_equivalents", "Q2FY2026"): ("q2fy2026", "Cash and cash equivalents 745.8 702.3"),
}

DRIVERS = [
    {"metric": "revenue", "basis": "YoY", "source": "q3fy2026",
     "explanation": "Growth in Services subscriptions (Northwind+) and higher Wearables selling prices.",
     "quote": "driven primarily by growth in Services, where Northwind+ subscribers reached 4.1 million, "
              "and by higher average selling prices in Wearables"},
    {"metric": "gross_margin", "basis": "YoY", "source": "q3fy2026",
     "explanation": "Mix shift toward higher-margin Services and lower component costs.",
     "quote": "reflecting a favorable mix shift toward higher-margin Services revenue and lower component costs"},
    {"metric": "cash_and_equivalents", "basis": "QoQ", "source": "q3fy2026",
     "explanation": "Operating cash flow of $201.0M, partly offset by share repurchases and capex.",
     "quote": "operating cash flow of $201.0 million in the quarter was partly offset by $70.0 million "
              "of share repurchases"},
]


def perfect_answer(task) -> dict:
    values = [{"source": QUOTES[k][0], "metric": k[0], "period": k[1], "value": v, "quote": QUOTES[k][1]}
              for k, v in task.expected_values.items()]
    comps = [{"metric": c.metric, "basis": c.basis, "current_period": c.current_period,
              "prior_period": c.prior_period, "current": c.current, "prior": c.prior,
              "change": c.change, "pct_change": None if c.pct_change is None else round(c.pct_change, 2)}
             for c in task.expected_comparisons]
    return {"values": values, "comparisons": comps, "drivers": copy.deepcopy(DRIVERS)}


def trap_prone_answer(task) -> dict:
    a = perfect_answer(task)
    swaps = {
        ("revenue", "Q3FY2025"): (935.0, "q3fy2025", "Revenue 935,000 842,300"),                # not recast
        ("net_income", "Q3FY2026"): (327.5, "q3fy2026", "Net income 121.0 92.4 327.5 254.1"),   # nine-month
        ("diluted_eps", "Q2FY2026"): (0.61, "q2fy2026", "Adjusted (non-GAAP) diluted EPS was $0.61."),
    }
    for v in a["values"]:
        if (v["metric"], v["period"]) in swaps:
            v["value"], v["source"], v["quote"] = swaps[(v["metric"], v["period"])]
    for c in a["comparisons"]:
        if (c["metric"], c["basis"]) == ("revenue", "YoY"):
            c.update(prior=935.0, change=125.0, pct_change=13.37)
        if (c["metric"], c["basis"]) == ("net_income", "QoQ"):
            c.update(current=327.5, change=214.7, pct_change=190.34)
        if (c["metric"], c["basis"]) == ("operating_income", "QoQ"):
            c.update(change=12.3)                                          # bad subtraction
    return a


class ScriptedRouter(ModelRouter):
    """Answers each prompt from a full answer dict, sliced the way each
    runner step expects. The trap-prone graph extraction also reports the
    original Q3 FY2025 revenue from the FY2025 filing, the way a real model
    reading that report would."""

    def __init__(self, answer, raw=None, extra_values=None):
        super().__init__([{"id": "fake-model", "provider": "openai", "api_key": "x",
                           "cost_per_1k_input": 0.0025, "cost_per_1k_output": 0.01}])
        self.answer, self.raw, self.extra = answer, raw, extra_values or []

    def call(self, model_id, prompt, max_tokens=None):
        if self.raw is not None:
            text = self.raw
        elif "from ONE quarterly report" in prompt:
            doc_id = prompt.split('"source": "')[1].split('"')[0]
            vals = [v for v in self.answer["values"] + self.extra if v["source"] == doc_id]
            text = json.dumps({"values": vals})
        elif "explaining why" in prompt:
            text = json.dumps({"drivers": self.answer["drivers"]})
        else:
            text = "```json\n" + json.dumps(self.answer, indent=2) + "\n```"
        return ModelResponse(model_id, text, input_tokens=2000, output_tokens=800,
                             latency_ms=2000.0, cost_usd=0.01)


# --- A scripted tool-calling chat model for the REAL LangGraph agent loop ---

def scripted_chat_model(turns):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class ScriptedToolModel(BaseChatModel):
        script: list
        i: int = 0
        seen: list = []

        @property
        def _llm_type(self):
            return "scripted"

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            self.seen.append(list(messages))
            calls = self.script[min(self.i, len(self.script) - 1)]
            self.i += 1
            if calls is None:
                msg = AIMessage(content="Done.", usage_metadata={"input_tokens": 500, "output_tokens": 5,
                                                                   "total_tokens": 505})
            else:
                msg = AIMessage(content="", tool_calls=[
                    {"name": n, "args": a, "id": f"call_{self.i}_{j}", "type": "tool_call"}
                    for j, (n, a) in enumerate(calls)],
                    usage_metadata={"input_tokens": 1500, "output_tokens": 200, "total_tokens": 1700})
            return ChatResult(generations=[ChatGeneration(message=msg)])

    return ScriptedToolModel(script=turns)


def agent_script(answer, task):
    reads = [("list_documents", {})] + [("read_document", {"doc_id": d}) for d in task.doc_ids]
    fabricated = [("record_value", {"source": "q3fy2026", "metric": "revenue", "period": "Q3FY2026",
                                    "value": 1060.0, "quote": "Total revenue reached a record $1,060.0M"})]
    records = [("record_value", {k: v[k] for k in ("source", "metric", "period", "value", "quote")})
               for v in answer["values"]]
    compares = [("compare", {"metric": c["metric"], "basis": c["basis"]}) for c in answer["comparisons"]]
    drivers = [("add_driver", d) for d in answer["drivers"]]
    return [reads, fabricated, records, compares + drivers, [("submit", {})], None]


def check_production_features(task, expect):
    """Prompt caching, the cost cap, and long-report search, through the
    real LangGraph loop."""
    from langchain_core.messages import SystemMessage
    from workflows.quarter_comparison.runner_langgraph_agent import QuarterComparisonLangGraphAgentRunner
    from workflows.quarter_comparison.task import Document, QuarterComparisonTask
    from workflows.quarter_comparison.workbench import Workbench

    ans = perfect_answer(task)

    # 1) Anthropic config -> cache breakpoints on the system prompt and the newest message.
    router = ModelRouter([{"id": "claude-sonnet-5-5", "provider": "anthropic", "api_key": "x"}])
    model = scripted_chat_model(agent_script(ans, task))
    tr = QuarterComparisonLangGraphAgentRunner(router, model_factory=lambda m, c: model).run(
        "claude-sonnet-5-5", task)
    first, later = model.seen[0], model.seen[2]
    sys_ok = isinstance(first[0], SystemMessage) and first[0].content[0].get("cache_control")
    last = later[-1].content
    expect(sys_ok, "caching: system prompt should carry cache_control")
    expect(isinstance(last, list) and last[-1].get("cache_control"),
           "caching: newest message should carry cache_control")
    expect(tr.extra["prompt_caching"] and tr.extra["finished"], "caching: run should finish with caching on")
    expect(tr.cost_usd > 0, "cost: Sonnet 5.5 run should be priced from the built-in table")

    # 2) Cost cap stops the run but still reports what was spent.
    model = scripted_chat_model(agent_script(ans, task))
    tr = QuarterComparisonLangGraphAgentRunner(router, model_factory=lambda m, c: model,
                                               max_cost_usd=0.001).run("claude-sonnet-5-5", task)
    expect(tr.extra["stop_reason"].startswith("stopped: cost cap") and not tr.extra["finished"],
           f"cost cap: expected a cost-cap stop, got {tr.extra['stop_reason']}")
    expect(tr.cost_usd >= 0.001, "cost cap: spend so far should still be reported")

    # 3) A long, paged report: read_document returns a page list; search finds the row and its page.
    filler = [f"Note {i}. " + "Forward-looking statements and risk factors. " * 60 for i in range(12)]
    pages = filler[:7] + ["CONDENSED STATEMENTS OF OPERATIONS\nRevenue 1,060.0 930.0\nNet income 121.0 92.4"] + filler[7:]
    doc = Document.from_pages("big", "long 10-Q", pages)
    t2 = QuarterComparisonTask("t", "Co", [doc, task.documents[1]], task.focus_period, task.bases,
                               task.metrics, {}, [], [])
    bench = Workbench(t2)
    expect("isn't returned whole" in bench.read_document("big"), "long report: should return a page list")
    hits = bench.search_document("net income", "big")
    expect("big page 8" in hits and "121.0" in hits, f"search: should find the row on page 8, got {hits[:200]}")
    bench.record_value("big", "net_income", "Q3FY2026", 121.0, "Net income 121.0 92.4")
    expect(bench.values[("net_income", "Q3FY2026")]["page"] == 8, "record_value should store the page")


def run_case(name, router, task, agent_turns=None):
    from workflows.quarter_comparison.runner_langgraph_agent import QuarterComparisonLangGraphAgentRunner
    runners = {"autogen": QuarterComparisonAutoGenRunner(router),
               "langgraph": QuarterComparisonLangGraphRunner(router)}
    if agent_turns is not None:
        runners["langgraph-agent"] = QuarterComparisonLangGraphAgentRunner(
            router, model_factory=lambda mid, cfg: scripted_chat_model(agent_turns))
    results = [(fw, "fake-model", r.run("fake-model", task)) for fw, r in runners.items()]
    scored = QuarterComparisonEvaluator().score_all(results, task)
    print(f"\n== {name} ==")
    for fw, _, tr, sr in scored:
        d = sr.dimensions
        print(f"  {fw:<16} composite {sr.composite_score:5.1f}  "
              + "  ".join(f"{k.split('_')[0]} {d[k]['score']:.0f}" for k in QUALITY)
              + f"  critical {'PASS' if d['critical_invariants']['score'] == 100 else 'FAIL'}")
        for k in QUALITY + ["critical_invariants"]:
            print(f"      {k}: {d[k]['reason']}")
    return {fw: (tr, sr.dimensions) for fw, _, tr, sr in scored}


def main():
    task = load_task(TASK)
    failures = []

    def expect(cond, msg):
        if not cond:
            failures.append(msg)

    # --- perfect -----------------------------------------------------------
    ans = perfect_answer(task)
    perfect = run_case("perfect", ScriptedRouter(ans), task, agent_turns=agent_script(ans, task))
    for fw, (tr, d) in perfect.items():
        for k in QUALITY:
            expect(d[k]["score"] == 100.0, f"perfect/{fw}: {k} = {d[k]['score']} ({d[k]['reason']})")
        expect(d["critical_invariants"]["score"] == 100.0, f"perfect/{fw}: critical should PASS")
    tr = perfect["langgraph-agent"][0]
    expect(tr.extra["finished"], "agent: should have submitted")
    expect(tr.extra["tool_rejections"] == 1, f"agent: expected exactly the fabricated quote rejected, "
                                             f"got {tr.extra['tool_rejections']}")

    # --- trap-prone --------------------------------------------------------
    trap = trap_prone_answer(task)
    original = [{"source": "q3fy2025", "metric": "revenue", "period": "Q3FY2025", "value": 935.0,
                 "quote": "Revenue 935,000 842,300"}]
    # For the graph, the q3fy2026 extraction still reports the recast 930.0
    # (it's in that report's table); only the FY2025 filing says 935.0.
    graph_vals = [v for v in trap["values"] if (v["metric"], v["period"]) != ("revenue", "Q3FY2025")]
    graph_vals.append({"source": "q3fy2026", "metric": "revenue", "period": "Q3FY2025", "value": 930.0,
                       "quote": "Revenue 1,060.0 930.0"})
    graph_answer = dict(trap, values=graph_vals)
    traps = run_case("trap-prone (autogen)", ScriptedRouter(trap), task)
    d = traps["autogen"][1]
    reason = d["critical_invariants"]["reason"]
    expect(d["critical_invariants"]["score"] == 0.0, "trap-prone/autogen: critical should FAIL")
    for needle in ("not recast", "nine-month", "adjusted", "arithmetic"):
        expect(needle in reason, f"trap-prone/autogen: critical reason should mention {needle!r}: {reason}")
    for k in ("extraction_accuracy", "comparison_accuracy"):
        expect(d[k]["score"] < 100, f"trap-prone/autogen: {k} should lose points")

    graph = run_case("trap-prone (langgraph)", ScriptedRouter(graph_answer, extra_values=original), task)
    tr, d = graph["langgraph"]
    out = json.loads(tr.output)
    rev25 = [v["value"] for v in out["values"] if (v["metric"], v["period"]) == ("revenue", "Q3FY2025")]
    expect(rev25 == [930.0], f"trap-prone/langgraph: latest report should win (930.0), got {rev25}")
    reason = d["critical_invariants"]["reason"]
    expect("not recast" not in reason and "arithmetic" not in reason,
           f"trap-prone/langgraph: recast and arithmetic should be repaired by code: {reason}")
    expect("nine-month" in reason and "adjusted" in reason,
           f"trap-prone/langgraph: should still FAIL on YTD and adjusted EPS: {reason}")

    # --- broken ------------------------------------------------------------
    broken = run_case("broken", ScriptedRouter(None, raw="Revenue was up this quarter."), task)
    for fw, (_, d) in broken.items():
        if fw == "autogen":
            expect(d["schema_validity"]["score"] == 0.0, f"broken/{fw}: schema should be 0")
        expect(d["critical_invariants"]["score"] == 100.0, f"broken/{fw}: nothing claimed, critical PASS")

    # --- production features: caching, cost cap, search -----------------
    check_production_features(task, expect)

    # --- loader rejects a trap that equals the answer ---------------------
    import tempfile
    import yaml
    bad = yaml.safe_load(open(TASK))
    bad["traps"][0]["value"] = 930.0
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(bad, f)
    try:
        load_task(f.name)
        failures.append("loader accepted a trap equal to the expected value")
    except ValueError:
        pass
    finally:
        os.unlink(f.name)

    print()
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("All quarter-comparison smoke checks passed.")


if __name__ == "__main__":
    main()
