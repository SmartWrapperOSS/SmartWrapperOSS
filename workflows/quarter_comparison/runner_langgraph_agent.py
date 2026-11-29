# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/runner_langgraph_agent.py   (--frameworks langgraph-agent)

THE AGENT: one tool-calling agent on the REAL LangGraph package
(prebuilt `create_react_agent`), with the Workbench tools from
workbench.py. It decides what to read, what to record, and when it's done;
the tools refuse ungrounded figures and do all the arithmetic.

    list_documents / read_document    read the reports
    record_value                      rejected unless the quote is verbatim
                                      and contains the number
    compare                           change + percent, computed in code
    add_driver                        explanation + verbatim quote
    submit                            finish

COST CONTROLS
  - Usage is counted after every model call (post_model_hook), so a run
    that stops early (step limit, error, cost cap) still reports what it
    spent.
  - `max_cost_usd` stops the run as soon as its spend reaches the cap.
  - Anthropic models get prompt caching: the system prompt and the newest
    message carry a cache breakpoint, so each step re-reads the
    conversation so far from cache (about 5-10% of the normal input price)
    instead of paying full price for it again. Turn it off per model with
    `prompt_caching: false` in config.yaml. OpenAI caches long prompts
    automatically.

Needs the optional framework extras: pip install -r requirements-frameworks.txt
"""

import json
import time
import warnings

from core.framework_clients import make_langchain_model
from core.model_router import ModelRouter
from core.types import TaskResult
from workflows.base import Workflow
from workflows.quarter_comparison.task import QuarterComparisonTask
from workflows.quarter_comparison.workbench import Workbench, agent_system_prompt, tool_specs

# ~4 reads + 17 values + 11 compares + 3-6 drivers + submit, at one tool
# call per step and two graph steps per tool round, plus room for retries
# after rejections.
RECURSION_LIMIT = 150


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "unknown"


class BudgetExceeded(Exception):
    pass


def _with_cache_breakpoint(message):
    """Copy of `message` whose content carries an Anthropic cache_control
    marker on its last text block (the original in graph state is untouched)."""
    content = message.content
    if isinstance(content, str):
        if not content:
            return message
        blocks = [{"type": "text", "text": content}]
    else:
        blocks = [dict(b) if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in content]
        if not blocks:
            return message
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return message.model_copy(update={"content": blocks})


class QuarterComparisonLangGraphAgentRunner(Workflow):
    def __init__(self, router: ModelRouter, model_factory=None, max_cost_usd: float = None):
        self.router = router
        # Injected in the smoke test to run the real LangGraph loop with a
        # scripted model and no API key.
        self.model_factory = model_factory or make_langchain_model
        self.max_cost_usd = max_cost_usd

    def run(self, model_id: str, task_input: QuarterComparisonTask) -> TaskResult:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from langgraph.errors import GraphRecursionError
        from langgraph.prebuilt import create_react_agent

        task = task_input
        config = self.router.configs.get(model_id, {})
        bench = Workbench(task)
        model = self.model_factory(model_id, config)
        caching = config.get("provider") == "anthropic" and config.get("prompt_caching", True)

        system = agent_system_prompt(task)
        prompt = (SystemMessage(content=[{"type": "text", "text": system,
                                          "cache_control": {"type": "ephemeral"}}])
                  if caching else system)

        usage = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0, "calls": 0, "cost": 0.0}

        def count_usage(state):
            last = state["messages"][-1]
            if isinstance(last, AIMessage):
                meta = last.usage_metadata or {}
                details = meta.get("input_token_details") or {}
                tin, tout = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
                cr, cw = details.get("cache_read", 0) or 0, details.get("cache_creation", 0) or 0
                usage["in"] += tin
                usage["out"] += tout
                usage["cache_read"] += cr
                usage["cache_write"] += cw
                usage["calls"] += 1
                usage["cost"] += self.router.calc_cost_with_cache(
                    model_id, tin - cr - cw, cr, cw, tout, config) if config else 0.0
                if self.max_cost_usd is not None and usage["cost"] >= self.max_cost_usd:
                    raise BudgetExceeded(f"cost cap ${self.max_cost_usd:.2f} reached")
            return {}

        def add_cache_breakpoint(state):
            msgs = list(state["messages"])
            if msgs:
                msgs[-1] = _with_cache_breakpoint(msgs[-1])
            return {"llm_input_messages": msgs}

        with warnings.catch_warnings():
            # create_react_agent is deprecated in favor of langchain.agents
            # but still ships (and is pinned) in langgraph 1.x.
            warnings.simplefilter("ignore")
            agent = create_react_agent(model, tool_specs(bench), prompt=prompt,
                                       pre_model_hook=add_cache_breakpoint if caching else None,
                                       post_model_hook=count_usage)

        stop_reason = "finished"
        start = time.time()
        try:
            agent.invoke(
                {"messages": [HumanMessage(f"Compare {task.focus_period} for {task.company} "
                                           f"against each basis period, then submit.")]},
                {"recursion_limit": RECURSION_LIMIT})
            if not bench.finished:
                stop_reason = "ended without calling submit"
        except GraphRecursionError:
            stop_reason = f"stopped: step limit {RECURSION_LIMIT} reached"
        except BudgetExceeded as e:
            stop_reason = f"stopped: {e}"
        except Exception as e:  # a framework/provider error ends this run, scored as-is
            stop_reason = f"error: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
        latency_ms = (time.time() - start) * 1000

        rejected = sum(1 for e in bench.log if not e["ok"])
        return TaskResult(
            output=json.dumps(bench.report(), indent=2),
            input_tokens=usage["in"], output_tokens=usage["out"],
            latency_ms=latency_ms, cost_usd=round(usage["cost"], 6),
            extra={"assembled_by_code": True, "finished": bench.finished, "stop_reason": stop_reason,
                   "tool_log": bench.log, "tool_calls": len(bench.log), "tool_rejections": rejected,
                   "model_calls": usage["calls"], "cache_read_tokens": usage["cache_read"],
                   "cache_write_tokens": usage["cache_write"], "prompt_caching": caching,
                   "pattern": "tool-calling agent, code checks + computes",
                   "framework_version": _version("langgraph")},
        )
