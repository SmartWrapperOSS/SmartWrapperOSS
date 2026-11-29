# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/quarter_comparison/runner_autogen.py   (--frameworks autogen)

The BASELINE: a simulated AutoGen-style two-agent conversation, no tools.
  Agent 1 ("Analyst")  reads every report and drafts the full JSON answer,
                       including the arithmetic.
  Agent 2 ("Reviewer") checks the draft against the reports and returns
                       the corrected final JSON.

This is how most "compare these two quarters" prototypes are built: paste
the reports in, ask for the comparison. Measuring it next to the graph and
the tool-using agent shows what code-side checks and arithmetic are worth.
"""

from core.model_router import ModelRouter
from core.types import TaskResult
from workflows.base import Workflow
from workflows.quarter_comparison.task import (
    OUTPUT_FORMAT, RULES, QuarterComparisonTask, documents_block, metrics_block, plan_block,
)

MAX_TOKENS = 4000

ANALYST_PROMPT = """You are a financial analyst comparing a company's quarterly reports.
Company: {company}

{plan}

METRICS
{metrics}

{rules}

REPORTS (earliest first)
{documents}

{output_format}"""

REVIEWER_PROMPT = """You are reviewing another analyst's quarter-over-quarter and
year-over-year comparison for accuracy. Check every value against the reports:
right column (three months, not year-to-date), GAAP not adjusted, totals not
segments, recast prior-period figures where a later report restates them,
right units, and quotes copied verbatim. Recheck every change and percentage.
Fix anything wrong and add anything missing.

Company: {company}

{plan}

METRICS
{metrics}

{rules}

REPORTS (earliest first)
{documents}

DRAFT
{draft}

{output_format}"""


class QuarterComparisonAutoGenRunner(Workflow):
    def __init__(self, router: ModelRouter):
        self.router = router

    def run(self, model_id: str, task_input: QuarterComparisonTask) -> TaskResult:
        task = task_input
        common = dict(company=task.company, plan=plan_block(task), metrics=metrics_block(task),
                      rules=RULES, documents=documents_block(task), output_format=OUTPUT_FORMAT)

        draft = self.router.call(model_id, ANALYST_PROMPT.format(**common), max_tokens=MAX_TOKENS)
        final = self.router.call(model_id, REVIEWER_PROMPT.format(draft=draft.text, **common),
                                 max_tokens=MAX_TOKENS)

        steps = [draft, final]
        return TaskResult(
            output=final.text,
            input_tokens=sum(s.input_tokens for s in steps),
            output_tokens=sum(s.output_tokens for s in steps),
            latency_ms=sum(s.latency_ms for s in steps),
            cost_usd=sum(s.cost_usd for s in steps),
            extra={"draft": draft.text, "pattern": "two-agent, model does arithmetic"},
        )
