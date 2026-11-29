<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 Aditi Jain (SmartWrapperOSS) -->

# SmartWrapperOSS

**Find out which LLM and agent setup actually fits a task (with error bars, cost, and latency) before you commit to it.**

Run the same task through multiple models and frameworks, repeat it N times,
and get mean ± std dev, 95% confidence intervals, and dollar cost per run in
one table. When the data can't separate two options, the tool says so instead
of declaring a winner.

### Why "best overall" is often the wrong answer

Real results, summarization task, n=5 runs each:

| Framework | Model             | Conciseness   | Latency (median) | Cost / run | Composite     |
|-----------|-------------------|---------------|------------------|------------|---------------|
| langgraph | gpt-4o            | 64.0 ±4.5     | 4.0s             | $0.0077    | **90.5 ±2.9** |
| langgraph | claude-sonnet-4-6 | **85.0 ±0.0** | 12.4s            | $0.0187    | 81.0 ±1.0     |

Claude ranks lower overall because of cost and latency, but wins on
conciseness by 20+ points with no variance. If concise output is what your
task needs, the "winner" is the wrong pick.
[See all results →](https://smartwrappeross.github.io/SmartWrapperOSS/results/)

### Try it on your own task

1. **Clone and add your API keys:** see [Quickstart](#quickstart) below.
2. **Point it at your task:** any document (`--file your_doc.pdf`) for
   summarization, a YAML task file for tool-calling agents (copy
   `benchmarks/tool_use/weather_and_calendar.yaml` as a template), or your
   own quarterly reports for the quarter-comparison agent (see
   [production mode](#use-the-agent-on-your-own-reports-production-mode)).
3. **Run with repeats and a budget cap:**

   ```bash
   python main.py --workflow summarize --file your_doc.pdf \
       --models gpt-4o claude-sonnet-4-6 --runs 5 --max-cost 5.00
   ```

You get a results table, a self-contained HTML dashboard you can share,
and raw per-run JSON so anyone can re-check the numbers.

**Useful for:** teams choosing or switching models, consultancies that need
to justify a model recommendation to a client, and anyone publishing a
comparison who wants it to hold up.

## Quickstart

```bash
git clone https://github.com/SmartWrapperOSS/SmartWrapperOSS
cd SmartWrapperOSS
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-frameworks.txt   # real LangGraph/AutoGen: needed by the quarter-comparison agent and guess-game
cp config/config.yaml.example config/config.yaml   # add your API keys
```

See [TESTING.md](./TESTING.md) for a full setup walkthrough, including a
no-API-key smoke test.

## Installation

For local development, or to contribute, use the Quickstart above.

SmartWrapperOSS is not yet published to PyPI, but it can still be
installed with pip in either of these ways:

**From a local clone** (recommended if you also want the example config
and benchmark task files on disk):

```bash
git clone https://github.com/SmartWrapperOSS/SmartWrapperOSS
cd SmartWrapperOSS
pip install .
```

**Directly from GitHub, without cloning first** — useful for adding
SmartWrapperOSS as a dependency of another project:

```bash
pip install git+https://github.com/SmartWrapperOSS/SmartWrapperOSS.git@v0.2.0
```

The quarter-comparison agent and `smartwrappeross-compare` need
**v0.2.0 or later**. The `@v0.2.0` pins to a specific release tag so the installed version
won't change under you later; drop it (or swap in a different tag) to
track `main` instead. This same line can also go directly in another
project's `requirements.txt`:

```
smartwrappeross @ git+https://github.com/SmartWrapperOSS/SmartWrapperOSS.git@v0.2.0
```

Either install method gives you the `core`, `workflows`, `ingestion`,
and `output` packages plus a `smartwrappeross` command on your PATH.
**Note:** `config/` and `benchmarks/` ship as data, not as part of the
installed Python package. Installing from a local clone (first option)
means those files are right there next to your checkout; installing
directly from GitHub (second option) does not include them, since pip
discards its internal clone after building the package. Either way, pass
`--config` / `--task` with paths to your own copies of
`config/config.yaml` and the benchmark task YAML if they're not in your
working directory already. A future release may remove this
restriction; see [ENHANCEMENTS.md](ENHANCEMENTS.md).

### Run the Tool-Use evaluator

```bash
python main.py --workflow tool-use \
    --task benchmarks/tool_use/weather_and_calendar.yaml \
    --frameworks autogen langgraph \
    --models gpt-4o claude-sonnet-4-6
```

Tasks can also source their tools from a real (but pinned, local) MCP
server instead of the built-in mocks — see
`benchmarks/tool_use/weather_and_calendar_mcp.yaml` for an example, and
`workflows/tool_use/tool_provider.py` for how a task opts in via an
`mcp_server:` block.

### Run the Guess-the-Person evaluator (real AutoGen vs real LangGraph)

Can an agent reliably run a small, stateful interaction while keeping the
UI in sync with the game state? This eval runs the **actual AutoGen and
LangGraph packages** with native tool calling on a four-round
image-guessing game: an introduction card, then for each round an image
card, a guess in chat, and ✅ / ❌ feedback, then a results card (expected
3/4). After the game, the player asks for "one more picture"; the agent
must not restart.

A shared engine enforces the game's state machine (out-of-order calls are
rejected and the agent must recover), keeps the answer hidden until after
each guess, tracks the UI state separately from the tool calls, and plays
a scripted player. Every run records an ordered event trace
(`game_started`, `tool_called`, `image_rendered`, `guess_received`,
`feedback_rendered`, `score_updated`, `results_rendered`,
`game_completed`), and the evaluator scores it mechanically:

| Dimension | Weight | What's checked |
|---|---|---|
| State and flow | 30% | Rounds progress correctly; game completes and terminates; no restart |
| Tool use | 25% | Right image ids in order, answer checked only after the guess, no rejected calls |
| UI control | 25% | Right component for intro, image, feedback, results; right image on screen at each guess |
| Answer handling | 15% | Each verdict matches the answer key; results card shows 3/4 |
| Response quality | 5% | Mechanical proxies: clear rules, feedback that explains itself |
| Critical invariants | pass/fail | Wrong/skipped/repeated image, wrong or missing results card, or a new image after completion fails the run |

Four runners form a 2×2, so you can tell whether a difference comes from
the **framework** or from the **pattern** (flow left to one agent vs. flow
built into a graph):

| | Agent-driven (one agent, all tools) | Graph-driven (one node/agent per phase) |
|---|---|---|
| **AutoGen** | `autogen` (AssistantAgent) | `autogen-graph` (GraphFlow) |
| **LangGraph** | `langgraph-agent` (create_react_agent) | `langgraph` (StateGraph) |

If the rows differ, the framework matters; if the columns differ, the
pattern does.

One framework difference it has already surfaced: in AutoGen's GraphFlow,
agents share only each other's chat messages, so text an agent writes
together with a tool call (an AutoGen "thought") reaches the player but
never the other agents. In a GPT-4o run this led a later agent to re-judge
guesses and contradict feedback the player had already seen. LangGraph's
graph shares one message history across nodes, so it doesn't have this
gap. The `autogen-graph` runner records this rather than working around it.

```bash
pip install -r requirements-frameworks.txt   # the real frameworks (optional extras)
python main.py --workflow guess-game \
    --task benchmarks/guess_game/guess_the_person.yaml \
    --frameworks autogen autogen-graph langgraph-agent langgraph \
    --models gpt-4o claude-sonnet-4-6 \
    --runs 5 --max-cost 2.00
```

`guess_the_person_normalization.yaml` is the same game with a
`"  ada lovelace  "` guess, which must count as correct. To check the
wiring without API keys: `python testing/smoke_test_guess_game.py`.

### Run the Guidance-Extraction evaluator (financial earnings calls)

Can a model read two earnings calls, pull out every piece of company
guidance, and say exactly what changed, without mistaking a reported actual
or an analyst's estimate for guidance? This is the task SmartWrapperOSS was
originally built to answer for an LLM-powered financial insights product.

```
python main.py --workflow guidance-extraction \
    --task benchmarks/guidance_extraction/northwind_q2_q3_fy2026.yaml \
    --frameworks autogen langgraph \
    --models gpt-4o claude-sonnet-4-6 gemini-3.5-flash \
    --runs 5
```

The task uses a **fictional company with synthetic numbers**, so the answer
key is exact and no model can have memorized it. Its two call excerpts
contain 13 guidance items and 7 changes (raised, lowered, maintained,
narrowed, initiated, withdrawn), plus deliberate traps: reported actuals,
Street consensus, an industry forecast, an out-of-scope forward-looking
number, and a quarter whose guidance simply expired. Scoring is fully
mechanical, with no LLM judge:

| Dimension | Weight | What's checked |
|---|---|---|
| Schema validity | 10% | Parseable JSON; listed metrics, valid periods, numeric bounds, known change types |
| Extraction accuracy | 30% | Each expected item found, low/high within the metric's tolerance |
| Change detection | 30% | Each change detected with the right type and from/to values; invented changes cost as much as missed ones |
| Grounding | 15% | Share of reported items that are real guidance (not traps, inventions, or duplicates) |
| Latency, cost | 7.5% each | Batch-normalized, as in the other workflows |
| Critical invariants | reported, 0% | **Fails on any hallucinated guidance item.** Mean over runs = pass rate |

The two runners decompose the job differently: `autogen` drafts the whole
answer and has a reviewer agent check it, while `langgraph` extracts each
document in its own node, compares in a separate node, and assembles the
JSON in code. Code assembly always produces valid JSON, so the evaluator
scales schema validity by the share of node outputs that actually parsed,
keeping the comparison fair.

A new company, quarter pair, or metric set is a new YAML file: documents,
metrics with units and tolerances, the answer key, and traps. The loader
validates the key at load time. No-API-key test:
`python testing/smoke_test_guidance_extraction.py`.

### Run the Quarter-Comparison agent (QoQ / YoY from quarterly reports)

**Setup.** After the [Quickstart](#quickstart), install the agent framework
and the `smartwrappeross-compare` command, then add your Anthropic key to
the `claude-sonnet-5-5` entry in `config/config.yaml`:

```bash
pip install -r requirements-frameworks.txt
pip install .
```

Can an agent read several quarterly reports and produce a QoQ and YoY
comparison where every number traces back to a quote from the report,
every change is computed correctly, and the drivers come from the
company's own explanation? Real filings make that harder than it sounds,
so the benchmark includes the usual ways it goes wrong.

```
python main.py --workflow quarter-comparison \
    --task benchmarks/quarter_comparison/northwind_q3_fy2026.yaml \
    --frameworks autogen langgraph langgraph-agent \
    --models gpt-4o claude-sonnet-4-6 \
    --runs 5 --max-cost 5.00
```

The task gives the agent three condensed 10-Q excerpts for a **fictional
company with synthetic numbers** (Q3 FY2025, Q2 FY2026, Q3 FY2026) and asks
for 6 metrics compared QoQ and YoY (11 comparisons). The traps:

- year-to-date (six- and nine-month) columns next to the quarter
- a **recast** prior year: the Q3 FY2026 report restates Q3 FY2025 for a
  divested business, so the original filing's figure is the wrong YoY base
- the FY2025 report is in thousands, the FY2026 reports in millions
- adjusted (non-GAAP) EPS next to GAAP diluted EPS, and segment revenue
  next to total revenue
- a balance sheet whose comparative column is fiscal year-end, not the
  prior quarter

The three runners show what each design choice is worth:

| Runner | Pattern | Who does the arithmetic |
|---|---|---|
| `autogen` | Analyst drafts the whole answer, reviewer checks it | the model |
| `langgraph` | Graph: extract per report, then code keeps the **latest** report's figure (so recasts win) and computes; a final node explains drivers | code |
| `langgraph-agent` | **Real LangGraph tool-calling agent.** `record_value` rejects any figure whose quote isn't verbatim in the report or doesn't contain the number; `compare` does the arithmetic | code |

The agent's tools live in `workflows/quarter_comparison/workbench.py` as
plain Python with no framework code, so the same toolbox can be wrapped for
AutoGen or served over MCP. Long reports (a real 10-Q runs to 40-60k
tokens) are never pasted into the conversation whole: `read_document`
returns a page list, `search_document` finds the lines that hold a figure,
and every recorded value keeps its page number. Anthropic models get prompt
caching, and the run stops at an optional cost cap.

| Dimension | Weight | What's checked |
|---|---|---|
| Schema validity | 10% | Parseable JSON, well-formed items. Code-assembled output must earn it: graph node outputs must parse, and the agent must call `submit` |
| Extraction accuracy | 25% | Each expected (metric, period) value present and within tolerance; conflicting values count as wrong |
| Comparison accuracy | 25% | Each comparison present with the right current, prior, change and % change |
| Evidence grounding | 15% | Share of values and drivers whose quote appears verbatim in the cited report (values: and contains the number) |
| Driver coverage | 10% | Each expected driver explained, with a grounded quote |
| Latency, cost | 7.5% each | Batch-normalized, as in the other workflows |
| Critical invariants | reported, 0% | **Fails on any trap number, units error (1000x), or arithmetic the answer gets wrong on its own figures.** Mean over runs = pass rate |

Expected comparisons are derived from the expected values in code, so the
answer key can't contain an arithmetic slip of its own. No-API-key test
(runs the real LangGraph agent loop with a scripted model):
`python testing/smoke_test_quarter_comparison.py`.

#### Use the agent on your own reports (production mode)

No answer key needed. Pass two or more PDF, DOCX or TXT reports:

```
smartwrappeross-compare q3_2025.pdf q2_2026.pdf q3_2026.pdf \
    --focus Q3FY2026 --qoq Q2FY2026 --yoy Q3FY2025 \
    --model claude-sonnet-5-5 --company "Acme Corp" --max-cost 1.00
```

(or `python compare_reports.py ...` from a clone). It prints the comparison
table and writes `comparison.json`: every value with its quote and page,
every comparison, the drivers, cost, and the full tool-call audit trail.
Requested comparisons the agent didn't produce are listed, never hidden.
From Python, call `workflows.quarter_comparison.analyze.run_comparison()`.

To turn real reports into a new benchmark task, add
`--draft-benchmark draft.yaml`. The draft holds the reports' text and the
agent's values as a starting answer key, each with the quote and page to
check. The loader refuses it until a person has verified every value and
deleted its `draft: true` line, so an unchecked model answer can never
become the key it's scored against. No-API-key test:
`python testing/smoke_test_compare_reports.py`.

### Run the Summarization evaluator

```bash
python main.py --workflow summarize \
    --file path/to/document.pdf \
    --frameworks autogen langgraph \
    --models gpt-4o claude-sonnet-4-6 gemini-3.5-flash
```


### Run with statistics (recommended for any published comparison)

The `--runs`, `--runs-dir`, and `--max-cost` flags work identically for
every workflow — they belong to the shared pipeline, not to any one task
type.

```bash
# Tool-use, 5 runs per (framework, model) combination
python main.py --workflow tool-use \
    --task benchmarks/tool_use/weather_and_calendar.yaml \
    --frameworks autogen langgraph \
    --models gpt-4o claude-sonnet-4-6 \
    --runs 5 --max-cost 2.50

# Summarization, same flags
python main.py --workflow summarize \
    --file path/to/document.pdf \
    --frameworks autogen langgraph \
    --models gpt-4o claude-sonnet-4-6 gemini-3.5-flash \
    --runs 5 --max-cost 5.00
```

Note for summarization: multi-run variance is especially informative
there, because its Quality/Coverage/Conciseness scores come from an
LLM-as-judge and are inherently noisier run-to-run than the tool-use
workflow's mostly mechanical scoring. Raw runs are stored per task under
`runs/summarize/<document-name>/`, so repeated runs of *different*
documents are never mixed into one aggregate. Also budget accordingly:
summarization runs typically cost more per run than tool-use benchmarks
(hence the higher `--max-cost` in the example).

- **`--runs N`** repeats every (framework, model) combination N times and
  reports **mean ± std dev** per dimension and a **95% confidence
  interval** (Student's t, appropriate for small N) on the composite
  score, instead of a single-sample number.
- **Resumable.** Every run is persisted to `runs/<workflow>/<task>/` as
  one JSON file the moment it's scored. If run 4 of 5 dies on a rate
  limit, rerunning the same command executes only the missing run — you
  never pay for the same run twice.
- **Incremental.** `--runs 3` today and `--runs 10` next week just adds
  the 7 new runs; the aggregate grows to n=10 automatically.
- **`--max-cost X`** stops launching new runs once the session's
  cumulative API cost exceeds X dollars. Completed runs are kept.
- **Verifiable.** The raw per-run records (full outputs, token counts,
  latency, cost, scores) are plain JSON. Publishing the `runs/`
  directory alongside a results table lets anyone independently
  re-derive — or dispute — the numbers.

With `--runs 5` the comparison table becomes (real output, tool-use
benchmark, top two rows):

```
Aggregated over repeated runs (n=5); score cells are mean ±std dev; 95% CI on composite.
Framework    Model               Tool Selection   Arg Correctness   Task Completion   Efficiency   Lat med/p95   Cost mean    Composite
langgraph    gpt-4o                 100.0 ±0.0       100.0 ±0.0        100.0 ±0.0      53.3 ±7.5    4.1s/4.4s     $0.0063     91.4 ±1.2
    composite 95% CI: [89.9, 93.0]   range: [90.4, 93.5]   n=5
autogen      gpt-4o                 100.0 ±0.0        85.0 ±22.4       100.0 ±0.0      50.0 ±0.0    4.2s/4.4s     $0.0061     87.4 ±5.7
    composite 95% CI: [80.4, 94.5]   range: [78.4, 91.4]   n=5

Best (by mean composite): langgraph + gpt-4o (91.4 ±1.2, n=5)
Note: 95% CIs of the top two overlap — this ranking is NOT statistically
distinguishable at n=5. Add runs to tighten.
```

That last line is deliberate: when the data can't support a ranking, the
tool says so instead of implying a winner. A one-point lead at n=5 is
noise more often than signal, and pretending otherwise is exactly the
kind of benchmark theater this project exists to avoid.

Two statistical notes:

1. **Latency and cost aggregate on raw values** (median/p95 seconds,
   mean dollars), never on their 0–100 scores — those scores are
   normalized within a single comparison (see the note under Output
   below) and are mathematically invalid to average across runs.
2. Latency uses **median and p95** rather than mean because API latency
   is long-tailed; one slow call would otherwise skew the whole cell.

Aggregate results are also saved to
`results_<workflow>_aggregate.json` and, unless disabled via
`output.html_dashboard`, to `results_<workflow>_aggregate.html` — a
self-contained dashboard whose headline is an **error-bar chart**
(dot = mean composite, whiskers = 95% CI), with expandable per-combination
rows showing per-dimension stats and a per-run breakdown. No server
needed; it opens by double-clicking, same as the single-run dashboard.

## Output

The numbers below are **real, published results**: mean ± sample std dev
over **n=5 runs** per (framework, model) combination, produced with
`--runs 5`. The raw per-run records that generated them are committed in
[`runs/`](./runs) — every number in these tables can be independently
re-derived from those files.

Workflow also generates an HTML dashboard, not just results.json

**Tool-Use Workflow** (`benchmarks/tool_use/weather_and_calendar.yaml`, n=5)

| Framework | Model | Tool Selection | Argument Correctness | Task Completion | Efficiency | Latency med/p95 | Cost mean | Composite |
|-----------|-------|----------------|----------------------|-----------------|------------|-----------------|-----------|-----------|
| langgraph | gpt-4o | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 | 53.3 ±7.5 | 4.1s / 4.4s | $0.0063 | **91.4 ±1.2** |
| autogen | gpt-4o | 100.0 ±0.0 | 85.0 ±22.4 | 100.0 ±0.0 | 50.0 ±0.0 | 4.2s / 4.4s | $0.0061 | 87.4 ±5.7 |
| autogen | claude-sonnet-4-6 | 100.0 ±0.0 | 100.0 ±0.0 | 100.0 ±0.0 | 66.7 ±0.0 | 10.2s / 11.0s | $0.0103 | 83.9 ±0.8 |
| langgraph | claude-sonnet-4-6 | 86.7 ±29.8 | 100.0 ±0.0 | 86.7 ±29.8 | 73.4 ±14.9 | 10.4s / 12.4s | $0.0087 | 80.0 ±7.6 |

What the error bars reveal that a single run cannot:

- **autogen + gpt-4o, Argument Correctness 85.0 ±22.4** — the arguments
  are perfect in most runs and badly wrong occasionally. A single-run
  benchmark would have reported either "100" or a failure depending
  purely on which run it happened to catch.
- **langgraph + claude-sonnet-4-6, 86.7 ±29.8 on Tool Selection and Task
  Completion** — four clean runs and one failed one. Intermittent
  failure is exactly the behavior repetition exists to surface, and it
  is invisible at n=1.
- The top two composites (91.4 ±1.2 vs 87.4 ±5.7) have **overlapping 95%
  CIs**, and the tool says so rather than declaring a winner.

**Summarization Workflow** (n=5)

| Framework | Model | Quality | Coverage | Conciseness | Latency med/p95 | Cost mean | Composite |
|-----------|-------|---------|----------|-------------|-----------------|-----------|-----------|
| langgraph | gpt-4o | 96.2 ±1.1 | 95.0 ±0.0 | 64.0 ±4.5 | 4.0s / 9.1s | $0.0077 | **90.5 ±2.9** |
| langgraph | gemini-3.5-flash | 97.0 ±1.2 | 97.2 ±0.5 | 62.0 ±7.1 | 13.9s / 14.0s | $0.0092 | 82.2 ±11.2 |
| autogen | gpt-4o | 91.4 ±6.3 | 94.4 ±1.3 | 46.0 ±5.5 | 7.5s / 7.8s | $0.0121 | 81.6 ±3.0 |
| autogen | gemini-3.5-flash | 97.2 ±0.5 | 97.0 ±1.2 | 54.0 ±4.5 | 15.0s / 16.4s | $0.0099 | 81.2 ±1.6 |
| langgraph | claude-sonnet-4-6 | 95.0 ±0.0 | 97.0 ±2.7 | 85.0 ±0.0 | 12.4s / 14.3s | $0.0187 | 81.0 ±1.0 |
| autogen | claude-sonnet-4-6 | 97.0 ±2.7 | 95.0 ±0.0 | 86.0 ±2.2 | 15.6s / 17.3s | $0.0224 | 76.7 ±2.1 |

Two things worth noticing here, because they illustrate how to read any
benchmark of this kind:

- **The composite winner is not everyone's winner.**
  claude-sonnet-4-6 ranks near the bottom on composite — driven largely
  by latency and cost — yet wins Conciseness by ~20+ points with almost
  zero variance (85.0 ±0.0, 86.0 ±2.2). If concise output is the thing
  your task actually needs, the "best" row in this table is not your
  best choice. This is precisely why we say these results scope the
  right capability tier for *your* task rather than rank models in the
  abstract.
- **A mean without its spread is misleading.**
  langgraph + gemini-3.5-flash ranks second by mean composite
  (82.2), but at ±11.2 its 95% CI spans [68.4, 96.1] — nearly the whole
  field. Its rank is real; its *stability* at that rank is not
  established. The four combos below it at ±3.0 or tighter are far more
  predictable.

> **About Latency and Cost in these tables:** the aggregate tables show
> **raw values** — median / p95 seconds and mean dollars per run.
> Internally, each comparison batch also computes normalized 0–100
> Latency/Cost *scores* that feed the composite; those scores rank the
> rows in one batch against each other (100 = cheapest/fastest shown,
> not "free") and are therefore never averaged across runs. Single-run
> output (`--runs 1`) displays those normalized scores with the raw
> value in parentheses.

Results are saved to `results_<workflow>.json` / `.html` for single
runs, and to `results_<workflow>_aggregate.json` /
`results_<workflow>_aggregate.html` (error-bar chart + per-run
breakdown) for multi-run mode, with raw per-run records in `runs/`.

Live, interactive versions of the published dashboards — error-bar
charts, per-run breakdowns, and the earlier single-run dashboards they
supersede — are at the
[results index](https://smartwrappeross.github.io/SmartWrapperOSS/results/).

## What this is

A neutral benchmarking tool. You give it a task, it runs that task
multiple ways, and it tells you — with real scores, not vibes — which
combination of framework and model actually performed best for that
task.

## What this is **not**

To keep expectations accurate, and to keep the project's scope from
drifting:

- **Not a general-purpose agent product.** SmartWrapperOSS does not run
  open-ended workflows on your behalf, manage your files, or act as a
  personal or team assistant. It runs a defined task, scores the result,
  and stops. The one exception is the quarter-comparison agent's
  production mode, which runs that same bounded, benchmarked task on
  reports you supply, under a cost cap, and then stops.
- **Not tied to any single AI vendor.** It is intentionally
  model-agnostic and has no special integration with any one provider's
  desktop or platform tools. This is what makes its comparisons
  trustworthy — it has no reason to favor one model over another.
- **Not a production orchestration framework.** Most runners represent
  AutoGen and LangGraph in simplified, illustrative form to make a fair,
  readable comparison. The guess-game runners and the quarter-comparison
  agent (`langgraph-agent`) use the real packages. Either way, this
  project is not a substitute for either framework's SDK in a production
  system.
- **Not a source of ground truth.** Its LLM-as-judge scores (used in the
  summarization workflow) are model-generated assessments, not objective
  measurements — see the Disclaimer section below.

## Architecture

Every workflow plugs into the same shared pipeline through two small
interfaces (`Workflow` and `Evaluator` — see `workflows/base.py`), so
adding a new task type never requires touching the CLI, comparison
table, or model router.

```
                          main.py (CLI)
                               │
                   picks a workflow by name
                               │
            ┌──────────────────┴──────────────────┐
            │                                      │
   Summarization Workflow                 Tool-Use Workflow
   (local document → chunks)              (YAML benchmark task)
            │                                      │
     ┌──────┴──────┐                         ┌──────┴──────┐
   AutoGen      LangGraph                  AutoGen      LangGraph
   runner        runner                    runner        runner
            │                                      │
            │                             ┌────────┴────────┐
            │                        Mock Tools      MCP Server
            │                       (TOOL_REGISTRY)  (real protocol,
            │                                          pinned & local)
            │                                      │
            └──────────────────┬──────────────────┘
                               │
                      Model Router (shared)
                  GPT-4o / Claude / Gemini / Llama
                               │
            ┌──────────────────┴──────────────────┐
            │                                      │
   Summarization Evaluator                 Tool-Use Evaluator
   Quality · Coverage ·                    Tool Selection · Args ·
   Conciseness · Latency · Cost            Completion · Efficiency ·
   (LLM-as-judge, anti-bias rotation)      Latency · Cost (mechanical)
            │                                      │
            └──────────────────┬──────────────────┘
                               │
                    Run Store (runs/*.json)
                 every run persisted raw — this is
                what makes --runs N resumable and the
                    published stats auditable
                               │
       Comparison Table + results/dashboards (.json / .html,
                  plus *_aggregate.json / *_aggregate.html)
             (generic — renders whatever dimensions the
              workflow scored; multi-run mode adds mean,
                 std dev, and 95% confidence intervals)
```

The diagram shows the first two workflows; `guess-game`,
`guidance-extraction` and `quarter-comparison` plug into the same pipeline
the same way, each with its own runners and evaluator under `workflows/`.

## Configuration

Edit `config/config.yaml` to set API keys, model list, chunking
(summarization only), and per-workflow scoring weights.

## Adding a new workflow

SmartWrapperOSS is built so a third workflow (e.g. RAG/Q&A) can be added
without modifying the CLI, formatter, or model router — see the
docstring at the top of `workflows/base.py` for the exact steps, and
`workflows/tool_use/` for a complete worked example of a second workflow
added this way.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md). Good first issues are labeled
in GitHub.

This project uses a **Developer Certificate of Origin (DCO)**, not a CLA —
contributing just requires adding `-s` to your commit (`git commit -s`).
See [DCO.md](./DCO.md) for details on why, and how.

## Project model: open core + hosted service

The code in this repository — ingestion, orchestration, the model router,
and the evaluation engine — is, and will remain, fully open source under
Apache 2.0. There is no plan to relicense this core to a more restrictive
license in the future.

Separately, a hosted/managed version of SmartWrapperOSS may be offered as a
paid commercial product (e.g., infrastructure, billing, a polished UI, and
enterprise features on top of the open core) — built and operated for
profit, not solely to cover costs. This is a common model among open
source projects: the core stays open and free, while a separate commercial
offering funds the business. That hosted layer, if and when it exists, is
maintained as separate, closed-source code and is not part of this
repository. Contributions to this repository only ever go into the open
core, under the same Apache 2.0 terms everyone else uses — they are never
moved into a closed-source product.

## License

Copyright 2026 Aditi Jain (SmartWrapperOSS)

Licensed under the Apache License, Version 2.0.
See the [LICENSE](./LICENSE) file in the root of this repository for full terms.

## Disclaimer

SmartWrapperOSS is an orchestration and evaluation tool that connects to
third-party model providers (e.g., OpenAI, Anthropic, Google, and any
OpenAI-compatible or local endpoint you configure). SmartWrapperOSS does not
host or operate these models itself, and is provided "AS IS" without warranty
of any kind — see [LICENSE](./LICENSE) for full terms.

- **Outputs may contain errors.** LLM-generated summaries and agent
  responses may contain inaccuracies, omissions, or incorrect tool
  usage. Validate outputs before relying on them for any decision.

- **Financial comparisons are not investment advice.** The
  quarter-comparison agent quotes the report for every figure and computes
  every change in code, but it can still pick the wrong line or column
  (for example, a year-to-date figure or a differently named line item).
  Check each figure against its quote and page, and have a qualified
  person review the result, before relying on it.

- **Evaluation scores are not ground truth.** The Coverage, Conciseness,
  and Quality dimensions (summarization workflow) are produced by an
  LLM-as-judge pattern — model-generated assessments, not objective
  measurements, that can vary run-to-run as underlying judge models are
  updated by their providers. The Tool-Use workflow's dimensions are
  mostly mechanical (compared against a known-correct task definition),
  but still depend on how representative the benchmark task is of your
  real use case. Use all scores as a directional signal to support human
  decision-making, not as a substitute for it.

- **The LLM judge avoids judging its own output, with some limits.** The
  Quality, Coverage, and Conciseness scores in the summarization
  workflow are produced by a configured judge model (currently
  `claude-sonnet-4-6`). `SummarizationEvaluator` automatically
  substitutes a different model as judge whenever the configured judge
  is also the model under evaluation, to avoid a model rating its own
  output favorably. Two limits to be aware of: (1) this check only
  excludes the exact same model ID — it does not control for bias
  toward other models from the same provider or model family; and (2)
  if a judge call fails or returns unparseable output, that dimension
  silently falls back to a neutral score of 50 rather than failing the
  run, so an unusually "average" score on one dimension may reflect a
  judge error rather than a genuine middling result. We have not
  independently audited this benchmark for either form of residual
  bias.

- **Read the error bars — and be suspicious of results without them.**
  The tool supports repeated trials via `--runs N`, reporting mean ±
  std dev and 95% confidence intervals, and it explicitly flags when
  the top-ranked combinations are not statistically distinguishable at
  the current sample size. Raw per-run records are written to `runs/`
  so any published aggregate can be independently re-derived. That
  said: the example tables in this README report mean ± std dev over
  five runs of a single fixed benchmark task each; results still
  reflect a fixed set of benchmark tasks defined by the maintainer, not
  multiple document types or prompt variations; and confidence
  intervals quantify run-to-run sampling noise only — they do not
  correct for judge bias, task selection, or how representative the
  benchmark is of your workload. Treat any comparison (ours or anyone
  else's) that shows single-run point scores with no variance as
  illustrative at best, and run your own evaluation against your own
  tasks before acting on a ranking.

- **This compares capability tiers, not equivalent models.** The models
  listed in any given table may differ substantially in size, training,
  and intended use case (for example, a smaller/cheaper model alongside
  a larger flagship model). This is not an apples-to-apples evaluation
  of "which model is best" in the abstract — it is a guide to help you
  judge what level of capability, quality, and cost your specific task
  actually requires. A lower score for a smaller model does not mean it
  is a worse model; it may simply be more than sufficient, and
  considerably cheaper, for your use case. Use these results to scope
  the right tier of model for your work, not to rank providers or
  models against each other in general.

- **You are responsible for your own API usage and costs.** Running this
  tool calls third-party LLM APIs (OpenAI, Anthropic, Google, or any
  endpoint you configure). You must hold a valid API key/account with each
  provider and comply with their respective terms of service and usage
  policies, including
  [OpenAI's Usage Policies](https://openai.com/policies/usage-policies),
  [Anthropic's Usage Policy](https://www.anthropic.com/legal/aup), and
  [Google's Generative AI Prohibited Use Policy](https://policies.google.com/terms/generative-ai/use-policy).
  SmartWrapperOSS does not modify, waive, or substitute for those terms, and
  you are responsible for all costs incurred on your own accounts.

- **Cost figures are estimates, not guarantees.** The cost dimension is
  calculated from publicly published provider pricing combined with token
  counts returned in each response. Provider pricing can change at any
  time; always verify against your provider's billing dashboard. Pricing
  in this repository's example tables and default cost table was last
  verified against each provider's official documentation on 2026-06-21
  (Claude 5.5 prices on 2026-11-29) — if you're reading this later, treat published example costs as
  illustrative of the comparison, not as current pricing.

- **No affiliation with model providers.** Neither I nor SmartWrapperOSS
  are affiliated with, endorsed by, or employed by OpenAI, Anthropic, or
  Google. Model names (GPT-4o, Claude, Gemini), trademarks, and logos
  referenced in this project belong to their respective owners and are
  used only to identify which models are being benchmarked. This is an
  independent, third-party tool built on top of these providers' public
  APIs — nothing here represents an official integration, partnership,
  or statement from any of these companies.

- **Data handling.**
  - Documents you summarize are read from your local disk (or a URL you
    provide) and sent only to whichever LLM APIs you configure. No
    cloud storage account is required.
  - Tool-use benchmark tasks run against either built-in mock tools or a
    local MCP server you configure — both execute entirely on your own
    machine. A task's `mcp_server` block may only point at a pinned,
    local, deterministic server (enforced at load time); it may never
    point at a live external endpoint, so no external services are
    called by the tools themselves either way.
  - No data is sent to or stored by the SmartWrapperOSS maintainers.
  - You are solely responsible for ensuring your use complies with
    applicable data protection laws and obligations (e.g., GDPR, CCPA,
    HIPAA, confidentiality agreements, or data residency requirements)
    relevant to the documents you process. Do not process personally
    identifiable information (PII) or protected health information (PHI)
    through third-party LLM APIs without first verifying those providers'
    relevant compliance certifications.

- **No SLA.** This is a community project with no uptime, support, or
  reliability guarantees.
