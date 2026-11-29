# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **New `quarter-comparison` workflow, including a real tool-calling agent.**
  Agents compare a focus quarter QoQ and YoY across several quarterly
  reports, quoting the report for every figure and explaining the drivers.
  Three runners: `autogen` (two-agent prompt chain, model does the
  arithmetic), `langgraph` (graph; code resolves recasts and computes), and
  `langgraph-agent` (real LangGraph agent whose tools reject ungrounded
  figures and do the arithmetic). Scored mechanically, with a critical check
  that fails on trap numbers (as-reported instead of recast, year-to-date,
  adjusted EPS, segment revenue, year-end balance), units errors, and wrong
  arithmetic. Ships with `benchmarks/quarter_comparison/northwind_q3_fy2026.yaml`
  (fictional company, synthetic numbers) and
  `testing/smoke_test_quarter_comparison.py`.
- **Production mode for the quarter-comparison agent.**
  `workflows/quarter_comparison/analyze.py` (`load_documents`,
  `run_comparison`) and the new `smartwrappeross-compare` command run the
  agent on your own reports with no answer key, returning every value with
  its quote and page, the comparisons, drivers, cost and an audit trail.
  `--draft-benchmark` turns a run into a draft benchmark task that the
  loader refuses until a person has verified it.
- Quarter-comparison agent: `search_document` tool and page-aware
  `read_document` (long reports are never pasted whole), page numbers on
  every quote, prompt caching for Anthropic models, a `max_cost_usd` cap,
  and usage counted after every model call so a run that stops early still
  reports its spend.
- `DocumentLoader.load_pages()` returns a PDF's text one string per page.
- `ModelRouter.calc_cost_with_cache()`, and built-in prices for Claude
  Sonnet 5.5, Haiku 5.5 and Opus 5.5.
- GitHub Actions workflow running every smoke test and a package install
  on each push and pull request (no secrets needed).
- `ModelRouter.call()` takes an optional `max_tokens`, and the `openai` and
  `anthropic` providers now honor a model's `max_tokens` from config.yaml
  (default still 1000), so long structured answers aren't truncated.
- **New `guidance-extraction` workflow (financial earnings-call guidance).**
  Agents extract company guidance from two earnings-call excerpts and report
  how it changed. Scored mechanically against an answer key: schema validity,
  extraction accuracy with per-metric numeric tolerance, change detection,
  grounding, and a critical hallucination check that fails on any reported
  actual, analyst consensus, or invented item presented as guidance. Ships
  with `benchmarks/guidance_extraction/northwind_q2_q3_fy2026.yaml` (fictional
  company, synthetic numbers) and AutoGen-style and LangGraph-style runners.
- `testing/smoke_test_guidance_extraction.py`: no-API-key test covering a
  perfect, a trap-prone, and a non-JSON answer through both runners.

### Fixed

- **guess-game: contradicting feedback is now caught.** A real GPT-4o run on
  `autogen-graph` told the player "✅ Correct!" and then "❌ Sorry, that's
  not Ada Lovelace" about the same guess, and the evaluator didn't notice.
  Extra ✅/❌ messages outside the official feedback now cost points in
  answer handling, and a contradiction fails the critical invariants.
- **Graph runners: judging split into "check" and "feedback" steps**, so no
  step holds a tool it can misuse to jump ahead (GPT-4o called
  reveal_answer for the next image right after giving feedback).
- ✅/❌ detection ignores leading Markdown and quotes (e.g. `**✅ Correct**`).
- Documented a real AutoGen GraphFlow behavior the benchmark exposes:
  agents share only each other's chat messages, so text one agent writes
  together with a tool call never reaches the others.

- **guess-game: feedback sent together with a tool call now reaches the
  player.** In the first real GPT-4o runs, three of four runners stalled in
  round 1: the model wrote "✅ Correct!" in the same response as its next
  tool call, and the engine treated that text as internal and ignored it.
  All four runners now deliver such text as chat before the tool runs
  (AutoGen's `thought`, LangGraph's AIMessage content via the node or a
  `post_model_hook`), and the trace marks it `with_tool_call`.
- The simulated player no longer answers "Okay!" when no guess is due; it
  reacts to what's on screen (e.g. "I don't see a picture on screen yet"),
  so an agent that forgot to show the image gets realistic pushback.
- Rejected calls during judging now tell the agent that no ✅/❌ feedback
  has reached the player yet, instead of a generic "can't do that now".
- New UI-control check: an image pasted into chat (Markdown/HTML) instead of
  the image card fails "no images pasted into chat".

### Added

- **New `guess-game` workflow (`guess_the_person` eval), run on the real
  AutoGen and LangGraph packages.** A four-round stateful image-guessing
  game that compares how each framework handles flow, native tool calling,
  and controlled UI. A shared engine enforces the state machine, hides
  answers until after each guess, tracks UI state separately from tool
  calls, plays a scripted player (including a post-game message), and
  records an ordered event trace. Scored mechanically on state and flow,
  tool use, UI control, answer handling, and response quality, plus a
  separate critical-invariants pass/fail. Fixtures: happy path and
  case/whitespace normalization.
- **2×2 framework × pattern comparison for `guess-game`.** Two more
  runners: `autogen-graph` (AutoGen GraphFlow, graph-driven) and
  `langgraph-agent` (LangGraph `create_react_agent`, agent-driven), next to
  `autogen` (agent-driven) and `langgraph` (graph-driven). Each run records
  its `pattern`. The table's framework column is wider to fit the names.
- `requirements-frameworks.txt`: optional, pinned framework dependencies
  (langgraph, langchain-openai/-anthropic, autogen-agentchat/-ext).
- `core/framework_clients.py`: builds each framework's own model client
  from a `config.yaml` entry (openai, anthropic, openai_compatible).
- `testing/smoke_test_guess_game.py`: no-API-key test that runs both real
  frameworks against scripted models (perfect and sloppy hosts).

### Changed

- `--models` no longer defaults to `gpt-4o claude-3-5-sonnet` (the second
  wasn't in the example config). It is now required, and an unknown id
  fails with the list of configured ids.

- **Removed the Google Cloud Storage dependency.** The summarization
  workflow now reads documents from a local file path (or an `http(s)://`
  URL) passed to `--file`. `google-cloud-storage` is no longer a
  requirement, and the `gcs:` section of `config.yaml` is no longer used
  (it is safely ignored if still present). `gs://` URIs now fail with a
  clear message — download the file first or use a pre-signed https URL.

## [0.1.0] - 2026-08-08

Initial public release.

### Added

- **Summarization workflow** — benchmark document summarization across
  orchestration frameworks and models. Documents are loaded from a
  configured GCS bucket, chunked per `config.yaml`. Scored on Quality,
  Coverage, and Conciseness (LLM-as-judge with anti-bias judge rotation),
  plus Latency and Cost.
- **Tool-Use workflow** — benchmark tool-calling agents against YAML-defined
  benchmark tasks. Scored on Tool Selection, Argument Correctness, Task
  Completion, and Efficiency (mechanical scoring against a known-correct
  task definition), plus Latency and Cost. Ships with one benchmark task
  (`weather_and_calendar.yaml`).
- **Framework runners** for both workflows in AutoGen-style and
  LangGraph-style orchestration (simplified, illustrative implementations —
  see README for scope notes).
- **Shared model router** supporting GPT-4o, Claude, Gemini, and any
  OpenAI-compatible or local endpoint.
- **Shared `Workflow` / `Evaluator` plugin interface** (`workflows/base.py`)
  so new workflow types can be added without touching the CLI, comparison
  table, or model router.
- **Multi-run statistics** — `--runs N` repeats each (framework, model)
  combination N times and reports mean ± standard deviation with 95%
  confidence intervals via `core/stats.py`, addressing single-run score
  noise.
- **Resumable, incremental runs** — raw per-run records are persisted to
  disk by `core/runstore.py`. Re-running the same command skips runs
  already completed, so an interrupted `--runs 10` resumes instead of
  restarting, and bumping `--runs 3` to `--runs 10` later only executes
  the additional 7.
- **`--max-cost`** — stops launching new runs once a session's cumulative
  API spend crosses a threshold; already-completed runs are kept and the
  same command resumes the rest later.
- **Concurrent execution** of (framework, model) combinations via a thread
  pool, with per-combination progress and running session cost printed as
  results land.
- **HTML dashboard output** (`output/dashboard.py`), in addition to the
  console comparison table and `results.json`, for both single-run and
  aggregated multi-run results.
- **Config system** (`config/config.yaml`) for API keys, model list, GCS
  bucket, per-workflow scoring weights, and optional prompt overrides for
  the summarization and tool-use runners.
- `TESTING.md` walkthrough, including a no-API-key smoke test.
- `CONTRIBUTING.md` and Developer Certificate of Origin (DCO) process for
  contributions — no CLA required.
- `ENHANCEMENTS.md` — a working list of scoped, self-contained contribution
  ideas for both existing workflows.

### Known limitations

- Framework runners represent AutoGen and LangGraph in simplified form and
  are not a substitute for either SDK in production.
- Summarization judge scores are model-generated assessments and can drift
  as underlying judge models are updated server-side by providers — see
  README Disclaimer.
- Tool-calling runners issue one tool call per turn (no parallel/batched
  tool calls yet — tracked in `ENHANCEMENTS.md`).
- Summarization workflow currently supports one document per run.

[Unreleased]: https://github.com/SmartWrapperOSS/SmartWrapperOSS/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SmartWrapperOSS/SmartWrapperOSS/releases/tag/v0.1.0
