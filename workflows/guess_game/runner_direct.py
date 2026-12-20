# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
workflows/guess_game/runner_direct.py

Runs the guessing game with NO orchestration framework — a plain
provider-SDK tool-calling loop. This is the baseline control for the
guess_game 2x2: it answers "how much does AutoGen / LangGraph actually add
(or cost) over calling the model's native function-calling directly?"

    framework name: "direct"      (--frameworks direct)
    pattern:        "direct"       (agent-driven; no graph, no framework)

The loop is deliberately tiny and hand-written: call the model with the
four card tools, run whatever tools it asks for through the shared
GameMachine, deliver any text written alongside a tool call as chat BEFORE
the tools run (the way a streaming chat UI shows it — identical to the
AutoGen runner's "thought" handling), and end the host's turn when it
replies in plain chat or hits MAX_TOOL_ITERATIONS. Then the scripted
player (the same shared GameMachine) takes its turn.

Fairness with the framework runners:
  - Same host system prompt (host_system_prompt) and same four tools, whose
    schemas are DERIVED from the exact signatures + docstrings in
    make_card_tools — so this runner gets no hand-tuned tool description.
  - Every tool call is dispatched through machine.call, the same single
    arbiter the framework wrappers forward to. The runner never scores
    itself; it only records the trace the evaluator reads.
  - Same MAX_TOOL_ITERATIONS and message cap as runner_autogen.

Providers: openai and openai_compatible (OpenAI Python SDK, native `tools`)
and anthropic (Anthropic SDK, native `tool_use`) — matching what
core/framework_clients.py supports. Adds NO new dependency: `openai` and
`anthropic` are already required by core/model_router.py.
"""

import inspect
import json
import time
import typing

from core.model_router import ModelRouter
from core.types import TaskResult
from workflows.base import Workflow
from workflows.guess_game.game import (
    GameMachine, GuessGameTask, host_system_prompt, make_card_tools,
)

# Mirrors runner_autogen.py so the baseline and the framework runs are capped
# the same way: a host may chain up to MAX_TOOL_ITERATIONS tool calls before
# it must reply in chat, and a host that loses the plot still stops.
MAX_TOOL_ITERATIONS = 3
MESSAGES_PER_ROUND = 4
MESSAGE_SLACK = 10


# --- tool-schema derivation (from the SAME signatures the frameworks use) -------

def _json_type(annotation) -> dict:
    """Map a Python type hint from make_card_tools to a JSON-schema fragment."""
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    origin = typing.get_origin(annotation)
    if origin in (list, typing.List):
        (item,) = typing.get_args(annotation) or (str,)
        return {"type": "array", "items": _json_type(item)}
    return {"type": "string"}


def _schema_for(func) -> dict:
    """Build {name, description, parameters} from a card-tool function's
    signature + docstring, so the direct runner describes each tool exactly
    as the framework runners do (no advantage, no drift)."""
    sig = inspect.signature(func)
    props, required = {}, []
    for name, param in sig.parameters.items():
        props[name] = _json_type(param.annotation)
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "name": func.__name__,
        "description": inspect.getdoc(func) or "",
        "parameters": {"type": "object", "properties": props, "required": required},
    }


def _openai_tools(funcs) -> list:
    return [{"type": "function", "function": _schema_for(f)} for f in funcs]


def _anthropic_tools(funcs) -> list:
    out = []
    for f in funcs:
        s = _schema_for(f)
        out.append({"name": s["name"], "description": s["description"],
                    "input_schema": s["parameters"]})
    return out


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "unknown"


class GuessGameDirectRunner(Workflow):
    """Framework-free baseline: the model's native tool-calling, driven by a
    hand-written round-robin loop against the shared GameMachine."""

    def __init__(self, router: ModelRouter):
        self.router = router

    def run(self, model_id: str, task: GuessGameTask) -> TaskResult:
        config = self.router.configs[model_id]
        provider = config["provider"]
        machine = GameMachine(task)
        funcs = make_card_tools(machine)

        in_tok = out_tok = model_calls = 0
        stop_reason = "finished"
        start = time.time()
        try:
            if provider in ("openai", "openai_compatible"):
                in_tok, out_tok, model_calls = self._run_openai(model_id, config, task, machine, funcs)
            elif provider == "anthropic":
                in_tok, out_tok, model_calls = self._run_anthropic(model_id, config, task, machine, funcs)
            else:
                raise ValueError(
                    f"Provider '{provider}' isn't supported for direct runs yet "
                    f"(supported: openai, anthropic, openai_compatible)."
                )
            if not machine.done:
                stop_reason = f"stopped before finishing (phase={machine.phase.value})"
        except Exception as e:  # a provider error ends this run, scored as-is
            stop_reason = f"error: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
        latency_ms = (time.time() - start) * 1000

        sdk = "anthropic" if provider == "anthropic" else "openai"
        return TaskResult(
            output=stop_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=self.router._calc_cost(model_id, in_tok, out_tok, config),
            extra={"events": machine.events, "stop_reason": stop_reason,
                   "final_phase": machine.phase.value, "model_calls": model_calls,
                   "pattern": "direct", "framework_version": f"{sdk} {_version(sdk)}"},
        )

    # --- OpenAI / openai_compatible: native `tools` --------------------------

    def _run_openai(self, model_id, config, task, machine, funcs):
        import openai

        kwargs = {"api_key": config.get("api_key", "not-needed")}
        if config["provider"] == "openai_compatible":
            kwargs["base_url"] = config["base_url"]
            kwargs["timeout"] = config.get("timeout", 120)
        client = openai.OpenAI(**kwargs)
        api_model = config.get("api_model", model_id)
        max_tokens = config.get("max_tokens", 1000)
        tools = _openai_tools(funcs)

        messages = [{"role": "system", "content": host_system_prompt(task)},
                    {"role": "user", "content": task.opening_message}]
        in_tok = out_tok = model_calls = 0
        cap = len(task.rounds) * MESSAGES_PER_ROUND + MESSAGE_SLACK

        turns = 0
        while not machine.done and turns < cap:
            # HOST TURN — up to MAX_TOOL_ITERATIONS tool steps, then a reply.
            for _ in range(MAX_TOOL_ITERATIONS):
                resp = client.chat.completions.create(
                    model=api_model, messages=messages, tools=tools, max_tokens=max_tokens)
                model_calls += 1
                if resp.usage:
                    in_tok += resp.usage.prompt_tokens
                    out_tok += resp.usage.completion_tokens
                m = resp.choices[0].message
                tcs = m.tool_calls or []
                amsg = {"role": "assistant", "content": m.content}
                if tcs:
                    amsg["tool_calls"] = [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in tcs
                    ]
                messages.append(amsg)

                if tcs:
                    if m.content and m.content.strip():
                        machine.host_said(m.content, with_tool_call=True)
                    for tc in tcs:
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        result = machine.call(tc.function.name, args)
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    continue  # keep chaining within this host turn
                machine.host_said(m.content or "")
                break
            turns += 1
            if machine.done:
                break
            # PLAYER TURN — scripted guess / filler / post-game message.
            messages.append({"role": "user", "content": machine.player_reply()})
            turns += 1

        return in_tok, out_tok, model_calls

    # --- Anthropic: native `tool_use` ----------------------------------------

    def _run_anthropic(self, model_id, config, task, machine, funcs):
        import anthropic

        client = anthropic.Anthropic(api_key=config["api_key"])
        api_model = config.get("api_model", model_id)
        max_tokens = config.get("max_tokens", 1000)
        system = host_system_prompt(task)
        tools = _anthropic_tools(funcs)

        messages = [{"role": "user", "content": task.opening_message}]
        in_tok = out_tok = model_calls = 0
        cap = len(task.rounds) * MESSAGES_PER_ROUND + MESSAGE_SLACK

        turns = 0
        while not machine.done and turns < cap:
            for _ in range(MAX_TOOL_ITERATIONS):
                resp = client.messages.create(
                    model=api_model, system=system, max_tokens=max_tokens,
                    tools=tools, messages=messages)
                model_calls += 1
                in_tok += resp.usage.input_tokens
                out_tok += resp.usage.output_tokens

                blocks, tool_uses, texts = [], [], []
                for b in resp.content:
                    if b.type == "text":
                        blocks.append({"type": "text", "text": b.text})
                        if b.text.strip():
                            texts.append(b.text.strip())
                    elif b.type == "tool_use":
                        blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                        tool_uses.append(b)
                messages.append({"role": "assistant", "content": blocks})
                text = " ".join(texts)

                if tool_uses:
                    if text:
                        machine.host_said(text, with_tool_call=True)
                    results = []
                    for tu in tool_uses:
                        result = machine.call(tu.name, tu.input if isinstance(tu.input, dict) else {})
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": result})
                    messages.append({"role": "user", "content": results})
                    continue
                machine.host_said(text)
                break
            turns += 1
            if machine.done:
                break
            messages.append({"role": "user", "content": machine.player_reply()})
            turns += 1

        return in_tok, out_tok, model_calls
