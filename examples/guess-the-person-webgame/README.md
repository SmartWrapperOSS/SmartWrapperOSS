# Guess the Person — web game

A small **browser implementation** of the
[`guess_the_person`](../../benchmarks/guess_game/guess_the_person.yaml) benchmark.
Where the benchmark harness drives the game with a *scripted* player to score
agents, this is the same game played by a *real person* in a browser, with an
LLM host (OpenAI GPT-4) running it.

It's here as a reference: a concrete, runnable example of the exact pattern the
benchmark tests — **an agent keeping a small, stateful UI in sync purely through
tool calls, with the answer hidden until it's revealed to judge a guess.**

## How it maps to the benchmark

| Benchmark (`guess_the_person.yaml`) | This web game |
|---|---|
| `instructions` string | used **verbatim** as the host system prompt |
| `show_image` / `reveal_answer` tools | real OpenAI function-calling tools |
| intro card → image → guess → feedback ×4 → results card | the same flow, driven by the model |
| answer key hidden until `reveal_answer` | the server owns the key; the browser never sees a name until the model reveals it to judge |
| mock `fixtures/<id>.png` | real public-domain portraits (`img-001..004.jpg`) |

The host **cannot see the images** (no vision) — exactly like the benchmark, it
only chooses which `image_id` to show and judges the typed guess against the name
`reveal_answer` returns.

## The two panels

```
┌─────────────────────────────┐
│  TOP CARD                    │   ← a photo, OR a message
│  (image / intro / feedback / │     the LLM sets this via tools only
│   final score)               │
├─────────────────────────────┤
│  [ type your guess… ] [Send] │   ← free text box → goes to the LLM
└─────────────────────────────┘
```

## Files

- `play-cards-api.ts` — the server. One endpoint, `POST /api/play-cards/turn`:
  feeds the running conversation to GPT-4 with the four card tools, runs whatever
  tools it calls (the answer key + active-image state live here), loops until the
  model stops calling tools, and returns `{ reply, imageUrl, phase, score,
  messages }`. Stateless — the client re-posts the history each turn.
- `PlayCards.tsx` — the React client. Holds the conversation, renders the card +
  reply, sends the player's text. ~160 lines, no app-specific imports.
- `img-001..004.jpg` — the four portraits (Ada Lovelace, Alan Turing, Grace
  Hopper, Katherine Johnson), served at `/play-cards/<id>.jpg`.

## Running it

The server fragment is written as a Cloudflare Worker fetch-handler, but the
logic is plain TypeScript + `fetch` — host `handlePlayCardsApi` in any
Worker/Node server, serve the four images at `/play-cards/<id>.jpg`, and render
`<PlayCards />` in a Vite/React app that proxies `/api/*` to the server.

The host needs an `OPENAI_API_KEY` in its environment (never committed). With no
key the endpoint returns `503 openai_unavailable`.

## Example turn (what GPT-4 actually does)

```
Turn 1 (opening)   → show_intro_card(rules) → "Round 1!" → show_image(img-001) → "Who is this?"
Turn 2 (correct)   → reveal_answer(img-001) → "✅ Correct! +1" → show_image(img-002)
Turn 3 (wrong)     → reveal_answer(img-002) → "❌ It was Alan Turing" → show_image(img-003)
...
After round 4      → show_results_card(score) → stops; won't start a new round
```
