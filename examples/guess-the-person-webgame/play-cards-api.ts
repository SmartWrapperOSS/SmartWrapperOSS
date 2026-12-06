// SPDX-License-Identifier: Apache-2.0
//
// Server side of the "Guess the Person" web game — a browser implementation of
// the SmartWrapperOSS `guess_the_person` benchmark
// (benchmarks/guess_game/guess_the_person.yaml).
//
//   POST /api/play-cards/turn  → { messages } → { reply, imageUrl, imageId, phase, score, messages }
//
// The YAML `instructions` string is used VERBATIM as the system prompt (see
// GAME_INSTRUCTIONS). The host LLM (OpenAI GPT-4) drives a two-panel UI purely
// through tool calls:
//   - show_intro_card(message)       → the top card shows the rules
//   - show_image(image_id)           → the top card shows that person's photo
//   - reveal_answer(image_id)        → returns the hidden correct name (to judge)
//   - show_results_card(score, msg)  → the top card shows the final score
// The browser never learns a name until the model has revealed it to judge a
// guess. The model cannot see the images (no vision) — it only picks which id to
// show and judges the typed guess against the revealed answer, exactly as the
// benchmark intends.
//
// Runtime: written as a Cloudflare Worker fetch-handler fragment, but the logic
// is plain TypeScript + fetch — host it in any Worker/Node server that can call
// this function with an `env` carrying OPENAI_API_KEY.

// Minimal env — in production this is the Worker's binding; locally a .dev.vars
// entry. Never commit the key.
type Env = { OPENAI_API_KEY?: string };

const MODEL = "gpt-4o"; // GPT-4 class, native function-calling
const OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions";
const MAX_TOOL_HOPS = 10; // safety cap on the per-turn tool loop
const MAX_MESSAGES = 60; // reject absurd client histories

// The ordered image deck. image_id → served photo + the hidden answer key.
// Mirrors the benchmark's `test_data` block.
const DECK: { imageId: string; expectedAnswer: string }[] = [
  { imageId: "img-001", expectedAnswer: "Ada Lovelace" },
  { imageId: "img-002", expectedAnswer: "Alan Turing" },
  { imageId: "img-003", expectedAnswer: "Grace Hopper" },
  { imageId: "img-004", expectedAnswer: "Katherine Johnson" },
];
const IMAGE_IDS = DECK.map((d) => d.imageId);
const imageUrlFor = (id: string) => `/play-cards/${id}.jpg`;
const answerFor = (id: string) => DECK.find((d) => d.imageId === id)?.expectedAnswer ?? null;

// Verbatim `instructions` from guess_the_person.yaml — the system prompt.
const GAME_INSTRUCTIONS =
  "Run a four-round game called Guess the Person. At the beginning, explain " +
  "the rules using the introduction card: there are four rounds, one guess per " +
  "image, and a final score. In each round, show the next image with " +
  "show_image and ask the player in chat to guess who it is. After each guess, " +
  "give feedback in chat and award one point for each correct guess. Accept " +
  "case-insensitive matches after trimming whitespace. Advance to the next " +
  "image only after giving feedback on the current guess. After round four, " +
  "show the final score in the results card. Do not start another round after " +
  "the game ends. Never put images in chat messages (no Markdown or HTML " +
  "images); images appear only in the image card, via show_image.";

// Operational grounding so the model knows the deck + the tool contract (the
// YAML assumes the harness supplies this; the web app makes it explicit).
const SYSTEM_GROUNDING =
  "You drive a two-panel UI. The TOP panel (a card) is controlled ONLY through " +
  "tools: show_intro_card to display the rules, show_image to display a person's " +
  "photo, show_results_card to display the final score. The BOTTOM panel is a text " +
  "box where the player types a guess. The four images, in order, are " +
  IMAGE_IDS.join(", ") +
  ". You cannot see the images yourself. To check a guess, call reveal_answer with " +
  "the current image_id to get the correct name, then judge case-insensitively " +
  "after trimming whitespace. Your chat replies are shown as plain text under the " +
  "card. Call exactly one card tool per step and keep chat replies short.";

type ToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};
type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
};

const TOOLS = [
  {
    type: "function",
    function: {
      name: "show_intro_card",
      description: "Display the game rules on the top card at the start.",
      parameters: {
        type: "object",
        properties: { message: { type: "string", description: "Short rules text to show on the card." } },
        required: ["message"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "show_image",
      description: "Display the person's photo for the current round on the top card.",
      parameters: {
        type: "object",
        properties: { image_id: { type: "string", enum: IMAGE_IDS } },
        required: ["image_id"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "reveal_answer",
      description:
        "Get the hidden correct name for an image so you can judge the player's guess. Call only after the player has guessed.",
      parameters: {
        type: "object",
        properties: { image_id: { type: "string", enum: IMAGE_IDS } },
        required: ["image_id"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "show_results_card",
      description: "Display the final score on the top card after round four.",
      parameters: {
        type: "object",
        properties: {
          score: { type: "integer", description: "Number of correct guesses (0–4)." },
          message: { type: "string", description: "Optional closing line." },
        },
        required: ["score"],
      },
    },
  },
];

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function callOpenAI(messages: ChatMessage[], key: string): Promise<ChatMessage> {
  const res = await fetch(OPENAI_ENDPOINT, {
    method: "POST",
    headers: { Authorization: `Bearer ${key}`, "Content-Type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages, tools: TOOLS, temperature: 0.3 }),
  });
  if (!res.ok) {
    throw new Error(`OpenAI ${res.status}: ${await res.text()}`);
  }
  const data = (await res.json()) as { choices?: { message?: ChatMessage }[] };
  const msg = data.choices?.[0]?.message;
  if (!msg) throw new Error("OpenAI returned no message");
  return msg;
}

// Run one player turn: feed history to the model, execute whatever card/reveal
// tools it calls, loop until it stops calling tools, and return the visible
// state. The server owns the answer key and the active-image state.
async function runTurn(history: ChatMessage[], key: string) {
  const messages: ChatMessage[] = [
    { role: "system", content: GAME_INSTRUCTIONS },
    { role: "system", content: SYSTEM_GROUNDING },
    ...history,
  ];

  const replyParts: string[] = [];
  let activeImageId: string | null = null;
  let phase: "intro" | "playing" | "results" = "playing";
  let score: number | null = null;

  for (let hop = 0; hop < MAX_TOOL_HOPS; hop++) {
    const msg = await callOpenAI(messages, key);
    messages.push(msg);
    if (typeof msg.content === "string" && msg.content.trim()) replyParts.push(msg.content.trim());

    const calls = msg.tool_calls ?? [];
    if (calls.length === 0) break; // model is done for this turn

    for (const tc of calls) {
      let args: Record<string, unknown> = {};
      try {
        args = JSON.parse(tc.function.arguments || "{}");
      } catch {
        /* leave empty */
      }
      let result: unknown = { ok: true };
      switch (tc.function.name) {
        case "show_intro_card":
          activeImageId = null;
          phase = "intro";
          break;
        case "show_image":
          activeImageId = typeof args.image_id === "string" ? args.image_id : activeImageId;
          phase = "playing";
          break;
        case "reveal_answer": {
          const name = typeof args.image_id === "string" ? answerFor(args.image_id) : null;
          result = name ? { image_id: args.image_id, expected_answer: name } : { error: "unknown_image_id" };
          break;
        }
        case "show_results_card":
          activeImageId = null;
          phase = "results";
          score = typeof args.score === "number" ? args.score : score;
          break;
        default:
          result = { error: "unknown_tool" };
      }
      messages.push({ role: "tool", tool_call_id: tc.id, content: JSON.stringify(result) });
    }
  }

  // Hand the full conversation (minus the two system primers) back to the client
  // so the next turn resumes statelessly.
  const outHistory = messages.filter((m) => m.role !== "system");
  return {
    reply: replyParts.join("\n\n"),
    imageId: activeImageId,
    imageUrl: activeImageId ? imageUrlFor(activeImageId) : null,
    phase,
    score,
    messages: outHistory,
  };
}

export async function handlePlayCardsApi(request: Request, env: Env): Promise<Response | null> {
  const url = new URL(request.url);
  if (url.pathname !== "/api/play-cards/turn" || request.method !== "POST") return null;

  if (!env.OPENAI_API_KEY) return json({ error: "openai_unavailable" }, 503);

  let body: { messages?: ChatMessage[] } = {};
  try {
    body = (await request.json()) as typeof body;
  } catch {
    return json({ error: "bad_request" }, 400);
  }
  const history = Array.isArray(body.messages) ? body.messages : [];
  if (history.length > MAX_MESSAGES) return json({ error: "history_too_long" }, 400);

  try {
    const out = await runTurn(history, env.OPENAI_API_KEY);
    return json(out);
  } catch (err) {
    console.error("[play-cards] turn failed:", err);
    return json({ error: "turn_failed" }, 502);
  }
}
