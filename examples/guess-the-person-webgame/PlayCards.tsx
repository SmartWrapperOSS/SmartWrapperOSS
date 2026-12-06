// SPDX-License-Identifier: Apache-2.0
//
// "Guess the Person" — browser client for the web game that implements the
// SmartWrapperOSS `guess_the_person` benchmark.
//
// Two panels only:
//   - TOP card: shows the current person's photo, or a message (intro / feedback /
//     final score). The LLM decides what the card shows, purely via tool calls.
//   - BOTTOM: a free text box + submit. The player types a guess; it goes to the LLM.
//
// The client is a thin shell: it holds the running conversation and re-posts it each
// turn to /api/play-cards/turn (see play-cards-api.ts), then renders whatever card +
// reply the server returns. All game logic (flow, scoring, answer key) lives in the
// model + the server handler.
//
// Styling uses Tailwind utility classes with a few app-specific brand tokens
// (bg-brand-paper, text-brand-ink, border-brand-line, bg-brand-primary). Swap those
// for your own palette, or map them in your Tailwind theme.

import { useEffect, useRef, useState } from "react";

type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: unknown[];
  tool_call_id?: string;
};
type TurnResponse = {
  reply: string;
  imageId: string | null;
  imageUrl: string | null;
  phase: "intro" | "playing" | "results";
  score: number | null;
  messages: ChatMessage[];
  error?: string;
};

const OPENING_MESSAGE = "Hi! I'd like to play."; // benchmark `opening_message`

export function PlayCards() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [reply, setReply] = useState("");
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [phase, setPhase] = useState<TurnResponse["phase"]>("intro");
  const [score, setScore] = useState<number | null>(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const started = useRef(false);

  async function sendTurn(userText?: string) {
    if (loading) return;
    setLoading(true);
    setError("");
    const nextHistory: ChatMessage[] = userText
      ? [...messages, { role: "user", content: userText }]
      : messages;
    try {
      const res = await fetch("/api/play-cards/turn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: nextHistory }),
      });
      const data = (await res.json()) as TurnResponse;
      if (data.error) {
        setError(
          data.error === "openai_unavailable"
            ? "OpenAI key not configured on the server."
            : "The game host hit a snag. Try again.",
        );
        return;
      }
      setMessages(data.messages);
      setReply(data.reply);
      setImageUrl(data.imageUrl);
      setPhase(data.phase);
      setScore(data.score);
    } catch {
      setError("Couldn't reach the game host. Is the app server running?");
    } finally {
      setLoading(false);
    }
  }

  // Auto-start: open with the player's greeting so the intro card appears.
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void sendTurn(OPENING_MESSAGE);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function submit() {
    const text = input.trim();
    if (!text) {
      setError("Type your guess first.");
      return;
    }
    setInput("");
    void sendTurn(text);
  }

  const showScore = phase === "results" && typeof score === "number";

  return (
    <div className="min-h-screen bg-brand-paper text-brand-ink flex flex-col items-center px-4 py-8">
      <div className="w-full max-w-md flex flex-col gap-5">
        <h1 className="text-2xl font-semibold">Guess the Person</h1>

        {error && <p className="text-sm text-red-600">{error}</p>}

        {/* TOP: the card — a photo, or a message */}
        <div className="flex min-h-[18rem] flex-col gap-4 rounded-2xl border border-brand-line bg-white p-5">
          {imageUrl && (
            <div className="flex h-64 items-center justify-center overflow-hidden rounded-lg bg-brand-paper">
              <img src={imageUrl} alt="Who is this?" className="max-h-full max-w-full object-contain" />
            </div>
          )}

          {showScore && (
            <div className="text-center">
              <div className="text-5xl font-bold">{score} / 4</div>
              <div className="mt-1 text-brand-ink/60">correct</div>
            </div>
          )}

          {reply ? (
            <p className="whitespace-pre-wrap text-lg leading-snug">{reply}</p>
          ) : (
            loading && !imageUrl && <p className="text-brand-ink/50">Setting up the game…</p>
          )}
        </div>

        {/* BOTTOM: free text box + submit */}
        <div className="flex items-center gap-2 rounded-2xl border border-brand-line bg-white px-3 py-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                submit();
              }
            }}
            placeholder="Type your answer…"
            className="flex-1 bg-transparent px-1 text-base outline-none placeholder:text-brand-ink/40"
          />
          <button
            type="button"
            onClick={submit}
            aria-label="Submit answer"
            className="flex h-10 items-center justify-center rounded-full bg-brand-primary px-5 font-semibold text-white hover:opacity-90"
          >
            {loading ? <span className="text-sm">…</span> : "Send"}
          </button>
        </div>
      </div>
    </div>
  );
}
