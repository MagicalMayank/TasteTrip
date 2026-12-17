import React from "react";
import Link from "next/link";
import { ArrowUpRight, HelpCircle } from "lucide-react";

const FAQS = [
  {
    q: "How does TasteTrip remember my travel style without repeating past trips?",
    a: "Hard constraints (home city, daily budget, carry-on weight, dietary rules, and dislike chips) live in structured SQLite. Past itineraries, saved cafes, packing lists, budget notes, and post-trip reflections live in ChromaDB and are retrieved with metadata filters plus a 365-day recency boost—so a 2025 reflection overrides an older 2023 habit.",
  },
  {
    q: "Why does TasteTrip use a deterministic budget tool instead of letting the LLM add costs?",
    a: "Small local language models frequently mis-sum multi-day expenses or quietly invent numbers to fit a budget cap. TasteTrip forces all totals through calculate_trip_budget and overwrites draft arithmetic with the tool's output.",
  },
  {
    q: "What is the difference between Demo mode and Local mode?",
    a: "Demo mode runs completely in the browser with 6 pre-recorded verified traces and localStorage-backed Memory & Profile editing—ideal for Vercel preview without GPU/Ollama hosting. Local mode connects via SSE (/chat) and REST (/profile, /memories, /export, /delete-all) to your local FastAPI + Ollama backend.",
  },
  {
    q: "How does TasteTrip handle prompt injection from web search results?",
    a: "DuckDuckGo snippets pass through a sanitizer before reaching the planner or drafter. Results are marked untrusted, suspicious instruction strings (e.g. 'ignore previous instructions') are stripped and logged in injection_flags, and the system prompt explicitly treats tool text as data only.",
  },
  {
    q: "Can I pause, export, or delete my memories?",
    a: "Yes. On the Memory page, every card has a 'Use in planning' toggle that immediately disables retrieval without deleting the note. Under Profile & Data you can export your full JSON vault or wipe all data for a user.",
  },
];

export default function FaqPage() {
  return (
    <div className="px-5 py-8 sm:px-8 sm:py-10">
      <div className="flex flex-col gap-4 border-b border-milk-choc/70 pb-6 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-dune">
            TRUST, SAFETY &amp; OPERATION
          </p>
          <h1 className="mt-1 font-display text-5xl font-bold uppercase tracking-wide text-sand-light">
            FREQUENTLY ASKED QUESTIONS
          </h1>
        </div>
        <Link
          href="/how-it-works"
          className="inline-flex items-center gap-1.5 rounded-full border border-milk-choc bg-cocoa px-4 py-2 font-mono text-xs uppercase tracking-wider text-sand hover:border-caramel"
        >
          <span>See Architecture</span>
          <ArrowUpRight className="h-3.5 w-3.5 text-caramel" />
        </Link>
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-2">
        {FAQS.map((item) => (
          <article key={item.q} className="cocoa-panel cocoa-panel-hover p-6">
            <div className="flex items-start gap-2.5">
              <HelpCircle className="mt-0.5 h-4 w-4 shrink-0 text-caramel" />
              <div>
                <h2 className="text-base font-semibold text-sand-light">{item.q}</h2>
                <p className="mt-2 text-sm leading-relaxed text-sand/85">{item.a}</p>
              </div>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
