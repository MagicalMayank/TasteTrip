import React from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Database,
  FileCheck2,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import { DEMO_TRACES } from "@/data/demoTraces";

const PIPELINE_STEPS = [
  {
    code: "STEP 01 / PRECHECK",
    title: "Deterministic Request Check",
    detail:
      "Extracts duration, origin, budget cap, and season before touching an LLM. If duration or origin is missing, asks one focused clarifying question at zero token cost.",
    icon: CheckCircle2,
  },
  {
    code: "STEP 02 / RAG",
    title: "Filtered + Recency-Weighted Memory",
    detail:
      "SQLite holds structured constraints and full memories; ChromaDB indexes overview & per-day chunks with all-MiniLM-L6-v2. Metadata filters run first, then score = similarity × ((1 − w) + w × recency) with a 365-day half-life.",
    icon: Database,
  },
  {
    code: "STEP 03 / PLANNER",
    title: "Bounded LangGraph Tool Loop (max 6)",
    detail:
      "Qwen 2.5 7B (or any configured adapter) chooses validated Pydantic tools step-by-step: memory search, Open-Meteo weather, Nominatim+OSRM distance, DuckDuckGo web search, or deterministic budget math.",
    icon: Cpu,
  },
  {
    code: "STEP 04 / TOOLS",
    title: "Authoritative Arithmetic & Sanitized Web",
    detail:
      "The LLM never performs final budget totals—calculate_trip_budget computes transport, stay, food, activities, and buffer deterministically. Web snippets are tagged untrusted and stripped of prompt injections.",
    icon: Wrench,
  },
  {
    code: "STEP 05 / VERIFY",
    title: "Grounded Citations & Disclosure",
    detail:
      "Unknown memory: or tool:T# citations are dropped and disclosed. Claims without tool/memory backing are flagged with an amber unverified badge rather than presented as verified facts.",
    icon: FileCheck2,
  },
];

const LIMITATIONS = [
  {
    title: "No live booking, seat maps, or real-time fares",
    detail:
      "TasteTrip estimates train/flight/hotel costs from historical notes and user budget parameters; it does not query airline GDS or hotel reservation APIs.",
  },
  {
    title: "14-day weather forecast horizon",
    detail:
      "Open-Meteo live forecasts cover up to 14 days ahead. Far-future trips transparently fall back to historical monthly climate averages.",
  },
  {
    title: "Road routing via OSRM & great-circle fallback",
    detail:
      "Distance/travel time estimates road corridors (OSRM); mountain weather delays, ferry schedules, and rail waitlists are not dynamically checked.",
  },
  {
    title: "Local 7B model strictness vs. demo replay",
    detail:
      "Small 7B local models (Qwen 2.5 7B) require schema-constrained JSON + 1 automatic repair pass. Vercel deployments run in zero-cost Demo Replay mode unless pointed at a local FastAPI + Ollama host.",
  },
];

export default function HowItWorksPage() {
  return (
    <div className="space-y-8 px-5 py-8 sm:px-8 sm:py-10">
      {/* Dark Chocolate Intro */}
      <section className="border-b border-milk-choc/70 pb-6">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-dune">
          ARCHITECTURE &amp; TRANSPARENCY
        </p>
        <h1 className="mt-1 font-display text-5xl font-bold uppercase tracking-wide text-sand-light sm:text-6xl">
          HOW TASTETRIP WORKS
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-sand/85">
          Every itinerary combines structured traveler rules (SQLite), semantic personal memory
          (ChromaDB), and a bounded 6-step LangGraph tool loop where numbers and weather come from
          real tools—never model guesswork.
        </p>
      </section>

      {/* Signature Light Mode Section (--sand-light background, --chocolate text) */}
      <section
        className="light-sand-section p-6 sm:p-8"
        aria-label="Agent pipeline and system limitations"
      >
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-milk-choc/25 pb-5">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-milk-choc">
              PIPELINE / 5 STAGES
            </p>
            <h2 className="mt-1 font-display text-4xl font-bold uppercase tracking-wide text-chocolate">
              FROM MEMORY TO VERIFIED PLAN
            </h2>
          </div>
          <Link
            href="/"
            className="cta-caramel-pill inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-xs font-bold uppercase tracking-wider"
          >
            <span>Open Planner</span>
            <ArrowUpRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="mt-6 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {PIPELINE_STEPS.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.code}
                className="rounded-2xl border border-milk-choc/25 bg-white/55 p-5 shadow-sm"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-terracotta">
                    {step.code}
                  </span>
                  <Icon className="h-4 w-4 text-milk-choc" />
                </div>
                <h3 className="mt-2 text-lg font-bold text-chocolate">{step.title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-milk-choc">{step.detail}</p>
              </div>
            );
          })}
        </div>

        {/* Limitations block inside Light Sand Section */}
        <div className="mt-10 border-t border-milk-choc/25 pt-7">
          <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-[0.2em] text-terracotta">
            <AlertTriangle className="h-4 w-4" />
            <span>KNOWN LIMITATIONS &amp; HONEST BOUNDARIES</span>
          </div>
          <h2 className="mt-1 font-display text-3xl font-bold uppercase tracking-wide text-chocolate">
            WHAT TASTETRIP DOES NOT PRETEND TO KNOW
          </h2>
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            {LIMITATIONS.map((lim) => (
              <div
                key={lim.title}
                className="rounded-2xl border border-milk-choc/20 bg-sand/45 p-4"
              >
                <h3 className="text-sm font-bold text-chocolate">{lim.title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-milk-choc">{lim.detail}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 6 Demo Traces Showcase */}
      <section className="space-y-4">
        <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-dune">
          <ShieldAlert className="h-4 w-4 text-caramel" />
          <span>TRACE ARCHIVE / 6 DEMO SCENARIOS</span>
        </div>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {DEMO_TRACES.map((t) => (
            <div key={t.id} className="cocoa-panel cocoa-panel-hover flex flex-col justify-between p-5">
              <div>
                <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-caramel">
                  {t.badge}
                </p>
                <h3 className="mt-1.5 text-lg font-semibold text-sand-light">{t.title}</h3>
                <p className="mt-1 text-xs text-dune">{t.subtitle}</p>
                <ul className="mt-3 space-y-1 text-xs text-sand/85">
                  {t.highlights.map((h) => (
                    <li key={h} className="flex items-center gap-1.5">
                      <span className="h-1.5 w-1.5 rounded-full bg-caramel" />
                      <span>{h}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <Link
                href={`/?trace=${t.id}#planner-workspace`}
                className="mt-4 inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-caramel hover:text-sand-light"
              >
                <span>Replay trace</span>
                <ArrowUpRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
