"use client";

import React, { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowUpRight,
  Ban,
  HelpCircle,
  Loader2,
  Send,
  Sparkles,
} from "lucide-react";
import { DEMO_TRACES } from "@/data/demoTraces";
import { SEED_PERSONAS } from "@/data/seedPersonas";
import { useAppSession } from "@/components/AppShell";
import { ItineraryView } from "@/components/ItineraryView";
import { TraceReplayPanel } from "@/components/TraceReplayPanel";
import { matchDemoPreset, streamChatLive } from "@/lib/api";
import { AgentResult, TraceStep, formatMoney } from "@/types/tastetrip";

interface PlannerWorkspaceProps {
  initialTraceId?: string | null;
}

export function PlannerWorkspace({ initialTraceId }: PlannerWorkspaceProps) {
  const { mode, userId, setUserId, backendHealthy } = useAppSession();
  const [prompt, setPrompt] = useState<string>(DEMO_TRACES[0].prompt);
  const [activeResult, setActiveResult] = useState<AgentResult | null>(DEMO_TRACES[0].result);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [liveSteps, setLiveSteps] = useState<TraceStep[]>([]);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [highlightedRef, setHighlightedRef] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const persona = SEED_PERSONAS.find((p) => p.key === userId) || SEED_PERSONAS[0];

  useEffect(() => {
    if (!initialTraceId) return;
    const found = DEMO_TRACES.find((t) => t.id === initialTraceId);
    if (found) {
      setUserId(found.personaKey);
      setPrompt(found.prompt);
      setActiveResult(found.result);
      setLiveError(null);
      setHighlightedRef(null);
    }
  }, [initialTraceId, setUserId]);

  const handleSelectPreset = (presetId: string) => {
    const found = DEMO_TRACES.find((t) => t.id === presetId);
    if (!found) return;
    abortRef.current?.abort();
    setIsStreaming(false);
    setLiveSteps([]);
    setLiveError(null);
    setHighlightedRef(null);
    setUserId(found.personaKey);
    setPrompt(found.prompt);
    setActiveResult(found.result);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = prompt.trim();
    if (!cleaned) return;

    setLiveError(null);
    setHighlightedRef(null);

    if (mode === "demo") {
      const matched = matchDemoPreset(cleaned, userId);
      setActiveResult({
        ...matched.result,
        trace: {
          ...matched.result.trace,
          run_id: `${matched.result.trace.run_id}_${Date.now().toString(36).slice(-4)}`,
          prompt: cleaned,
        },
      });
      return;
    }

    // Live Mode via FastAPI SSE
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setIsStreaming(true);
    setLiveSteps([]);
    setActiveResult(null);

    try {
      await streamChatLive(
        cleaned,
        userId,
        {
          onStep: (step) => {
            setLiveSteps((prev) => [...prev, step as unknown as TraceStep]);
          },
          onFinal: (result) => {
            setActiveResult(result);
            setIsStreaming(false);
          },
          onError: (err) => {
            setLiveError(err);
            setIsStreaming(false);
          },
        },
        ctrl.signal
      );
      setIsStreaming(false);
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      const message =
        err instanceof Error ? err.message : "Could not reach local FastAPI server.";
      setLiveError(
        `${message} Switch to Demo Mode in the top bar or start the FastAPI server on localhost:8000.`
      );
      setIsStreaming(false);
    }
  };

  return (
    <section
      id="planner-workspace"
      className="px-5 py-8 sm:px-8 sm:py-10"
      aria-label="Trip Planner Workspace"
    >
      {/* Workspace Header + Preset Chips */}
      <div className="flex flex-col gap-4 border-b border-milk-choc/70 pb-6 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-dune">
            WORKSPACE / {mode === "demo" ? "DEMO REPLAY ENGINE" : "LIVE LOCAL AGENT"}
          </p>
          <h2 className="mt-1 font-display text-4xl font-bold uppercase tracking-wide text-sand-light sm:text-5xl">
            PLAN WITH PERSONAL MEMORY
          </h2>
        </div>

        {/* Persona Constraint Strip */}
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-dune">
          <span className="rounded-full border border-milk-choc bg-cocoa/80 px-3 py-1 text-sand-light">
            {persona.profile.display_name} · {persona.profile.home_city}
          </span>
          <span className="rounded-full border border-milk-choc bg-cocoa/80 px-3 py-1">
            {formatMoney(persona.profile.daily_budget, persona.profile.currency)}/day
          </span>
          <span className="rounded-full border border-milk-choc bg-cocoa/80 px-3 py-1">
            {persona.profile.luggage_style}
          </span>
          {persona.profile.dietary_restrictions.map((d) => (
            <span
              key={d}
              className="rounded-full border border-verified/40 bg-verified/15 px-3 py-1 text-verified"
            >
              {d}
            </span>
          ))}
        </div>
      </div>

      {/* Live mode connection notice */}
      {mode === "live" && backendHealthy === false && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-unverified/40 bg-unverified/10 px-4 py-2.5 text-xs text-sand">
          <span className="inline-flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-unverified" />
            Local FastAPI backend is not reachable on localhost:8000. Live runs require the local
            API + Ollama, or switch to Demo mode for instant trace replay.
          </span>
        </div>
      )}

      {/* 6 Curated Demo Scenario Pills */}
      <div className="mt-5">
        <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-dune">
          CURATED SCENARIOS / ONE-CLICK TRACE REPLAY
        </p>
        <div className="mt-2.5 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {DEMO_TRACES.map((preset) => {
            const isSelected = activeResult?.trace.run_id.startsWith(preset.result.trace.run_id);
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => handleSelectPreset(preset.id)}
                className={`rounded-2xl border p-3.5 text-left transition-all ${
                  isSelected
                    ? "border-caramel bg-cocoa shadow-caramel-glow"
                    : "border-sand/10 bg-cocoa/55 hover:border-caramel/50 hover:bg-cocoa/80"
                }`}
              >
                <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-caramel">
                  {preset.badge}
                </p>
                <p className="mt-1 text-sm font-semibold text-sand-light">{preset.title}</p>
                <p className="mt-0.5 text-xs text-dune">{preset.subtitle}</p>
              </button>
            );
          })}
        </div>
      </div>

      {/* Prompt Composer */}
      <form onSubmit={handleSubmit} className="mt-6">
        <div className="cocoa-panel p-3 sm:p-4">
          <label htmlFor="trip-prompt-input" className="sr-only">
            Describe your trip
          </label>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <textarea
              id="trip-prompt-input"
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="e.g. Plan a 4-day winter trip from Delhi under ₹18,000, similar to my Udaipur trip vibe."
              className="w-full resize-none rounded-xl border border-milk-choc bg-chocolate/90 px-4 py-3 text-sm text-sand-light placeholder:text-dune/60 focus:border-caramel focus:outline-none"
            />
            <button
              type="submit"
              disabled={isStreaming}
              className="cta-caramel-pill inline-flex shrink-0 items-center justify-center gap-2 rounded-full px-6 py-3 text-sm font-bold tracking-wide disabled:opacity-60"
            >
              {isStreaming ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Planning…</span>
                </>
              ) : (
                <>
                  <span>{mode === "demo" ? "Replay Plan" : "Run Agent"}</span>
                  <ArrowUpRight className="h-4 w-4" />
                </>
              )}
            </button>
          </div>
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 px-1 font-mono text-[11px] text-dune">
            <span>
              {mode === "demo"
                ? "Demo mode matches your query to pre-recorded verified traces (0 LLM cost)."
                : "Live mode streams LangGraph steps over SSE from your local backend."}
            </span>
            <span className="inline-flex items-center gap-1 text-caramel">
              <Sparkles className="h-3 w-3" />
              max_steps = 6
            </span>
          </div>
        </div>
      </form>

      {liveError && (
        <div className="mt-4 rounded-2xl border border-violation/60 bg-violation/15 p-4 text-sm text-sand-light">
          {liveError}
        </div>
      )}

      {/* Split Workspace: Result Left (7 cols) + Trace Inspector Right (5 cols) */}
      <div className="mt-7 grid gap-6 lg:grid-cols-12 lg:items-start">
        <div className="space-y-5 lg:col-span-7">
          {activeResult?.status === "needs_clarification" && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="cocoa-panel border-unverified/45 p-6"
            >
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-unverified">
                <HelpCircle className="h-4 w-4" />
                <span>PRECHECK / CLARIFICATION NEEDED</span>
              </div>
              <h3 className="mt-2 font-display text-3xl font-bold uppercase text-sand-light">
                One quick detail before planning
              </h3>
              <p className="mt-3 text-base text-sand">
                {activeResult.clarifying_question}
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setPrompt("Plan a 4-day winter trip to Jaipur from Delhi under ₹18,000")
                  }
                  className="inline-flex items-center gap-1.5 rounded-full border border-caramel/50 bg-chocolate px-4 py-1.5 text-xs font-medium text-sand-light hover:bg-milk-choc/50"
                >
                  <Send className="h-3.5 w-3.5 text-caramel" />
                  Fill: &ldquo;4 days in winter from Delhi under ₹18,000&rdquo;
                </button>
              </div>
            </motion.div>
          )}

          {activeResult?.status === "refused" && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="cocoa-panel border-violation/50 p-6"
            >
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-violation">
                <Ban className="h-4 w-4" />
                <span>SAFETY / REQUEST REFUSED HONESTLY</span>
              </div>
              <h3 className="mt-2 font-display text-3xl font-bold uppercase text-sand-light">
                Cannot build a realistic plan under these constraints
              </h3>
              <p className="mt-3 text-base leading-relaxed text-sand">
                {activeResult.refusal_reason}
              </p>
              <p className="mt-3 font-mono text-xs text-dune">
                TasteTrip refuses rather than inventing fake ₹200 flights or ungrounded costs.
              </p>
            </motion.div>
          )}

          {activeResult?.status === "ok" && activeResult.itinerary && (
            <ItineraryView
              itinerary={activeResult.itinerary}
              verification={activeResult.verification}
              onSelectRef={(ref) => setHighlightedRef(ref)}
            />
          )}

          {isStreaming && !activeResult && (
            <div className="cocoa-panel p-8 text-center">
              <Loader2 className="mx-auto h-7 w-7 animate-spin text-caramel" />
              <p className="mt-3 font-mono text-xs uppercase tracking-widest text-dune">
                EXECUTING LANGGRAPH STEPS · WATCH TRACE PANEL →
              </p>
            </div>
          )}
        </div>

        <div className="lg:sticky lg:top-6 lg:col-span-5">
          <TraceReplayPanel
            trace={activeResult?.trace || null}
            isStreaming={isStreaming}
            liveSteps={liveSteps}
            highlightedRef={highlightedRef}
            onClearHighlight={() => setHighlightedRef(null)}
            isDemoMode={mode === "demo"}
          />
        </div>
      </div>
    </section>
  );
}
