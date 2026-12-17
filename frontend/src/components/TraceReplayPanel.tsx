"use client";

import React, { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import { MEMORY_TYPE_LABELS, Trace, TraceStep } from "@/types/tastetrip";

interface TraceReplayPanelProps {
  trace: Trace | null;
  isStreaming: boolean;
  liveSteps: TraceStep[];
  highlightedRef: string | null;
  onClearHighlight?: () => void;
  isDemoMode: boolean;
}

type SpeedOption = 0.5 | 1 | 2 | 99;

export function TraceReplayPanel({
  trace,
  isStreaming,
  liveSteps,
  highlightedRef,
  onClearHighlight,
  isDemoMode,
}: TraceReplayPanelProps) {
  const [activeTab, setActiveTab] = useState<"steps" | "memories" | "tools">("steps");
  const [expandedStep, setExpandedStep] = useState<number | null>(null);

  // Demo replay engine state
  const allSteps = isStreaming ? liveSteps : trace?.steps || [];
  const [visibleCount, setVisibleCount] = useState<number>(allSteps.length);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<SpeedOption>(1);

  // Auto-switch tab when user clicks a citation chip (memory:... or tool:T#)
  useEffect(() => {
    if (!highlightedRef) return;
    if (highlightedRef.startsWith("memory:")) setActiveTab("memories");
    else if (highlightedRef.startsWith("tool:")) setActiveTab("tools");
  }, [highlightedRef]);

  // Reset replay cursor whenever a new trace loads
  useEffect(() => {
    if (isStreaming) {
      setVisibleCount(liveSteps.length);
      setIsPlaying(false);
      return;
    }
    if (!trace) {
      setVisibleCount(0);
      setIsPlaying(false);
      return;
    }
    if (isDemoMode) {
      setVisibleCount(1);
      setIsPlaying(true);
    } else {
      setVisibleCount(trace.steps.length);
      setIsPlaying(false);
    }
  }, [trace?.run_id, isDemoMode, isStreaming, liveSteps.length]);

  useEffect(() => {
    if (!isPlaying || isStreaming || !trace) return;
    if (visibleCount >= trace.steps.length) {
      setIsPlaying(false);
      return;
    }
    if (speed === 99) {
      setVisibleCount(trace.steps.length);
      setIsPlaying(false);
      return;
    }
    const delayMs = Math.round(520 / speed);
    const timer = setTimeout(() => {
      setVisibleCount((c) => Math.min(c + 1, trace.steps.length));
    }, delayMs);
    return () => clearTimeout(timer);
  }, [isPlaying, visibleCount, speed, trace, isStreaming]);

  const displayedSteps = useMemo(() => {
    if (isStreaming) return liveSteps;
    if (!trace) return [];
    return trace.steps.slice(0, visibleCount);
  }, [isStreaming, liveSteps, trace, visibleCount]);

  if (!trace && !isStreaming) {
    return (
      <aside className="cocoa-panel p-5">
        <p className="font-mono text-xs uppercase tracking-[0.18em] text-dune">
          TRACE INSPECTOR / READY
        </p>
        <p className="mt-2 text-sm text-sand/85">
          Select a sample prompt or submit your own request to inspect retrieved memories, tool
          observations, and step-by-step verification.
        </p>
      </aside>
    );
  }

  return (
    <aside className="cocoa-panel flex flex-col gap-4 p-5" aria-label="Agent Trace Inspector">
      {/* Header + Telemetry */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sand/10 pb-3">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-dune">
            {isStreaming
              ? "LIVE STREAM / SSE"
              : isDemoMode
                ? "DEMO REPLAY / PRE-RECORDED"
                : "AGENT TRACE / COMPLETE"}
          </p>
          <h3 className="mt-0.5 text-base font-semibold text-sand-light">
            {trace ? `Run ${trace.run_id}` : "Running LangGraph loop..."}
          </h3>
        </div>
        {trace && (
          <div className="flex flex-wrap gap-1.5 font-mono text-[11px]">
            <span className="rounded-md bg-chocolate px-2 py-0.5 text-dune">
              {trace.model}
            </span>
            <span className="rounded-md bg-chocolate px-2 py-0.5 text-caramel">
              {trace.planner_steps}/{trace.max_steps} tools
            </span>
            <span className="rounded-md bg-chocolate px-2 py-0.5 text-sand">
              {(trace.latency_ms / 1000).toFixed(2)}s
            </span>
          </div>
        )}
      </div>

      {/* Demo Replay Engine Controls */}
      {trace && !isStreaming && trace.steps.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-milk-choc/80 bg-chocolate/80 px-3 py-2">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => {
                setVisibleCount(1);
                setIsPlaying(true);
              }}
              aria-label="Restart trace replay"
              className="rounded-lg p-1.5 text-dune hover:bg-milk-choc/50 hover:text-sand-light"
              title="Restart replay"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setVisibleCount((c) => Math.max(1, c - 1));
              }}
              aria-label="Previous step"
              className="rounded-lg p-1.5 text-dune hover:bg-milk-choc/50 hover:text-sand-light"
              title="Previous step"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => {
                if (visibleCount >= trace.steps.length) {
                  setVisibleCount(1);
                  setIsPlaying(true);
                } else {
                  setIsPlaying((p) => !p);
                }
              }}
              aria-label={isPlaying ? "Pause replay" : "Play replay"}
              className="inline-flex items-center gap-1 rounded-full bg-caramel px-3 py-1 font-mono text-[11px] font-semibold uppercase text-espresso hover:brightness-110"
            >
              {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
              <span>{isPlaying ? "Pause" : visibleCount >= trace.steps.length ? "Replay" : "Play"}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setVisibleCount((c) => Math.min(trace.steps.length, c + 1));
              }}
              aria-label="Next step"
              className="rounded-lg p-1.5 text-dune hover:bg-milk-choc/50 hover:text-sand-light"
              title="Next step"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          <div className="flex items-center gap-1 font-mono text-[11px]">
            <span className="mr-1 text-dune">
              {visibleCount}/{trace.steps.length}
            </span>
            {([0.5, 1, 2, 99] as SpeedOption[]).map((opt) => (
              <button
                key={opt}
                type="button"
                onClick={() => {
                  setSpeed(opt);
                  if (opt === 99) {
                    setVisibleCount(trace.steps.length);
                    setIsPlaying(false);
                  }
                }}
                className={`rounded-md px-1.5 py-0.5 transition-colors ${
                  speed === opt
                    ? "bg-milk-choc text-sand-light"
                    : "text-dune hover:text-sand-light"
                }`}
              >
                {opt === 99 ? (
                  <span className="inline-flex items-center gap-0.5">
                    <FastForward className="h-3 w-3" />
                    All
                  </span>
                ) : (
                  `${opt}x`
                )}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Tabs */}
      <div className="grid grid-cols-3 gap-1 rounded-xl bg-chocolate/70 p-1 font-mono text-xs">
        <button
          type="button"
          onClick={() => setActiveTab("steps")}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 transition-colors ${
            activeTab === "steps"
              ? "bg-cocoa text-sand-light ring-1 ring-caramel/40"
              : "text-dune hover:text-sand"
          }`}
        >
          <Cpu className="h-3.5 w-3.5" />
          <span>Steps ({displayedSteps.length})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("memories")}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 transition-colors ${
            activeTab === "memories"
              ? "bg-cocoa text-sand-light ring-1 ring-caramel/40"
              : "text-dune hover:text-sand"
          }`}
        >
          <Database className="h-3.5 w-3.5" />
          <span>Memories ({trace?.retrieved_memories.length ?? 0})</span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab("tools")}
          className={`flex items-center justify-center gap-1.5 rounded-lg py-1.5 transition-colors ${
            activeTab === "tools"
              ? "bg-cocoa text-sand-light ring-1 ring-caramel/40"
              : "text-dune hover:text-sand"
          }`}
        >
          <Wrench className="h-3.5 w-3.5" />
          <span>Tools ({trace?.observations.length ?? 0})</span>
        </button>
      </div>

      {/* Highlight banner when user clicks a citation */}
      {highlightedRef && (
        <div className="flex items-center justify-between rounded-lg border border-caramel/50 bg-caramel/10 px-3 py-1.5 font-mono text-xs text-sand-light">
          <span>Focused citation: {highlightedRef}</span>
          {onClearHighlight && (
            <button
              type="button"
              onClick={onClearHighlight}
              className="text-caramel underline hover:text-sand-light"
            >
              Clear
            </button>
          )}
        </div>
      )}

      {/* Tab Content */}
      <div className="max-h-[580px] space-y-2.5 overflow-y-auto pr-1">
        {activeTab === "steps" && (
          <AnimatePresence initial={false}>
            {displayedSteps.map((step, idx) => {
              const isOpen = expandedStep === step.index;
              const isVerified = step.kind === "verify";
              const isRefuse = step.kind === "refuse";
              return (
                <motion.div
                  key={`${step.index}-${step.kind}-${idx}`}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.22 }}
                  className={`trace-badge rounded-xl p-3 ${
                    isVerified
                      ? "!border-l-verified"
                      : isRefuse
                        ? "!border-l-violation"
                        : ""
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setExpandedStep(isOpen ? null : step.index)}
                    className="flex w-full items-start justify-between gap-2 text-left"
                  >
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-dune">
                        <span>STEP {String(idx + 1).padStart(2, "0")} / {step.kind}</span>
                        {step.latency_ms > 0 && <span>· {Math.round(step.latency_ms)} ms</span>}
                      </div>
                      <p className="mt-1 text-sm font-medium text-sand-light">{step.label}</p>
                    </div>
                    <ChevronDown
                      className={`mt-1 h-4 w-4 shrink-0 text-dune transition-transform ${
                        isOpen ? "rotate-180" : ""
                      }`}
                    />
                  </button>
                  {(step.detail || (isOpen && Object.keys(step.data || {}).length > 0)) && (
                    <div className={`mt-2 text-xs text-sand/80 ${isOpen ? "" : "line-clamp-2"}`}>
                      {step.detail && <p>{step.detail}</p>}
                      {isOpen && Object.keys(step.data || {}).length > 0 && (
                        <pre className="mt-2 overflow-x-auto rounded-lg bg-espresso/70 p-2 font-mono text-[11px] text-dune">
                          {JSON.stringify(step.data, null, 2)}
                        </pre>
                      )}
                    </div>
                  )}
                </motion.div>
              );
            })}
          </AnimatePresence>
        )}

        {activeTab === "memories" && (
          <div className="space-y-2.5">
            {(trace?.memory_conflicts || []).map((c, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-unverified/40 bg-unverified/10 p-3 text-xs text-sand"
              >
                <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-unverified">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  <span>Conflict Resolved · {c.topic}</span>
                </div>
                <p className="mt-1 text-sand-light">{c.resolution}</p>
              </div>
            ))}

            {(trace?.retrieved_memories || []).length === 0 ? (
              <p className="py-4 text-center text-xs text-dune">
                No memories were retrieved for this run.
              </p>
            ) : (
              trace?.retrieved_memories.map((mem) => {
                const isHighlighted = highlightedRef === `memory:${mem.memory_id}`;
                return (
                  <div
                    key={mem.chunk_id}
                    className={`rounded-xl border p-3 transition-all ${
                      isHighlighted
                        ? "border-caramel bg-milk-choc/50 shadow-caramel-glow"
                        : "border-sand/10 bg-chocolate/70"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-caramel">
                        {mem.ref || "M?"} · {MEMORY_TYPE_LABELS[mem.doc_type] || mem.doc_type}
                      </span>
                      <span className="font-mono text-[11px] text-dune">
                        {mem.date.slice(0, 10)}
                      </span>
                    </div>
                    <h4 className="mt-1 text-sm font-semibold text-sand-light">{mem.title}</h4>
                    <p className="mt-1 text-xs leading-relaxed text-sand/85">{mem.text}</p>
                    <div className="mt-2 flex flex-wrap items-center gap-3 font-mono text-[10px] text-dune">
                      <span>SIM {mem.similarity.toFixed(2)}</span>
                      <span>RECENCY {mem.recency.toFixed(2)}</span>
                      <span className="text-sand-light">SCORE {mem.score.toFixed(2)}</span>
                    </div>
                    {mem.superseded_by && (
                      <p className="mt-1.5 font-mono text-[10px] text-unverified">
                        Superseded in conflict by {mem.superseded_by}
                      </p>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}

        {activeTab === "tools" && (
          <div className="space-y-2.5">
            {(trace?.observations || []).length === 0 ? (
              <p className="py-4 text-center text-xs text-dune">
                No external tools were called on this run.
              </p>
            ) : (
              trace?.observations.map((obs) => {
                const isHighlighted = highlightedRef === `tool:${obs.id}`;
                return (
                  <div
                    key={obs.id}
                    className={`rounded-xl border p-3 transition-all ${
                      isHighlighted
                        ? "border-caramel bg-milk-choc/50 shadow-caramel-glow"
                        : "border-sand/10 bg-chocolate/70"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-caramel">
                        {obs.id} · {obs.tool}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 font-mono text-[10px] uppercase ${
                          obs.ok ? "text-verified" : "text-violation"
                        }`}
                      >
                        {obs.ok ? (
                          <>
                            <CheckCircle2 className="h-3 w-3" /> OK · {Math.round(obs.latency_ms)}ms
                          </>
                        ) : (
                          <>Failed</>
                        )}
                      </span>
                    </div>
                    <p className="mt-1 text-xs font-medium text-sand-light">{obs.summary}</p>
                    {obs.injection_flags.length > 0 && (
                      <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-unverified/40 bg-unverified/15 px-2.5 py-1 font-mono text-[10px] text-unverified">
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                        <span>Untrusted web sanitized: {obs.injection_flags.join(", ")}</span>
                      </div>
                    )}
                    <pre className="mt-2 overflow-x-auto rounded-lg bg-espresso/75 p-2 font-mono text-[10px] text-dune">
                      {JSON.stringify(obs.args, null, 2)}
                    </pre>
                  </div>
                );
              })
            )}
          </div>
        )}
      </div>

      {/* Token & LLM breakdown footer */}
      {trace && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-sand/10 pt-2.5 font-mono text-[10px] uppercase tracking-wider text-dune">
          <span>LLM CALLS: {trace.llm_calls}</span>
          <span>
            TOKENS: {trace.token_usage.total_tokens ?? 0} ({trace.token_usage.prompt_tokens ?? 0} in /{" "}
            {trace.token_usage.completion_tokens ?? 0} out)
          </span>
        </div>
      )}
    </aside>
  );
}
