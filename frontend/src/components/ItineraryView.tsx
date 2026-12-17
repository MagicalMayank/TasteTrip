"use client";

import React from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  AlertTriangle,
  Calendar,
  CheckCircle2,
  Clock,
  CloudSun,
  MapPin,
  ShieldCheck,
  Sparkles,
  Wallet,
} from "lucide-react";
import {
  formatMoney,
  Itinerary,
  ItemCategory,
  VerificationResult,
} from "@/types/tastetrip";

interface ItineraryViewProps {
  itinerary: Itinerary;
  verification: VerificationResult | null;
  onSelectRef: (ref: string) => void;
}

const CATEGORY_LABELS: Record<ItemCategory, string> = {
  transport: "Transit",
  stay: "Stay",
  food: "Food",
  activity: "Activity",
  buffer: "Buffer",
  other: "Note",
};

export function ItineraryView({
  itinerary,
  verification,
  onSelectRef,
}: ItineraryViewProps) {
  const b = itinerary.budget;
  const pct = b.limit && b.limit > 0 ? Math.round((b.total / b.limit) * 100) : null;
  const barWidth = pct !== null ? Math.min(100, pct) : 65;

  // Budget bar color rule: sand track, caramel fill, turns terracotta (>=85%) then brick (>100%)
  const budgetBarColor =
    pct !== null && pct > 100
      ? "bg-violation"
      : pct !== null && pct >= 85
        ? "bg-terracotta"
        : "bg-caramel";

  const hasUnverified = (verification?.unverified_claims.length ?? 0) > 0;
  const hasViolations = (verification?.constraint_violations.length ?? 0) > 0;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      className="space-y-5"
    >
      {/* Editorial Itinerary Header */}
      <div className="cocoa-panel p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-dune">
              ITINERARY / {itinerary.origin || "ORIGIN"} → {itinerary.destination.toUpperCase()}
            </p>
            <h2 className="mt-1 font-display text-4xl font-bold uppercase tracking-wide text-sand-light sm:text-5xl">
              {itinerary.title}
            </h2>
          </div>

          {/* Grounded / Verified Status Badge */}
          <div className="flex flex-wrap items-center gap-2">
            {verification ? (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-xs uppercase tracking-wider ${
                  hasViolations
                    ? "border-violation/50 bg-violation/15 text-violation"
                    : hasUnverified
                      ? "border-unverified/50 bg-unverified/15 text-unverified"
                      : "border-verified/50 bg-verified/15 text-verified"
                }`}
              >
                {hasViolations ? (
                  <AlertCircle className="h-3.5 w-3.5" />
                ) : hasUnverified ? (
                  <AlertTriangle className="h-3.5 w-3.5" />
                ) : (
                  <ShieldCheck className="h-3.5 w-3.5" />
                )}
                <span>
                  Verified: {verification.verified}/{verification.total} claims
                </span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-verified/50 bg-verified/15 px-3 py-1 font-mono text-xs uppercase tracking-wider text-verified">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>Grounded Plan</span>
              </span>
            )}
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-4 font-mono text-xs text-dune">
          <span className="inline-flex items-center gap-1.5">
            <MapPin className="h-3.5 w-3.5 text-caramel" />
            {itinerary.origin || "Flexible"} → {itinerary.destination}
          </span>
          {(itinerary.start_date || itinerary.end_date) && (
            <span className="inline-flex items-center gap-1.5">
              <Calendar className="h-3.5 w-3.5 text-caramel" />
              {itinerary.start_date} → {itinerary.end_date}
            </span>
          )}
          <span>{itinerary.days.length} DAYS</span>
        </div>

        {itinerary.summary && (
          <p className="mt-4 text-sm leading-relaxed text-sand/95">{itinerary.summary}</p>
        )}
      </div>

      {/* Authoritative Deterministic Budget Card */}
      <div className="cocoa-panel p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wallet className="h-4 w-4 text-caramel" />
            <h3 className="font-mono text-xs uppercase tracking-[0.16em] text-dune">
              BUDGET / DETERMINISTIC TOOL AUTHORITY
            </h3>
          </div>
          {b.source_ref && (
            <button
              type="button"
              onClick={() => onSelectRef(b.source_ref!)}
              className="rounded-full border border-caramel/40 bg-chocolate px-2.5 py-0.5 font-mono text-[11px] text-caramel hover:bg-milk-choc/50"
            >
              {b.source_ref}
            </button>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2">
          <div className="flex items-baseline gap-2.5">
            <span className="font-display text-4xl font-bold text-sand-light">
              {formatMoney(b.total, b.currency)}
            </span>
            {b.limit !== null && (
              <span className="font-mono text-xs text-dune">
                of {formatMoney(b.limit, b.currency)} cap
              </span>
            )}
          </div>
          <div className="font-mono text-xs">
            {b.per_day !== null && (
              <span className="mr-3 text-dune">{formatMoney(b.per_day, b.currency)}/day</span>
            )}
            {b.within_budget !== null && (
              <span className={b.within_budget ? "text-verified" : "text-violation"}>
                {b.within_budget ? "WITHIN CAP" : "OVER CAP"}
                {pct !== null ? ` (${pct}%)` : ""}
              </span>
            )}
          </div>
        </div>

        {/* Sand track, caramel -> terracotta -> brick fill */}
        <div
          className="mt-3 h-3 w-full overflow-hidden rounded-full bg-sand/25"
          role="progressbar"
          aria-valuenow={pct ?? 0}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            className={`h-full rounded-full transition-all duration-500 ${budgetBarColor}`}
            style={{ width: `${barWidth}%` }}
          />
        </div>

        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
          {[
            ["Transport", b.transport],
            ["Stay", b.stay],
            ["Food", b.food],
            ["Activities", b.activities],
            ["Buffer", b.buffer],
          ].map(([label, val]) => (
            <div
              key={String(label)}
              className="rounded-xl border border-sand/10 bg-chocolate/70 px-3 py-2"
            >
              <p className="font-mono text-[10px] uppercase tracking-wider text-dune">{label}</p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-sand-light">
                {formatMoney(Number(val), b.currency)}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Day-by-Day Cards */}
      <div className="space-y-4">
        {itinerary.days.map((day) => (
          <section key={day.day} className="cocoa-panel cocoa-panel-hover p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-sand/10 pb-3">
              <div>
                <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-caramel">
                  DAY {String(day.day).padStart(2, "0")}
                  {day.date ? ` / ${day.date}` : ""}
                </p>
                <h3 className="mt-0.5 text-lg font-semibold text-sand-light">{day.title}</h3>
              </div>
              <span className="font-mono text-xs text-dune">{day.items.length} stops</span>
            </div>

            <div className="mt-4 space-y-3.5">
              {day.items.map((item, idx) => {
                // Check if this item has an unverified claim from the verifier
                const itemUnverified = verification?.unverified_claims.find(
                  (c) => c.day === day.day && c.item_index === idx
                );
                return (
                  <div
                    key={`${day.day}-${idx}`}
                    className="rounded-xl border border-sand/10 bg-chocolate/65 p-4 transition-colors hover:border-milk-choc"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="rounded-md bg-cocoa px-2 py-0.5 font-mono text-xs font-semibold text-caramel">
                          {item.time || "FLEX"}
                        </span>
                        <span className="rounded-full border border-milk-choc px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-dune">
                          {CATEGORY_LABELS[item.category] || item.category}
                        </span>
                        <h4
                          className={`text-base font-semibold text-sand-light ${
                            itemUnverified ? "underline decoration-unverified decoration-2 underline-offset-4" : ""
                          }`}
                        >
                          {item.place}
                        </h4>
                        {itemUnverified && (
                          <span className="rounded-full border border-unverified/60 bg-unverified/15 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-unverified">
                            unverified
                          </span>
                        )}
                      </div>
                      <span className="font-mono text-sm font-semibold text-sand-light">
                        {formatMoney(item.est_cost, b.currency)}
                      </span>
                    </div>

                    {item.description && (
                      <p className="mt-2 text-sm leading-relaxed text-sand/85">
                        {item.description}
                      </p>
                    )}

                    {itemUnverified && (
                      <p className="mt-2 text-xs text-unverified">
                        Unverified detail: {itemUnverified.reason}
                      </p>
                    )}

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-dune">
                        {item.travel_time && (
                          <span className="inline-flex items-center gap-1">
                            <Clock className="h-3 w-3 text-caramel" />
                            {item.travel_time}
                          </span>
                        )}
                        {item.weather_note && (
                          <span className="inline-flex items-center gap-1">
                            <CloudSun className="h-3 w-3 text-caramel" />
                            {item.weather_note}
                          </span>
                        )}
                      </div>

                      {item.source_refs.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {item.source_refs.map((ref) => (
                            <button
                              key={ref}
                              type="button"
                              onClick={() => onSelectRef(ref)}
                              className="rounded-full border border-sand/15 bg-cocoa px-2.5 py-0.5 font-mono text-[10px] text-sand hover:border-caramel hover:text-caramel"
                              title="Inspect source in trace drawer"
                            >
                              {ref}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>

      {/* Grounding: Memories Used + Assumptions + Limitations */}
      <div className="grid gap-4 md:grid-cols-2">
        {itinerary.memories_used.length > 0 && (
          <div className="cocoa-panel p-5">
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.16em] text-dune">
              <Sparkles className="h-3.5 w-3.5 text-caramel" />
              <span>MEMORIES APPLIED ({itinerary.memories_used.length})</span>
            </div>
            <ul className="mt-3 space-y-2.5">
              {itinerary.memories_used.map((m) => (
                <li
                  key={m.memory_id}
                  className="rounded-xl border border-sand/10 bg-chocolate/65 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-sand-light">{m.title || m.memory_id}</span>
                    <button
                      type="button"
                      onClick={() => onSelectRef(`memory:${m.memory_id}`)}
                      className="font-mono text-[10px] uppercase text-caramel hover:underline"
                    >
                      {m.ref || "View"}
                    </button>
                  </div>
                  <p className="mt-1 text-sand/80">{m.why}</p>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="cocoa-panel p-5">
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-dune">
            ASSUMPTIONS &amp; DISCLOSED LIMITATIONS
          </p>
          <div className="mt-3 space-y-3 text-xs text-sand/85">
            {itinerary.assumptions.length > 0 && (
              <div>
                <p className="font-mono text-[10px] uppercase tracking-wider text-caramel">
                  Assumptions
                </p>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {itinerary.assumptions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            )}
            {itinerary.open_questions.length > 0 && (
              <div>
                <p className="font-mono text-[10px] uppercase tracking-wider text-unverified">
                  Open to verify
                </p>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {itinerary.open_questions.map((q, i) => (
                    <li key={i}>{q}</li>
                  ))}
                </ul>
              </div>
            )}
            {itinerary.limitations.length > 0 && (
              <div>
                <p className="font-mono text-[10px] uppercase tracking-wider text-dune">
                  Limitations
                </p>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {itinerary.limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
}
