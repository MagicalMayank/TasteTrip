"use client";

import React, { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import { ArrowUpRight } from "lucide-react";
import { HeroPassportVisual } from "@/components/HeroPassportVisual";
import { PlannerWorkspace } from "@/components/PlannerWorkspace";

function HomeContent() {
  const searchParams = useSearchParams();
  const traceId = searchParams.get("trace");

  const scrollToPlanner = () => {
    const el = document.getElementById("planner-workspace");
    el?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div>
      {/* Signature Chocolate & Sand Hero */}
      <section className="relative overflow-hidden border-b border-milk-choc/70 px-5 pb-8 pt-6 sm:px-8 sm:pb-10 sm:pt-8">
        {/* Giant Uppercase Condensed Headline */}
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
          className="text-center"
        >
          <p className="font-mono text-[11px] uppercase tracking-[0.26em] text-dune">
            PERSONAL TRAVEL MEMORY / LANGGRAPH / DETERMINISTIC BUDGETS
          </p>
          <h1 className="hero-headline-gradient mt-2 select-none font-display text-[15vw] font-extrabold uppercase leading-[0.88] tracking-[0.02em] sm:text-[11vw] lg:text-[118px]">
            TRIPS THAT KNOW YOU
          </h1>
        </motion.div>

        {/* Illustrated SVG Passport & Topographic Contour Scene */}
        <div className="mt-6 sm:mt-8">
          <HeroPassportVisual />
        </div>

        {/* Bottom-left tagline & Bottom-right Pill CTA */}
        <div className="mt-8 flex flex-col items-start justify-between gap-5 sm:flex-row sm:items-end">
          <div className="max-w-md">
            <p className="font-serif text-2xl italic text-sand-light sm:text-3xl">
              &ldquo;Trips that know you.&rdquo;
            </p>
            <p className="mt-1.5 text-sm text-dune">
              Grounded itineraries built from your real past trips, saved places, packing lists,
              live Open-Meteo weather, OSRM road times, and exact tool-checked arithmetic.
            </p>
          </div>

          <button
            type="button"
            onClick={scrollToPlanner}
            className="cta-caramel-pill cta-pulse inline-flex items-center gap-2.5 rounded-full px-7 py-3.5 text-sm font-bold uppercase tracking-wider"
          >
            <span>Start planning</span>
            <ArrowUpRight className="h-4 w-4" />
          </button>
        </div>
      </section>

      {/* Interactive Planner + Demo Replay / Live Stream */}
      <PlannerWorkspace initialTraceId={traceId} />
    </div>
  );
}

export default function HomePage() {
  return (
    <Suspense fallback={<div className="p-8 font-mono text-xs text-dune">Loading TasteTrip…</div>}>
      <HomeContent />
    </Suspense>
  );
}
