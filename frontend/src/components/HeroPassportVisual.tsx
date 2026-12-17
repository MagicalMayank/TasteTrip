"use client";

import React from "react";
import { motion } from "framer-motion";
import { CheckCircle2, Compass, ShieldCheck } from "lucide-react";

export function HeroPassportVisual() {
  return (
    <div
      className="relative mx-auto flex h-[300px] w-full max-w-[540px] items-center justify-center overflow-hidden rounded-[22px] border border-milk-choc/80 bg-espresso/45 sm:h-[340px]"
      aria-hidden="true"
    >
      {/* Topographic contour lines in --milk-choc */}
      <svg
        viewBox="0 0 600 380"
        className="pointer-events-none absolute inset-0 h-full w-full opacity-55"
        fill="none"
      >
        <defs>
          <radialGradient id="duneGround" cx="50%" cy="85%" r="60%">
            <stop offset="0%" stopColor="#D98F4E" stopOpacity="0.24" />
            <stop offset="55%" stopColor="#5A3A28" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#1C0F0A" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="contourStroke" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#5A3A28" stopOpacity="0.35" />
            <stop offset="50%" stopColor="#C9A97A" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#5A3A28" stopOpacity="0.35" />
          </linearGradient>
        </defs>

        {/* Subtle dune horizon */}
        <path
          d="M0 300 Q 150 245, 310 278 T 600 265 L 600 380 L 0 380 Z"
          fill="url(#duneGround)"
        />
        <path
          d="M0 322 Q 190 275, 360 304 T 600 295 L 600 380 L 0 380 Z"
          fill="#3E2418"
          fillOpacity="0.55"
        />

        {/* Topographic contour rings */}
        <path
          d="M-30 95 C 90 40, 210 140, 340 85 C 450 40, 540 110, 640 70"
          stroke="url(#contourStroke)"
          strokeWidth="1.2"
        />
        <path
          d="M-20 145 C 110 85, 225 190, 360 128 C 470 80, 550 155, 640 115"
          stroke="url(#contourStroke)"
          strokeWidth="1.2"
        />
        <path
          d="M-20 195 C 130 135, 240 230, 375 170 C 485 125, 560 195, 640 160"
          stroke="url(#contourStroke)"
          strokeWidth="1"
        />
        <circle cx="485" cy="95" r="56" stroke="#5A3A28" strokeOpacity="0.45" strokeDasharray="4 4" />
        <circle cx="115" cy="220" r="78" stroke="#5A3A28" strokeOpacity="0.35" />
      </svg>

      {/* Soft caramel rim glow behind floating ticket */}
      <div className="pointer-events-none absolute h-44 w-72 rounded-full bg-caramel/20 blur-3xl" />

      {/* Floating Itinerary Passport / Boarding Pass */}
      <motion.div
        initial={{ opacity: 0, y: 18, rotate: -1.5 }}
        animate={{ opacity: 1, y: 0, rotate: -1.5 }}
        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        className="relative z-10 w-[86%] max-w-[390px] rounded-[20px] border border-sand/35 bg-gradient-to-br from-cocoa/95 via-chocolate/95 to-espresso/95 p-5 shadow-[0_24px_48px_-14px_rgba(0,0,0,0.85),0_0_28px_-6px_rgba(217,143,78,0.3)] backdrop-blur-md"
      >
        {/* Caramel rim top highlight */}
        <div className="absolute inset-x-5 top-0 h-[1.5px] bg-gradient-to-r from-transparent via-caramel/80 to-transparent" />

        <div className="flex items-center justify-between border-b border-sand/15 pb-3">
          <div className="flex items-center gap-2">
            <Compass className="h-4 w-4 text-caramel" />
            <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-dune">
              GROUNDED PASS / M1–M4
            </span>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full border border-verified/40 bg-verified/15 px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-verified">
            <CheckCircle2 className="h-3 w-3" />
            7/7 verified
          </span>
        </div>

        <div className="mt-4 flex items-end justify-between gap-4">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-dune">ORIGIN</p>
            <p className="font-display text-4xl font-bold tracking-wider text-sand-light">DEL</p>
            <p className="text-xs text-dune">Delhi · 10:15</p>
          </div>

          <div className="flex flex-1 flex-col items-center pb-2">
            <div className="flex w-full items-center gap-1.5">
              <span className="h-1.5 w-1.5 rounded-full bg-caramel" />
              <div className="h-[1px] flex-1 border-t border-dashed border-caramel/60" />
              <span className="font-mono text-[10px] text-caramel">4D / RAIL</span>
              <div className="h-[1px] flex-1 border-t border-dashed border-caramel/60" />
              <span className="h-1.5 w-1.5 rounded-full bg-sand" />
            </div>
          </div>

          <div className="text-right">
            <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-dune">DEST</p>
            <p className="font-display text-4xl font-bold tracking-wider text-sand-light">JAI</p>
            <p className="text-xs text-dune">Jaipur · Haveli</p>
          </div>
        </div>

        {/* Perforated ticket divider */}
        <div className="relative my-4 flex items-center">
          <div className="-ml-7 h-4 w-4 rounded-full border border-sand/20 bg-espresso" />
          <div className="mx-2 flex-1 border-t border-dashed border-sand/20" />
          <div className="-mr-7 h-4 w-4 rounded-full border border-sand/20 bg-espresso" />
        </div>

        <div className="grid grid-cols-3 gap-2 text-left">
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-dune">CAP / TOOL T3</p>
            <p className="font-mono text-xs font-semibold text-sand-light">₹16,416 / ₹18k</p>
          </div>
          <div>
            <p className="font-mono text-[10px] uppercase tracking-wider text-dune">LUGGAGE</p>
            <p className="font-mono text-xs font-semibold text-sand-light">7 kg Carry-on</p>
          </div>
          <div className="text-right">
            <p className="font-mono text-[10px] uppercase tracking-wider text-dune">CONSTRAINTS</p>
            <p className="inline-flex items-center gap-1 font-mono text-xs font-semibold text-caramel">
              <ShieldCheck className="h-3.5 w-3.5" />
              No crowds
            </p>
          </div>
        </div>
      </motion.div>
    </div>
  );
}
