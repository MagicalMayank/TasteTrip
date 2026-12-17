"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { MotionConfig } from "framer-motion";
import { Compass, Menu, X } from "lucide-react";
import {
  AppMode,
  checkBackendHealth,
  getDefaultMode,
  getStoredUser,
  setStoredMode,
  setStoredUser,
} from "@/lib/api";
import { SEED_PERSONAS } from "@/data/seedPersonas";

interface AppSessionContextValue {
  mode: AppMode;
  setMode: (mode: AppMode) => void;
  userId: string;
  setUserId: (id: string) => void;
  backendHealthy: boolean | null;
}

const AppSessionContext = createContext<AppSessionContextValue>({
  mode: "demo",
  setMode: () => {},
  userId: "aarav",
  setUserId: () => {},
  backendHealthy: null,
});

export function useAppSession() {
  return useContext(AppSessionContext);
}

const NAV_LINKS = [
  { href: "/", label: "Plan" },
  { href: "/memory", label: "Memory" },
  { href: "/how-it-works", label: "How it works" },
  { href: "/faq", label: "FAQ" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mode, setModeState] = useState<AppMode>("demo");
  const [userId, setUserIdState] = useState<string>("aarav");
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    setModeState(getDefaultMode());
    setUserIdState(getStoredUser());
  }, []);

  useEffect(() => {
    if (mode === "live") {
      checkBackendHealth().then(setBackendHealthy);
    } else {
      setBackendHealthy(null);
    }
  }, [mode]);

  const setMode = (next: AppMode) => {
    setModeState(next);
    setStoredMode(next);
  };

  const setUserId = (next: string) => {
    setUserIdState(next);
    setStoredUser(next);
  };

  const activePersona = SEED_PERSONAS.find((p) => p.key === userId) || SEED_PERSONAS[0];

  return (
    <MotionConfig reducedMotion="user">
      <AppSessionContext.Provider value={{ mode, setMode, userId, setUserId, backendHealthy }}>
        <div className="min-h-screen px-2.5 py-2.5 sm:px-5 sm:py-5 md:px-7 md:py-6">
          {/* Signature Chocolate & Sand Main Container */}
          <div className="mx-auto flex min-h-[calc(100vh-3rem)] max-w-[1380px] flex-col rounded-[26px] border border-milk-choc bg-chocolate shadow-container">
            {/* Minimal Navigation */}
            <header className="relative z-30 flex items-center justify-between gap-4 border-b border-milk-choc/70 px-5 py-4 sm:px-8">
              {/* Left: Wordmark */}
              <Link
                href="/"
                className="group flex items-center gap-2.5 text-sand-light transition-colors hover:text-caramel"
              >
                <span className="flex h-8 w-8 items-center justify-center rounded-full border border-caramel/40 bg-cocoa text-caramel transition-transform group-hover:scale-105">
                  <Compass className="h-4 w-4" />
                </span>
                <span className="font-display text-xl font-bold tracking-[0.14em] uppercase">
                  TasteTrip
                </span>
              </Link>

              {/* Center: Navigation Links */}
              <nav aria-label="Main navigation" className="hidden items-center gap-1 md:flex">
                {NAV_LINKS.map((link) => {
                  const isActive =
                    link.href === "/"
                      ? pathname === "/" || pathname === "/plan"
                      : pathname.startsWith(link.href);
                  return (
                    <Link
                      key={link.href}
                      href={link.href}
                      className={`rounded-full px-4 py-1.5 text-sm font-medium transition-all ${
                        isActive
                          ? "bg-cocoa text-sand-light ring-1 ring-caramel/50"
                          : "text-sand/80 hover:bg-milk-choc/40 hover:text-sand-light"
                      }`}
                    >
                      {link.label}
                    </Link>
                  );
                })}
              </nav>

              {/* Right: Mode + Persona selector */}
              <div className="hidden items-center gap-3 md:flex">
                <label className="sr-only" htmlFor="nav-persona-select">
                  Active traveler profile
                </label>
                <select
                  id="nav-persona-select"
                  value={userId}
                  onChange={(e) => setUserId(e.target.value)}
                  className="rounded-full border border-milk-choc bg-cocoa/80 px-3 py-1.5 font-mono text-xs uppercase tracking-wider text-sand transition-colors hover:border-caramel/60"
                  title={`Active persona: ${activePersona.profile.display_name}`}
                >
                  {SEED_PERSONAS.map((p) => (
                    <option key={p.key} value={p.key} className="bg-chocolate text-sand">
                      {p.profile.display_name}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={() => setMode(mode === "demo" ? "live" : "demo")}
                  className="flex items-center gap-2 rounded-full border border-milk-choc bg-cocoa/70 px-3.5 py-1.5 font-mono text-xs uppercase tracking-wider text-dune transition-colors hover:border-caramel/60 hover:text-sand-light"
                  title="Switch between Demo Mode (pre-recorded traces) and Live Mode (local FastAPI)"
                >
                  <span
                    className={`h-2 w-2 rounded-full ${
                      mode === "demo"
                        ? "bg-caramel"
                        : backendHealthy === true
                          ? "bg-verified"
                          : backendHealthy === false
                            ? "bg-violation"
                            : "bg-unverified"
                    }`}
                  />
                  <span>{mode === "demo" ? "Demo mode" : "Local mode"}</span>
                </button>
              </div>

              {/* Mobile menu toggle */}
              <button
                type="button"
                onClick={() => setMobileOpen((v) => !v)}
                aria-label="Toggle navigation menu"
                className="flex h-9 w-9 items-center justify-center rounded-full border border-milk-choc bg-cocoa text-sand md:hidden"
              >
                {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </button>
            </header>

            {/* Mobile Nav Drawer */}
            {mobileOpen && (
              <div className="border-b border-milk-choc bg-cocoa/90 px-5 py-4 md:hidden">
                <div className="flex flex-col gap-2">
                  {NAV_LINKS.map((link) => {
                    const isActive =
                      link.href === "/"
                        ? pathname === "/" || pathname === "/plan"
                        : pathname.startsWith(link.href);
                    return (
                      <Link
                        key={link.href}
                        href={link.href}
                        onClick={() => setMobileOpen(false)}
                        className={`rounded-xl px-3.5 py-2 text-sm font-medium ${
                          isActive ? "bg-chocolate text-caramel" : "text-sand hover:bg-milk-choc/40"
                        }`}
                      >
                        {link.label}
                      </Link>
                    );
                  })}
                  <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-milk-choc/60 pt-3">
                    <select
                      aria-label="Active traveler profile"
                      value={userId}
                      onChange={(e) => setUserId(e.target.value)}
                      className="rounded-full border border-milk-choc bg-chocolate px-3 py-1.5 font-mono text-xs uppercase text-sand"
                    >
                      {SEED_PERSONAS.map((p) => (
                        <option key={p.key} value={p.key}>
                          {p.profile.display_name}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => setMode(mode === "demo" ? "live" : "demo")}
                      className="rounded-full border border-milk-choc bg-chocolate px-3 py-1.5 font-mono text-xs uppercase text-dune"
                    >
                      {mode === "demo" ? "Demo mode" : "Local mode"}
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* Main Content */}
            <main className="flex-1">{children}</main>

            {/* Minimal Footer */}
            <footer className="flex flex-col items-start justify-between gap-3 border-t border-milk-choc/70 px-5 py-4 text-xs text-dune sm:flex-row sm:items-center sm:px-8">
              <div className="flex items-center gap-3">
                <span className="font-mono uppercase tracking-widest">
                  TASTETRIP / PERSONAL MEMORY + VERIFIED TRAVEL
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-4 font-mono uppercase tracking-wider">
                <Link href="/profile" className="hover:text-sand-light">
                  Profile &amp; Data
                </Link>
                <Link href="/how-it-works" className="hover:text-sand-light">
                  Limitations
                </Link>
                <span className="text-dune/80">
                  {mode === "demo" ? "Vercel Demo Replay" : "FastAPI + Ollama Local"}
                </span>
              </div>
            </footer>
          </div>
        </div>
      </AppSessionContext.Provider>
    </MotionConfig>
  );
}
