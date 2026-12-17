import { DEMO_TRACES } from "@/data/demoTraces";
import { SEED_PERSONAS } from "@/data/seedPersonas";
import {
  AgentResult,
  DemoTracePreset,
  MemoryCreate,
  MemoryDoc,
  MemoryType,
  UserProfile,
} from "@/types/tastetrip";

export type AppMode = "demo" | "live";

const STORAGE_MODE_KEY = "tastetrip_mode_v1";
const STORAGE_USER_KEY = "tastetrip_user_v1";
const STORAGE_PROFILES_KEY = "tastetrip_demo_profiles_v1";
const STORAGE_MEMORIES_KEY = "tastetrip_demo_memories_v1";

export function getApiBaseUrl(): string {
  return (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
}

export function getDefaultMode(): AppMode {
  if (typeof window !== "undefined") {
    const saved = window.localStorage.getItem(STORAGE_MODE_KEY);
    if (saved === "demo" || saved === "live") return saved;
  }
  return process.env.NEXT_PUBLIC_MODE === "live" ? "live" : "demo";
}

export function setStoredMode(mode: AppMode): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_MODE_KEY, mode);
    window.dispatchEvent(new CustomEvent("tastetrip:mode-changed", { detail: mode }));
  }
}

export function getStoredUser(): string {
  if (typeof window !== "undefined") {
    const saved = window.localStorage.getItem(STORAGE_USER_KEY);
    if (saved) return saved;
  }
  return "aarav";
}

export function setStoredUser(userId: string): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_USER_KEY, userId);
    window.dispatchEvent(new CustomEvent("tastetrip:user-changed", { detail: userId }));
  }
}

// ------------------------------------------------------------------ Demo Local Store
function readDemoProfiles(): Record<string, UserProfile> {
  if (typeof window === "undefined") {
    return Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.profile]));
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_PROFILES_KEY);
    if (raw) return JSON.parse(raw) as Record<string, UserProfile>;
  } catch {
    // fall through
  }
  const initial = Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.profile]));
  window.localStorage.setItem(STORAGE_PROFILES_KEY, JSON.stringify(initial));
  return initial;
}

function readDemoMemories(): Record<string, MemoryDoc[]> {
  if (typeof window === "undefined") {
    return Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.memories]));
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_MEMORIES_KEY);
    if (raw) return JSON.parse(raw) as Record<string, MemoryDoc[]>;
  } catch {
    // fall through
  }
  const initial = Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.memories]));
  window.localStorage.setItem(STORAGE_MEMORIES_KEY, JSON.stringify(initial));
  return initial;
}

function writeDemoProfiles(data: Record<string, UserProfile>): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_PROFILES_KEY, JSON.stringify(data));
  }
}

function writeDemoMemories(data: Record<string, MemoryDoc[]>): void {
  if (typeof window !== "undefined") {
    window.localStorage.setItem(STORAGE_MEMORIES_KEY, JSON.stringify(data));
  }
}

export function resetAllDemoSeed(): void {
  if (typeof window !== "undefined") {
    const initialProfiles = Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.profile]));
    const initialMemories = Object.fromEntries(SEED_PERSONAS.map((p) => [p.key, p.memories]));
    window.localStorage.setItem(STORAGE_PROFILES_KEY, JSON.stringify(initialProfiles));
    window.localStorage.setItem(STORAGE_MEMORIES_KEY, JSON.stringify(initialMemories));
  }
}

// ------------------------------------------------------------------ Profile API
export async function fetchProfile(userId: string, mode: AppMode): Promise<UserProfile> {
  if (mode === "live") {
    const res = await fetch(`${getApiBaseUrl()}/profile?user_id=${encodeURIComponent(userId)}`);
    if (!res.ok) throw new Error(`Failed to fetch profile (${res.status})`);
    return (await res.json()) as UserProfile;
  }
  const all = readDemoProfiles();
  return (
    all[userId] ||
    SEED_PERSONAS[0].profile
  );
}

export async function saveProfile(
  userId: string,
  profile: UserProfile,
  mode: AppMode
): Promise<UserProfile> {
  if (mode === "live") {
    const res = await fetch(`${getApiBaseUrl()}/profile?user_id=${encodeURIComponent(userId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(profile),
    });
    if (!res.ok) throw new Error(`Failed to save profile (${res.status})`);
    return (await res.json()) as UserProfile;
  }
  const all = readDemoProfiles();
  const updated = { ...profile, user_id: userId, updated_at: new Date().toISOString() };
  all[userId] = updated;
  writeDemoProfiles(all);
  return updated;
}

// ------------------------------------------------------------------ Memories API
export async function fetchMemories(
  userId: string,
  mode: AppMode,
  options?: { docType?: MemoryType | "all"; query?: string }
): Promise<MemoryDoc[]> {
  let list: MemoryDoc[];
  if (mode === "live") {
    const params = new URLSearchParams({ user_id: userId });
    if (options?.docType && options.docType !== "all") params.set("doc_type", options.docType);
    if (options?.query) params.set("q", options.query);
    const res = await fetch(`${getApiBaseUrl()}/memories?${params.toString()}`);
    if (!res.ok) throw new Error(`Failed to fetch memories (${res.status})`);
    const body = await res.json();
    list = Array.isArray(body) ? body : body.memories || [];
  } else {
    const all = readDemoMemories();
    list = [...(all[userId] || [])];
    if (options?.docType && options.docType !== "all") {
      list = list.filter((m) => m.doc_type === options.docType);
    }
    if (options?.query && options.query.trim()) {
      const terms = options.query.toLowerCase().split(/\s+/).filter(Boolean);
      list = list
        .map((m) => {
          const hay = `${m.title} ${m.text} ${JSON.stringify(m.metadata)} ${JSON.stringify(m.groups)}`.toLowerCase();
          const hits = terms.reduce((acc, t) => acc + (hay.includes(t) ? 1 : 0), 0);
          return { m, hits };
        })
        .filter((x) => x.hits > 0)
        .sort((a, b) => b.hits - a.hits)
        .map((x) => x.m);
    }
  }
  return list.sort((a, b) => (b.date || "").localeCompare(a.date || ""));
}

export async function createMemory(
  userId: string,
  payload: MemoryCreate,
  mode: AppMode
): Promise<MemoryDoc> {
  if (mode === "live") {
    const res = await fetch(`${getApiBaseUrl()}/memories?user_id=${encodeURIComponent(userId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`Failed to create memory (${res.status})`);
    return (await res.json()) as MemoryDoc;
  }
  const all = readDemoMemories();
  const doc: MemoryDoc = {
    memory_id: `${userId}-${payload.doc_type.slice(0, 2)}-${Date.now().toString(36)}`,
    user_id: userId,
    doc_type: payload.doc_type,
    title: payload.title,
    text: payload.text,
    date: payload.date || new Date().toISOString(),
    source: payload.source || "manual",
    metadata: payload.metadata,
    days: payload.days || [],
    groups: payload.groups || {},
    active: true,
  };
  all[userId] = [doc, ...(all[userId] || [])];
  writeDemoMemories(all);
  return doc;
}

export async function updateMemory(
  userId: string,
  memoryId: string,
  patch: Partial<MemoryDoc>,
  mode: AppMode
): Promise<MemoryDoc> {
  if (mode === "live") {
    const res = await fetch(
      `${getApiBaseUrl()}/memories/${encodeURIComponent(memoryId)}?user_id=${encodeURIComponent(userId)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      }
    );
    if (!res.ok) throw new Error(`Failed to update memory (${res.status})`);
    return (await res.json()) as MemoryDoc;
  }
  const all = readDemoMemories();
  const items = all[userId] || [];
  let updated: MemoryDoc | null = null;
  all[userId] = items.map((m) => {
    if (m.memory_id === memoryId) {
      updated = { ...m, ...patch };
      return updated;
    }
    return m;
  });
  writeDemoMemories(all);
  if (!updated) throw new Error("Memory not found");
  return updated;
}

export async function deleteMemory(
  userId: string,
  memoryId: string,
  mode: AppMode
): Promise<void> {
  if (mode === "live") {
    const res = await fetch(
      `${getApiBaseUrl()}/memories/${encodeURIComponent(memoryId)}?user_id=${encodeURIComponent(userId)}`,
      { method: "DELETE" }
    );
    if (!res.ok) throw new Error(`Failed to delete memory (${res.status})`);
    return;
  }
  const all = readDemoMemories();
  all[userId] = (all[userId] || []).filter((m) => m.memory_id !== memoryId);
  writeDemoMemories(all);
}

export async function exportUserData(
  userId: string,
  mode: AppMode
): Promise<{ profile: UserProfile; memories: MemoryDoc[]; exported_at: string }> {
  if (mode === "live") {
    const res = await fetch(`${getApiBaseUrl()}/export?user_id=${encodeURIComponent(userId)}`);
    if (!res.ok) throw new Error(`Failed to export data (${res.status})`);
    return await res.json();
  }
  const profile = await fetchProfile(userId, "demo");
  const memories = await fetchMemories(userId, "demo");
  return { profile, memories, exported_at: new Date().toISOString() };
}

export async function deleteAllUserData(userId: string, mode: AppMode): Promise<void> {
  if (mode === "live") {
    const res = await fetch(`${getApiBaseUrl()}/delete-all?user_id=${encodeURIComponent(userId)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(`Failed to delete data (${res.status})`);
    return;
  }
  const allMem = readDemoMemories();
  allMem[userId] = [];
  writeDemoMemories(allMem);
  const allProf = readDemoProfiles();
  allProf[userId] = {
    user_id: userId,
    display_name: "Traveler",
    home_city: null,
    currency: "INR",
    daily_budget: 4000,
    pace: "balanced",
    stay_style: "boutique",
    food_preferences: [],
    dietary_restrictions: [],
    dislikes: [],
    luggage_style: "carry-on",
    preferred_months: [],
    onboarded: false,
  };
  writeDemoProfiles(allProf);
}

// ------------------------------------------------------------------ Live SSE Chat Client
export interface StreamCallbacks {
  onRunStart?: (payload: Record<string, unknown>) => void;
  onStep?: (step: Record<string, unknown>) => void;
  onToolResult?: (obs: Record<string, unknown>) => void;
  onFinal?: (result: AgentResult) => void;
  onError?: (err: string) => void;
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 2200);
    const res = await fetch(`${getApiBaseUrl()}/health`, { signal: ctrl.signal });
    clearTimeout(timer);
    return res.ok;
  } catch {
    return false;
  }
}

export async function streamChatLive(
  prompt: string,
  userId: string,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${getApiBaseUrl()}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ prompt, user_id: userId }),
    signal,
  });

  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`API error ${res.status}: ${txt || res.statusText}`);
  }

  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const result = (await res.json()) as AgentResult;
    callbacks.onFinal?.(result);
    return;
  }

  if (!res.body) {
    throw new Error("Empty SSE response stream from server");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      const lines = chunk.split("\n");
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("data:")) {
          dataStr += line.slice(5).trimStart();
        }
      }
      if (!dataStr || dataStr === "[DONE]") continue;
      try {
        const evt = JSON.parse(dataStr) as Record<string, unknown>;
        if (evt.type === "run_start") callbacks.onRunStart?.(evt);
        else if (evt.type === "step" && evt.step) callbacks.onStep?.(evt.step as Record<string, unknown>);
        else if (evt.type === "tool_result" && evt.observation)
          callbacks.onToolResult?.(evt.observation as Record<string, unknown>);
        else if (evt.type === "final" && evt.result) callbacks.onFinal?.(evt.result as AgentResult);
        else if (evt.type === "error") callbacks.onError?.(String(evt.error || "Unknown stream error"));
      } catch {
        // Ignore malformed partial JSON frames
      }
    }
  }
}

// ------------------------------------------------------------------ Demo Matcher
export function matchDemoPreset(prompt: string, userId: string): DemoTracePreset {
  const q = prompt.trim().toLowerCase();
  if (q.includes("2,000") || q.includes("2000") || q.includes("impossible")) {
    return DEMO_TRACES[5];
  }
  if (q === "plan a trip to jaipur" || (q.split(/\s+/).length <= 6 && !/\d/.test(q) && !q.includes("cold"))) {
    return DEMO_TRACES[4];
  }
  if (q.includes("cold") || q.includes("pack") || q.includes("mussoorie") || q.includes("landour")) {
    return DEMO_TRACES[3];
  }
  if (userId === "meera" || q.includes("kyoto") || q.includes("vegetarian") || q.includes("tokyo")) {
    return DEMO_TRACES[1];
  }
  if (userId === "kabir" || q.includes("rishikesh") || q.includes("hostel") || q.includes("rafting")) {
    return DEMO_TRACES[2];
  }
  return DEMO_TRACES[0];
}
