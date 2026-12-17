export type Pace = "relaxed" | "balanced" | "packed";
export type StayStyle = "hostel" | "boutique" | "hotel" | "homestay";
export type LuggageStyle = "carry-on" | "check-in";

export type MemoryType =
  | "past_itinerary"
  | "saved_place"
  | "packing_list"
  | "budget_note"
  | "reflection";

export type TraceStepKind =
  | "precheck"
  | "retrieve"
  | "plan"
  | "tool_call"
  | "observe"
  | "draft"
  | "verify"
  | "revise"
  | "respond"
  | "clarify"
  | "refuse";

export type RunStatus = "ok" | "needs_clarification" | "refused" | "error";

export interface UserProfile {
  user_id: string;
  display_name: string;
  home_city: string | null;
  currency: string;
  daily_budget: number;
  pace: Pace;
  stay_style: StayStyle;
  food_preferences: string[];
  dietary_restrictions: string[];
  dislikes: string[];
  luggage_style: LuggageStyle;
  preferred_months: number[];
  onboarded: boolean;
  updated_at?: string;
}

export interface MemoryDay {
  day: number;
  title: string;
  text: string;
}

export interface MemoryDoc {
  memory_id: string;
  user_id: string;
  doc_type: MemoryType;
  title: string;
  text: string;
  date: string;
  source: string;
  metadata: Record<string, unknown>;
  days: MemoryDay[];
  groups: Record<string, string[]>;
  active: boolean;
}

export interface MemoryCreate {
  doc_type: MemoryType;
  title: string;
  text: string;
  date?: string;
  source?: string;
  metadata: Record<string, unknown>;
  days?: MemoryDay[];
  groups?: Record<string, string[]>;
}

export interface RetrievedMemory {
  ref: string | null;
  memory_id: string;
  chunk_id: string;
  user_id: string;
  doc_type: MemoryType;
  title: string;
  text: string;
  date: string;
  source: string;
  metadata: Record<string, unknown>;
  similarity: number;
  recency: number;
  score: number;
  rank: number;
  superseded_by: string | null;
}

export interface MemoryConflict {
  topic: string;
  older_memory_id: string;
  older_date: string;
  older_stance: string;
  newer_memory_id: string;
  newer_date: string;
  newer_stance: string;
  resolution: string;
  used_memory_id: string;
}

export interface Observation {
  id: string;
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  data: unknown;
  error: string | null;
  latency_ms: number;
  started_at: string;
  untrusted: boolean;
  summary: string;
  limitations: string[];
  llm_content: string;
  injection_flags: string[];
}

export interface ToolCallRecord {
  id: string;
  step: number;
  tool: string;
  args_raw?: unknown;
  args?: Record<string, unknown> | null;
  args_valid: boolean;
  validation_error?: string | null;
  ok: boolean;
  error?: string | null;
  latency_ms: number;
  started_at: string;
}

export type ItemCategory = "transport" | "stay" | "food" | "activity" | "buffer" | "other";

export interface ItineraryItem {
  time: string;
  place: string;
  description: string;
  est_cost: number;
  travel_time: string;
  weather_note: string | null;
  category: ItemCategory;
  source_refs: string[];
}

export interface DayPlan {
  day: number;
  date: string | null;
  title: string;
  items: ItineraryItem[];
}

export interface BudgetSummary {
  currency: string;
  transport: number;
  stay: number;
  food: number;
  activities: number;
  buffer: number;
  total: number;
  limit: number | null;
  within_budget: boolean | null;
  per_day: number | null;
  source_ref: string | null;
}

export interface MemoryUse {
  memory_id: string;
  title: string;
  doc_type: string | null;
  why: string;
  ref: string | null;
}

export interface Itinerary {
  title: string;
  origin: string | null;
  destination: string;
  start_date: string | null;
  end_date: string | null;
  summary: string;
  days: DayPlan[];
  budget: BudgetSummary;
  memories_used: MemoryUse[];
  assumptions: string[];
  open_questions: string[];
  limitations: string[];
  user_id?: string;
  country_hint?: string | null;
}

export interface VerificationClaim {
  id: string;
  claim: string;
  kind: string;
  source_ref: string | null;
  verified: boolean;
  reason: string;
  evidence: string | null;
  day: number | null;
  item_index: number | null;
}

export interface ConstraintViolation {
  rule: string;
  detail: string;
  severity: "violation" | "warning";
  hard: boolean;
  day: number | null;
  item_index: number | null;
}

export interface VerificationResult {
  verified: number;
  total: number;
  claims: VerificationClaim[];
  unverified_claims: VerificationClaim[];
  constraint_violations: ConstraintViolation[];
  revision_attempted: boolean;
  revisions_used: number;
  budget_recomputed?: BudgetSummary | null;
  budget_matches_tool?: boolean | null;
  notes: string[];
  passed: boolean;
}

export interface TraceStep {
  index: number;
  kind: TraceStepKind;
  label: string;
  detail: string;
  started_at: string;
  latency_ms: number;
  data: Record<string, unknown>;
}

export interface Trace {
  run_id: string;
  created_at: string;
  model: string;
  prompt: string;
  user_id: string;
  today: string;
  status: RunStatus;
  steps: TraceStep[];
  planner_steps: number;
  max_steps: number;
  planner_decisions: Record<string, unknown>[];
  retrieved_memories: RetrievedMemory[];
  memory_conflicts: MemoryConflict[];
  tool_calls: ToolCallRecord[];
  observations: Observation[];
  verification: VerificationResult | null;
  itinerary: Itinerary | null;
  clarifying_question: string | null;
  refusal_reason: string | null;
  error: string | null;
  limitations: string[];
  latency_ms: number;
  latency_breakdown: Record<string, number>;
  token_usage: Record<string, number>;
  llm_calls: number;
}

export interface AgentResult {
  status: RunStatus;
  clarifying_question: string | null;
  refusal_reason: string | null;
  error: string | null;
  itinerary: Itinerary | null;
  verification: VerificationResult | null;
  trace: Trace;
}

export interface DemoTracePreset {
  id: string;
  badge: string;
  title: string;
  subtitle: string;
  personaKey: string;
  prompt: string;
  highlights: string[];
  result: AgentResult;
}

export const DISLIKE_CATALOG: Record<string, string> = {
  "early-flights": "Early flights",
  crowds: "Crowds",
  "long-drives": "Long drives",
  "tourist-traps": "Tourist traps",
  "packed-schedules": "Packed schedules",
  nightlife: "Nightlife",
  "rigid-tours": "Rigid group tours",
  "spicy-food": "Very spicy food",
  "cold-weather": "Bitter cold",
  "boat-rides": "Boat rides",
  queues: "Long queues",
};

export const DIETARY_CATALOG: Record<string, string> = {
  vegetarian: "Vegetarian",
  vegan: "Vegan",
  jain: "Jain",
  halal: "Halal",
  "gluten-free": "Gluten-free",
  "lactose-free": "Lactose-free",
  "nut-allergy": "Nut allergy",
  "seafood-allergy": "Seafood allergy",
};

export const CURRENCY_SYMBOLS: Record<string, string> = {
  INR: "₹",
  USD: "$",
  EUR: "€",
  GBP: "£",
  JPY: "¥",
};

export const MEMORY_TYPE_LABELS: Record<MemoryType, string> = {
  past_itinerary: "Past itinerary",
  saved_place: "Saved place",
  packing_list: "Packing list",
  budget_note: "Budget note",
  reflection: "Reflection",
};

export function formatMoney(amount: number | null | undefined, currency = "INR"): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) return "—";
  const sym = CURRENCY_SYMBOLS[currency.toUpperCase()] ?? `${currency.toUpperCase()} `;
  const rounded = Math.round(Number(amount));
  const locale = currency.toUpperCase() === "INR" ? "en-IN" : "en-US";
  return `${sym}${rounded.toLocaleString(locale)}`;
}
