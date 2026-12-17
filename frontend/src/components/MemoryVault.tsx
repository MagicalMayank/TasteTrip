"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Check,
  Database,
  Download,
  Edit3,
  Plus,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Trash2,
  UserCheck,
  X,
} from "lucide-react";
import { useAppSession } from "@/components/AppShell";
import {
  createMemory,
  deleteAllUserData,
  deleteMemory,
  exportUserData,
  fetchMemories,
  fetchProfile,
  resetAllDemoSeed,
  saveProfile,
  updateMemory,
} from "@/lib/api";
import {
  DIETARY_CATALOG,
  DISLIKE_CATALOG,
  LuggageStyle,
  MEMORY_TYPE_LABELS,
  MemoryCreate,
  MemoryDoc,
  MemoryType,
  Pace,
  StayStyle,
  UserProfile,
} from "@/types/tastetrip";

interface MemoryVaultProps {
  defaultTab?: "memories" | "profile";
}

export function MemoryVault({ defaultTab = "memories" }: MemoryVaultProps) {
  const { mode, userId } = useAppSession();
  const [tab, setTab] = useState<"memories" | "profile">(defaultTab);

  // Memories state
  const [memories, setMemories] = useState<MemoryDoc[]>([]);
  const [docFilter, setDocFilter] = useState<MemoryType | "all">("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [loadingMem, setLoadingMem] = useState(true);
  const [memError, setMemError] = useState<string | null>(null);

  // Create/Edit modal state
  const [modalOpen, setModalOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [formType, setFormType] = useState<MemoryType>("saved_place");
  const [formTitle, setFormTitle] = useState("");
  const [formText, setFormText] = useState("");
  const [formCityOrDest, setFormCityOrDest] = useState("");
  const [formExtra, setFormExtra] = useState("");

  // Profile state
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const loadMemories = useCallback(async () => {
    setLoadingMem(true);
    setMemError(null);
    try {
      const list = await fetchMemories(userId, mode, {
        docType: docFilter,
        query: searchQuery,
      });
      setMemories(list);
    } catch (err) {
      setMemError(err instanceof Error ? err.message : "Failed to load memories");
    } finally {
      setLoadingMem(false);
    }
  }, [userId, mode, docFilter, searchQuery]);

  const loadProfile = useCallback(async () => {
    try {
      const p = await fetchProfile(userId, mode);
      setProfile(p);
    } catch {
      // ignore if unreachable
    }
  }, [userId, mode]);

  useEffect(() => {
    loadMemories();
  }, [loadMemories]);

  useEffect(() => {
    loadProfile();
  }, [loadProfile]);

  const handleToggleActive = async (mem: MemoryDoc) => {
    await updateMemory(userId, mem.memory_id, { active: !mem.active }, mode);
    loadMemories();
  };

  const handleDeleteMemory = async (memoryId: string) => {
    await deleteMemory(userId, memoryId, mode);
    loadMemories();
  };

  const openCreateModal = () => {
    setEditingId(null);
    setFormType("saved_place");
    setFormTitle("");
    setFormText("");
    setFormCityOrDest("");
    setFormExtra("");
    setModalOpen(true);
  };

  const openEditModal = (mem: MemoryDoc) => {
    setEditingId(mem.memory_id);
    setFormType(mem.doc_type);
    setFormTitle(mem.title);
    setFormText(mem.text);
    setFormCityOrDest(
      String(mem.metadata.destination || mem.metadata.city || mem.metadata.trip_type || "")
    );
    setFormExtra(
      String(mem.metadata.season || mem.metadata.category || mem.metadata.sentiment || "")
    );
    setModalOpen(true);
  };

  const handleSaveMemoryModal = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formTitle.trim()) return;

    const place = formCityOrDest.trim() || "India";
    let metadata: Record<string, unknown> = {};
    if (formType === "saved_place") {
      metadata = { city: place, category: formExtra.trim() || "cafe", vibe_tags: [] };
    } else if (formType === "past_itinerary") {
      metadata = {
        destination: place,
        season: formExtra.trim() || "winter",
        budget_tier: "mid",
        pace: "balanced",
        rating: 5,
      };
    } else if (formType === "packing_list") {
      metadata = {
        trip_type: place,
        season: formExtra.trim() || "winter",
        duration_days: 4,
      };
    } else if (formType === "budget_note") {
      metadata = {
        destination: place,
        currency: profile?.currency || "INR",
        daily_avg: profile?.daily_budget || 4000,
        splurge_items: [],
      };
    } else {
      metadata = {
        destination: place,
        sentiment: ["positive", "mixed", "negative"].includes(formExtra.trim())
          ? formExtra.trim()
          : "positive",
      };
    }

    if (editingId) {
      await updateMemory(
        userId,
        editingId,
        { title: formTitle.trim(), text: formText.trim(), metadata },
        mode
      );
    } else {
      const payload: MemoryCreate = {
        doc_type: formType,
        title: formTitle.trim(),
        text: formText.trim(),
        metadata,
      };
      await createMemory(userId, payload, mode);
    }
    setModalOpen(false);
    loadMemories();
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!profile) return;
    const saved = await saveProfile(userId, profile, mode);
    setProfile(saved);
    setSavedNotice("Profile constraints saved.");
    setTimeout(() => setSavedNotice(null), 2600);
  };

  const handleExport = async () => {
    const data = await exportUserData(userId, mode);
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tastetrip-${userId}-export.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDeleteAll = async () => {
    await deleteAllUserData(userId, mode);
    await loadMemories();
    await loadProfile();
    setSavedNotice("All profile preferences and memories cleared for this user.");
    setTimeout(() => setSavedNotice(null), 3000);
  };

  const handleResetDemo = async () => {
    resetAllDemoSeed();
    await loadMemories();
    await loadProfile();
    setSavedNotice("Restored original 3 personas & 24 seeded travel memories.");
    setTimeout(() => setSavedNotice(null), 3000);
  };

  const toggleProfileList = (field: "dislikes" | "dietary_restrictions", slug: string) => {
    if (!profile) return;
    const current = profile[field];
    const next = current.includes(slug)
      ? current.filter((x) => x !== slug)
      : [...current, slug];
    setProfile({ ...profile, [field]: next });
  };

  return (
    <div className="px-5 py-8 sm:px-8 sm:py-10">
      {/* Header + Sub-tabs */}
      <div className="flex flex-col gap-4 border-b border-milk-choc/70 pb-6 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-dune">
            RAG VAULT &amp; CONSTRAINTS / USER: {userId.toUpperCase()}
          </p>
          <h1 className="mt-1 font-display text-5xl font-bold uppercase tracking-wide text-sand-light">
            TRAVEL MEMORY &amp; PROFILE
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setTab("memories")}
            className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition-colors ${
              tab === "memories"
                ? "bg-caramel text-espresso font-semibold"
                : "border border-milk-choc bg-cocoa text-sand hover:border-caramel/60"
            }`}
          >
            <Database className="h-4 w-4" />
            <span>Memories ({memories.length})</span>
          </button>
          <button
            type="button"
            onClick={() => setTab("profile")}
            className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition-colors ${
              tab === "profile"
                ? "bg-caramel text-espresso font-semibold"
                : "border border-milk-choc bg-cocoa text-sand hover:border-caramel/60"
            }`}
          >
            <SlidersHorizontal className="h-4 w-4" />
            <span>Profile &amp; Data</span>
          </button>
        </div>
      </div>

      {savedNotice && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-verified/50 bg-verified/15 px-4 py-2.5 text-sm text-verified">
          <Check className="h-4 w-4" />
          <span>{savedNotice}</span>
        </div>
      )}

      {tab === "memories" && (
        <div className="mt-6 space-y-6">
          {/* Search + Type Filters + Add */}
          <div className="cocoa-panel flex flex-col gap-4 p-4">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-dune" />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder='Ask your memory (e.g. "cold weather", "Udaipur", "cafe")'
                  className="w-full rounded-full border border-milk-choc bg-chocolate/90 py-2.5 pl-10 pr-4 text-sm text-sand-light placeholder:text-dune/60 focus:border-caramel focus:outline-none"
                />
              </div>
              <button
                type="button"
                onClick={openCreateModal}
                className="cta-caramel-pill inline-flex shrink-0 items-center justify-center gap-1.5 rounded-full px-5 py-2.5 text-sm font-bold"
              >
                <Plus className="h-4 w-4" />
                <span>Add Memory</span>
              </button>
            </div>

            <div className="flex flex-wrap gap-2">
              {(["all", "past_itinerary", "saved_place", "packing_list", "budget_note", "reflection"] as const).map(
                (t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setDocFilter(t)}
                    className={`rounded-full px-3.5 py-1 font-mono text-xs uppercase tracking-wider transition-colors ${
                      docFilter === t
                        ? "bg-milk-choc text-sand-light ring-1 ring-caramel/60"
                        : "bg-chocolate/70 text-dune hover:text-sand"
                    }`}
                  >
                    {t === "all" ? "All types" : MEMORY_TYPE_LABELS[t]}
                  </button>
                )
              )}
            </div>
          </div>

          {memError && (
            <div className="rounded-xl border border-violation/50 bg-violation/15 p-4 text-sm text-sand-light">
              {memError}
            </div>
          )}

          {loadingMem ? (
            <div className="py-12 text-center font-mono text-xs uppercase tracking-widest text-dune">
              Loading memories…
            </div>
          ) : memories.length === 0 ? (
            <div className="cocoa-panel p-8 text-center">
              <p className="text-base text-sand">No memories match your current filter.</p>
              {mode === "demo" && (
                <button
                  type="button"
                  onClick={handleResetDemo}
                  className="mt-4 inline-flex items-center gap-1.5 rounded-full border border-caramel/50 px-4 py-2 font-mono text-xs uppercase text-caramel hover:bg-milk-choc/40"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Restore Seeded Memories
                </button>
              )}
            </div>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              {memories.map((mem) => (
                <article
                  key={mem.memory_id}
                  className={`cocoa-panel cocoa-panel-hover flex flex-col justify-between p-5 ${
                    !mem.active ? "opacity-55" : ""
                  }`}
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <span className="font-mono text-[11px] uppercase tracking-wider text-caramel">
                        {MEMORY_TYPE_LABELS[mem.doc_type]} · {mem.date.slice(0, 10)}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleToggleActive(mem)}
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider transition-colors ${
                          mem.active
                            ? "border-verified/50 bg-verified/15 text-verified"
                            : "border-milk-choc bg-chocolate text-dune"
                        }`}
                        title="Toggle whether the planner can retrieve this memory"
                      >
                        {mem.active ? "Use in planning: ON" : "Paused"}
                      </button>
                    </div>

                    <h3 className="mt-2 text-lg font-semibold text-sand-light">{mem.title}</h3>
                    <p className="mt-1.5 text-sm leading-relaxed text-sand/85">{mem.text}</p>

                    {/* Packing groups preview */}
                    {Object.keys(mem.groups || {}).length > 0 && (
                      <div className="mt-3 space-y-1.5 rounded-xl bg-chocolate/70 p-3 text-xs">
                        {Object.entries(mem.groups).map(([group, items]) => (
                          <div key={group}>
                            <span className="font-mono text-[10px] uppercase tracking-wider text-caramel">
                              {group}:{" "}
                            </span>
                            <span className="text-sand/85">{items.join(", ")}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Metadata chips */}
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {Object.entries(mem.metadata || {})
                        .filter(([k]) => !["date"].includes(k))
                        .slice(0, 5)
                        .map(([k, v]) => (
                          <span
                            key={k}
                            className="rounded-md bg-chocolate px-2 py-0.5 font-mono text-[10px] text-dune"
                          >
                            {k}: {Array.isArray(v) ? v.join(", ") : String(v)}
                          </span>
                        ))}
                    </div>
                  </div>

                  <div className="mt-4 flex items-center justify-between border-t border-sand/10 pt-3">
                    <span className="font-mono text-[10px] text-dune">{mem.memory_id}</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => openEditModal(mem)}
                        className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs text-sand hover:bg-milk-choc/50"
                      >
                        <Edit3 className="h-3.5 w-3.5 text-caramel" />
                        Edit
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDeleteMemory(mem.memory_id)}
                        className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs text-violation hover:bg-violation/15"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete
                      </button>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === "profile" && profile && (
        <form onSubmit={handleSaveProfile} className="mt-6 space-y-6">
          <div className="cocoa-panel p-6">
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-[0.16em] text-dune">
              <UserCheck className="h-4 w-4 text-caramel" />
              <span>HARD CONSTRAINTS / STRUCTURED SQLITE PROFILE</span>
            </div>

            <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Display name</label>
                <input
                  type="text"
                  value={profile.display_name}
                  onChange={(e) => setProfile({ ...profile, display_name: e.target.value })}
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                />
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Home city</label>
                <input
                  type="text"
                  value={profile.home_city || ""}
                  onChange={(e) => setProfile({ ...profile, home_city: e.target.value || null })}
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                />
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">
                  Daily budget ({profile.currency})
                </label>
                <input
                  type="number"
                  min={0}
                  value={profile.daily_budget}
                  onChange={(e) =>
                    setProfile({ ...profile, daily_budget: Number(e.target.value) || 0 })
                  }
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                />
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Pace</label>
                <select
                  value={profile.pace}
                  onChange={(e) => setProfile({ ...profile, pace: e.target.value as Pace })}
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                >
                  <option value="relaxed">Relaxed</option>
                  <option value="balanced">Balanced</option>
                  <option value="packed">Packed</option>
                </select>
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Stay style</label>
                <select
                  value={profile.stay_style}
                  onChange={(e) =>
                    setProfile({ ...profile, stay_style: e.target.value as StayStyle })
                  }
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                >
                  <option value="boutique">Boutique</option>
                  <option value="hostel">Hostel</option>
                  <option value="hotel">Hotel</option>
                  <option value="homestay">Homestay</option>
                </select>
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Luggage</label>
                <select
                  value={profile.luggage_style}
                  onChange={(e) =>
                    setProfile({ ...profile, luggage_style: e.target.value as LuggageStyle })
                  }
                  className="mt-1.5 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                >
                  <option value="carry-on">Carry-on only (≤ 7 kg)</option>
                  <option value="check-in">Check-in (≤ 20 kg)</option>
                </select>
              </div>
            </div>

            {/* Dislike Chips */}
            <div className="mt-6">
              <p className="font-mono text-xs uppercase tracking-wider text-dune">
                Dislikes (hard-enforced exclusions)
              </p>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {Object.entries(DISLIKE_CATALOG).map(([slug, label]) => {
                  const active = profile.dislikes.includes(slug);
                  return (
                    <button
                      key={slug}
                      type="button"
                      onClick={() => toggleProfileList("dislikes", slug)}
                      className={`rounded-full border px-3.5 py-1 text-xs font-medium transition-colors ${
                        active
                          ? "border-caramel bg-caramel/20 text-sand-light"
                          : "border-milk-choc bg-chocolate/70 text-dune hover:text-sand"
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dietary Chips */}
            <div className="mt-6">
              <p className="font-mono text-xs uppercase tracking-wider text-dune">
                Dietary restrictions
              </p>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {Object.entries(DIETARY_CATALOG).map(([slug, label]) => {
                  const active = profile.dietary_restrictions.includes(slug);
                  return (
                    <button
                      key={slug}
                      type="button"
                      onClick={() => toggleProfileList("dietary_restrictions", slug)}
                      className={`rounded-full border px-3.5 py-1 text-xs font-medium transition-colors ${
                        active
                          ? "border-verified bg-verified/20 text-verified"
                          : "border-milk-choc bg-chocolate/70 text-dune hover:text-sand"
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-sand/10 pt-5">
              <button
                type="submit"
                className="cta-caramel-pill rounded-full px-6 py-2.5 text-sm font-bold"
              >
                Save Constraints
              </button>

              <div className="flex flex-wrap gap-2">
                {mode === "demo" && (
                  <button
                    type="button"
                    onClick={handleResetDemo}
                    className="inline-flex items-center gap-1.5 rounded-full border border-milk-choc bg-chocolate px-4 py-2 text-xs text-sand hover:border-caramel/50"
                  >
                    <RotateCcw className="h-3.5 w-3.5 text-caramel" />
                    Reset Seed Data
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleExport}
                  className="inline-flex items-center gap-1.5 rounded-full border border-milk-choc bg-chocolate px-4 py-2 text-xs text-sand hover:border-caramel/50"
                >
                  <Download className="h-3.5 w-3.5 text-caramel" />
                  Export JSON
                </button>
                <button
                  type="button"
                  onClick={handleDeleteAll}
                  className="inline-flex items-center gap-1.5 rounded-full border border-violation/50 bg-violation/15 px-4 py-2 text-xs text-violation hover:bg-violation/25"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Delete All Data
                </button>
              </div>
            </div>
          </div>
        </form>
      )}

      {/* Create / Edit Memory Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-espresso/80 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
        >
          <form
            onSubmit={handleSaveMemoryModal}
            className="cocoa-panel w-full max-w-lg space-y-4 border-caramel/40 p-6"
          >
            <div className="flex items-center justify-between">
              <h2 className="font-display text-3xl font-bold uppercase text-sand-light">
                {editingId ? "Edit Travel Memory" : "New Travel Memory"}
              </h2>
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="rounded-full p-1.5 text-dune hover:bg-milk-choc/50 hover:text-sand-light"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {!editingId && (
              <div>
                <label className="block font-mono text-xs uppercase text-dune">Memory Type</label>
                <select
                  value={formType}
                  onChange={(e) => setFormType(e.target.value as MemoryType)}
                  className="mt-1 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                >
                  {Object.entries(MEMORY_TYPE_LABELS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div>
              <label className="block font-mono text-xs uppercase text-dune">Title</label>
              <input
                type="text"
                required
                value={formTitle}
                onChange={(e) => setFormTitle(e.target.value)}
                placeholder="e.g. Jaipur Courtyard Cafe"
                className="mt-1 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
              />
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="block font-mono text-xs uppercase text-dune">
                  {formType === "saved_place"
                    ? "City"
                    : formType === "packing_list"
                      ? "Trip type"
                      : "Destination"}
                </label>
                <input
                  type="text"
                  value={formCityOrDest}
                  onChange={(e) => setFormCityOrDest(e.target.value)}
                  placeholder="e.g. Jaipur"
                  className="mt-1 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                />
              </div>
              <div>
                <label className="block font-mono text-xs uppercase text-dune">
                  {formType === "saved_place"
                    ? "Category (cafe/stay/food)"
                    : formType === "reflection"
                      ? "Sentiment (positive/mixed)"
                      : "Season"}
                </label>
                <input
                  type="text"
                  value={formExtra}
                  onChange={(e) => setFormExtra(e.target.value)}
                  placeholder="e.g. winter or cafe"
                  className="mt-1 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
                />
              </div>
            </div>

            <div>
              <label className="block font-mono text-xs uppercase text-dune">Details</label>
              <textarea
                rows={4}
                value={formText}
                onChange={(e) => setFormText(e.target.value)}
                placeholder="What you liked, avoided, spent, or packed..."
                className="mt-1 w-full rounded-xl border border-milk-choc bg-chocolate px-3.5 py-2 text-sm text-sand-light"
              />
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="rounded-full border border-milk-choc px-4 py-2 text-sm text-sand hover:bg-milk-choc/40"
              >
                Cancel
              </button>
              <button type="submit" className="cta-caramel-pill rounded-full px-5 py-2 text-sm font-bold">
                {editingId ? "Save Changes" : "Create Memory"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
