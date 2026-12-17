"use client";

import React, { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { PlannerWorkspace } from "@/components/PlannerWorkspace";

function PlanPageContent() {
  const searchParams = useSearchParams();
  return <PlannerWorkspace initialTraceId={searchParams.get("trace")} />;
}

export default function PlanPage() {
  return (
    <Suspense fallback={<div className="p-8 font-mono text-xs text-dune">Loading planner…</div>}>
      <PlanPageContent />
    </Suspense>
  );
}
