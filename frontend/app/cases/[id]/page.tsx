"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import CaseResultView from "@/components/CaseResultView";
import GovShell from "@/components/GovShell";
import { api } from "@/services/api";
import { VerificationCase } from "@/types";

export default function CaseDetailPage({ params }: { params: { id: string } }) {
  const [data, setData] = useState<VerificationCase | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getCase(params.id).then(setData).catch((e) => setError(e.message));
  }, [params.id]);

  return (
    <GovShell>
      <div className="space-y-4">
        <Link href="/history" className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#1E40AF] hover:underline">
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Verification History
        </Link>
        {error && <div className="p-4 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm">{error}</div>}
        {data ? (
          <CaseResultView initialCase={data} onCaseUpdated={setData} />
        ) : (
          !error && <div className="p-8 text-center text-sm text-slate-500">Loading case record...</div>
        )}
      </div>
    </GovShell>
  );
}
