"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, Loader2 } from "lucide-react";
import CaseResultView from "@/components/CaseResultView";
import AppShell from "@/components/AppShell";
import { api } from "@/services/api";
import { VerificationCase } from "@/types";
import { Alert } from "@/components/ui";

export default function CaseDetailPage({ params }: { params: { id: string } }) {
  const [data, setData] = useState<VerificationCase | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getCase(params.id).then(setData).catch((e) => setError(e.message));
  }, [params.id]);

  return (
    <AppShell>
      <div className="space-y-5">
        <Link href="/history" className="inline-flex items-center gap-1.5 text-[13px] text-zinc-500 transition-colors hover:text-zinc-900">
          <ArrowLeft className="h-4 w-4" />
          Case history
        </Link>
        {error && <Alert>{error}</Alert>}
        {data ? (
          <CaseResultView initialCase={data} onCaseUpdated={setData} />
        ) : (
          !error && (
            <div className="flex items-center justify-center gap-2 py-24 text-sm text-zinc-500">
              <Loader2 className="h-4 w-4 animate-spin" />
              Loading case…
            </div>
          )
        )}
      </div>
    </AppShell>
  );
}
