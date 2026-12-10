"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ChevronLeft, ChevronRight, Download, Search, SearchX } from "lucide-react";
import AppShell, { useUser } from "@/components/AppShell";
import { api, fetchAuthorizedBlobUrl } from "@/services/api";
import {
  Button,
  Card,
  cn,
  EmptyState,
  inputClass,
  PageHeader,
  StatusBadge,
  tableClass,
  tdClass,
  theadClass,
  thClass,
  timeAgo,
  titleCase,
  trClass,
} from "@/components/ui";

export default function CaseList({ queue = false }: { queue?: boolean }) {
  const user = useUser();
  const isOfficer = user?.role === "Verification Officer";
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [reviewFilter, setReviewFilter] = useState(queue ? "AWAITING_REVIEW" : "ALL");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const pageSize = 12;

  const load = async () => {
    setLoading(true);
    const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    if (search) params.set("search", search);
    if (category !== "ALL") params.set("category", category);
    if (statusFilter !== "ALL") params.set("status", statusFilter);
    if (reviewFilter !== "ALL") params.set("review", reviewFilter);
    try {
      const res = await api.getHistory(params);
      setItems(res.items);
      setTotal(res.total);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, category, statusFilter, reviewFilter]);

  const downloadPdf = async (caseCode: string) => {
    const url = await fetchAuthorizedBlobUrl(`/api/reports/${caseCode}/pdf`);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${caseCode}_IDSecure_Report.pdf`;
    a.click();
  };

  const from = total ? (page - 1) * pageSize + 1 : 0;
  const to = Math.min(page * pageSize, total);
  const title = queue ? "Review queue" : isOfficer ? "My cases" : "All cases";
  const description = queue
    ? "Cases officers have submitted and that are waiting for your decision."
    : isOfficer
    ? "Everything you have screened, where it is in review, and what the reviewer decided."
    : "Every screening across all officers, with its review status.";

  return (
    <AppShell>
      <div className="space-y-6">
        <PageHeader eyebrow={queue ? "Reviewer workflow" : undefined} title={title} description={description} />

        <Card className="overflow-hidden">
          <div className="flex flex-col gap-3 border-b border-zinc-100 p-4 lg:flex-row lg:items-center">
            <form
              className="relative flex-1"
              onSubmit={(e) => {
                e.preventDefault();
                setPage(1);
                load();
              }}
            >
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-400" />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search by case ID or filename, then press Enter"
                className={cn(inputClass, "pl-9")}
                aria-label="Search cases"
              />
            </form>
            {!queue && (
              <select
                value={reviewFilter}
                onChange={(e) => {
                  setPage(1);
                  setReviewFilter(e.target.value);
                }}
                className={cn(inputClass, "lg:w-52")}
                aria-label="Filter by review stage"
              >
                <option value="ALL">Every review stage</option>
                <option value="DRAFT">Draft · not submitted</option>
                <option value="AWAITING_REVIEW">Awaiting reviewer</option>
                <option value="RETURNED">Returned to officer</option>
                <option value="APPROVED">Approved</option>
                <option value="REJECTED">Rejected</option>
              </select>
            )}
            <select
              value={category}
              onChange={(e) => {
                setPage(1);
                setCategory(e.target.value);
              }}
              className={cn(inputClass, "lg:w-44")}
              aria-label="Filter by category"
            >
              <option value="ALL">All categories</option>
              <option value="PASSPORT">Passport</option>
              <option value="VISA">Visa</option>
              <option value="IDENTITY DOCUMENT">Identity document</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => {
                setPage(1);
                setStatusFilter(e.target.value);
              }}
              className={cn(inputClass, "lg:w-52")}
              aria-label="Filter by AI result"
            >
              <option value="ALL">Any AI result</option>
              <option value="REVIEW READY">Review ready</option>
              <option value="MANUAL REVIEW REQUIRED">Manual review required</option>
              <option value="INSUFFICIENT IMAGE QUALITY">Insufficient image quality</option>
              <option value="UNSUPPORTED DOCUMENT">Unsupported document</option>
            </select>
          </div>

          <div className="overflow-x-auto">
            <table className={tableClass}>
              <thead className={theadClass}>
                <tr>
                  <th className={thClass}>Case</th>
                  {!isOfficer && <th className={thClass}>Officer</th>}
                  <th className={thClass}>Category</th>
                  <th className={thClass}>AI result</th>
                  <th className={thClass}>Review stage</th>
                  <th className={thClass}>Last update</th>
                  <th className={cn(thClass, "text-right")}>{queue ? "" : "Report"}</th>
                </tr>
              </thead>
              <tbody className={cn(loading && "opacity-60 transition-opacity")}>
                {items.length ? (
                  items.map((c) => (
                    <tr key={c.case_code} className={trClass}>
                      <td className={tdClass}>
                        <Link href={`/cases/${c.case_code}`} className="font-mono text-[12px] font-medium text-brand-600 hover:text-brand-700 hover:underline">
                          {c.case_code}
                        </Link>
                        <div className="max-w-[200px] truncate text-[11px] text-zinc-400" title={c.original_filename}>
                          {c.original_filename}
                        </div>
                      </td>
                      {!isOfficer && <td className={cn(tdClass, "text-zinc-700")}>{c.created_by_name}</td>}
                      <td className={tdClass}>{titleCase(c.document_category)}</td>
                      <td className={tdClass}>
                        <StatusBadge status={c.verification_status} />
                      </td>
                      <td className={tdClass}>
                        <StatusBadge status={c.review_status} />
                      </td>
                      <td className={cn(tdClass, "whitespace-nowrap text-zinc-500")}>{timeAgo(c.updated_at || c.created_at)}</td>
                      <td className={cn(tdClass, "text-right")}>
                        {queue ? (
                          <Link href={`/cases/${c.case_code}`} className="inline-flex h-8 items-center rounded-lg px-3 text-[13px] font-medium text-white btn-glow">
                            Review
                          </Link>
                        ) : (
                          <Button variant="ghost" size="sm" onClick={() => downloadPdf(c.case_code)} aria-label={`Download PDF report for ${c.case_code}`}>
                            <Download className="h-3.5 w-3.5" />
                            PDF
                          </Button>
                        )}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={7}>
                      <EmptyState
                        icon={<SearchX className="h-4 w-4" />}
                        title={loading ? "Loading cases…" : queue ? "The queue is empty" : "No matching cases"}
                        description={loading ? undefined : queue ? "New submissions from officers appear here." : "Try another search or clear the filters."}
                      />
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between border-t border-zinc-100 px-5 py-3 text-[13px] text-zinc-500">
            <span className="tabular">{total ? `${from}–${to} of ${total} cases` : "0 cases"}</span>
            <div className="flex gap-1.5">
              <Button variant="secondary" size="sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} aria-label="Previous page">
                <ChevronLeft className="h-4 w-4" />
              </Button>
              <Button variant="secondary" size="sm" disabled={page * pageSize >= total} onClick={() => setPage((p) => p + 1)} aria-label="Next page">
                <ChevronRight className="h-4 w-4" />
              </Button>
            </div>
          </div>
        </Card>
      </div>
    </AppShell>
  );
}
