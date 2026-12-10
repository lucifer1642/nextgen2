"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { Download, Search } from "lucide-react";
import GovShell from "@/components/GovShell";
import { api, fetchAuthorizedBlobUrl } from "@/services/api";

export default function HistoryPage() {
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [page, setPage] = useState(1);
  const pageSize = 12;

  const load = async () => {
    const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    if (search) params.set("search", search);
    if (category !== "ALL") params.set("category", category);
    if (statusFilter !== "ALL") params.set("status", statusFilter);
    const res = await api.getHistory(params);
    setItems(res.items);
    setTotal(res.total);
  };

  useEffect(() => {
    load();
  }, [page, category, statusFilter]);

  const downloadPdf = async (caseCode: string) => {
    const url = await fetchAuthorizedBlobUrl(`/api/reports/${caseCode}/pdf`);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${caseCode}_IDSecure_Report.pdf`;
    a.click();
  };

  return (
    <GovShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#0B2545]">Verification History</h1>
          <p className="text-sm text-slate-600">Search, filter, and download official PDF screening reports.</p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 grid grid-cols-1 md:grid-cols-4 gap-3">
          <div className="relative md:col-span-2">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && load()}
              placeholder="Search Case ID (IDS-...) or filename..."
              className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg"
            />
          </div>
          <select
            value={category}
            onChange={(e) => {
              setPage(1);
              setCategory(e.target.value);
            }}
            className="px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white"
          >
            <option value="ALL">All Categories</option>
            <option value="PASSPORT">Passport</option>
            <option value="AADHAAR">Aadhaar-style</option>
            <option value="PAN">PAN-style</option>
            <option value="DRIVING_LICENCE">Driving Licence</option>
            <option value="VOTER_ID">Voter ID</option>
          </select>
          <select
            value={statusFilter}
            onChange={(e) => {
              setPage(1);
              setStatusFilter(e.target.value);
            }}
            className="px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white"
          >
            <option value="ALL">All Statuses</option>
            <option value="REVIEW READY">REVIEW READY</option>
            <option value="MANUAL REVIEW REQUIRED">MANUAL REVIEW REQUIRED</option>
            <option value="INSUFFICIENT IMAGE QUALITY">INSUFFICIENT IMAGE QUALITY</option>
            <option value="UNSUPPORTED DOCUMENT">UNSUPPORTED DOCUMENT</option>
          </select>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Case ID</th>
                  <th className="px-5 py-3">Filename</th>
                  <th className="px-5 py-3">Category</th>
                  <th className="px-5 py-3">Screening Status</th>
                  <th className="px-5 py-3">Review Status</th>
                  <th className="px-5 py-3">PDF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.length ? (
                  items.map((c) => (
                    <tr key={c.case_code} className="hover:bg-slate-50">
                      <td className="px-5 py-3 font-mono text-xs font-semibold text-[#1E40AF]">
                        <Link href={`/cases/${c.case_code}`} className="hover:underline">
                          {c.case_code}
                        </Link>
                      </td>
                      <td className="px-5 py-3 text-xs text-slate-700">{c.original_filename}</td>
                      <td className="px-5 py-3 text-xs font-medium">{c.document_category}</td>
                      <td className="px-5 py-3 text-xs">{c.verification_status}</td>
                      <td className="px-5 py-3 text-xs">{c.review_status}</td>
                      <td className="px-5 py-3">
                        <button
                          onClick={() => downloadPdf(c.case_code)}
                          className="inline-flex items-center gap-1 text-xs font-semibold text-[#0B2545] hover:text-[#1E40AF]"
                        >
                          <Download className="w-3.5 h-3.5" />
                          PDF
                        </button>
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={6} className="px-5 py-8 text-center text-sm text-slate-400">
                      No matching verification records found.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="px-5 py-3 bg-slate-50 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600">
            <span>Total Records: {total}</span>
            <div className="flex gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="px-3 py-1 rounded border border-slate-300 bg-white disabled:opacity-40"
              >
                Prev
              </button>
              <button
                disabled={page * pageSize >= total}
                onClick={() => setPage((p) => p + 1)}
                className="px-3 py-1 rounded border border-slate-300 bg-white disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        </div>
      </div>
    </GovShell>
  );
}
