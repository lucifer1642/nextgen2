"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileCheck2,
  FilePlus2,
  Files,
  RefreshCw,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import GovShell from "@/components/GovShell";
import Tilt3DCard from "@/components/Tilt3DCard";
import { api } from "@/services/api";
import { DashboardSummary } from "@/types";

export default function DashboardPage() {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getDashboardSummary();
      setData(res);
    } catch (e: any) {
      setError(e.message || "Failed to load dashboard");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <GovShell>
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-[#0B2545]">Screening Operations Dashboard</h1>
            <p className="text-sm text-slate-600">
              Live database telemetry from MongoDB verification records.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={load}
              className="btn-3d inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
            <Link
              href="/verify"
              className="btn-3d inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#1E40AF] hover:bg-[#1E3A8A] text-white text-xs font-semibold"
            >
              <FilePlus2 className="w-4 h-4" />
              New Document Screening
            </Link>
          </div>
        </div>

        {error && (
          <div className="p-4 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm">{error}</div>
        )}

        {/* 3D KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
          {[
            { label: "Total Processed", value: data?.total_processed ?? 0, icon: Files, accent: "border-l-[#1E40AF]" },
            { label: "Awaiting Review", value: data?.awaiting_review ?? 0, icon: Clock, accent: "border-l-[#FF9933]" },
            { label: "Completed Reviews", value: data?.completed_screenings ?? 0, icon: CheckCircle2, accent: "border-l-[#138808]" },
            { label: "Processing Errors", value: data?.processing_errors ?? 0, icon: AlertTriangle, accent: "border-l-red-600" },
            { label: "Avg Latency", value: `${data?.avg_processing_time_ms ?? 0} ms`, icon: FileCheck2, accent: "border-l-[#0B2545]" },
          ].map((card, idx) => {
            const Icon = card.icon;
            return (
              <Tilt3DCard key={card.label} intensity={9}>
                <div
                  style={{ animationDelay: `${idx * 70}ms` }}
                  className={`animate-reveal-3d card-3d-surface bg-white/95 backdrop-blur rounded-xl p-4 shadow-md border border-slate-200 border-l-4 ${card.accent}`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">{card.label}</span>
                    <Icon className="w-4 h-4 text-slate-400" />
                  </div>
                  <div className="mt-2 text-2xl font-bold text-[#0B2545]">{loading ? "—" : card.value}</div>
                </div>
              </Tilt3DCard>
            );
          })}
        </div>

        {/* 3D Charts */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Tilt3DCard intensity={4}>
            <div className="card-3d-surface bg-white rounded-xl p-5 shadow-md border border-slate-200">
              <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider mb-4">
                Document Category Distribution
              </h2>
              <div className="h-64">
                {data && data.category_distribution.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.category_distribution}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="value" fill="#1E40AF" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-sm text-slate-400">
                    No documents processed yet. Start a screening to populate charts.
                  </div>
                )}
              </div>
            </div>
          </Tilt3DCard>

          <Tilt3DCard intensity={4}>
            <div className="card-3d-surface bg-white rounded-xl p-5 shadow-md border border-slate-200">
              <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider mb-4">
                Daily Screening Activity
              </h2>
              <div className="h-64">
                {data && data.daily_activity.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={data.daily_activity}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Area type="monotone" dataKey="count" stroke="#0B2545" fill="#93C5FD" />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-sm text-slate-400">
                    No daily activity recorded yet.
                  </div>
                )}
              </div>
            </div>
          </Tilt3DCard>
        </div>

        {/* Recent Cases */}
        <div className="card-3d-surface bg-white rounded-xl shadow-md border border-slate-200 overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">Recent Screening Cases</h2>
            <Link href="/history" className="text-xs font-semibold text-[#1E40AF] hover:underline">
              View All History →
            </Link>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Case ID</th>
                  <th className="px-5 py-3">Category</th>
                  <th className="px-5 py-3">Screening Status</th>
                  <th className="px-5 py-3">Officer Review</th>
                  <th className="px-5 py-3">Confidence</th>
                  <th className="px-5 py-3">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data?.recent_cases.length ? (
                  data.recent_cases.map((c) => (
                    <tr key={c.case_code} className="hover:bg-blue-50/50 transition-colors">
                      <td className="px-5 py-3 font-mono text-xs font-semibold text-[#1E40AF]">
                        <Link href={`/cases/${c.case_code}`} className="hover:underline">
                          {c.case_code}
                        </Link>
                      </td>
                      <td className="px-5 py-3 text-xs font-medium">{c.document_category}</td>
                      <td className="px-5 py-3 text-xs">
                        <span className="px-2 py-0.5 rounded-full bg-blue-50 text-[#1E40AF] font-semibold">
                          {c.verification_status}
                        </span>
                      </td>
                      <td className="px-5 py-3 text-xs">{c.review_status}</td>
                      <td className="px-5 py-3 text-xs">{(c.overall_confidence * 100).toFixed(1)}%</td>
                      <td className="px-5 py-3 text-xs text-slate-500">{c.processing_time_ms} ms</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={6} className="px-5 py-8 text-center text-sm text-slate-400">
                      No screening cases recorded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </GovShell>
  );
}
