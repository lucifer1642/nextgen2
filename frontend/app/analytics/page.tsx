"use client";

import React, { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import GovShell from "@/components/GovShell";
import { api } from "@/services/api";

export default function AnalyticsPage() {
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    api.getAnalytics().then(setData).catch(() => {});
  }, []);

  const evalData = data?.held_out_evaluation || {};
  const perfBars: Array<{ metric: string; val: number; test: number }> = evalData.bars || [];

  return (
    <GovShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#0B2545]">Analytics & Held-Out Benchmark Performance</h1>
          <p className="text-sm text-slate-600">
            Actual measured evaluation metrics from held-out test splits and live screening volume.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
            <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider mb-4">
              Held-Out Test Benchmark (%)
            </h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perfBars}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="metric" tick={{ fontSize: 10 }} interval={0} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="val" name="Validation" fill="#1E40AF" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="test" name="Held-out test" fill="#138808" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
            <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">
              Evaluation Summary Notes
            </h2>
            <p className="text-xs text-slate-600 leading-relaxed">{evalData.notes || "Run training/generate_metrics.py to populate held-out evaluation."}</p>
            <div className="grid grid-cols-2 gap-3 text-xs pt-2">
              <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                <div className="text-slate-500">Test Samples</div>
                <div className="text-lg font-bold text-[#0B2545]">{evalData.test_samples ?? 0}</div>
              </div>
              <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                <div className="text-slate-500">OCR Backend</div>
                <div className="text-lg font-bold text-[#0B2545] uppercase">{evalData.ocr?.backend ?? "N/A"}</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </GovShell>
  );
}
