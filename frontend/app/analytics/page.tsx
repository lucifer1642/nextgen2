"use client";

import React, { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, Database, ScanText } from "lucide-react";
import AppShell from "@/components/AppShell";
import { api } from "@/services/api";
import { Card, CardHeader, EmptyState, PageHeader } from "@/components/ui";

const axis = { fontSize: 11, fill: "#71717A" };

export default function AnalyticsPage() {
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    api.getAnalytics().then(setData).catch(() => {});
  }, []);

  const evalData = data?.held_out_evaluation || {};
  const perfBars: Array<{ metric: string; val: number; test: number }> = evalData.bars || [];

  return (
    <AppShell>
      <div className="space-y-6">
        <PageHeader title="Analytics" description="Validation and held-out test scores for every model, measured on data the models never saw." />

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.6fr_1fr]">
          <Card>
            <CardHeader title="Validation vs held-out test" description="Score in percent (AUC, mAP50 or TAR, depending on the model)" />
            <div className="h-80 p-4">
              {perfBars.length ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={perfBars} margin={{ top: 8, right: 8, left: -16, bottom: 32 }} barGap={3}>
                    <CartesianGrid vertical={false} stroke="#F4F4F5" />
                    <XAxis dataKey="metric" tick={axis} axisLine={false} tickLine={false} interval={0} angle={-20} textAnchor="end" height={56} />
                    <YAxis domain={[0, 100]} tick={axis} axisLine={false} tickLine={false} />
                    <Tooltip cursor={{ fill: "#F4F4F5" }} contentStyle={{ borderRadius: 8, border: "1px solid #E4E4E7", fontSize: 12 }} />
                    <Legend iconType="circle" wrapperStyle={{ fontSize: 12, paddingTop: 8 }} verticalAlign="top" align="right" />
                    <Bar dataKey="val" name="Validation" fill="#A5B4FC" radius={[4, 4, 0, 0]} maxBarSize={28} />
                    <Bar dataKey="test" name="Held-out test" fill="#4F46E5" radius={[4, 4, 0, 0]} maxBarSize={28} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <EmptyState icon={<BarChart3 className="h-4 w-4" />} title="No evaluation data" description="Held-out metrics appear once the models' metrics files are present." />
              )}
            </div>
          </Card>

          <div className="space-y-6">
            <Card>
              <CardHeader title="About these numbers" />
              <p className="px-5 py-4 text-[13px] leading-relaxed text-zinc-600">
                {evalData.notes || "Held-out results are read from each model's own metrics file."}
              </p>
            </Card>
            <div className="grid grid-cols-2 gap-4">
              <Card className="p-4">
                <div className="flex items-center gap-2 text-[13px] text-zinc-500">
                  <Database className="h-3.5 w-3.5" />
                  Test samples
                </div>
                <div className="mt-2 text-2xl font-semibold tracking-tight text-zinc-950 tabular">{(evalData.test_samples ?? 0).toLocaleString()}</div>
              </Card>
              <Card className="p-4">
                <div className="flex items-center gap-2 text-[13px] text-zinc-500">
                  <ScanText className="h-3.5 w-3.5" />
                  OCR engine
                </div>
                <div className="mt-2 truncate text-lg font-semibold tracking-tight text-zinc-950">{evalData.ocr?.backend ?? "—"}</div>
              </Card>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
