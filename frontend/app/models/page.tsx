"use client";

import React, { useEffect, useState } from "react";
import GovShell from "@/components/GovShell";
import { api, API_BASE } from "@/services/api";

export default function ModelsPage() {
  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);

  useEffect(() => {
    api.getModels().then((r) => {
      setModels(r.models);
      setDatasets(r.datasets);
    }).catch(() => {});
  }, []);

  return (
    <GovShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#0B2545]">Model Monitoring & Registry</h1>
          <p className="text-sm text-slate-600">Active AI model versions, dataset provenance, and measured test performance.</p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 font-bold text-sm text-[#0B2545] uppercase tracking-wider">
            Active Inference Models
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-5 py-3">Model</th>
                  <th className="px-5 py-3">Version</th>
                  <th className="px-5 py-3">Dataset</th>
                  <th className="px-5 py-3">Metric</th>
                  <th className="px-5 py-3">Val Score</th>
                  <th className="px-5 py-3">Test Score</th>
                  <th className="px-5 py-3">Avg Latency</th>
                  <th className="px-5 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {models.map((m) => (
                  <tr key={m.id}>
                    <td className="px-5 py-3 font-semibold text-xs text-[#0B2545]">{m.model_name}</td>
                    <td className="px-5 py-3 font-mono text-xs">{m.version}</td>
                    <td className="px-5 py-3 text-xs">{m.dataset_version}</td>
                    <td className="px-5 py-3 text-xs">{m.metric}</td>
                    <td className="px-5 py-3 text-xs">{m.val_score == null ? "—" : `${(Number(m.val_score) * 100).toFixed(1)}%`}</td>
                    <td className="px-5 py-3 text-xs">{m.test_score == null ? "—" : `${(Number(m.test_score) * 100).toFixed(1)}%`}</td>
                    <td className="px-5 py-3 text-xs">{m.avg_inference_ms} ms</td>
                    <td className="px-5 py-3 text-xs">
                      <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 font-bold">{m.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {models.filter((m) => m.plots?.length).map((m) => (
          <div key={`plots-${m.id}`} className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
            <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">{m.model_name}: training & evaluation</h2>
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              {m.plots.map((p: string) => (
                <a key={p} href={`${API_BASE}${p}`} target="_blank" rel="noreferrer">
                  <img src={`${API_BASE}${p}`} alt={p} className="w-full rounded border border-slate-200 bg-white" />
                </a>
              ))}
            </div>
          </div>
        ))}

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-2">
          <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">Registered Dataset Versions</h2>
          {datasets.map((d) => (
            <div key={d.id} className="text-xs text-slate-700 flex items-center justify-between py-2 border-b last:border-0 border-slate-100">
              <span><strong>{d.name}</strong> ({d.version})</span>
              <span>Total Images: <b>{d.total_images}</b> | Splits: <code>{d.splits_summary}</code></span>
            </div>
          ))}
        </div>
      </div>
    </GovShell>
  );
}
