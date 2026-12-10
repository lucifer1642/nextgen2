"use client";

import React, { useEffect, useState } from "react";
import { Database } from "lucide-react";
import AppShell from "@/components/AppShell";
import { api, API_BASE } from "@/services/api";
import { Badge, Card, CardHeader, cn, PageHeader, tableClass, tdClass, theadClass, thClass, trClass } from "@/components/ui";

const pct = (v: any) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`);

export default function ModelsPage() {
  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);

  useEffect(() => {
    api
      .getModels()
      .then((r) => {
        setModels(r.models);
        setDatasets(r.datasets);
      })
      .catch(() => {});
  }, []);

  return (
    <AppShell>
      <div className="space-y-6">
        <PageHeader title="Models" description="Every model in the screening pipeline, its version, training data and held-out score." />

        <Card className="overflow-hidden">
          <CardHeader title="Active models" description={`${models.length} models loaded for inference`} />
          <div className="overflow-x-auto">
            <table className={tableClass}>
              <thead className={theadClass}>
                <tr>
                  <th className={thClass}>Model</th>
                  <th className={thClass}>Version</th>
                  <th className={thClass}>Training data</th>
                  <th className={thClass}>Metric</th>
                  <th className={cn(thClass, "text-right")}>Validation</th>
                  <th className={cn(thClass, "text-right")}>Test</th>
                  <th className={cn(thClass, "text-right")}>Latency</th>
                  <th className={thClass}>Status</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id} className={trClass}>
                    <td className={cn(tdClass, "font-medium text-zinc-900")}>{m.model_name}</td>
                    <td className={cn(tdClass, "font-mono text-[12px]")}>{m.version}</td>
                    <td className={cn(tdClass, "text-zinc-600")}>{m.dataset_version}</td>
                    <td className={cn(tdClass, "text-zinc-600")}>{m.metric}</td>
                    <td className={cn(tdClass, "text-right tabular")}>{pct(m.val_score)}</td>
                    <td className={cn(tdClass, "text-right font-medium tabular text-zinc-900")}>{pct(m.test_score)}</td>
                    <td className={cn(tdClass, "text-right tabular text-zinc-500")}>{m.avg_inference_ms} ms</td>
                    <td className={tdClass}>
                      <Badge tone="success" dot>
                        {String(m.status).toLowerCase() === "active" ? "Active" : m.status}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        {models
          .filter((m) => m.plots?.length)
          .map((m) => (
            <Card key={`plots-${m.id}`}>
              <CardHeader title={m.model_name} description="Training curves and held-out evaluation plots (open any plot to enlarge)" />
              <div className="grid grid-cols-1 gap-4 p-5 xl:grid-cols-2">
                {m.plots.map((p: string) => (
                  <a
                    key={p}
                    href={`${API_BASE}${p}`}
                    target="_blank"
                    rel="noreferrer"
                    className="group overflow-hidden rounded-lg border border-zinc-200 bg-white transition-shadow hover:shadow-raised"
                  >
                    <img src={`${API_BASE}${p}`} alt={p.split("/").pop()} className="w-full" loading="lazy" />
                  </a>
                ))}
              </div>
            </Card>
          ))}

        <Card>
          <CardHeader title="Datasets" description="Data used for training and evaluation, with how each was split" />
          <ul className="divide-y divide-zinc-100">
            {datasets.map((d) => (
              <li key={d.id} className="flex flex-col gap-1 px-5 py-3.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-3">
                  <span className="rounded-md bg-zinc-100 p-1.5 text-zinc-500">
                    <Database className="h-3.5 w-3.5" />
                  </span>
                  <div>
                    <p className="text-[13px] font-medium text-zinc-900">{d.name}</p>
                    <p className="text-xs text-zinc-500">{d.splits_summary}</p>
                  </div>
                </div>
                <div className="flex items-center gap-2 pl-10 sm:pl-0">
                  <Badge>{d.version}</Badge>
                  <span className="text-xs text-zinc-500 tabular">{Number(d.total_images).toLocaleString()} images</span>
                </div>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </AppShell>
  );
}
