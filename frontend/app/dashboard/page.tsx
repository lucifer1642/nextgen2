"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileEdit,
  Gauge,
  Hourglass,
  Inbox,
  KeyRound,
  Plus,
  RefreshCw,
  ScanSearch,
  Send,
  ShieldCheck,
  Undo2,
  UserCog,
  Users,
  XCircle,
  Zap,
} from "lucide-react";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import AppShell, { useUser } from "@/components/AppShell";
import { api } from "@/services/api";
import { CaseBrief, DashboardSummary } from "@/types";
import { Aurora, CountUp } from "@/components/motion";
import {
  Alert,
  Badge,
  Button,
  buttonClass,
  Card,
  CardHeader,
  cn,
  EmptyState,
  NeuCard,
  PageHeader,
  StatusBadge,
  statusLabel,
  tableClass,
  tdClass,
  theadClass,
  thClass,
  timeAgo,
  titleCase,
  trClass,
} from "@/components/ui";

const axis = { fontSize: 11, fill: "#71717A" };
const tooltipStyle = { borderRadius: 10, border: "1px solid rgba(255,255,255,0.8)", background: "rgba(255,255,255,0.9)", boxShadow: "0 8px 24px -8px rgba(16,24,40,.2)", fontSize: 12 };

function riskTone(p?: number | null) {
  const v = p ?? 0;
  return v >= 0.5 ? "from-rose-400 to-rose-600" : v >= 0.2 ? "from-amber-300 to-orange-500" : "from-emerald-400 to-emerald-600";
}

function RiskBar({ p }: { p?: number | null }) {
  const v = Math.max(0, Math.min(1, p ?? 0));
  return (
    <div className="flex items-center gap-2">
      <div className="neu-inset h-2 w-24 overflow-hidden rounded-full p-[2px]">
        <div className={cn("bar-in h-full rounded-full bg-gradient-to-r", riskTone(v))} style={{ width: `${Math.max(v * 100, 4)}%` }} />
      </div>
      <span className="text-xs tabular text-zinc-600">{v.toFixed(2)}</span>
    </div>
  );
}

function Kpi({ label, value, icon: Icon, tone, suffix = "", decimals = 0, hint, i = 0 }: { label: string; value: number; icon: React.ElementType; tone: string; suffix?: string; decimals?: number; hint?: string; i?: number }) {
  return (
    <NeuCard className="group p-4 transition-transform duration-300 ease-out-expo hover:-translate-y-1 animate-fade-up" style={{ animationDelay: `${i * 60}ms` }}>
      <div className="flex items-center justify-between">
        <span className="text-[13px] font-medium text-zinc-500">{label}</span>
        <span className={cn("flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br text-white shadow-[0_6px_14px_-6px_rgba(49,46,129,0.6)] transition-transform duration-300 group-hover:rotate-6 group-hover:scale-110", tone)}>
          <Icon className="h-4 w-4" />
        </span>
      </div>
      <div className="mt-4 text-[28px] font-semibold leading-none tracking-tight text-zinc-950">
        <CountUp value={value} decimals={decimals} suffix={suffix} duration={1000} />
      </div>
      {hint && <p className="mt-1.5 text-[11px] text-zinc-500">{hint}</p>}
    </NeuCard>
  );
}

function DailyChart({ data }: { data: DashboardSummary }) {
  return data.daily_activity.length ? (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data.daily_activity} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
        <defs>
          <linearGradient id="dashArea" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#4F46E5" stopOpacity={0.25} />
            <stop offset="100%" stopColor="#4F46E5" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid vertical={false} stroke="rgba(49,46,129,0.08)" />
        <XAxis dataKey="date" tick={axis} axisLine={false} tickLine={false} tickFormatter={(d) => d.slice(5)} />
        <YAxis allowDecimals={false} tick={axis} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={tooltipStyle} />
        <Area type="monotone" dataKey="count" name="Cases" stroke="#4F46E5" strokeWidth={2} fill="url(#dashArea)" dot={{ r: 3, fill: "#4F46E5" }} />
      </AreaChart>
    </ResponsiveContainer>
  ) : (
    <EmptyState icon={<Activity className="h-4 w-4" />} title="No activity yet" />
  );
}

function greeting() {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening";
}

/* ====================================================================== officer: "My desk" */
function OfficerDesk({ data, name }: { data: DashboardSummary; name: string }) {
  const v = data.role_view;
  const c = v.counts;
  const stages = [
    { key: "DRAFT", label: "Drafts", hint: "screened, not sent", value: c.draft, icon: FileEdit, tone: "from-zinc-400 to-zinc-600" },
    { key: "AWAITING_REVIEW", label: "With reviewer", hint: "waiting for a decision", value: c.awaiting, icon: Hourglass, tone: "from-brand-500 to-violet-500" },
    { key: "RETURNED", label: "Returned to you", hint: "fix and resubmit", value: c.returned, icon: Undo2, tone: "from-amber-400 to-orange-500" },
    { key: "APPROVED", label: "Approved", hint: "final", value: c.approved, icon: CheckCircle2, tone: "from-emerald-400 to-emerald-600" },
    { key: "REJECTED", label: "Rejected", hint: "final", value: c.rejected, icon: XCircle, tone: "from-rose-400 to-rose-600" },
  ];
  const rate = v.approval_rate;
  return (
    <div className="space-y-6">
      {/* greeting hero */}
      <div className="glass-strong relative overflow-hidden rounded-3xl p-6 sm:p-8">
        <Aurora className="opacity-70" />
        <div className="relative flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
          <div>
            <p className="text-xs font-medium text-brand-600">Verification officer desk</p>
            <h1 className="mt-1 text-[26px] font-semibold tracking-tight text-zinc-950">
              {greeting()}
              {name && name !== "Verification Officer" ? `, ${name.split(" ")[0]}` : ""}.
            </h1>
            <p className="mt-1.5 max-w-xl text-sm text-zinc-600">
              {c.returned
                ? `${c.returned} case${c.returned > 1 ? "s were" : " was"} sent back by a reviewer. Start there.`
                : c.draft
                ? `You have ${c.draft} screened case${c.draft > 1 ? "s" : ""} not yet submitted for review.`
                : "Nothing waiting on you. Screen the next document when it arrives."}
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className="neu relative flex h-24 w-24 items-center justify-center rounded-full">
              <svg viewBox="0 0 36 36" className="absolute inset-2 -rotate-90">
                <circle cx="18" cy="18" r="15.5" fill="none" stroke="rgba(49,46,129,0.08)" strokeWidth="3" />
                <circle
                  cx="18"
                  cy="18"
                  r="15.5"
                  fill="none"
                  stroke="url(#rateGrad)"
                  strokeWidth="3"
                  strokeLinecap="round"
                  strokeDasharray={`${(rate ?? 0) * 97.4} 97.4`}
                  className="transition-[stroke-dasharray] duration-1000 ease-out-expo"
                />
                <defs>
                  <linearGradient id="rateGrad" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#34D399" />
                    <stop offset="100%" stopColor="#059669" />
                  </linearGradient>
                </defs>
              </svg>
              <div className="text-center">
                <div className="text-lg font-semibold text-zinc-950 tabular">{rate == null ? "—" : `${Math.round(rate * 100)}%`}</div>
                <div className="text-[10px] text-zinc-500">approved</div>
              </div>
            </div>
            <Link href="/verify" className={buttonClass("primary", "lg", "rounded-full")}>
              <Plus className="h-4 w-4" /> Screen a document
            </Link>
          </div>
        </div>
      </div>

      {/* pipeline stepper */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        {stages.map((s, i) => (
          <Link key={s.key} href="/history" className="group">
            <NeuCard className={cn("relative h-full p-4 transition-transform duration-300 ease-out-expo group-hover:-translate-y-1 animate-fade-up", s.key === "RETURNED" && s.value > 0 && "ring-2 ring-amber-300/70")} style={{ animationDelay: `${i * 70}ms` }}>
              <span className={cn("flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br text-white shadow-[0_6px_14px_-6px_rgba(49,46,129,0.6)]", s.tone)}>
                <s.icon className="h-4 w-4" />
              </span>
              <div className="mt-3 text-2xl font-semibold text-zinc-950">
                <CountUp value={s.value} />
              </div>
              <div className="text-[13px] font-medium text-zinc-800">{s.label}</div>
              <div className="text-[11px] text-zinc-500">{s.hint}</div>
              {i < stages.length - 1 && i !== 2 && <ArrowRight aria-hidden className="absolute -right-3 top-1/2 hidden h-4 w-4 -translate-y-1/2 text-zinc-300 md:block" />}
            </NeuCard>
          </Link>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.2fr_1fr]">
        <Card className="overflow-hidden">
          <CardHeader title="Needs your attention" description="Returned cases first, then drafts you haven't submitted" />
          {v.action_items.length ? (
            <ul className="divide-y divide-indigo-950/[0.05]">
              {v.action_items.map((it: CaseBrief, i: number) => (
                <li key={it.case_code} className="animate-fade-up" style={{ animationDelay: `${i * 50}ms` }}>
                  <Link href={`/cases/${it.case_code}`} className="flex items-start gap-3 px-5 py-3.5 transition-colors hover:bg-white/50">
                    <span className={cn("mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-white", it.review_status === "RETURNED" ? "bg-gradient-to-br from-amber-400 to-orange-500" : "bg-gradient-to-br from-zinc-400 to-zinc-600")}>
                      {it.review_status === "RETURNED" ? <Undo2 className="h-3.5 w-3.5" /> : <FileEdit className="h-3.5 w-3.5" />}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[12px] font-medium text-brand-700">{it.case_code}</span>
                        <StatusBadge status={it.review_status} />
                      </div>
                      <p className="mt-0.5 truncate text-[12.5px] text-zinc-600">
                        {it.review_status === "RETURNED" && it.last_note ? `“${it.last_note}”` : `${titleCase(it.document_category)} · AI: ${it.decision ?? "—"} · ${timeAgo(it.created_at)}`}
                      </p>
                    </div>
                    <ArrowRight className="mt-2 h-4 w-4 shrink-0 text-zinc-300" />
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <EmptyState icon={<CheckCircle2 className="h-4 w-4" />} title="All clear" description="No returned cases or unsubmitted drafts." />
          )}
        </Card>

        <Card className="overflow-hidden">
          <CardHeader title="Updates from reviewers" description="Decisions on cases you submitted" />
          {v.updates.length ? (
            <ol className="space-y-0 px-5 py-4">
              {v.updates.map((u: any, i: number) => (
                <li key={`${u.case_code}-${u.at}`} className="relative flex gap-3 pb-4 last:pb-0 animate-fade-up" style={{ animationDelay: `${i * 60}ms` }}>
                  {i < v.updates.length - 1 && <span aria-hidden className="absolute left-[11px] top-7 h-[calc(100%-1.25rem)] w-px bg-gradient-to-b from-brand-200 to-transparent" />}
                  <span className={cn("relative mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-white", u.action === "APPROVED" ? "bg-emerald-500" : u.action === "REJECTED" ? "bg-rose-500" : "bg-amber-500")}>
                    {u.action === "APPROVED" ? <CheckCircle2 className="h-3 w-3" /> : u.action === "REJECTED" ? <XCircle className="h-3 w-3" /> : <Undo2 className="h-3 w-3" />}
                  </span>
                  <div className="min-w-0">
                    <p className="text-[13px] text-zinc-800">
                      <span className="font-medium">{u.reviewer_name}</span> {u.action === "RETURNED" ? "returned" : u.action.toLowerCase()}{" "}
                      <Link href={`/cases/${u.case_code}`} className="font-mono text-[12px] text-brand-600 hover:underline">
                        {u.case_code}
                      </Link>
                    </p>
                    {u.notes && <p className="mt-0.5 line-clamp-2 text-[12px] text-zinc-500">{u.notes}</p>}
                    <p className="text-[11px] text-zinc-400">{timeAgo(u.at)}</p>
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <EmptyState icon={<Inbox className="h-4 w-4" />} title="No decisions yet" description="When a reviewer acts on your cases it shows up here." />
          )}
        </Card>
      </div>

      <Card>
        <CardHeader title="Your screening activity" description="Cases you screened per day" />
        <div className="h-56 p-4">
          <DailyChart data={data} />
        </div>
      </Card>
    </div>
  );
}

/* ====================================================================== reviewer: "Review desk" */
const mixColor: Record<string, string> = { APPROVED: "#10B981", REJECTED: "#F43F5E", RETURNED: "#F59E0B" };

function ReviewerDesk({ data }: { data: DashboardSummary }) {
  const v = data.role_view;
  const mixTotal = v.decision_mix.reduce((a: number, m: any) => a + m.value, 0);
  return (
    <div className="space-y-6">
      {/* dark command band */}
      <div className="noise relative overflow-hidden rounded-3xl bg-[#0b0d24] p-6 text-white shadow-float sm:p-8">
        <Aurora tone="dark" />
        <div aria-hidden className="absolute inset-0 bg-grid-dark mask-fade-b opacity-60" />
        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <p className="text-xs font-medium text-brand-300">Reviewer desk</p>
            <h1 className="mt-1 text-[26px] font-semibold tracking-tight">
              {v.queue_size ? (
                <>
                  <span className="text-shimmer">{v.queue_size} case{v.queue_size > 1 ? "s" : ""}</span> waiting for your decision
                </>
              ) : (
                "Your queue is clear"
              )}
            </h1>
            <p className="mt-1.5 text-sm text-zinc-400">Sorted by fraud probability, so the riskiest cases come first.</p>
          </div>
          <Link href="/queue" className={buttonClass("primary", "lg", "rounded-full")}>
            Open review queue <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
        <div className="relative mt-7 grid grid-cols-2 gap-3 md:grid-cols-4">
          {[
            { label: "In queue", value: v.queue_size, icon: Inbox, suffix: "" },
            { label: "High risk (≥ 0.5)", value: v.high_risk, icon: AlertTriangle, suffix: "" },
            { label: "Oldest waiting", value: v.oldest_hours, icon: Clock, suffix: " h", decimals: 1 },
            { label: "Decided today", value: v.decided_today, icon: Zap, suffix: "" },
          ].map((k, i) => (
            <div key={k.label} className="glass-dark rounded-2xl p-4 animate-fade-up" style={{ animationDelay: `${i * 70}ms` }}>
              <div className="flex items-center justify-between text-[12px] text-zinc-400">
                {k.label}
                <k.icon className="h-4 w-4 text-brand-300" />
              </div>
              <div className="mt-2 text-2xl font-semibold tabular">
                <CountUp value={k.value} suffix={k.suffix} decimals={k.decimals ?? 0} />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.6fr_1fr]">
        <Card className="overflow-hidden">
          <CardHeader
            title="Priority queue"
            description="Highest fraud probability first"
            action={
              <Link href="/queue" className="inline-flex items-center gap-1 text-[13px] font-medium text-brand-600 hover:text-brand-700">
                Full queue <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          />
          <div className="overflow-x-auto">
            <table className={tableClass}>
              <thead className={theadClass}>
                <tr>
                  <th className={thClass}>Case</th>
                  <th className={thClass}>Officer says</th>
                  <th className={thClass}>Fraud risk</th>
                  <th className={thClass}>Waiting</th>
                  <th className={thClass} />
                </tr>
              </thead>
              <tbody>
                {v.queue.length ? (
                  v.queue.map((q: CaseBrief) => (
                    <tr key={q.case_code} className={trClass}>
                      <td className={tdClass}>
                        <div className="font-mono text-[12px] font-medium text-zinc-900">{q.case_code}</div>
                        <div className="text-[11px] text-zinc-500">
                          {q.created_by_name} · {titleCase(q.document_category)}
                        </div>
                      </td>
                      <td className={tdClass}>
                        <Badge tone={q.recommendation === "APPROVE" ? "success" : q.recommendation === "REJECT" ? "danger" : "warning"}>
                          {q.recommendation === "APPROVE" ? "Approve" : q.recommendation === "REJECT" ? "Reject" : "Unsure"}
                        </Badge>
                      </td>
                      <td className={tdClass}>
                        <RiskBar p={q.fraud_probability} />
                      </td>
                      <td className={cn(tdClass, "whitespace-nowrap text-zinc-500 tabular")}>{q.waiting_hours < 1 ? "< 1 h" : `${q.waiting_hours} h`}</td>
                      <td className={cn(tdClass, "text-right")}>
                        <Link href={`/cases/${q.case_code}`} className="btn-glow inline-flex h-8 items-center rounded-lg px-3 text-[13px] font-medium text-white">
                          Review
                        </Link>
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5}>
                      <EmptyState icon={<CheckCircle2 className="h-4 w-4" />} title="Nothing to review" description="Submitted cases appear here." />
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Your decisions" description="All-time mix" />
            <div className="flex items-center gap-4 p-5">
              <div className="relative h-36 w-36 shrink-0">
                {mixTotal ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={v.decision_mix} dataKey="value" nameKey="name" innerRadius={44} outerRadius={64} paddingAngle={3} stroke="none" animationDuration={900}>
                        {v.decision_mix.map((m: any) => (
                          <Cell key={m.name} fill={mixColor[m.name]} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={tooltipStyle} formatter={(val: any, n: any) => [val, statusLabel(n)]} />
                    </PieChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="neu-inset h-full w-full rounded-full" />
                )}
                <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                  <span className="text-xl font-semibold text-zinc-950 tabular">{mixTotal}</span>
                  <span className="text-[10px] text-zinc-500">decisions</span>
                </div>
              </div>
              <ul className="flex-1 space-y-2">
                {v.decision_mix.map((m: any) => (
                  <li key={m.name} className="flex items-center justify-between text-[13px]">
                    <span className="inline-flex items-center gap-2 text-zinc-700">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ background: mixColor[m.name] }} />
                      {statusLabel(m.name)}
                    </span>
                    <span className="font-medium tabular text-zinc-900">{m.value}</span>
                  </li>
                ))}
              </ul>
            </div>
          </Card>
          <div className="grid grid-cols-2 gap-4">
            <NeuCard className="p-4">
              <Gauge className="h-4 w-4 text-brand-600" />
              <div className="mt-2 text-xl font-semibold text-zinc-950 tabular">{v.avg_turnaround_hours == null ? "—" : v.avg_turnaround_hours < 0.1 ? "< 0.1 h" : `${v.avg_turnaround_hours} h`}</div>
              <div className="text-[12px] text-zinc-500">avg. submit → decision</div>
            </NeuCard>
            <NeuCard className="p-4">
              <ShieldCheck className="h-4 w-4 text-violet-600" />
              <div className="mt-2 text-xl font-semibold text-zinc-950 tabular">
                <CountUp value={v.ai_overrides} />
              </div>
              <div className="text-[12px] text-zinc-500">times you overruled the AI</div>
            </NeuCard>
          </div>
        </div>
      </div>

      <Card className="overflow-hidden">
        <CardHeader title="Your recent decisions" description="Officers see these on their desk immediately" />
        {v.recent_decisions.length ? (
          <ul className="grid grid-cols-1 gap-px bg-indigo-950/[0.04] md:grid-cols-2 xl:grid-cols-3">
            {v.recent_decisions.map((d: any) => (
              <li key={`${d.case_code}-${d.at}`} className="bg-white/40 p-4 transition-colors hover:bg-white/70">
                <div className="flex items-center justify-between gap-2">
                  <Link href={`/cases/${d.case_code}`} className="font-mono text-[12px] font-medium text-brand-600 hover:underline">
                    {d.case_code}
                  </Link>
                  <StatusBadge status={d.action} />
                </div>
                <p className="mt-1.5 line-clamp-2 text-[12.5px] text-zinc-600">{d.notes || "No note."}</p>
                <p className="mt-1 text-[11px] text-zinc-400">
                  {d.created_by_name} · {timeAgo(d.at)}
                </p>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState title="No decisions yet" />
        )}
      </Card>
    </div>
  );
}

/* ====================================================================== admin: "Control centre" */
const pipeColor: Record<string, string> = { DRAFT: "#A1A1AA", AWAITING_REVIEW: "#6366F1", RETURNED: "#F59E0B", APPROVED: "#10B981", REJECTED: "#F43F5E" };

function AdminCentre({ data }: { data: DashboardSummary }) {
  const v = data.role_view;
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Administrator"
        title="Control centre"
        description="The whole operation at a glance: people, pipeline, and security."
        actions={
          <>
            <Link href="/admin" className={buttonClass("secondary")}>
              <UserCog className="h-4 w-4" /> Manage users
            </Link>
            <Link href="/verify" className={buttonClass("primary")}>
              <Plus className="h-4 w-4" /> New screening
            </Link>
          </>
        }
      />

      <div className="grid grid-cols-2 gap-5 md:grid-cols-3 xl:grid-cols-6">
        <Kpi i={0} label="Cases" value={data.total_processed} icon={ScanSearch} tone="from-brand-500 to-violet-500" />
        <Kpi i={1} label="In review" value={data.awaiting_review} icon={Hourglass} tone="from-indigo-400 to-indigo-600" />
        <Kpi i={2} label="Decided" value={data.completed_screenings} icon={CheckCircle2} tone="from-emerald-400 to-teal-500" />
        <Kpi i={3} label="Active users" value={v.users.active} icon={Users} tone="from-sky-400 to-indigo-500" hint={`${v.users.total} accounts`} />
        <Kpi i={4} label="Events today" value={v.events_today} icon={Activity} tone="from-fuchsia-400 to-violet-500" />
        <Kpi i={5} label="Avg latency" value={data.avg_processing_time_ms / 1000} decimals={1} suffix=" s" icon={Gauge} tone="from-amber-400 to-orange-500" />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.4fr_1fr]">
        <Card>
          <CardHeader title="Case pipeline" description="Where every case sits in the officer → reviewer workflow" />
          <div className="space-y-3 p-5">
            {v.pipeline.map((p: any, i: number) => {
              const max = Math.max(...v.pipeline.map((x: any) => x.value), 1);
              return (
                <div key={p.name} className="grid grid-cols-[150px_1fr_40px] items-center gap-3 animate-fade-up" style={{ animationDelay: `${i * 70}ms` }}>
                  <span className="text-[13px] text-zinc-700">{statusLabel(p.name)}</span>
                  <div className="neu-inset h-3 overflow-hidden rounded-full p-[2px]">
                    <div className="bar-in h-full rounded-full" style={{ width: `${Math.max((p.value / max) * 100, p.value ? 4 : 0)}%`, background: pipeColor[p.name] }} />
                  </div>
                  <span className="text-right text-[13px] font-medium tabular text-zinc-900">{p.value}</span>
                </div>
              );
            })}
          </div>
        </Card>

        <Card>
          <CardHeader title="Team" description="Active accounts by role" />
          <div className="grid grid-cols-3 gap-3 p-5">
            {v.users.by_role.map((r: any) => (
              <NeuCard key={r.name} className="p-3 text-center">
                <div className="text-2xl font-semibold text-zinc-950 tabular">
                  <CountUp value={r.value} />
                </div>
                <div className="mt-0.5 text-[11px] leading-tight text-zinc-500">{r.name}</div>
              </NeuCard>
            ))}
          </div>
          <div className="grid grid-cols-2 gap-3 px-5 pb-5">
            <div className="neu-inset flex items-center gap-3 rounded-xl p-3">
              <KeyRound className="h-4 w-4 text-emerald-600" />
              <div>
                <div className="text-sm font-semibold tabular text-zinc-900">{v.logins_today}</div>
                <div className="text-[11px] text-zinc-500">sign-ins today</div>
              </div>
            </div>
            <div className={cn("neu-inset flex items-center gap-3 rounded-xl p-3", v.failed_logins_today > 0 && "ring-1 ring-rose-200")}>
              <AlertTriangle className={cn("h-4 w-4", v.failed_logins_today ? "text-rose-600" : "text-zinc-400")} />
              <div>
                <div className="text-sm font-semibold tabular text-zinc-900">{v.failed_logins_today}</div>
                <div className="text-[11px] text-zinc-500">failed sign-ins</div>
              </div>
            </div>
          </div>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="overflow-hidden">
          <CardHeader title="Officer performance" description="Screened, decided and sent back per officer" />
          <div className="overflow-x-auto">
            <table className={tableClass}>
              <thead className={theadClass}>
                <tr>
                  <th className={thClass}>Officer</th>
                  <th className={cn(thClass, "text-right")}>Screened</th>
                  <th className={cn(thClass, "text-right")}>Approved</th>
                  <th className={cn(thClass, "text-right")}>Rejected</th>
                  <th className={cn(thClass, "text-right")}>Returns</th>
                </tr>
              </thead>
              <tbody>
                {v.officers.map((o: any) => (
                  <tr key={o.name} className={trClass}>
                    <td className={cn(tdClass, "font-medium text-zinc-900")}>{o.name}</td>
                    <td className={cn(tdClass, "text-right tabular")}>{o.screened}</td>
                    <td className={cn(tdClass, "text-right tabular text-emerald-700")}>{o.approved}</td>
                    <td className={cn(tdClass, "text-right tabular text-rose-700")}>{o.rejected}</td>
                    <td className={cn(tdClass, "text-right tabular text-amber-700")}>{o.returned}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="overflow-hidden">
          <CardHeader
            title="Live audit log"
            description={`Retention ${v.retention_days} days`}
            action={
              <Link href="/admin" className="inline-flex items-center gap-1 text-[13px] font-medium text-brand-600 hover:text-brand-700">
                Full log <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          />
          <ul className="divide-y divide-indigo-950/[0.05]">
            {v.recent_audit.map((a: any) => (
              <li key={a.id} className="flex items-center gap-3 px-5 py-2.5">
                <span className={cn("h-2 w-2 shrink-0 rounded-full", a.action.includes("FAILED") ? "bg-rose-500" : a.action.startsWith("CASE_") ? "bg-brand-500" : "bg-emerald-500")} />
                <span className="min-w-0 flex-1 truncate text-[12.5px] text-zinc-700">
                  <span className="font-medium text-zinc-900">{titleCase(a.action)}</span>
                  {a.resource_id ? <span className="font-mono text-[11.5px] text-zinc-500"> · {a.resource_id}</span> : null}
                </span>
                <span className="shrink-0 text-[11px] text-zinc-400">{a.user_email?.split("@")[0] ?? "anonymous"}</span>
                <span className="w-16 shrink-0 text-right text-[11px] text-zinc-400">{timeAgo(a.created_at)}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader title="Documents by category" />
          <div className="h-56 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.category_distribution} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="adminBar" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#8B5CF6" />
                    <stop offset="100%" stopColor="#4F46E5" />
                  </linearGradient>
                </defs>
                <CartesianGrid vertical={false} stroke="rgba(49,46,129,0.08)" />
                <XAxis dataKey="name" tick={axis} axisLine={false} tickLine={false} tickFormatter={(x) => titleCase(x)} />
                <YAxis allowDecimals={false} tick={axis} axisLine={false} tickLine={false} />
                <Tooltip cursor={{ fill: "rgba(255,255,255,0.4)" }} contentStyle={tooltipStyle} />
                <Bar dataKey="value" name="Cases" fill="url(#adminBar)" radius={[8, 8, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <CardHeader title="Daily screening volume" />
          <div className="h-56 p-4">
            <DailyChart data={data} />
          </div>
        </Card>
      </div>
    </div>
  );
}

/* ====================================================================== page */
export default function DashboardPage() {
  const user = useUser();
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.getDashboardSummary());
    } catch (e: any) {
      setError(e.message || "Could not load the dashboard.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const kind = data?.role_view?.kind;
  return (
    <AppShell>
      <div className="space-y-4">
        <div className="flex justify-end">
          <Button variant="ghost" size="sm" onClick={load} disabled={loading}>
            <RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} /> Refresh
          </Button>
        </div>
        {error && <Alert>{error}</Alert>}
        {!data ? (
          <div className="grid grid-cols-2 gap-5 md:grid-cols-4">
            {[0, 1, 2, 3].map((i) => (
              <NeuCard key={i} className="h-28 animate-pulse" />
            ))}
          </div>
        ) : kind === "officer" ? (
          <OfficerDesk data={data} name={user?.full_name ?? "Officer"} />
        ) : kind === "reviewer" ? (
          <ReviewerDesk data={data} />
        ) : (
          <AdminCentre data={data} />
        )}
      </div>
    </AppShell>
  );
}
