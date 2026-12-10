"use client";

import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, CircleAlert, Download, Eye, Hourglass, Info, ScanSearch, Send, ShieldAlert, Undo2, XCircle } from "lucide-react";
import { api, fetchAuthorizedBlobUrl } from "@/services/api";
import { VerificationCase } from "@/types";
import { useUser } from "@/components/AppShell";
import {
  Alert,
  Badge,
  Button,
  canDecide,
  canScreen,
  Card,
  CardHeader,
  cn,
  statusLabel,
  timeAgo,
  inputClass,
  labelClass,
  StatusBadge,
  statusTone,
  tableClass,
  tdClass,
  theadClass,
  thClass,
  titleCase,
  trClass,
} from "@/components/ui";

const bannerStyles = {
  success: { wrap: "border-white/80 bg-gradient-to-br from-emerald-100/80 via-white/60 to-white/40", icon: "bg-gradient-to-br from-emerald-400 to-emerald-600", bar: "bg-gradient-to-r from-emerald-400 to-emerald-600", Icon: CheckCircle2 },
  warning: { wrap: "border-white/80 bg-gradient-to-br from-amber-100/80 via-white/60 to-white/40", icon: "bg-gradient-to-br from-amber-400 to-orange-500", bar: "bg-gradient-to-r from-amber-300 to-orange-500", Icon: AlertTriangle },
  danger: { wrap: "border-white/80 bg-gradient-to-br from-rose-100/80 via-white/60 to-white/40", icon: "bg-gradient-to-br from-rose-400 to-rose-600", bar: "bg-gradient-to-r from-amber-400 via-rose-500 to-rose-600", Icon: XCircle },
  neutral: { wrap: "border-white/80 bg-white/55", icon: "bg-zinc-500", bar: "bg-zinc-400", Icon: Info },
  brand: { wrap: "border-white/80 bg-white/55", icon: "bg-brand-600", bar: "bg-brand-500", Icon: Info },
};

const recLabel = (r?: string | null) => (r === "APPROVE" ? "Approve" : r === "REJECT" ? "Reject" : "Unsure");
const recommendationTitle = (d: string) => (d === "reject" ? "reject recommended" : d === "review" ? "manual review recommended" : d === "pass" ? "passed strong checks" : "screened");
const eventIcon: Record<string, React.ElementType> = { SUBMITTED: Send, RESUBMITTED: Send, APPROVED: CheckCircle2, REJECTED: XCircle, RETURNED: Undo2 };
const eventTone: Record<string, string> = {
  SUBMITTED: "bg-gradient-to-br from-sky-400 to-indigo-500",
  RESUBMITTED: "bg-gradient-to-br from-sky-400 to-indigo-500",
  APPROVED: "bg-gradient-to-br from-emerald-400 to-emerald-600",
  REJECTED: "bg-gradient-to-br from-rose-400 to-rose-600",
  RETURNED: "bg-gradient-to-br from-amber-400 to-orange-500",
};

const evidenceIcon = { PASS: CheckCircle2, WARN: CircleAlert, FAIL: XCircle };
const evidenceColor = { PASS: "text-emerald-600", WARN: "text-amber-500", FAIL: "text-rose-600" };

export default function CaseResultView({
  initialCase,
  onCaseUpdated,
}: {
  initialCase: VerificationCase;
  onCaseUpdated?: (updated: VerificationCase) => void;
}) {
  const [data, setData] = useState<VerificationCase>(initialCase);
  const [viewMode, setViewMode] = useState<"original" | "heatmap">("original");
  const [origUrl, setOrigUrl] = useState<string | null>(null);
  const [heatUrl, setHeatUrl] = useState<string | null>(null);

  const user = useUser();
  const [corrections, setCorrections] = useState<Record<string, string>>({});
  const [officerRec, setOfficerRec] = useState("");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [pending, setPending] = useState<null | "SUBMIT" | "APPROVED" | "REJECTED" | "RETURNED">(null);
  const [msg, setMsg] = useState<{ tone: "success" | "danger"; text: string } | null>(null);

  useEffect(() => {
    setData(initialCase);
    const initCorr: Record<string, string> = {};
    initialCase.extracted_fields.forEach((f) => {
      if (f.corrected_value) initCorr[f.field_name] = f.corrected_value;
    });
    setCorrections(initCorr);

    let active = true;
    if (initialCase.mime_type?.startsWith("image/")) {
      fetchAuthorizedBlobUrl(`/api/verification/${initialCase.case_code}/document`)
        .then((u) => active && setOrigUrl(u))
        .catch(() => {});
    }
    if (initialCase.anomaly?.has_heatmap) {
      fetchAuthorizedBlobUrl(`/api/verification/${initialCase.case_code}/heatmap`)
        .then((u) => active && setHeatUrl(u))
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [initialCase]);

  const handleDownloadPdf = async () => {
    const url = await fetchAuthorizedBlobUrl(`/api/reports/${data.case_code}/pdf`);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${data.case_code}_IDSecure_Report.pdf`;
    a.click();
  };

  const decisionKey = String((data.consistency_checks as Record<string, unknown>)?.decision ?? "").toLowerCase();
  useEffect(() => {
    setOfficerRec(decisionKey === "pass" ? "APPROVE" : decisionKey === "reject" ? "REJECT" : "UNSURE");
  }, [decisionKey]);

  const status = data.review_status;
  const role = user?.role;
  const isOwner = !!user && user.id === data.created_by;
  const officerCanAct = canScreen(role) && (role === "Administrator" || isOwner) && (status === "DRAFT" || status === "RETURNED");
  const reviewerCanAct = canDecide(role) && status === "AWAITING_REVIEW";
  const editable = officerCanAct || reviewerCanAct;
  const lastReturn = data.reviews.find((r) => r.action === "RETURNED");
  const lastSubmit = data.reviews.find((r) => r.action === "SUBMITTED" || r.action === "RESUBMITTED");
  const finalEvent = status === "APPROVED" || status === "REJECTED" ? data.reviews.find((r) => r.action === status) : undefined;

  const runAction = async () => {
    const action = pending;
    setPending(null);
    if (!action) return;
    setSaving(true);
    setMsg(null);
    try {
      const field_corrections = Object.fromEntries(Object.entries(corrections).filter(([, v]) => v));
      const updated =
        action === "SUBMIT"
          ? await api.submitCase(data.case_code, { recommendation: officerRec, notes, field_corrections })
          : await api.submitReview(data.case_code, { decision: action, notes, field_corrections });
      setData(updated);
      onCaseUpdated?.(updated);
      setNotes("");
      setMsg({
        tone: "success",
        text:
          action === "SUBMIT"
            ? "Sent to the review queue. The reviewer's decision will appear on this case and on your desk."
            : action === "RETURNED"
            ? "Returned to the officer with your note."
            : `Case ${action.toLowerCase()}. The officer can see your decision now.`,
      });
    } catch (e: any) {
      setMsg({ tone: "danger", text: e.message || "Could not save." });
    }
    setSaving(false);
  };

  const confirmCopy: Record<string, { title: string; body: string; cta: string }> = {
    SUBMIT: {
      title: status === "RETURNED" ? "Resubmit to the reviewer?" : "Submit to the reviewer?",
      body: "Your recommendation, notes and field corrections go to the review queue. You can't edit the case while it is being reviewed.",
      cta: status === "RETURNED" ? "Resubmit" : "Submit for review",
    },
    APPROVED: { title: "Approve this case?", body: "This is the final decision. The officer will see it on their desk.", cta: "Approve case" },
    REJECTED: { title: "Reject this case?", body: "This is the final decision. The officer will see it on their desk.", cta: "Reject case" },
    RETURNED: { title: "Return to the officer?", body: "The case goes back to the officer's desk with your note so they can fix it and resubmit.", cta: "Return case" },
  };

  // Lead with the fusion model's recommendation (pass / review / reject) when the backend provides it.
  const recommendation =
    decisionKey === "reject"
      ? { tone: "danger" as const, title: "Reject recommended" }
      : decisionKey === "review"
      ? { tone: "warning" as const, title: "Manual review recommended" }
      : decisionKey === "pass"
      ? { tone: "success" as const, title: "Passed all strong checks" }
      : { tone: statusTone(data.verification_status), title: titleCase(data.verification_status) };
  const tone = recommendation.tone;
  const banner = bannerStyles[tone];
  const fraudProb = Math.max(0, Math.min(1, 1 - data.overall_confidence));
  const counts = data.evidence.reduce((acc, e) => ({ ...acc, [e.status]: (acc[e.status] || 0) + 1 }), {} as Record<string, number>);

  return (
    <div className="space-y-6">
      {/* ------------------------------------------------ decision banner */}
      <div className={cn("relative overflow-hidden rounded-3xl border p-5 shadow-[0_1px_0_rgba(255,255,255,0.9)_inset,0_24px_60px_-30px_rgba(49,46,129,0.45)] backdrop-blur-xl sm:p-6", banner.wrap)}>
        <div className="flex flex-col gap-5 md:flex-row md:items-center md:justify-between">
          <div className="flex items-start gap-4">
            <span className={cn("flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl text-white shadow-[0_10px_24px_-10px_rgba(0,0,0,0.45)] animate-fade-up", banner.icon)}>
              <banner.Icon className="h-5 w-5" />
            </span>
            <div>
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-500">
                <span className="font-mono font-medium text-zinc-700">{data.case_code}</span>
                <span>·</span>
                <span>{titleCase(data.document_category)}</span>
                <span>·</span>
                <span className="tabular">{(data.processing_time_ms / 1000).toFixed(1)} s</span>
              </div>
              <h2 className="mt-1 text-xl font-semibold tracking-tight text-zinc-950">{recommendation.title}</h2>
              <div className="mt-2 flex flex-wrap items-center gap-2 text-[13px] text-zinc-600">
                <StatusBadge status={data.verification_status} />
                <span className="text-zinc-300">|</span>
                <span>Review stage:</span>
                <StatusBadge status={data.review_status} />
                <span className="hidden sm:inline text-zinc-300">|</span>
                <span className="inline-flex items-center gap-2">
                  {counts.PASS ? <Badge tone="success">{counts.PASS} passed</Badge> : null}
                  {counts.WARN ? <Badge tone="warning">{counts.WARN} {counts.WARN === 1 ? "warning" : "warnings"}</Badge> : null}
                  {counts.FAIL ? <Badge tone="danger">{counts.FAIL} failed</Badge> : null}
                </span>
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-3 md:items-end">
            <div className="w-full md:w-56">
              <div className="flex items-baseline justify-between text-xs text-zinc-500">
                <span>Fraud probability</span>
                <span className="text-base font-semibold text-zinc-950 tabular">{fraudProb.toFixed(3)}</span>
              </div>
              <div className="neu-inset mt-2 h-2.5 overflow-hidden rounded-full p-0.5">
                <div className={cn("h-full rounded-full transition-[width] duration-700 ease-out-expo", banner.bar)} style={{ width: `${fraudProb * 100}%` }} />
              </div>
            </div>
            <Button variant="dark" onClick={handleDownloadPdf}>
              <Download className="h-4 w-4" />
              Download PDF report
            </Button>
          </div>
        </div>
      </div>

      {/* ------------------------------------------------ image + evidence */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="flex flex-col overflow-hidden">
          <CardHeader
            title="Document"
            description="Red: flagged characters · Green: portrait · Blue: MRZ"
            action={
              <div className="neu-inset inline-flex rounded-xl p-1 text-xs font-medium" role="tablist">
                {(["original", "heatmap"] as const).map((m) => (
                  <button
                    key={m}
                    role="tab"
                    aria-selected={viewMode === m}
                    onClick={() => setViewMode(m)}
                    disabled={m === "heatmap" && !heatUrl}
                    className={cn(
                      "rounded-md px-3 py-1 transition-colors disabled:opacity-40",
                      viewMode === m ? "bg-white text-zinc-900 shadow-[0_4px_10px_-4px_rgba(49,46,129,0.35)]" : "text-zinc-500 hover:text-zinc-800"
                    )}
                  >
                    {m === "original" ? "Original" : "Annotated"}
                  </button>
                ))}
              </div>
            }
          />
          <div className="flex aspect-[16/11] items-center justify-center bg-white/25 p-4">
            {viewMode === "heatmap" && heatUrl ? (
              <img src={heatUrl} alt="Annotated document" className="max-h-full max-w-full rounded-md object-contain shadow-card" />
            ) : origUrl ? (
              <img src={origUrl} alt="Uploaded document" className="max-h-full max-w-full rounded-md object-contain shadow-card" />
            ) : (
              <div className="flex items-center gap-2 text-xs text-zinc-500">
                <Eye className="h-4 w-4" />
                Preview is available for image uploads ({data.mime_type})
              </div>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-zinc-100 px-5 py-3 text-xs text-zinc-500">
            <span>
              Highest anomaly score <span className="font-medium text-zinc-800 tabular">{data.anomaly?.anomaly_score?.toFixed(2)}</span>
            </span>
            <span>
              <span className="font-medium text-zinc-800 tabular">{data.anomaly?.suspicious_regions?.length ?? 0}</span> flagged regions
            </span>
          </div>
        </Card>

        <Card className="flex flex-col">
          <CardHeader title="Evidence" description="What each check found, and the threshold it was compared with" />
          <ul className="flex-1 divide-y divide-zinc-100">
            {data.evidence.map((ev, i) => {
              const Icon = evidenceIcon[ev.status] ?? Info;
              return (
                <li key={i} className="flex items-start gap-3 px-5 py-3">
                  <Icon className={cn("mt-0.5 h-4 w-4 shrink-0", evidenceColor[ev.status])} />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-3">
                      <p className="text-[13px] font-medium text-zinc-900">{ev.source}</p>
                      <StatusBadge status={ev.status} />
                    </div>
                    <p className="mt-0.5 text-[13px] leading-relaxed text-zinc-500">{ev.detail}</p>
                  </div>
                </li>
              );
            })}
          </ul>
          <div className="neu-inset m-4 mt-0 flex items-start gap-2 rounded-xl px-3 py-2.5 text-xs leading-relaxed text-zinc-600">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-400" />
            {data.limitations}
          </div>
        </Card>
      </div>

      {/* ------------------------------------------------ extracted fields */}
      <Card className="overflow-hidden">
        <CardHeader
          title="Extracted fields"
          description={editable ? "Correct any field the OCR misread. The original AI value is kept for the audit trail." : "Corrections are locked at this review stage."}
        />
        <div className="overflow-x-auto">
          <table className={tableClass}>
            <thead className={theadClass}>
              <tr>
                <th className={thClass}>Field</th>
                <th className={thClass}>Extracted value</th>
                <th className={cn(thClass, "text-right")}>Confidence</th>
                <th className={thClass}>Correction</th>
              </tr>
            </thead>
            <tbody>
              {data.extracted_fields.map((f) => (
                <tr key={f.field_name} className={trClass}>
                  <td className={cn(tdClass, "font-medium text-zinc-900")}>{titleCase(f.field_name)}</td>
                  <td className={cn(tdClass, "font-mono text-[12px] text-zinc-800")}>{f.original_value ?? <span className="italic text-zinc-400">not found</span>}</td>
                  <td className={cn(tdClass, "text-right tabular")}>{(f.confidence * 100).toFixed(1)}%</td>
                  <td className="px-5 py-2">
                    <input
                      type="text"
                      value={corrections[f.field_name] ?? ""}
                      onChange={(e) => setCorrections({ ...corrections, [f.field_name]: e.target.value })}
                      placeholder={editable ? "Leave blank if correct" : "—"}
                      disabled={!editable}
                      aria-label={`Correction for ${titleCase(f.field_name)}`}
                      className={cn(inputClass, "h-8 text-[13px] disabled:cursor-not-allowed disabled:opacity-70")}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* ------------------------------------------------ MRZ */}
      {data.mrz?.applicable && (
        <Card>
          <CardHeader
            title={`Machine-readable zone${data.mrz.format ? ` · ${data.mrz.format}` : ""}`}
            description="ICAO Doc 9303 check digits recomputed from the OCR'd MRZ"
            action={<Badge tone={data.mrz.all_check_digits_valid ? "success" : "danger"} dot>{data.mrz.all_check_digits_valid ? "All check digits valid" : "Check digit failed"}</Badge>}
          />
          <div className="space-y-4 p-5">
            {data.mrz.raw_lines?.length > 0 && (
              <pre className="overflow-x-auto rounded-lg bg-ink px-4 py-3 font-mono text-[12.5px] leading-relaxed tracking-wide text-emerald-300">{data.mrz.raw_lines.join("\n")}</pre>
            )}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {Object.entries(data.mrz.check_digits || {}).map(([k, v]) => (
                <div key={k} className={cn("rounded-lg border px-3 py-2.5", v.valid ? "border-zinc-200" : "border-rose-200 bg-rose-50/50")}>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-zinc-700">{titleCase(k)}</span>
                    {v.valid ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> : <XCircle className="h-3.5 w-3.5 text-rose-600" />}
                  </div>
                  <p className="mt-1 text-xs text-zinc-500 tabular">
                    expected <span className="font-mono font-medium text-zinc-800">{v.expected}</span> · computed{" "}
                    <span className="font-mono font-medium text-zinc-800">{v.computed}</span>
                  </p>
                </div>
              ))}
            </div>
            {data.mrz.note && <p className="text-xs text-zinc-500">{data.mrz.note}</p>}
          </div>
        </Card>
      )}

      {/* ------------------------------------------------ workflow: action panel + timeline */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.25fr_1fr]">
        <Card>
          <CardHeader
            title={
              <span className="inline-flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-brand-600" />
                {reviewerCanAct ? "Reviewer decision" : officerCanAct ? "Submit for review" : "Review status"}
              </span>
            }
            description={
              reviewerCanAct
                ? `Submitted by ${data.created_by_name ?? "the officer"}. Approve, reject, or send it back with a note.`
                : officerCanAct
                ? "Add your recommendation and notes, then send the case to a reviewer."
                : "Every action is recorded in the timeline and the audit log."
            }
          />
          <div className="space-y-4 p-5">
            {msg && <Alert tone={msg.tone}>{msg.text}</Alert>}

            {officerCanAct && status === "RETURNED" && lastReturn && (
              <div className="rounded-xl border border-amber-200/80 bg-gradient-to-br from-amber-50 to-white/60 p-4">
                <div className="flex items-center gap-2 text-[13px] font-semibold text-amber-900">
                  <Undo2 className="h-4 w-4" /> Returned by {lastReturn.reviewer_name} · {timeAgo(lastReturn.created_at)}
                </div>
                <p className="mt-1.5 text-[13px] leading-relaxed text-amber-900/90">{lastReturn.notes}</p>
              </div>
            )}

            {reviewerCanAct && lastSubmit && (
              <div className="neu-inset rounded-xl p-4">
                <div className="flex flex-wrap items-center gap-2 text-[13px] text-zinc-600">
                  <span className="font-semibold text-zinc-900">{lastSubmit.reviewer_name}</span>
                  <span>recommends</span>
                  <Badge tone={lastSubmit.recommendation === "APPROVE" ? "success" : lastSubmit.recommendation === "REJECT" ? "danger" : "warning"}>
                    {recLabel(lastSubmit.recommendation)}
                  </Badge>
                  <span className="text-zinc-400">· {timeAgo(lastSubmit.created_at)}</span>
                </div>
                {lastSubmit.notes && <p className="mt-2 text-[13px] leading-relaxed text-zinc-700">&ldquo;{lastSubmit.notes}&rdquo;</p>}
              </div>
            )}

            {officerCanAct && (
              <>
                <div>
                  <span className={labelClass}>Your recommendation</span>
                  <div className="neu-inset grid grid-cols-3 gap-1 rounded-xl p-1" role="radiogroup" aria-label="Recommendation">
                    {(["APPROVE", "UNSURE", "REJECT"] as const).map((r) => (
                      <button
                        key={r}
                        role="radio"
                        aria-checked={officerRec === r}
                        onClick={() => setOfficerRec(r)}
                        className={cn(
                          "rounded-lg px-3 py-2 text-[13px] font-medium transition-all duration-200",
                          officerRec === r
                            ? r === "APPROVE"
                              ? "bg-white text-emerald-700 shadow-[0_6px_14px_-6px_rgba(5,150,105,0.5)]"
                              : r === "REJECT"
                              ? "bg-white text-rose-700 shadow-[0_6px_14px_-6px_rgba(225,29,72,0.5)]"
                              : "bg-white text-amber-700 shadow-[0_6px_14px_-6px_rgba(217,119,6,0.5)]"
                            : "text-zinc-500 hover:text-zinc-800"
                        )}
                      >
                        {recLabel(r)}
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <label htmlFor="notes" className={labelClass}>
                    Notes for the reviewer
                  </label>
                  <textarea id="notes" rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Physical checks, what you saw in person, anything the AI missed…" className={cn(inputClass, "h-auto py-2")} />
                </div>
                <div className="flex justify-end">
                  <Button onClick={() => setPending("SUBMIT")} disabled={saving}>
                    <Send className="h-4 w-4" />
                    {saving ? "Sending…" : status === "RETURNED" ? "Resubmit to reviewer" : "Submit to reviewer"}
                  </Button>
                </div>
              </>
            )}

            {reviewerCanAct && (
              <>
                <div>
                  <label htmlFor="rnotes" className={labelClass}>
                    Decision note <span className="font-normal text-zinc-400">(required when returning)</span>
                  </label>
                  <textarea id="rnotes" rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Why you decided this, or what the officer should fix…" className={cn(inputClass, "h-auto py-2")} />
                </div>
                <div className="flex flex-wrap justify-end gap-2">
                  <Button variant="secondary" onClick={() => setPending("RETURNED")} disabled={saving || !notes.trim()} title={!notes.trim() ? "Add a note first" : undefined}>
                    <Undo2 className="h-4 w-4" /> Return to officer
                  </Button>
                  <Button
                    onClick={() => setPending("REJECTED")}
                    disabled={saving}
                    className="bg-gradient-to-br from-rose-500 to-rose-600 text-white shadow-[0_10px_26px_-10px_rgba(225,29,72,0.7)] hover:from-rose-500 hover:to-rose-700"
                    variant="dark"
                  >
                    <XCircle className="h-4 w-4" /> Reject
                  </Button>
                  <Button variant="success" onClick={() => setPending("APPROVED")} disabled={saving}>
                    <CheckCircle2 className="h-4 w-4" /> Approve
                  </Button>
                </div>
              </>
            )}

            {!officerCanAct && !reviewerCanAct && (
              <div className="neu-inset flex items-start gap-3 rounded-xl p-4">
                <span
                  className={cn(
                    "flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-white",
                    status === "APPROVED"
                      ? "bg-gradient-to-br from-emerald-400 to-emerald-600"
                      : status === "REJECTED"
                      ? "bg-gradient-to-br from-rose-400 to-rose-600"
                      : "bg-gradient-to-br from-brand-500 to-violet-500"
                  )}
                >
                  {status === "APPROVED" ? <CheckCircle2 className="h-4 w-4" /> : status === "REJECTED" ? <XCircle className="h-4 w-4" /> : <Hourglass className="h-4 w-4" />}
                </span>
                <div className="text-[13px] leading-relaxed text-zinc-600">
                  {finalEvent ? (
                    <>
                      <p className="font-semibold text-zinc-900">
                        {status === "APPROVED" ? "Approved" : "Rejected"} by {finalEvent.reviewer_name} · {timeAgo(finalEvent.created_at)}
                      </p>
                      {finalEvent.notes && <p className="mt-1">&ldquo;{finalEvent.notes}&rdquo;</p>}
                    </>
                  ) : status === "AWAITING_REVIEW" ? (
                    <>
                      <p className="font-semibold text-zinc-900">Waiting for a reviewer</p>
                      <p className="mt-1">The decision will appear here and on {isOwner ? "your" : "the officer's"} desk as soon as a reviewer acts.</p>
                    </>
                  ) : status === "RETURNED" ? (
                    <>
                      <p className="font-semibold text-zinc-900">Returned to {data.created_by_name ?? "the officer"}</p>
                      {lastReturn?.notes && <p className="mt-1">&ldquo;{lastReturn.notes}&rdquo;</p>}
                    </>
                  ) : (
                    <>
                      <p className="font-semibold text-zinc-900">Not submitted yet</p>
                      <p className="mt-1">{data.created_by_name ?? "The officer"} screened this case but hasn&apos;t sent it for review.</p>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader title="Timeline" description="Who did what, visible to the officer, reviewer and admin" />
          <ol className="relative space-y-0 px-5 py-4">
            {[
              { key: "screened", icon: ScanSearch, tone: "bg-gradient-to-br from-brand-500 to-violet-500", title: `Screened by ${data.created_by_name ?? "officer"}`, sub: `AI: ${recommendationTitle(decisionKey)}`, at: data.created_at, notes: null as string | null },
              ...[...data.reviews].reverse().map((r) => ({
                key: String(r.id),
                icon: eventIcon[r.action] ?? Info,
                tone: eventTone[r.action] ?? "bg-zinc-400",
                title: `${statusLabel(r.action)} by ${r.reviewer_name}`,
                sub: [r.actor_role, r.recommendation ? `recommends ${recLabel(r.recommendation).toLowerCase()}` : null, r.corrections && Object.keys(r.corrections).length ? `${Object.keys(r.corrections).length} field correction(s)` : null]
                  .filter(Boolean)
                  .join(" · "),
                at: r.created_at,
                notes: r.notes,
              })),
            ].map((e, i, arr) => (
              <li key={e.key} className="relative flex gap-3 pb-5 last:pb-0 animate-fade-up" style={{ animationDelay: `${i * 60}ms` }}>
                {i < arr.length - 1 && <span aria-hidden className="absolute left-[15px] top-8 h-[calc(100%-1.5rem)] w-px bg-gradient-to-b from-brand-300/70 to-transparent" />}
                <span className={cn("relative flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-white shadow-[0_6px_14px_-6px_rgba(49,46,129,0.6)]", e.tone)}>
                  <e.icon className="h-3.5 w-3.5" />
                </span>
                <div className="min-w-0 pt-0.5">
                  <p className="text-[13px] font-medium text-zinc-900">{e.title}</p>
                  <p className="text-[11px] text-zinc-500">
                    {e.sub ? `${e.sub} · ` : ""}
                    {timeAgo(e.at)}
                  </p>
                  {e.notes && <p className="mt-1 rounded-lg bg-white/60 px-2.5 py-1.5 text-[12.5px] leading-relaxed text-zinc-700 ring-1 ring-white">{e.notes}</p>}
                </div>
              </li>
            ))}
          </ol>
        </Card>
      </div>

      {/* ------------------------------------------------ confirm dialog */}
      {pending && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
          <div className="absolute inset-0 bg-zinc-950/40 backdrop-blur-[2px] animate-fade-in" onClick={() => setPending(null)} />
          <div className="glass-strong relative w-full max-w-md rounded-2xl p-6 animate-fade-up">
            <h3 id="confirm-title" className="text-base font-semibold text-zinc-950">
              {confirmCopy[pending].title}
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-zinc-600">
              {confirmCopy[pending].body} Case <span className="font-mono text-zinc-900">{data.case_code}</span>; the original AI results stay unchanged.
            </p>
            <div className="mt-6 flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setPending(null)}>
                Cancel
              </Button>
              <Button onClick={runAction}>{confirmCopy[pending].cta}</Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
