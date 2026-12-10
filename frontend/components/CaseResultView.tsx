"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Eye,
  FileWarning,
  Info,
  Save,
  ShieldAlert,
} from "lucide-react";
import { api, fetchAuthorizedBlobUrl } from "@/services/api";
import { VerificationCase } from "@/types";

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

  const [corrections, setCorrections] = useState<Record<string, string>>({});
  const [decision, setDecision] = useState("APPROVED_FOR_SCREENING");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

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

  const handleSaveReview = async () => {
    setConfirmOpen(false);
    setSaving(true);
    setMsg(null);
    try {
      const updated = await api.submitReview(data.case_code, {
        decision,
        notes,
        field_corrections: corrections,
      });
      setData(updated);
      onCaseUpdated?.(updated);
      setMsg("Officer review and field corrections saved to the case record.");
    } catch (e: any) {
      setMsg(e.message || "Failed to save review.");
    } finally {
      setSaving(false);
    }
  };

  const statusBadgeStyle = () => {
    switch (data.verification_status) {
      case "REVIEW READY":
        return "bg-emerald-50 text-emerald-800 border-emerald-300";
      case "MANUAL REVIEW REQUIRED":
        return "bg-amber-50 text-amber-900 border-amber-300";
      case "INSUFFICIENT IMAGE QUALITY":
      case "PROCESSING ERROR":
        return "bg-red-50 text-red-800 border-red-300";
      default:
        return "bg-slate-100 text-slate-800 border-slate-300";
    }
  };

  return (
    <div className="space-y-6">
      {/* Outcome Banner */}
      <div className={`rounded-xl border p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 ${statusBadgeStyle()}`}>
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider">
            <span>Case {data.case_code}</span>
            <span>•</span>
            <span>{data.document_category}</span>
            <span>•</span>
            <span>{data.processing_time_ms} ms</span>
          </div>
          <h2 className="text-xl font-bold flex items-center gap-2">
            {data.verification_status === "REVIEW READY" ? (
              <CheckCircle2 className="w-5 h-5" />
            ) : (
              <AlertTriangle className="w-5 h-5" />
            )}
            <span>Screening Result: {data.verification_status}</span>
          </h2>
          <p className="text-xs opacity-90">
            Combined Confidence: {(data.overall_confidence * 100).toFixed(1)}% | Human Review Status:{" "}
            <strong>{data.review_status}</strong>
          </p>
        </div>

        <button
          onClick={handleDownloadPdf}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#0B2545] hover:bg-[#13315C] text-white text-xs font-semibold shadow-sm shrink-0"
        >
          <Download className="w-4 h-4" />
          Download PDF Report
        </button>
      </div>

      {/* Image / Heatmap & Forensics Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">
              Document & Tampering Heatmap
            </h3>
            <div className="flex rounded-lg border border-slate-300 overflow-hidden text-xs font-semibold">
              <button
                onClick={() => setViewMode("original")}
                className={`px-3 py-1 ${viewMode === "original" ? "bg-[#0B2545] text-white" : "bg-white text-slate-700"}`}
              >
                Original
              </button>
              <button
                onClick={() => setViewMode("heatmap")}
                disabled={!heatUrl}
                className={`px-3 py-1 ${viewMode === "heatmap" ? "bg-[#0B2545] text-white" : "bg-white text-slate-700"} disabled:opacity-40`}
              >
                Anomaly Heatmap
              </button>
            </div>
          </div>

          <div className="aspect-[16/10] bg-slate-100 rounded-lg border border-slate-200 flex items-center justify-center overflow-hidden">
            {viewMode === "heatmap" && heatUrl ? (
              <img src={heatUrl} alt="Tampering Heatmap" className="max-h-full max-w-full object-contain" />
            ) : origUrl ? (
              <img src={origUrl} alt="Uploaded Document" className="max-h-full max-w-full object-contain" />
            ) : (
              <div className="text-xs text-slate-500 flex items-center gap-2">
                <Eye className="w-4 h-4" />
                <span>Preview available for image uploads ({data.mime_type})</span>
              </div>
            )}
          </div>

          <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs space-y-1">
            <div className="flex items-center justify-between font-semibold text-slate-800">
              <span>Visual Anomaly Score: {data.anomaly?.anomaly_score?.toFixed(2)}</span>
              <span>Localized Regions: {data.anomaly?.suspicious_regions?.length ?? 0}</span>
            </div>
            <p className="text-[11px] text-slate-600">{data.anomaly?.limitations}</p>
          </div>
        </div>

        {/* Explainable Evidence */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">
            Explainable Verification Evidence
          </h3>
          <div className="space-y-2.5">
            {data.evidence.map((ev, i) => (
              <div key={i} className="p-3 rounded-lg border border-slate-200 bg-slate-50/70 flex items-start gap-3">
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase shrink-0 mt-0.5 ${
                    ev.status === "PASS"
                      ? "bg-emerald-100 text-emerald-800"
                      : ev.status === "WARN"
                      ? "bg-amber-100 text-amber-900"
                      : "bg-red-100 text-red-800"
                  }`}
                >
                  {ev.status}
                </span>
                <div className="text-xs">
                  <div className="font-semibold text-slate-800">{ev.source}</div>
                  <div className="text-slate-600 mt-0.5">{ev.detail}</div>
                </div>
              </div>
            ))}
          </div>

          <div className="p-3 rounded-lg bg-blue-50 border border-blue-200 text-xs text-blue-900 flex items-start gap-2">
            <Info className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{data.limitations}</span>
          </div>
        </div>
      </div>

      {/* OCR Fields + Correction */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">
            OCR Extracted Information & Officer Corrections
          </h3>
          <span className="text-xs text-slate-500">Original AI predictions are preserved separately</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-500 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5">Field</th>
                <th className="px-4 py-2.5">AI Extracted Value</th>
                <th className="px-4 py-2.5">Confidence</th>
                <th className="px-4 py-2.5">Officer Correction (Optional)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.extracted_fields.map((f) => (
                <tr key={f.field_name}>
                  <td className="px-4 py-2.5 font-semibold text-xs uppercase text-slate-700">{f.field_name}</td>
                  <td className="px-4 py-2.5 text-xs font-mono text-slate-800 whitespace-pre-wrap">
                    {f.original_value ?? <span className="text-slate-400 italic">null</span>}
                  </td>
                  <td className="px-4 py-2.5 text-xs">{(f.confidence * 100).toFixed(1)}%</td>
                  <td className="px-4 py-2">
                    <input
                      type="text"
                      value={corrections[f.field_name] ?? ""}
                      onChange={(e) => setCorrections({ ...corrections, [f.field_name]: e.target.value })}
                      placeholder="Enter correction if OCR erred..."
                      className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-md focus:ring-2 focus:ring-[#1E40AF] focus:outline-none"
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Conditional Passport MRZ Section */}
      {data.mrz?.applicable && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">
              Passport MRZ Recognition & ICAO Doc 9303 Check-Digits ({data.mrz.format || "N/A"})
            </h3>
            <span
              className={`px-2.5 py-1 rounded-full text-xs font-bold ${
                data.mrz.all_check_digits_valid ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-900"
              }`}
            >
              {data.mrz.all_check_digits_valid ? "All Check Digits Valid" : "Check Digit Warning"}
            </span>
          </div>
          {data.mrz.raw_lines?.length > 0 && (
            <pre className="p-3 rounded-lg bg-slate-900 text-emerald-300 text-xs font-mono overflow-x-auto">
              {data.mrz.raw_lines.join("\n")}
            </pre>
          )}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {Object.entries(data.mrz.check_digits || {}).map(([k, v]) => (
              <div key={k} className="p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs">
                <div className="font-semibold uppercase text-slate-600">{k.replace(/_/g, " ")}</div>
                <div className="mt-1 flex items-center justify-between">
                  <span>
                    Exp: <b>{v.expected}</b> / Comp: <b>{v.computed}</b>
                  </span>
                  <span className={v.valid ? "text-emerald-700 font-bold" : "text-red-700 font-bold"}>
                    {v.valid ? "PASS" : "FAIL"}
                  </span>
                </div>
              </div>
            ))}
          </div>
          <p className="text-[11px] text-slate-500">{data.mrz.note}</p>
        </div>
      )}

      {/* Officer Review Decision */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
        <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-[#FF9933]" />
          <span>Record Human Officer Review</span>
        </h3>
        {msg && (
          <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-medium">
            {msg}
          </div>
        )}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Review Decision</label>
            <select
              value={decision}
              onChange={(e) => setDecision(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white"
            >
              <option value="APPROVED_FOR_SCREENING">Approved — Screening Complete</option>
              <option value="FLAGGED_FOR_ESCALATION">Flagged — Escalate to Senior Officer</option>
              <option value="REJECTED_QUALITY">Rejected — Request Clearer Resubmission</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Officer Notes</label>
            <input
              type="text"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Document observations, physical check notes..."
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg"
            />
          </div>
        </div>

        <button
          onClick={() => setConfirmOpen(true)}
          disabled={saving}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#138808] hover:bg-emerald-800 text-white text-xs font-semibold shadow-sm disabled:opacity-50"
        >
          <Save className="w-4 h-4" />
          {saving ? "Saving Review..." : "Submit Officer Review & Corrections"}
        </button>
      </div>

      {/* Confirmation Dialog */}
      {confirmOpen && (
        <div className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl max-w-md w-full p-6 space-y-4 shadow-xl">
            <div className="flex items-center gap-2 text-[#0B2545] font-bold">
              <FileWarning className="w-5 h-5 text-[#FF9933]" />
              <span>Confirm Officer Review Submission</span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              This will record your decision (<strong>{decision}</strong>) and any OCR field corrections in the
              audit trail for Case <strong>{data.case_code}</strong>. Original AI predictions remain preserved.
            </p>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setConfirmOpen(false)}
                className="px-4 py-2 rounded-lg border border-slate-300 text-xs font-semibold text-slate-700"
              >
                Cancel
              </button>
              <button
                onClick={handleSaveReview}
                className="px-4 py-2 rounded-lg bg-[#0B2545] text-white text-xs font-semibold"
              >
                Confirm & Save
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
