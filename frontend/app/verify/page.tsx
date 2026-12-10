"use client";

import React, { useEffect, useRef, useState } from "react";
import { Camera, FileText, FileUp, ImageIcon, Loader2, RotateCw, ScanSearch, Sun, UploadCloud, UserRound, X } from "lucide-react";
import CaseResultView from "@/components/CaseResultView";
import Link from "next/link";
import AppShell, { useUser } from "@/components/AppShell";
import { api } from "@/services/api";
import { VerificationCase } from "@/types";
import { Alert, Button, buttonClass, Card, cn, EmptyState, PageHeader } from "@/components/ui";

function Step({ n, title, hint, children, done }: { n: number; title: string; hint?: string; children: React.ReactNode; done?: boolean }) {
  return (
    <section className="relative pl-10">
      <span
        className={cn(
          "absolute left-0 top-0 flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold ring-1 ring-inset transition-colors",
          done ? "bg-gradient-to-br from-brand-500 to-violet-500 text-white ring-transparent shadow-[0_6px_14px_-6px_rgba(99,102,241,0.8)]" : "neu-sm text-zinc-500 ring-transparent"
        )}
      >
        {n}
      </span>
      <h2 className="text-sm font-semibold text-zinc-900">{title}</h2>
      {hint && <p className="mt-0.5 text-[13px] text-zinc-500">{hint}</p>}
      <div className="mt-3">{children}</div>
    </section>
  );
}

export default function VerifyDocumentPage() {
  const user = useUser();
  if (user?.role === "Reviewer") {
    return (
      <AppShell>
        <Card className="mx-auto mt-10 max-w-lg">
          <EmptyState
            icon={<ScanSearch className="h-4 w-4" />}
            title="Screening is done by verification officers"
            description="Reviewers decide cases that officers submit. Open your review queue to see what is waiting."
          />
          <div className="flex justify-center pb-8">
            <Link href="/queue" className={buttonClass("primary")}>
              Open review queue
            </Link>
          </div>
        </Card>
      </AppShell>
    );
  }
  return <VerifyWorkspace />;
}

function VerifyWorkspace() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const processingRef = useRef(false);
  const uploadedDocumentRef = useRef<{ file: File; fileUuid: string } | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  const selfieInputRef = useRef<HTMLInputElement>(null);
  const [selfieFile, setSelfieFile] = useState<File | null>(null);
  const [selfieUrl, setSelfieUrl] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [rotation, setRotation] = useState(0);
  const [brightness, setBrightness] = useState(100);
  const [applyPerspective, setApplyPerspective] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [caseResult, setCaseResult] = useState<VerificationCase | null>(null);

  useEffect(() => {
    if (cameraActive && videoRef.current && cameraStreamRef.current) {
      videoRef.current.srcObject = cameraStreamRef.current;
    }
  }, [cameraActive]);

  useEffect(
    () => () => {
      cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    },
    []
  );

  useEffect(() => {
    if (caseResult) resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [caseResult]);

  const handleFileChosen = (file: File) => {
    if (processingRef.current) return;
    setError(null);
    setCaseResult(null);
    const allowed = ["image/jpeg", "image/png", "image/webp", "application/pdf"];
    if (!allowed.includes(file.type)) {
      setError("Only JPG, PNG, WEBP and PDF files are supported.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError("The file is larger than the 10 MB limit.");
      return;
    }
    setSelectedFile(file);
    uploadedDocumentRef.current = null;
    setRotation(0);
    setBrightness(100);
    setPreviewUrl(file.type.startsWith("image/") ? URL.createObjectURL(file) : null);
  };

  const stopCamera = () => {
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraReady(false);
    setCameraActive(false);
  };

  const startCamera = async () => {
    if (cameraStarting) return;
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access is not available in this browser.");
      return;
    }
    setCameraStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
      cameraStreamRef.current = stream;
      setCameraReady(false);
      setCameraActive(true);
    } catch {
      setError("Camera access was denied or no camera is available.");
    } finally {
      setCameraStarting(false);
    }
  };

  const captureSnapshot = () => {
    if (!videoRef.current || !videoRef.current.videoWidth || !videoRef.current.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    canvas.getContext("2d")?.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    stopCamera();
    canvas.toBlob(
      (blob) => {
        if (blob) handleFileChosen(new File([blob], `webcam_capture_${Date.now()}.jpg`, { type: "image/jpeg" }));
      },
      "image/jpeg",
      0.92
    );
  };

  const handleRunScreening = async () => {
    if (!selectedFile || processingRef.current) return;
    processingRef.current = true;
    setProcessing(true);
    setError(null);
    setCaseResult(null);
    try {
      let fileUuid = uploadedDocumentRef.current?.file === selectedFile ? uploadedDocumentRef.current.fileUuid : null;
      if (!fileUuid) {
        const up = await api.uploadDocument(selectedFile);
        fileUuid = up.file_uuid;
        uploadedDocumentRef.current = { file: selectedFile, fileUuid };
      }
      let selfieUuid: string | null = null;
      if (selfieFile) selfieUuid = (await api.uploadDocument(selfieFile)).file_uuid;
      setCaseResult(await api.processDocument(fileUuid, applyPerspective, selfieUuid));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Screening failed.");
    } finally {
      processingRef.current = false;
      setProcessing(false);
    }
  };

  return (
    <AppShell>
      <div className="space-y-6">
        <PageHeader
          title="Screen a document"
          description="Upload a passport, visa or licence. Add the holder's selfie to include face matching. When you're happy with the result, submit it to a reviewer."
        />

        {error && <Alert>{error}</Alert>}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,420px)_1fr]">
          {/* ------------------------------------------------ steps */}
          <Card className="space-y-8 p-6">
            <Step n={1} title="Document" hint="JPG, PNG, WEBP or PDF, up to 10 MB" done={!!selectedFile}>
              <div
                role="button"
                tabIndex={0}
                onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  if (e.dataTransfer.files?.[0]) handleFileChosen(e.dataTransfer.files[0]);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={cn(
                  "group flex cursor-pointer flex-col items-center rounded-2xl border border-dashed px-4 py-8 text-center transition-[border-color,background-color,transform] duration-200",
                  dragOver ? "border-brand-500 bg-brand-50/70 scale-[1.01]" : "neu-inset border-transparent hover:border-brand-300"
                )}
              >
                <span className="neu flex h-12 w-12 items-center justify-center rounded-2xl transition-transform duration-300 group-hover:-translate-y-0.5">
                  <UploadCloud className="h-5 w-5 text-brand-600" />
                </span>
                <p className="mt-3 text-sm font-medium text-zinc-800">
                  Drop a file here or <span className="text-brand-600">browse</span>
                </p>
                <p className="mt-0.5 text-xs text-zinc-500">The document stays on this server</p>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.pdf"
                className="hidden"
                onChange={(e) => {
                  if (e.currentTarget.files?.[0]) handleFileChosen(e.currentTarget.files[0]);
                  e.currentTarget.value = "";
                }}
              />

              <div className="mt-3 flex gap-2">
                <Button variant="secondary" size="sm" className="flex-1" onClick={() => fileInputRef.current?.click()}>
                  <FileUp className="h-4 w-4" />
                  Browse files
                </Button>
                <Button variant="secondary" size="sm" className="flex-1" onClick={cameraActive ? stopCamera : startCamera} disabled={cameraStarting}>
                  <Camera className="h-4 w-4" />
                  {cameraStarting ? "Starting camera…" : cameraActive ? "Close camera" : "Use webcam"}
                </Button>
              </div>

              {cameraActive && (
                <div className="mt-3 space-y-2 overflow-hidden rounded-xl bg-zinc-950 p-2 animate-fade-in">
                  <video ref={videoRef} autoPlay muted playsInline onLoadedMetadata={() => setCameraReady(true)} className="w-full rounded-lg" />
                  <Button size="sm" className="w-full" onClick={captureSnapshot} disabled={!cameraReady}>
                    Capture frame
                  </Button>
                </div>
              )}

              {selectedFile && (
                <div className="mt-3 flex items-center gap-3 rounded-xl border border-white/80 bg-white/60 px-3 py-2.5 backdrop-blur animate-fade-in">
                  {selectedFile.type.startsWith("image/") ? <ImageIcon className="h-4 w-4 text-zinc-400" /> : <FileText className="h-4 w-4 text-zinc-400" />}
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-[13px] font-medium text-zinc-800">{selectedFile.name}</p>
                    <p className="text-[11px] text-zinc-500">{(selectedFile.size / 1024).toFixed(1)} KB</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedFile(null);
                      setPreviewUrl(null);
                      setCaseResult(null);
                    }}
                    className="rounded-md p-1 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-700"
                    aria-label="Remove document"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              )}
            </Step>

            <Step n={2} title="Holder selfie" hint="Optional. Compared with the document photo." done={!!selfieFile}>
              <div className="flex items-center gap-3">
                {selfieUrl ? (
                  <img src={selfieUrl} alt="Selfie" className="h-12 w-12 rounded-full object-cover ring-2 ring-white shadow-card" />
                ) : (
                  <span className="neu-inset flex h-12 w-12 items-center justify-center rounded-full text-zinc-400">
                    <UserRound className="h-5 w-5" />
                  </span>
                )}
                <Button variant="secondary" size="sm" onClick={() => selfieInputRef.current?.click()}>
                  {selfieFile ? "Change selfie" : "Add selfie"}
                </Button>
                {selfieFile && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      setSelfieFile(null);
                      setSelfieUrl(null);
                    }}
                  >
                    Remove
                  </Button>
                )}
              </div>
              <input
                ref={selfieInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,.webp"
                className="hidden"
                onChange={(e) => {
                  const f = e.currentTarget.files?.[0];
                  if (f) {
                    setSelfieFile(f);
                    setSelfieUrl(URL.createObjectURL(f));
                  }
                  e.currentTarget.value = "";
                }}
              />
            </Step>

            <Step n={3} title="Run screening" hint="Six checks and the fusion model, about 4 seconds." done={!!caseResult}>
              <label className="neu-sm mb-4 flex cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2.5">
                <span>
                  <span className="block text-[13px] font-medium text-zinc-800">Auto-crop and straighten</span>
                  <span className="block text-[11px] text-zinc-500">For photos taken at an angle</span>
                </span>
                <input type="checkbox" checked={applyPerspective} onChange={(e) => setApplyPerspective(e.target.checked)} className="h-4 w-4 accent-brand-600" />
              </label>
              <Button size="lg" className="w-full" onClick={handleRunScreening} disabled={!selectedFile || processing}>
                {processing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Screening…
                  </>
                ) : (
                  <>
                    <ScanSearch className="h-4 w-4" />
                    Run screening
                  </>
                )}
              </Button>
            </Step>
          </Card>

          {/* ------------------------------------------------ preview */}
          <Card className="flex flex-col overflow-hidden">
            <div className="flex items-center justify-between border-b border-zinc-100 px-5 py-3">
              <h2 className="text-sm font-semibold text-zinc-900">Preview</h2>
              {previewUrl && (
                <div className="flex items-center gap-3">
                  <label className="flex items-center gap-2 text-xs text-zinc-500">
                    <Sun className="h-3.5 w-3.5" />
                    <input type="range" min={70} max={140} value={brightness} onChange={(e) => setBrightness(Number(e.target.value))} className="w-24 accent-brand-600" aria-label="Preview brightness" />
                  </label>
                  <Button variant="ghost" size="sm" onClick={() => setRotation((r) => (r + 90) % 360)}>
                    <RotateCw className="h-3.5 w-3.5" />
                    Rotate
                  </Button>
                </div>
              )}
            </div>
            <div className="relative flex min-h-[380px] flex-1 items-center justify-center overflow-hidden bg-white/25 bg-grid p-6 [--scan-distance:420px]">
              {processing && <div className="pointer-events-none absolute inset-x-0 top-0 z-10 h-16 bg-gradient-to-b from-transparent via-brand-500/25 to-transparent animate-scan" />}
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Document preview"
                  style={{ transform: `rotate(${rotation}deg)`, filter: `brightness(${brightness}%)` }}
                  className="max-h-[440px] max-w-full rounded-lg object-contain shadow-raised ring-1 ring-zinc-200 transition-transform duration-300 ease-out-expo"
                />
              ) : selectedFile ? (
                <div className="flex flex-col items-center gap-2 text-sm text-zinc-600">
                  <FileText className="h-8 w-8 text-zinc-400" />
                  PDF ready: {selectedFile.name}
                </div>
              ) : (
                <div className="flex flex-col items-center gap-2 text-center">
                  <ImageIcon className="h-8 w-8 text-zinc-300" />
                  <p className="text-sm text-zinc-500">Your document preview appears here</p>
                </div>
              )}
            </div>
          </Card>
        </div>

        {caseResult && (
          <div ref={resultRef} className="scroll-mt-20 animate-fade-up">
            <CaseResultView initialCase={caseResult} onCaseUpdated={setCaseResult} />
          </div>
        )}
      </div>
    </AppShell>
  );
}
