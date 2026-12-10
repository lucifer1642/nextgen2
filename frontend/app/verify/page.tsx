"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Camera,
  FileUp,
  Loader2,
  RotateCw,
  SlidersHorizontal,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import CaseResultView from "@/components/CaseResultView";
import GovShell from "@/components/GovShell";
import { api } from "@/services/api";
import { VerificationCase } from "@/types";

export default function VerifyDocumentPage() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const processingRef = useRef(false);
  const uploadedDocumentRef = useRef<{ file: File; fileUuid: string } | null>(null);

  const selfieInputRef = useRef<HTMLInputElement>(null);
  const [selfieFile, setSelfieFile] = useState<File | null>(null);
  const [selfieUrl, setSelfieUrl] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [rotation, setRotation] = useState(0);
  const [brightness, setBrightness] = useState(100);
  const [applyPerspective, setApplyPerspective] = useState(false);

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

  useEffect(() => () => {
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  const handleFileChosen = (file: File) => {
    if (processingRef.current) return;
    setError(null);
    setCaseResult(null);
    const allowed = ["image/jpeg", "image/png", "image/webp", "application/pdf"];
    if (!allowed.includes(file.type)) {
      setError("Only JPG, PNG, WEBP, and PDF files are supported.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError("File exceeds 10 MB maximum upload limit.");
      return;
    }
    setSelectedFile(file);
    uploadedDocumentRef.current = null;
    setRotation(0);
    setBrightness(100);
    if (file.type.startsWith("image/")) {
      setPreviewUrl(URL.createObjectURL(file));
    } else {
      setPreviewUrl(null);
    }
  };

  const startCamera = async () => {
    if (cameraStarting) return;
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access is unavailable in this browser or page context.");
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
      setError("Camera access denied or unavailable on this device.");
    } finally {
      setCameraStarting(false);
    }
  };

  const captureSnapshot = () => {
    if (!videoRef.current || !videoRef.current.videoWidth || !videoRef.current.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx?.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraReady(false);
    setCameraActive(false);

    canvas.toBlob((blob) => {
      if (blob) {
        const f = new File([blob], `webcam_capture_${Date.now()}.jpg`, { type: "image/jpeg" });
        handleFileChosen(f);
      }
    }, "image/jpeg", 0.92);
  };

  const handleRunScreening = async () => {
    if (!selectedFile || processingRef.current) return;
    processingRef.current = true;
    setProcessing(true);
    setError(null);
    setCaseResult(null);
    try {
      let fileUuid = uploadedDocumentRef.current?.file === selectedFile
        ? uploadedDocumentRef.current.fileUuid
        : null;
      if (!fileUuid) {
        const up = await api.uploadDocument(selectedFile);
        fileUuid = up.file_uuid;
        uploadedDocumentRef.current = { file: selectedFile, fileUuid };
      }
      let selfieUuid: string | null = null;
      if (selfieFile) {
        const s = await api.uploadDocument(selfieFile);
        selfieUuid = s.file_uuid;
      }
      const res = await api.processDocument(fileUuid, applyPerspective, selfieUuid);
      setCaseResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Document screening failed.");
    } finally {
      processingRef.current = false;
      setProcessing(false);
    }
  };

  return (
    <GovShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#0B2545]">Document Screening & Verification</h1>
          <p className="text-sm text-slate-600">
            Upload or capture an identity document (JPG, PNG, WEBP, PDF) to run Classification, OCR, Passport MRZ, and Tampering Forensics.
          </p>
        </div>

        {error && (
          <div className="p-4 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm font-medium">{error}</div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5">
            <div className="bg-white rounded-xl border border-slate-200 shadow-md p-5 space-y-4">
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  if (e.dataTransfer.files?.[0]) handleFileChosen(e.dataTransfer.files[0]);
                }}
                onClick={() => fileInputRef.current?.click()}
                className="border-2 border-dashed border-slate-300 hover:border-[#1E40AF] rounded-xl p-8 text-center cursor-pointer transition-all bg-slate-50/70 hover:bg-blue-50/40"
              >
                <UploadCloud className="w-10 h-10 text-[#1E40AF] mx-auto mb-2" />
                <p className="text-sm font-semibold text-[#0B2545]">Drag & drop document here, or click to browse</p>
                <p className="text-xs text-slate-500 mt-1">Supports JPG, PNG, WEBP, PDF up to 10 MB</p>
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

              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg border border-slate-300 bg-white text-xs font-semibold text-slate-700"
                >
                  <FileUp className="w-4 h-4" />
                  Browse File
                </button>
                <button
                  type="button"
                  onClick={startCamera}
                  disabled={cameraStarting}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg border border-slate-300 bg-white text-xs font-semibold text-slate-700 disabled:opacity-60"
                >
                  <Camera className="w-4 h-4" />
                  {cameraStarting ? "Requesting Camera..." : "Webcam Capture"}
                </button>
              </div>

              {cameraActive && (
                <div className="space-y-2 p-3 rounded-lg bg-slate-900 text-white">
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    onLoadedMetadata={() => setCameraReady(true)}
                    className="w-full rounded"
                  />
                  <button
                    type="button"
                    onClick={captureSnapshot}
                    disabled={!cameraReady}
                    className="w-full py-2 rounded bg-[#FF9933] text-[#0B2545] font-bold text-xs disabled:opacity-60"
                  >
                    Capture Document Frame
                  </button>
                </div>
              )}

              {selectedFile && (
                <div className="pt-3 border-t border-slate-200 space-y-3">
                  <div className="text-xs font-semibold text-slate-700">
                    Selected: <span className="font-mono text-[#1E40AF]">{selectedFile.name}</span> (
                    {(selectedFile.size / 1024).toFixed(1)} KB)
                  </div>

                  <div className="flex items-center justify-between text-xs">
                    <button
                      type="button"
                      onClick={() => setRotation((r) => (r + 90) % 360)}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-300 hover:bg-slate-50 font-medium"
                    >
                      <RotateCw className="w-3.5 h-3.5" />
                      Rotate ({rotation}°)
                    </button>
                    <label className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={applyPerspective}
                        onChange={(e) => setApplyPerspective(e.target.checked)}
                      />
                      Auto-Crop & Perspective Warp
                    </label>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-slate-600">
                      <span className="flex items-center gap-1">
                        <SlidersHorizontal className="w-3 h-3" /> Preview Brightness
                      </span>
                      <span>{brightness}%</span>
                    </div>
                    <input
                      type="range"
                      min={70}
                      max={140}
                      value={brightness}
                      onChange={(e) => setBrightness(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  <div className="p-3 rounded-lg border border-slate-200 bg-slate-50/70 space-y-2">
                    <div className="text-xs font-semibold text-slate-700">
                      Holder selfie (optional): face match against the document photo
                    </div>
                    <div className="flex items-center gap-3">
                      {selfieUrl && <img src={selfieUrl} alt="Selfie" className="w-14 h-14 object-cover rounded border border-slate-300" />}
                      <button
                        type="button"
                        onClick={() => selfieInputRef.current?.click()}
                        className="inline-flex items-center gap-1.5 py-1.5 px-3 rounded-lg border border-slate-300 bg-white text-xs font-semibold text-slate-700"
                      >
                        <Camera className="w-4 h-4" />
                        {selfieFile ? "Change selfie" : "Add selfie"}
                      </button>
                      {selfieFile && (
                        <button
                          type="button"
                          onClick={() => { setSelfieFile(null); setSelfieUrl(null); }}
                          className="text-xs text-slate-500 underline"
                        >
                          remove
                        </button>
                      )}
                    </div>
                    <input
                      ref={selfieInputRef}
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.currentTarget.files?.[0];
                        if (f) { setSelfieFile(f); setSelfieUrl(URL.createObjectURL(f)); }
                        e.currentTarget.value = "";
                      }}
                    />
                  </div>

                  <button
                    type="button"
                    onClick={handleRunScreening}
                    disabled={processing}
                    className="w-full py-3 rounded-lg bg-[#0B2545] hover:bg-[#13315C] text-white text-sm font-semibold flex items-center justify-center gap-2 disabled:opacity-60"
                  >
                    {processing ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        Running AI Screening Pipeline...
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4 text-[#FF9933]" />
                        Run AI Document Screening
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          </div>

          <div className="lg:col-span-7">
            <div className="bg-white rounded-xl border border-slate-200 shadow-md p-5 flex flex-col h-full">
              <h3 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider mb-3">
                3D Document Preview & AI Scanner
              </h3>
              <div className="relative flex-1 min-h-[300px] bg-slate-900/5 rounded-lg border border-slate-200 flex items-center justify-center overflow-hidden p-4">
                {processing && (
                  <div className="pointer-events-none absolute inset-x-0 h-1.5 bg-gradient-to-r from-transparent via-[#FF9933] to-transparent shadow-[0_0_18px_4px_rgba(255,153,51,0.75)] z-20 animate-scan-laser" />
                )}
                {previewUrl ? (
                  <img
                    src={previewUrl}
                    alt="Preview"
                    style={{
                      transform: `perspective(900px) rotate(${rotation}deg)`,
                      filter: `brightness(${brightness}%)`,
                    }}
                    className="max-h-[360px] max-w-full object-contain transition-transform duration-300 shadow-lg rounded"
                  />
                ) : selectedFile ? (
                  <div className="text-sm text-slate-600">PDF Document Ready: {selectedFile.name}</div>
                ) : (
                  <div className="text-sm text-slate-400">Upload or capture a document to preview</div>
                )}
              </div>
            </div>
          </div>
        </div>

        {caseResult && <CaseResultView initialCase={caseResult} onCaseUpdated={setCaseResult} />}
      </div>
    </GovShell>
  );
}
