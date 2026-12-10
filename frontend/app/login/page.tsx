"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { AlertCircle, CheckCircle2, Eye, EyeOff, Lock, Mail, ScanLine, ShieldCheck } from "lucide-react";
import Tilt3DCard from "@/components/Tilt3DCard";
import { api, setAuth } from "@/services/api";

const loginSchema = z.object({
  email: z.string().email("Enter a valid official email address"),
  password: z.string().min(6, "Password must be at least 6 characters"),
});

type LoginForm = z.infer<typeof loginSchema>;

export default function LoginPage() {
  const router = useRouter();
  const [showPwd, setShowPwd] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const {
    register,
    handleSubmit,
    setValue,
    formState: { errors, isSubmitting },
  } = useForm<LoginForm>({ resolver: zodResolver(loginSchema) });

  const onSubmit = async (data: LoginForm) => {
    setErrorMsg(null);
    try {
      const res = await api.login(data.email, data.password);
      setAuth(res.access_token, res.user);
      router.push("/");
    } catch (err: any) {
      setErrorMsg(err.message || "Authentication failed.");
    }
  };

  const fillDemo = (email: string) => {
    setValue("email", email);
    setValue("password", "IdSecure@2026");
  };

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-br from-[#071930] via-[#0B2545] to-[#13315C] relative overflow-hidden">
      <div className="gov-tricolour-bar w-full z-20" />

      {/* 3D Ambient Background Orbs */}
      <div className="pointer-events-none absolute -top-24 -left-24 w-96 h-96 rounded-full bg-[#FF9933]/15 blur-3xl animate-pulse" />
      <div className="pointer-events-none absolute bottom-0 right-0 w-[28rem] h-[28rem] rounded-full bg-[#1E40AF]/25 blur-3xl animate-pulse" />

      <header className="text-white py-4 px-6 z-10 border-b border-white/10 backdrop-blur-md">
        <div className="max-w-6xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-full bg-white/10 border border-[#FF9933]/70 flex items-center justify-center shadow-lg">
              <ShieldCheck className="w-6 h-6 text-[#FF9933] animate-spin-3d" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-wide">IDSECURE AI</h1>
              <p className="text-xs text-slate-300">
                Intelligent Document Screening • Explainable Verification • Secure Decisions
              </p>
            </div>
          </div>
          <span className="hidden sm:inline-block text-xs px-3 py-1 rounded-full bg-[#1E40AF] text-blue-100 border border-blue-400/30 font-medium">
            Academic Prototype Portal
          </span>
        </div>
      </header>

      <main className="flex-1 flex items-center justify-center p-4 sm:p-8 z-10">
        <div className="max-w-5xl w-full grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* 3D Floating Holographic ID Card Showcase */}
          <div className="hidden lg:flex lg:col-span-6 flex-col items-center justify-center space-y-6 text-white">
            <Tilt3DCard intensity={14} className="w-full max-w-md animate-float-3d">
              <div className="rounded-2xl bg-gradient-to-br from-[#13315C]/90 via-[#0B2545]/95 to-[#071930]/95 border border-blue-400/30 p-6 shadow-2xl relative overflow-hidden">
                <div className="gov-tricolour-bar w-full rounded-full mb-4" />
                <div className="flex items-center justify-between mb-4">
                  <span className="text-[11px] font-bold tracking-widest uppercase text-[#FF9933]">
                    AI Screening Engine v1.1
                  </span>
                  <ScanLine className="w-5 h-5 text-cyan-300 animate-pulse" />
                </div>
                <div className="flex items-center gap-4">
                  <div className="w-20 h-24 rounded-lg bg-gradient-to-b from-blue-500/20 to-slate-800 border border-blue-300/30 flex items-center justify-center text-[10px] text-blue-200 font-mono">
                    SPECIMEN
                  </div>
                  <div className="space-y-2 flex-1">
                    <div className="h-3 w-3/4 rounded bg-white/20" />
                    <div className="h-2.5 w-1/2 rounded bg-white/15" />
                    <div className="h-2.5 w-2/3 rounded bg-white/10" />
                    <div className="flex gap-2 pt-1">
                      <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-bold border border-emerald-400/30 flex items-center gap-1">
                        <CheckCircle2 className="w-3 h-3" /> ICAO MRZ
                      </span>
                      <span className="px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 text-[10px] font-bold border border-cyan-400/30">
                        ELA FORENSICS
                      </span>
                    </div>
                  </div>
                </div>
                <div className="mt-5 pt-3 border-t border-white/10 font-mono text-[10px] text-cyan-200/80 tracking-widest">
                  P&lt;INDSPECIMEN&lt;&lt;IDSECURE&lt;&lt;AI&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;
                </div>
              </div>
            </Tilt3DCard>
            <p className="text-xs text-slate-300 text-center max-w-sm leading-relaxed">
              Multi-model AI pipeline combining ViT Classification, OCR Extraction, ICAO Doc 9303 MRZ Validation, and
              Visual Tampering Forensics.
            </p>
          </div>

          {/* 3D Interactive Login Card */}
          <div className="lg:col-span-6 flex justify-center">
            <Tilt3DCard intensity={6} className="w-full max-w-md animate-reveal-3d">
              <div className="bg-white/95 backdrop-blur-md rounded-2xl shadow-2xl border border-white/40 overflow-hidden">
                <div className="bg-[#0B2545] px-6 py-5 text-white border-b-4 border-[#FF9933]">
                  <h2 className="text-lg font-semibold">Authorized Officer Sign In</h2>
                  <p className="text-xs text-slate-300 mt-1">
                    Access requires a verified Officer, Reviewer, or Administrator account.
                  </p>
                </div>

                <form onSubmit={handleSubmit(onSubmit)} className="p-6 space-y-4">
                  {errorMsg && (
                    <div className="flex items-start gap-2 p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs">
                      <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                      <span>{errorMsg}</span>
                    </div>
                  )}

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 uppercase tracking-wider mb-1.5">
                      Official Email
                    </label>
                    <div className="relative">
                      <Mail className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
                      <input
                        type="email"
                        {...register("email")}
                        placeholder="officer@idsecure.gov.in"
                        className="w-full pl-9 pr-3 py-2.5 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-[#1E40AF]"
                      />
                    </div>
                    {errors.email && <p className="text-xs text-red-600 mt-1">{errors.email.message}</p>}
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 uppercase tracking-wider mb-1.5">
                      Password
                    </label>
                    <div className="relative">
                      <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
                      <input
                        type={showPwd ? "text" : "password"}
                        {...register("password")}
                        placeholder="••••••••••••"
                        className="w-full pl-9 pr-10 py-2.5 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-[#1E40AF]"
                      />
                      <button
                        type="button"
                        onClick={() => setShowPwd(!showPwd)}
                        className="absolute right-3 top-2.5 text-slate-500 hover:text-slate-800"
                        aria-label="Toggle password visibility"
                      >
                        {showPwd ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                      </button>
                    </div>
                    {errors.password && <p className="text-xs text-red-600 mt-1">{errors.password.message}</p>}
                  </div>

                  <button
                    type="submit"
                    disabled={isSubmitting}
                    className="btn-3d w-full py-2.5 rounded-lg bg-[#0B2545] hover:bg-[#13315C] text-white font-semibold text-sm disabled:opacity-60"
                  >
                    {isSubmitting ? "Authenticating..." : "Sign In to Portal"}
                  </button>

                  <div className="pt-4 border-t border-slate-200">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
                      Academic Evaluation Accounts (Click to Fill)
                    </p>
                    <div className="grid grid-cols-3 gap-2">
                      <button
                        type="button"
                        onClick={() => fillDemo("officer@idsecure.gov.in")}
                        className="text-xs py-1.5 px-2 rounded border border-slate-300 hover:bg-blue-50 hover:border-[#1E40AF] text-slate-700 font-medium transition-colors"
                      >
                        Officer
                      </button>
                      <button
                        type="button"
                        onClick={() => fillDemo("reviewer@idsecure.gov.in")}
                        className="text-xs py-1.5 px-2 rounded border border-slate-300 hover:bg-blue-50 hover:border-[#1E40AF] text-slate-700 font-medium transition-colors"
                      >
                        Reviewer
                      </button>
                      <button
                        type="button"
                        onClick={() => fillDemo("admin@idsecure.gov.in")}
                        className="text-xs py-1.5 px-2 rounded border border-slate-300 hover:bg-blue-50 hover:border-[#1E40AF] text-slate-700 font-medium transition-colors"
                      >
                        Admin
                      </button>
                    </div>
                  </div>
                </form>
              </div>
            </Tilt3DCard>
          </div>
        </div>
      </main>

      <footer className="py-3 px-6 text-center text-xs text-slate-300 border-t border-white/10 z-10">
        IDSecure AI is a decision-support academic prototype. It does not prove identity or connect to official government databases.
      </footer>
    </div>
  );
}
