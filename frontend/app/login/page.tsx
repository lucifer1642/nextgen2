"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { AlertCircle, ArrowLeft, ArrowRight, Eye, EyeOff, Loader2, ScanFace, ShieldCheck, Binary } from "lucide-react";
import { api, setAuth } from "@/services/api";
import { Button, cn, inputClass, labelClass, Logo } from "@/components/ui";
import { Aurora, WordRotator } from "@/components/motion";

const loginSchema = z.object({
  email: z.string().email("Enter a valid email address"),
  password: z.string().min(6, "Password must be at least 6 characters"),
});
type LoginForm = z.infer<typeof loginSchema>;

const demoAccounts = [
  { role: "Officer", email: "officer@idsecure.gov.in", note: "Screen documents" },
  { role: "Reviewer", email: "reviewer@idsecure.gov.in", note: "Review cases" },
  { role: "Admin", email: "admin@idsecure.gov.in", note: "Users and audit" },
];

export default function LoginPage() {
  const router = useRouter();
  const [showPwd, setShowPwd] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);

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
      router.push("/dashboard");
    } catch (err: any) {
      setErrorMsg(err.message || "Sign-in failed. Check your email and password.");
    }
  };

  const fillDemo = (email: string) => {
    setPicked(email);
    setValue("email", email, { shouldValidate: true });
    setValue("password", "IdSecure@2026", { shouldValidate: true });
  };

  return (
    <div className="grid min-h-screen bg-[#eceff7] lg:grid-cols-[1.05fr_1fr]">
      {/* ------------------------------------------------------------ brand panel */}
      <aside className="noise relative hidden overflow-hidden bg-[#07081a] text-white lg:flex lg:flex-col">
        <Aurora tone="dark" />
        <div aria-hidden className="absolute inset-0 bg-grid-dark mask-fade-b" />

        <div className="relative flex h-full flex-col justify-between p-12">
          <Link href="/" aria-label="IDSecure AI home">
            <Logo tone="light" />
          </Link>

          <div className="max-w-md">
            <h2 className="text-[38px] font-semibold leading-[1.08] tracking-[-0.035em]">
              Every decision
              <br />
              comes with its <WordRotator words={["evidence.", "reasons.", "audit trail."]} className="text-shimmer" />
            </h2>
            <p className="mt-4 text-[15px] leading-relaxed text-zinc-400">
              Six independent checks, one calibrated fraud probability, and the reasons an officer needs to confirm it.
            </p>
            <ul className="mt-10 space-y-5">
              {[
                { icon: Binary, title: "Exact MRZ checks", body: "ICAO 9303 check digits recomputed on every passport and visa." },
                { icon: ScanFace, title: "Face and photo forensics", body: "ArcFace matching plus splice and photo-swap detectors." },
                { icon: ShieldCheck, title: "Private by default", body: "CPU inference on your own server, with a full audit trail." },
              ].map((f) => (
                <li key={f.title} className="glass-dark flex gap-4 rounded-2xl p-3.5 animate-fade-up">
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-brand-500/40 to-violet-500/30 ring-1 ring-inset ring-white/15">
                    <f.icon className="h-4 w-4 text-brand-300" />
                  </span>
                  <div>
                    <p className="text-sm font-medium text-zinc-100">{f.title}</p>
                    <p className="mt-0.5 text-[13px] text-zinc-400">{f.body}</p>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          <div className="space-y-1 font-mono text-[11px] leading-relaxed tracking-wide text-zinc-600" aria-hidden>
            <p>P&lt;INDSPECIMEN&lt;&lt;IDSECURE&lt;&lt;AI&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;</p>
            <p>A0000000&lt;0IND0001010M3012315&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;06</p>
          </div>
        </div>
      </aside>

      {/* ------------------------------------------------------------ form */}
      <main className="relative flex flex-col overflow-hidden">
        <Aurora />
        <div aria-hidden className="absolute inset-0 bg-grid opacity-70 mask-fade-b" />
        <div className="relative flex items-center justify-between px-6 py-5 sm:px-10">
          <span className="lg:hidden">
            <Logo />
          </span>
          <Link href="/" className="ml-auto inline-flex items-center gap-1.5 text-[13px] text-zinc-500 transition-colors hover:text-zinc-900">
            <ArrowLeft className="h-4 w-4" />
            Back to home
          </Link>
        </div>

        <div className="relative flex flex-1 items-center justify-center px-6 pb-16 sm:px-10">
          <div className="glass-strong w-full max-w-[440px] rounded-3xl p-8 animate-fade-up sm:p-9">
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-950">Sign in to IDSecure</h1>
            <p className="mt-1.5 text-sm text-zinc-500">Use your officer, reviewer or administrator account.</p>

            <form onSubmit={handleSubmit(onSubmit)} className="mt-8 space-y-5" noValidate>
              {errorMsg && (
                <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-[13px] text-rose-700">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{errorMsg}</span>
                </div>
              )}

              <div>
                <label htmlFor="email" className={labelClass}>
                  Work email
                </label>
                <input id="email" type="email" autoComplete="email" {...register("email")} placeholder="name@organisation.gov.in" className={cn(inputClass, "h-10")} />
                {errors.email && <p className="mt-1.5 text-xs text-rose-600">{errors.email.message}</p>}
              </div>

              <div>
                <label htmlFor="password" className={labelClass}>
                  Password
                </label>
                <div className="relative">
                  <input
                    id="password"
                    type={showPwd ? "text" : "password"}
                    autoComplete="current-password"
                    {...register("password")}
                    placeholder="Enter your password"
                    className={cn(inputClass, "h-10 pr-10")}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPwd((s) => !s)}
                    className="absolute inset-y-0 right-0 flex w-10 items-center justify-center text-zinc-400 transition-colors hover:text-zinc-700"
                    aria-label={showPwd ? "Hide password" : "Show password"}
                  >
                    {showPwd ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
                {errors.password && <p className="mt-1.5 text-xs text-rose-600">{errors.password.message}</p>}
              </div>

              <Button type="submit" size="lg" disabled={isSubmitting} className="w-full">
                {isSubmitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Signing in…
                  </>
                ) : (
                  <>
                    Sign in
                    <ArrowRight className="h-4 w-4" />
                  </>
                )}
              </Button>
            </form>

            <div className="mt-10">
              <div className="flex items-center gap-3">
                <span className="h-px flex-1 bg-zinc-200" />
                <span className="text-xs text-zinc-400">Demo accounts for evaluation</span>
                <span className="h-px flex-1 bg-zinc-200" />
              </div>
              <div className="mt-4 grid grid-cols-3 gap-2">
                {demoAccounts.map((d) => (
                  <button
                    key={d.email}
                    type="button"
                    onClick={() => fillDemo(d.email)}
                    className={cn(
                      "rounded-xl px-3 py-2.5 text-left",
                      picked === d.email ? "neu-inset ring-1 ring-brand-400/60" : "neu-btn"
                    )}
                  >
                    <span className="block text-[13px] font-medium text-zinc-900">{d.role}</span>
                    <span className="block text-[11px] text-zinc-500">{d.note}</span>
                  </button>
                ))}
              </div>
              <p className="mt-3 text-xs text-zinc-400">Picking an account fills in its email and the shared demo password.</p>
            </div>
          </div>
        </div>

        <p className="relative px-6 pb-6 text-center text-xs text-zinc-500 sm:px-10">
          Academic prototype. Decision support only; not connected to government databases.
        </p>
      </main>
    </div>
  );
}
