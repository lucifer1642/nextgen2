import Link from "next/link";
import {
  ArrowRight,
  BadgeCheck,
  Binary,
  Cpu,
  FileScan,
  Fingerprint,
  KeyRound,
  Layers,
  LockKeyhole,
  ScanFace,
  ScrollText,
  ShieldCheck,
  Sparkles,
  Type,
  Upload,
  UserCheck,
  Workflow,
  XCircle,
  Zap,
} from "lucide-react";
import { buttonClass, Logo, cn } from "@/components/ui";
import { Aurora, CountUp, Reveal, Spotlight, TiltCard, WordRotator } from "@/components/motion";

/* Every number on this page comes from the project's held-out evaluation (report, Chapter 4). */

const stats = [
  { value: 0.96, decimals: 3, suffix: "", label: "Fusion AUC on 100 unseen screening cases" },
  { value: 95.6, decimals: 1, suffix: "%", label: "Genuine faces accepted at a 0.1% false-accept rate" },
  { value: 100, decimals: 0, suffix: "%", label: "MRZ tampering and impostor selfies caught" },
  { value: 4, decimals: 0, suffix: " s", prefix: "~", label: "Per case on an ordinary laptop CPU" },
];

const checks = [
  { icon: Type, title: "Forged characters", body: "A YOLO26 detector scans the page tile by tile at native resolution for characters that were reprinted or edited.", tag: "63,704 FCD tiles", hue: "from-indigo-500 to-violet-500" },
  { icon: ScanFace, title: "Swapped or spliced photo", body: "A ViT-B/16 splice detector and a portrait-swap classifier inspect the photo area for pasted faces and blending seams.", tag: "AUC 0.946 · 0.944", hue: "from-violet-500 to-fuchsia-500" },
  { icon: Binary, title: "MRZ check digits", body: "The machine-readable zone is read and every ICAO Doc 9303 check digit is recomputed. An edited date cannot hide.", tag: "Exact rule", hue: "from-sky-500 to-indigo-500" },
  { icon: FileScan, title: "Printed fields vs MRZ", body: "Dates, document number, surname and nationality printed on the page are compared with what the MRZ says.", tag: "Printed-only edits", hue: "from-cyan-500 to-sky-500" },
  { icon: UserCheck, title: "Face match", body: "SCRFD and ArcFace compare the holder's selfie with the document portrait at a threshold set for 0.1% false accepts.", tag: "TAR 95.6% @ 0.1% FAR", hue: "from-emerald-500 to-teal-500" },
  { icon: Layers, title: "Calibrated fusion", body: "LightGBM weighs fourteen signals into one fraud probability, with thresholds set from measured error rates.", tag: "4.1% genuine flagged", hue: "from-amber-500 to-orange-500" },
];

const scenarios = [
  { label: "Impostor selfie", value: 100 },
  { label: "MRZ tampering", value: 100 },
  { label: "Printed-field edits", value: 77.8 },
  { label: "Photo swap", value: 69.2 },
];

const tech = ["ICAO Doc 9303", "YOLO26", "ViT-B/16", "ArcFace", "SCRFD", "ResNet-18", "LightGBM", "RapidOCR", "ONNX Runtime", "FastAPI", "Next.js"];

const evidence = [
  { status: "PASS", source: "Face match · ArcFace", detail: "Cosine 0.671 vs threshold 0.204" },
  { status: "FAIL", source: "MRZ check digits · ICAO 9303", detail: "Failed: date of birth, composite" },
  { status: "WARN", source: "Printed fields vs MRZ", detail: "Date of birth not in printed text" },
  { status: "PASS", source: "Portrait swap detector", detail: "P(swap) 0.463 vs threshold 0.632" },
];

function StatusChip({ status }: { status: string }) {
  const map: Record<string, string> = {
    PASS: "bg-emerald-50 text-emerald-700 ring-emerald-200",
    WARN: "bg-amber-50 text-amber-800 ring-amber-200",
    FAIL: "bg-rose-50 text-rose-700 ring-rose-200",
  };
  return <span className={cn("rounded-md px-1.5 py-0.5 text-[10px] font-semibold ring-1 ring-inset", map[status])}>{status}</span>;
}

/* Product mock-up of a screened case, drawn in HTML so it stays sharp at any size. */
function CaseMock() {
  return (
    <div className="glow-border shadow-[0_40px_120px_-30px_rgba(99,102,241,0.65)]">
      <div className="glass-strong overflow-hidden rounded-[19px]">
        <div className="flex items-center justify-between border-b border-indigo-950/[0.06] bg-white/40 px-4 py-2.5">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-300" />
            <span className="h-2.5 w-2.5 rounded-full bg-amber-300" />
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-300" />
          </div>
          <span className="font-mono text-[11px] text-zinc-500">IDS-20261210-AF128E · Passport</span>
          <span className="text-[11px] text-zinc-400">3.96 s</span>
        </div>

        <div className="grid gap-4 p-4 sm:grid-cols-[1.05fr_1fr]">
          <div className="relative overflow-hidden rounded-xl border border-violet-200/70 bg-gradient-to-br from-violet-50 via-indigo-50 to-sky-50 p-3.5 [--scan-distance:200px]">
            <div className="pointer-events-none absolute inset-x-0 top-0 h-10 bg-gradient-to-b from-transparent via-brand-400/30 to-transparent animate-scan" />
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-bold tracking-[0.18em] text-indigo-900/80">PASSPORT · IND</span>
              <span className="text-[9px] font-medium text-indigo-900/50">Specimen</span>
            </div>
            <div className="mt-3 flex gap-3">
              <div className="relative h-[84px] w-[66px] shrink-0 overflow-hidden rounded-md bg-gradient-to-b from-slate-300 to-slate-400 ring-2 ring-emerald-500/80">
                <svg viewBox="0 0 66 84" className="absolute inset-0 h-full w-full text-slate-100/90" aria-hidden>
                  <circle cx="33" cy="32" r="14" fill="currentColor" />
                  <path d="M8 84c2-17 12-26 25-26s23 9 25 26Z" fill="currentColor" />
                </svg>
              </div>
              <dl className="grid min-w-0 flex-1 grid-cols-[auto_1fr] content-start gap-x-2 gap-y-1 text-[10px] leading-tight">
                {[
                  ["Surname", "RAO"],
                  ["Given", "ANANYA"],
                  ["No.", "Z4829173"],
                  ["Birth", "12 MAR 1995"],
                  ["Expiry", "21 APR 2031"],
                ].map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="whitespace-nowrap text-indigo-900/50">{k}</dt>
                    <dd className={cn("justify-self-start whitespace-nowrap font-semibold text-indigo-950", k === "Birth" && "-mx-0.5 rounded bg-amber-200/80 px-0.5")}>{v}</dd>
                  </div>
                ))}
              </dl>
            </div>
            <div className="mt-3 rounded-md border border-sky-400/60 bg-white/60 px-2 py-1.5 font-mono text-[9.5px] leading-[1.45] tracking-tight text-indigo-950">
              <div className="truncate">P&lt;INDRAO&lt;&lt;ANANYA&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;&lt;</div>
              <div className="truncate">
                Z4829173&lt;6IND95<span className="rounded-sm bg-rose-500 px-px text-white">0</span>3127F3104218&lt;&lt;&lt;&lt;&lt;&lt;<span className="rounded-sm bg-rose-500 px-px text-white">4</span>
              </div>
            </div>
          </div>

          <div className="flex flex-col">
            <p className="text-[11px] font-semibold text-zinc-900">Evidence</p>
            <ul className="mt-2 space-y-1.5">
              {evidence.map((e) => (
                <li key={e.source} className="flex items-start gap-2 rounded-lg border border-white/80 bg-white/55 px-2.5 py-2 shadow-[0_1px_0_rgba(255,255,255,0.9)_inset]">
                  <StatusChip status={e.status} />
                  <div className="min-w-0">
                    <p className="truncate text-[11px] font-medium text-zinc-800">{e.source}</p>
                    <p className="truncate text-[10px] text-zinc-500">{e.detail}</p>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-indigo-950/[0.06] bg-white/30 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <span className="rounded-md bg-gradient-to-br from-rose-500 to-rose-600 px-2 py-1 text-[11px] font-semibold text-white shadow-[0_6px_14px_-6px_rgba(225,29,72,0.8)]">Reject</span>
            <span className="text-[12px] text-zinc-600">
              Fraud probability <span className="font-semibold text-zinc-900 tabular">0.955</span>
            </span>
          </div>
          <div className="hidden h-1.5 w-32 overflow-hidden rounded-full bg-indigo-950/10 sm:block">
            <div className="h-full w-[95.5%] rounded-full bg-gradient-to-r from-amber-400 via-rose-500 to-rose-600" />
          </div>
        </div>
      </div>
    </div>
  );
}

function SectionTitle({ eyebrow, title, light, className }: { eyebrow: string; title: string; light?: boolean; className?: string }) {
  return (
    <Reveal className={cn("max-w-2xl", className)}>
      <p className={cn("inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium", light ? "glass-dark text-brand-200" : "glass text-brand-700")}>
        <span className={cn("h-1.5 w-1.5 rounded-full", light ? "bg-brand-300" : "bg-brand-500")} />
        {eyebrow}
      </p>
      <h2 className={cn("mt-4 text-3xl font-semibold tracking-[-0.03em] sm:text-[42px] sm:leading-[1.1]", light ? "text-white" : "text-zinc-950")}>{title}</h2>
    </Reveal>
  );
}

export default function LandingPage() {
  return (
    <div className="relative min-h-screen overflow-x-clip bg-[#eceff7] text-zinc-900">
      {/* ------------------------------------------------------------ floating glass nav */}
      <header className="fixed inset-x-0 top-4 z-50 px-4">
        <div className="glass-strong mx-auto flex h-14 max-w-5xl items-center justify-between rounded-full pl-5 pr-2">
          <Link href="/" aria-label="IDSecure AI home">
            <Logo />
          </Link>
          <nav className="hidden items-center gap-1 text-[13px] text-zinc-600 md:flex">
            {[
              ["#how", "How it works"],
              ["#checks", "Checks"],
              ["#results", "Results"],
              ["#security", "Security"],
            ].map(([href, label]) => (
              <a key={href} href={href} className="rounded-full px-3 py-1.5 transition-colors duration-150 hover:bg-white/70 hover:text-zinc-900">
                {label}
              </a>
            ))}
          </nav>
          <div className="flex items-center gap-1.5">
            <Link href="/login" className={buttonClass("primary", "md", "rounded-full")}>
              Sign in
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </header>

      {/* ------------------------------------------------------------ hero (dark aurora) */}
      <section className="noise relative overflow-hidden bg-[#07081a] pb-28 pt-36 text-white lg:pb-36 lg:pt-44">
        <Aurora tone="dark" />
        <div aria-hidden className="absolute inset-0 bg-grid-dark mask-fade-b" />
        <div aria-hidden className="absolute inset-x-0 bottom-0 h-40 bg-gradient-to-b from-transparent to-[#eceff7]" />

        <div className="relative mx-auto grid max-w-6xl items-center gap-16 px-5 sm:px-8 lg:grid-cols-[1.05fr_1fr]">
          <div className="animate-fade-up">
            <span className="glass-dark inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs text-zinc-300">
              <Sparkles className="h-3.5 w-3.5 text-brand-300" />
              Explainable AI for identity document screening
            </span>
            <h1 className="mt-7 text-[42px] font-semibold leading-[1.04] tracking-[-0.04em] sm:text-[60px]">
              Catch{" "}
              <WordRotator words={["forged characters", "swapped photos", "tampered MRZs", "impostor selfies"]} className="text-shimmer" />
              <br />
              before they become fraud.
            </h1>
            <p className="mt-6 max-w-xl text-[17px] leading-relaxed text-zinc-400">
              IDSecure runs six independent checks on a passport, visa or licence and the holder&apos;s selfie, then shows your officers exactly why a case
              passed, needs review, or should be rejected.
            </p>
            <div className="mt-9 flex flex-wrap items-center gap-3">
              <Link href="/login" className={buttonClass("primary", "lg", "rounded-full px-6")}>
                Start screening
                <ArrowRight className="h-4 w-4" />
              </Link>
              <a href="#how" className="glass-dark inline-flex h-11 items-center gap-2 rounded-full px-6 text-[15px] font-medium text-white transition-colors hover:bg-white/10">
                See how it works
              </a>
            </div>
            <div className="mt-9 flex flex-wrap items-center gap-x-6 gap-y-2 text-[13px] text-zinc-400">
              <span className="inline-flex items-center gap-1.5">
                <Cpu className="h-4 w-4 text-brand-300" /> CPU-only, no GPU
              </span>
              <span className="inline-flex items-center gap-1.5">
                <LockKeyhole className="h-4 w-4 text-brand-300" /> Documents stay on your server
              </span>
              <span className="inline-flex items-center gap-1.5">
                <ScrollText className="h-4 w-4 text-brand-300" /> Every action audit-logged
              </span>
            </div>
          </div>

          <div className="relative animate-fade-up [animation-delay:150ms]">
            <TiltCard max={7}>
              <CaseMock />
            </TiltCard>
            {/* floating glass chips */}
            <div className="glass-strong animate-float absolute -left-8 -top-12 hidden items-center gap-2 rounded-2xl px-3 py-2 text-zinc-800 sm:flex">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-rose-400 to-rose-600 text-white">
                <XCircle className="h-4 w-4" />
              </span>
              <span className="text-[12px] leading-tight">
                <span className="block font-semibold">Check digit failed</span>
                <span className="text-zinc-500">date of birth</span>
              </span>
            </div>
            <div className="glass-strong animate-float absolute -bottom-14 -right-6 hidden items-center gap-2 rounded-2xl px-3 py-2 text-zinc-800 [animation-delay:-3s] sm:flex">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-violet-500 text-white">
                <Zap className="h-4 w-4" />
              </span>
              <span className="text-[12px] leading-tight">
                <span className="block font-semibold">3.96 s on a laptop CPU</span>
                <span className="text-zinc-500">7 models, no GPU</span>
              </span>
            </div>
          </div>
        </div>

        {/* tech marquee */}
        <div className="relative mx-auto mt-24 max-w-6xl px-5 sm:px-8">
          <p className="mb-4 text-center text-xs uppercase tracking-[0.2em] text-zinc-500">Built on open standards and models</p>
          <div className="glass-dark mask-fade-x overflow-hidden rounded-2xl py-4">
            <div className="animate-marquee flex w-max gap-10 pr-10">
              {[...tech, ...tech].map((t, i) => (
                <span key={i} className="whitespace-nowrap font-mono text-sm text-zinc-300">
                  {t}
                </span>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ stats (neumorphic) */}
      <section className="relative">
        <div className="mx-auto grid max-w-6xl grid-cols-2 gap-5 px-5 py-20 sm:px-8 lg:grid-cols-4">
          {stats.map((s, i) => (
            <Reveal key={s.label} delay={i * 90} className="neu rounded-3xl p-6 transition-transform duration-300 ease-out-expo hover:-translate-y-1">
              <div className="bg-gradient-to-br from-zinc-950 to-brand-700 bg-clip-text text-4xl font-semibold tracking-tight text-transparent">
                <CountUp value={s.value} decimals={s.decimals} suffix={s.suffix} prefix={s.prefix} />
              </div>
              <p className="mt-2 text-[13px] leading-snug text-zinc-500">{s.label}</p>
            </Reveal>
          ))}
        </div>
        <p className="mx-auto -mt-10 max-w-6xl px-5 pb-6 text-center text-xs text-zinc-500 sm:px-8">
          Measured on held-out data the models never saw: unseen countries, source images and people.
        </p>
      </section>

      {/* ------------------------------------------------------------ how it works */}
      <section id="how" className="relative scroll-mt-24 overflow-hidden">
        <Aurora className="opacity-70 [mask-image:linear-gradient(to_bottom,transparent,black_22%,black_78%,transparent)]" />
        <div className="relative mx-auto max-w-6xl px-5 py-24 sm:px-8">
          <SectionTitle eyebrow="How it works" title="From upload to an explained decision in seconds." />
          <ol className="relative mt-16 grid gap-6 md:grid-cols-3">
            <div aria-hidden className="absolute left-[16%] right-[16%] top-[54px] hidden h-px bg-gradient-to-r from-brand-300 via-violet-300 to-sky-300 md:block" />
            {[
              { icon: Upload, title: "Upload the document", body: "Drop a passport, visa or licence image or capture it with a webcam. Add the holder's selfie to enable face matching." },
              { icon: Workflow, title: "Six checks run", body: "Document content and face checks each look for a different kind of fraud, so beating one check is not enough." },
              { icon: ShieldCheck, title: "Pass, review or reject", body: "A calibrated fraud probability, the evidence behind it, an annotated image and a PDF report the officer signs off." },
            ].map((step, i) => (
              <Reveal as="li" key={step.title} delay={i * 120} className="glass relative rounded-3xl p-7">
                <div className="flex items-center justify-between">
                  <span className="neu flex h-14 w-14 items-center justify-center rounded-2xl text-brand-600">
                    <step.icon className="h-6 w-6" />
                  </span>
                  <span className="font-mono text-4xl font-semibold text-indigo-950/[0.07]">0{i + 1}</span>
                </div>
                <h3 className="mt-6 text-lg font-semibold text-zinc-900">{step.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-zinc-600">{step.body}</p>
              </Reveal>
            ))}
          </ol>
        </div>
      </section>

      {/* ------------------------------------------------------------ checks */}
      <section id="checks" className="relative scroll-mt-24">
        <div className="mx-auto max-w-6xl px-5 py-24 sm:px-8">
          <div className="flex flex-col justify-between gap-6 md:flex-row md:items-end">
            <SectionTitle eyebrow="Six independent checks" title="Each check catches a different forgery." />
            <Reveal delay={100} className="max-w-sm text-sm leading-relaxed text-zinc-600">
              Exact rules where the standard allows them, learned models where it does not, and one calibrated model to combine them.
            </Reveal>
          </div>
          <div className="mt-14 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {checks.map((c, i) => (
              <Reveal key={c.title} delay={(i % 3) * 90}>
                <Spotlight className="glass group h-full rounded-3xl p-7 transition-transform duration-300 ease-out-expo hover:-translate-y-1.5">
                  <span className={cn("flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br text-white shadow-[0_10px_24px_-10px_rgba(79,70,229,0.8)] transition-transform duration-300 group-hover:-rotate-6 group-hover:scale-110", c.hue)}>
                    <c.icon className="h-5 w-5" />
                  </span>
                  <h3 className="mt-6 text-[17px] font-semibold text-zinc-900">{c.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-zinc-600">{c.body}</p>
                  <p className="neu-inset mt-6 inline-flex rounded-full px-3 py-1 font-mono text-[11px] text-zinc-600">{c.tag}</p>
                </Spotlight>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ results */}
      <section id="results" className="relative scroll-mt-24 overflow-hidden">
        <Aurora className="opacity-60 [mask-image:linear-gradient(to_bottom,transparent,black_22%,black_78%,transparent)]" />
        <div className="relative mx-auto grid max-w-6xl items-center gap-14 px-5 py-24 sm:px-8 lg:grid-cols-2">
          <div>
            <SectionTitle eyebrow="Measured, not promised" title="88% of fraud caught. 96% of genuine cases cleared." />
            <Reveal delay={100}>
              <p className="mt-5 text-[15px] leading-relaxed text-zinc-600">
                On 100 screening cases built from people none of the models had seen, the fusion model sent 88.2% of fraudulent cases to review or rejection,
                while 95.9% of genuine applicants passed straight through (a false-alarm rate of just 4.1%). Photo swaps remain the hardest, and the report says so.
              </p>
            </Reveal>
            <Reveal delay={180} className="mt-8 grid grid-cols-3 gap-4">
              {[
                [0.96, 3, "", "Test AUC"],
                [60.8, 1, "%", "Rejected outright"],
                [2.0, 1, "%", "Genuine rejected"],
              ].map(([v, d, s, l]) => (
                <div key={l as string} className="neu-sm rounded-2xl p-4">
                  <dt className="text-xs text-zinc-500">{l}</dt>
                  <dd className="mt-1 text-2xl font-semibold tracking-tight text-zinc-950">
                    <CountUp value={v as number} decimals={d as number} suffix={s as string} />
                  </dd>
                </div>
              ))}
            </Reveal>
          </div>

          <Reveal delay={120} className="glass-strong rounded-3xl p-7 sm:p-8">
            <div className="flex items-baseline justify-between">
              <h3 className="text-sm font-semibold text-zinc-900">Detection rate by fraud type</h3>
              <span className="text-xs text-zinc-500">at the review threshold</span>
            </div>
            <ul className="mt-7 space-y-6">
              {scenarios.map((s, i) => (
                <li key={s.label}>
                  <div className="flex items-baseline justify-between text-sm">
                    <span className="text-zinc-700">{s.label}</span>
                    <span className="font-semibold text-zinc-900 tabular">{s.value}%</span>
                  </div>
                  <div className="neu-inset mt-2.5 h-3 overflow-hidden rounded-full p-0.5">
                    <div className="grow-bar h-full rounded-full bg-gradient-to-r from-brand-500 via-violet-500 to-sky-400" style={{ width: `${s.value}%`, "--reveal-delay": `${200 + i * 120}ms` } as React.CSSProperties} />
                  </div>
                </li>
              ))}
              <li>
                <div className="flex items-baseline justify-between text-sm">
                  <span className="text-zinc-700">Genuine documents flagged</span>
                  <span className="font-semibold text-zinc-900 tabular">4.1%</span>
                </div>
                <div className="neu-inset mt-2.5 h-3 overflow-hidden rounded-full p-0.5">
                  <div className="grow-bar h-full rounded-full bg-gradient-to-r from-rose-400 to-rose-500" style={{ width: "4.1%", "--reveal-delay": "700ms" } as React.CSSProperties} />
                </div>
              </li>
            </ul>
          </Reveal>
        </div>
      </section>

      {/* ------------------------------------------------------------ explainability (dark glass) */}
      <section className="noise relative overflow-hidden bg-[#07081a] text-white">
        <Aurora tone="dark" />
        <div aria-hidden className="absolute inset-0 bg-grid-dark mask-fade-b" />
        <div className="relative mx-auto grid max-w-6xl items-center gap-14 px-5 py-28 sm:px-8 lg:grid-cols-2">
          <div>
            <SectionTitle light eyebrow="Explainable by design" title="No black-box verdicts." />
            <Reveal delay={100}>
              <p className="mt-5 text-[15px] leading-relaxed text-zinc-400">
                Every decision comes with the checks that produced it, the score each one gave, and the threshold it was compared with. A failed check digit is
                a fact an officer can verify by hand in a minute.
              </p>
              <ul className="mt-8 space-y-3 text-sm text-zinc-300">
                {["Annotated image with flagged characters, portrait and MRZ outlined", "Extracted fields with an officer-correction column, originals preserved", "One-click PDF report for the case file"].map((t) => (
                  <li key={t} className="flex items-start gap-3">
                    <BadgeCheck className="mt-0.5 h-4 w-4 shrink-0 text-brand-300" />
                    {t}
                  </li>
                ))}
              </ul>
            </Reveal>
          </div>

          <Reveal delay={150}>
            <TiltCard max={5} className="glass-dark rounded-3xl p-5">
              <div className="flex items-center justify-between border-b border-white/10 pb-4">
                <div>
                  <p className="font-mono text-xs text-zinc-500">IDS-20261210-36CCB1</p>
                  <p className="mt-0.5 text-sm font-medium">Photo swap suspected</p>
                </div>
                <span className="rounded-lg bg-rose-500/15 px-2.5 py-1 text-xs font-semibold text-rose-300 ring-1 ring-inset ring-rose-500/30">Reject · 0.981</span>
              </div>
              <ul className="mt-4 space-y-2">
                {[
                  ["FAIL", "Face match", "Cosine 0.043, threshold 0.204"],
                  ["FAIL", "Portrait swap detector", "P(swap) 0.827, threshold 0.632"],
                  ["PASS", "MRZ check digits", "All check digits valid"],
                  ["PASS", "Forged characters", "No region above 0.50"],
                ].map(([s, t, d]) => (
                  <li key={t} className="flex items-center gap-3 rounded-xl border border-white/[0.06] bg-white/[0.04] px-3 py-2.5 transition-colors hover:bg-white/[0.08]">
                    <span className={cn("rounded px-1.5 py-0.5 text-[10px] font-semibold ring-1 ring-inset", s === "PASS" ? "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30" : "bg-rose-500/10 text-rose-300 ring-rose-500/30")}>{s}</span>
                    <span className="text-[13px] font-medium text-zinc-200">{t}</span>
                    <span className="ml-auto hidden text-xs text-zinc-500 sm:inline">{d}</span>
                  </li>
                ))}
              </ul>
            </TiltCard>
          </Reveal>
        </div>
      </section>

      {/* ------------------------------------------------------------ security (neumorphic tiles) */}
      <section id="security" className="relative scroll-mt-24">
        <div className="mx-auto max-w-6xl px-5 py-24 sm:px-8">
          <SectionTitle eyebrow="Security and privacy" title="Built for the rules identity data lives under." />
          <div className="mt-14 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {[
              { icon: Cpu, title: "Runs on your hardware", body: "All seven models run on a CPU through ONNX Runtime. Documents never go to a third-party API." },
              { icon: KeyRound, title: "Role-based access", body: "Officer, reviewer and administrator roles. Passwords are hashed with PBKDF2-SHA256." },
              { icon: ScrollText, title: "Complete audit trail", body: "Logins, uploads, screenings and reviews are logged without storing document contents." },
              { icon: Fingerprint, title: "DPDP-aligned", body: "Purpose-limited processing and a configurable retention period, in line with the DPDP Act, 2023." },
            ].map((f, i) => (
              <Reveal key={f.title} delay={i * 90} className="neu group rounded-3xl p-6 transition-transform duration-300 ease-out-expo hover:-translate-y-1">
                <span className="neu-inset flex h-12 w-12 items-center justify-center rounded-2xl text-brand-600 transition-colors group-hover:text-violet-600">
                  <f.icon className="h-5 w-5" />
                </span>
                <h3 className="mt-5 text-[15px] font-semibold text-zinc-900">{f.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-zinc-600">{f.body}</p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ CTA */}
      <section className="px-5 pb-24 sm:px-8">
        <Reveal className="mx-auto max-w-6xl">
          <div className="glow-border rounded-[28px]">
            <div className="noise relative overflow-hidden rounded-[27px] bg-[#07081a] px-8 py-20 text-center sm:px-16">
              <Aurora tone="dark" />
              <div aria-hidden className="absolute inset-0 bg-grid-dark mask-fade-b" />
              <div className="relative">
                <h2 className="text-3xl font-semibold tracking-[-0.03em] text-white sm:text-5xl">
                  Screen your <span className="text-shimmer">first document.</span>
                </h2>
                <p className="mx-auto mt-5 max-w-xl text-[15px] leading-relaxed text-zinc-400">
                  Sign in with a demo officer account and try the five sample cases: genuine, impostor, photo swap, MRZ tamper and printed tamper.
                </p>
                <Link href="/login" className={buttonClass("primary", "lg", "mt-9 rounded-full px-7")}>
                  Sign in to the console
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </div>
            </div>
          </div>
        </Reveal>
      </section>

      {/* ------------------------------------------------------------ footer */}
      <footer className="border-t border-indigo-950/[0.06]">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 px-5 py-10 text-[13px] text-zinc-500 sm:px-8 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-3">
            <Logo />
            <span className="text-zinc-300">|</span>
            <span>Academic capstone prototype</span>
          </div>
          <p className="max-w-xl md:text-right">
            A decision-support tool, not an official authority. It does not connect to UIDAI, NSDL or Passport Seva, and an officer confirms every decision.
          </p>
        </div>
      </footer>
    </div>
  );
}
