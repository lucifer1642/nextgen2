import React from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/* ------------------------------------------------------------------ brand */
export function LogoMark({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className}>
      <rect width="32" height="32" rx="8" fill="currentColor" />
      <path d="M16 6.5 24 9.6v6.1c0 4.9-3.3 8.6-8 9.8-4.7-1.2-8-4.9-8-9.8V9.6l8-3.1Z" fill="white" fillOpacity="0.16" />
      <path d="M16 6.5 24 9.6v6.1c0 4.9-3.3 8.6-8 9.8-4.7-1.2-8-4.9-8-9.8V9.6l8-3.1Z" fill="none" stroke="white" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M11 16.2h10" stroke="white" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M12.5 19.4h7" stroke="white" strokeOpacity="0.6" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

export function Logo({ className = "", tone = "dark" }: { className?: string; tone?: "dark" | "light" }) {
  return (
    <span className={cn("inline-flex items-center gap-2", className)}>
      <LogoMark className={cn("h-7 w-7", tone === "dark" ? "text-brand-600" : "text-brand-500")} />
      <span className={cn("text-[15px] font-semibold tracking-tight", tone === "dark" ? "text-zinc-900" : "text-white")}>
        IDSecure<span className={tone === "dark" ? "text-zinc-400" : "text-zinc-500"}> AI</span>
      </span>
    </span>
  );
}

/* ------------------------------------------------------------------ layout */
export function Card({ className, children, ...rest }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={cn("glass relative rounded-2xl", className)} {...rest}>
      {children}
    </div>
  );
}

/* Soft neumorphic tile: raised from the surface instead of floating on glass. */
export function NeuCard({ className, children, inset, ...rest }: React.HTMLAttributes<HTMLDivElement> & { inset?: boolean }) {
  return (
    <div className={cn(inset ? "neu-inset" : "neu", "rounded-2xl", className)} {...rest}>
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  description,
  action,
  className,
}: {
  title: React.ReactNode;
  description?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("flex items-start justify-between gap-4 border-b border-indigo-950/[0.06] px-5 py-4", className)}>
      <div className="min-w-0">
        <h2 className="text-sm font-semibold text-zinc-900">{title}</h2>
        {description && <p className="mt-0.5 text-[13px] text-zinc-500">{description}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
  eyebrow,
}: {
  title: string;
  description?: string;
  actions?: React.ReactNode;
  eyebrow?: string;
}) {
  return (
    <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div>
        {eyebrow && <p className="mb-1 text-xs font-medium text-brand-600">{eyebrow}</p>}
        <h1 className="text-[22px] font-semibold tracking-tight text-zinc-900">{title}</h1>
        {description && <p className="mt-1 max-w-2xl text-sm text-zinc-500">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
    </div>
  );
}

/* ------------------------------------------------------------------ controls */
const buttonBase =
  "inline-flex items-center justify-center gap-2 rounded-lg text-sm font-medium transition-[background-color,border-color,color,box-shadow,transform] duration-150 ease-out active:scale-[0.98] disabled:pointer-events-none disabled:opacity-50";
const buttonVariants = {
  primary: "btn-glow text-white",
  dark: "bg-zinc-900 text-white shadow-sm hover:bg-zinc-800",
  secondary: "border border-white/80 bg-white/60 text-zinc-800 shadow-[0_1px_0_rgba(255,255,255,0.9)_inset,0_6px_16px_-8px_rgba(49,46,129,0.25)] backdrop-blur hover:bg-white/80",
  ghost: "text-zinc-600 hover:bg-white/60 hover:text-zinc-900",
  success: "bg-gradient-to-br from-emerald-500 to-emerald-600 text-white shadow-[0_10px_26px_-10px_rgba(5,150,105,0.7)] hover:from-emerald-500 hover:to-emerald-700",
  neu: "neu-btn text-zinc-800",
};
const buttonSizes = { sm: "h-8 px-3 text-[13px]", md: "h-9 px-4", lg: "h-11 px-5 text-[15px]" };

export function buttonClass(variant: keyof typeof buttonVariants = "primary", size: keyof typeof buttonSizes = "md", className?: string) {
  return cn(buttonBase, buttonVariants[variant], buttonSizes[size], className);
}

export function Button({
  variant = "primary",
  size = "md",
  className,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: keyof typeof buttonVariants; size?: keyof typeof buttonSizes }) {
  return <button className={buttonClass(variant, size, className)} {...rest} />;
}

export const inputClass =
  "h-9 w-full rounded-lg border border-white/80 bg-white/55 px-3 text-sm text-zinc-900 shadow-[inset_0_2px_4px_rgba(49,46,129,0.08)] backdrop-blur placeholder:text-zinc-400 transition-[border-color,box-shadow,background-color] focus:border-brand-400 focus:bg-white/80 focus:outline-none focus:ring-4 focus:ring-brand-500/15";

export const labelClass = "mb-1.5 block text-[13px] font-medium text-zinc-700";

/* ------------------------------------------------------------------ badges */
const tones = {
  neutral: "bg-white/60 text-zinc-700 ring-zinc-900/10",
  brand: "bg-brand-50 text-brand-700 ring-brand-200",
  success: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  warning: "bg-amber-50 text-amber-800 ring-amber-200",
  danger: "bg-rose-50 text-rose-700 ring-rose-200",
};
export type Tone = keyof typeof tones;

export function Badge({ tone = "neutral", children, className, dot }: { tone?: Tone; children: React.ReactNode; className?: string; dot?: boolean }) {
  const dotColor = { neutral: "bg-zinc-400", brand: "bg-brand-500", success: "bg-emerald-500", warning: "bg-amber-500", danger: "bg-rose-500" }[tone];
  return (
    <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset", tones[tone], className)}>
      {dot && <span className={cn("h-1.5 w-1.5 rounded-full", dotColor)} />}
      {children}
    </span>
  );
}

export function statusTone(status?: string): Tone {
  switch (status) {
    case "REVIEW READY":
    case "PASS":
    case "APPROVED":
      return "success";
    case "MANUAL REVIEW REQUIRED":
    case "WARN":
    case "RETURNED":
      return "warning";
    case "AWAITING_REVIEW":
    case "SUBMITTED":
    case "RESUBMITTED":
      return "brand";
    case "INSUFFICIENT IMAGE QUALITY":
    case "PROCESSING ERROR":
    case "UNSUPPORTED DOCUMENT":
    case "FAIL":
    case "REJECTED":
      return "danger";
    default:
      return "neutral";
  }
}

export function titleCase(s?: string | null) {
  if (!s) return "";
  return s
    .replace(/_/g, " ")
    .toLowerCase()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

const statusLabels: Record<string, string> = {
  DRAFT: "Draft · not submitted",
  AWAITING_REVIEW: "Awaiting reviewer",
  RETURNED: "Returned to officer",
  APPROVED: "Approved",
  REJECTED: "Rejected",
  SUBMITTED: "Submitted",
  RESUBMITTED: "Resubmitted",
};

export function statusLabel(status?: string | null) {
  return (status && statusLabels[status]) || titleCase(status);
}

export function StatusBadge({ status, className }: { status?: string; className?: string }) {
  return (
    <Badge tone={statusTone(status)} dot className={className}>
      {statusLabel(status)}
    </Badge>
  );
}

export function timeAgo(iso?: string | null) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

export type Role = "Administrator" | "Verification Officer" | "Reviewer";
export const canScreen = (role?: string) => role === "Verification Officer" || role === "Administrator";
export const canDecide = (role?: string) => role === "Reviewer" || role === "Administrator";

/* ------------------------------------------------------------------ feedback */
export function Alert({ tone = "danger", children, className }: { tone?: Tone; children: React.ReactNode; className?: string }) {
  const map = {
    neutral: "border-zinc-200 bg-zinc-50 text-zinc-700",
    brand: "border-brand-200 bg-brand-50 text-brand-900",
    success: "border-emerald-200 bg-emerald-50 text-emerald-800",
    warning: "border-amber-200 bg-amber-50 text-amber-900",
    danger: "border-rose-200 bg-rose-50 text-rose-700",
  };
  return <div className={cn("rounded-lg border px-4 py-3 text-sm", map[tone], className)}>{children}</div>;
}

export function EmptyState({ title, description, icon }: { title: string; description?: string; icon?: React.ReactNode }) {
  return (
    <div className="flex h-full min-h-[180px] flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      {icon && <div className="neu-sm mb-1 rounded-full p-2.5 text-brand-600">{icon}</div>}
      <p className="text-sm font-medium text-zinc-700">{title}</p>
      {description && <p className="max-w-sm text-[13px] text-zinc-500">{description}</p>}
    </div>
  );
}

/* ------------------------------------------------------------------ tables */
export const tableClass = "w-full text-left text-sm";
export const theadClass = "border-b border-indigo-950/[0.06] bg-white/35 text-xs font-medium text-zinc-500";
export const thClass = "px-5 py-2.5 font-medium";
export const tdClass = "px-5 py-3 text-[13px] text-zinc-700";
export const trClass = "border-b border-indigo-950/[0.05] last:border-0 transition-colors duration-150 hover:bg-white/50";
