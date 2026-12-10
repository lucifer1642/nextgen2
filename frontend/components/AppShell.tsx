"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  BarChart3,
  Cpu,
  History,
  Inbox,
  LayoutDashboard,
  LogOut,
  Menu,
  ScanSearch,
  ShieldCheck,
  Users,
  X,
} from "lucide-react";
import { api, clearAuth, getStoredUser, getToken } from "@/services/api";
import { User } from "@/types";
import { cn, Logo } from "@/components/ui";
import { Aurora } from "@/components/motion";

type NavItem = { href: string; label: string; icon: React.ElementType; count?: number };

/** The signed-in user, read after mount so server and client render the same first frame. */
export function useUser() {
  const [user, setUser] = useState<User | null>(null);
  useEffect(() => setUser(getStoredUser()), []);
  return user;
}

export default function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [user, setUser] = useState<User | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [counts, setCounts] = useState<{ queue?: number; returned?: number }>({});

  useEffect(() => {
    if (!getToken()) {
      router.replace("/login");
      return;
    }
    const stored = getStoredUser();
    if (stored) setUser(stored);
    api.me().then(setUser).catch(() => {});
  }, [router]);

  useEffect(() => setMobileOpen(false), [pathname]);

  // Live counters on the nav: reviewers see their queue, officers see cases sent back to them.
  useEffect(() => {
    if (!user) return;
    const total = (review: string) =>
      api.getHistory(new URLSearchParams({ review, page_size: "1" })).then((r) => r.total).catch(() => undefined);
    Promise.all([
      user.role !== "Verification Officer" ? total("AWAITING_REVIEW") : Promise.resolve(undefined),
      user.role !== "Reviewer" ? total("RETURNED") : Promise.resolve(undefined),
    ]).then(([queue, returned]) => setCounts({ queue, returned }));
  }, [user, pathname]);

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {}
    clearAuth();
    router.push("/login");
  };

  const role = user?.role;
  const groups: { label: string; items: NavItem[] }[] = !user
    ? []
    : role === "Verification Officer"
    ? [
        {
          label: "My work",
          items: [
            { href: "/dashboard", label: "My desk", icon: LayoutDashboard },
            { href: "/verify", label: "Screen a document", icon: ScanSearch },
            { href: "/history", label: "My cases", icon: History, count: counts.returned },
          ],
        },
        { label: "Reference", items: [{ href: "/models", label: "Models", icon: Cpu }] },
      ]
    : role === "Reviewer"
    ? [
        {
          label: "Review",
          items: [
            { href: "/dashboard", label: "Review desk", icon: LayoutDashboard },
            { href: "/queue", label: "Review queue", icon: Inbox, count: counts.queue },
            { href: "/history", label: "All cases", icon: History },
          ],
        },
        {
          label: "Insights",
          items: [
            { href: "/analytics", label: "Analytics", icon: BarChart3 },
            { href: "/models", label: "Models", icon: Cpu },
          ],
        },
      ]
    : [
        {
          label: "Operations",
          items: [
            { href: "/dashboard", label: "Control centre", icon: LayoutDashboard },
            { href: "/verify", label: "Screen a document", icon: ScanSearch },
            { href: "/queue", label: "Review queue", icon: Inbox, count: counts.queue },
            { href: "/history", label: "All cases", icon: History, count: counts.returned },
          ],
        },
        {
          label: "Insights",
          items: [
            { href: "/analytics", label: "Analytics", icon: BarChart3 },
            { href: "/models", label: "Models", icon: Cpu },
          ],
        },
        { label: "Administration", items: [{ href: "/admin", label: "Users & audit", icon: Users }] },
      ];

  const isActive = (href: string) => pathname === href || pathname.startsWith(href + "/") || (href === "/history" && pathname.startsWith("/cases"));
  const initials = (user?.full_name || "?").split(" ").map((p) => p[0]).slice(0, 2).join("").toUpperCase();

  const sidebar = (
    <div className="flex h-full flex-col">
      <div className="flex h-14 items-center px-5">
        <Link href="/dashboard" aria-label="IDSecure AI dashboard">
          <Logo />
        </Link>
      </div>

      <nav className="flex-1 space-y-6 overflow-y-auto px-3 py-4">
        {groups.map((g) => (
          <div key={g.label}>
            <p className="px-2 pb-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-400">{g.label}</p>
            <ul className="space-y-0.5">
              {g.items.map((item) => {
                const Icon = item.icon;
                const active = isActive(item.href);
                return (
                  <li key={item.href}>
                    <Link
                      href={item.href}
                      className={cn(
                        "group relative flex items-center gap-2.5 rounded-xl px-2.5 py-2 text-sm transition-[background-color,color,transform,box-shadow] duration-200 ease-out",
                        active
                          ? "bg-gradient-to-r from-white/95 to-white/60 font-medium text-zinc-900 shadow-[0_8px_20px_-10px_rgba(79,70,229,0.45),0_1px_0_rgba(255,255,255,1)_inset] ring-1 ring-white"
                          : "text-zinc-600 hover:translate-x-0.5 hover:bg-white/45 hover:text-zinc-900"
                      )}
                    >
                      <span className={cn("flex h-6 w-6 shrink-0 items-center justify-center rounded-lg transition-colors", active ? "bg-gradient-to-br from-brand-500 to-violet-500 text-white shadow-[0_4px_10px_-3px_rgba(99,102,241,0.7)]" : "text-zinc-400 group-hover:text-zinc-700")}>
                        <Icon className="h-3.5 w-3.5" />
                      </span>
                      {item.label}
                      {item.count ? (
                        <span className="ml-auto inline-flex min-w-[20px] items-center justify-center rounded-full bg-gradient-to-br from-brand-500 to-violet-500 px-1.5 py-0.5 text-[10px] font-semibold text-white shadow-[0_4px_10px_-3px_rgba(99,102,241,0.7)] tabular animate-fade-in">
                          {item.count}
                        </span>
                      ) : null}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className="m-3 rounded-xl border border-white/70 bg-white/45 p-3 backdrop-blur">
        <div className="flex items-center gap-2 text-xs font-medium text-zinc-800">
          <ShieldCheck className="h-3.5 w-3.5 text-brand-600" />
          Decision support only
        </div>
        <p className="mt-1 text-[11px] leading-relaxed text-zinc-500">
          Not connected to UIDAI, NSDL or Passport Seva. An officer submits and a reviewer confirms every decision.
        </p>
      </div>
    </div>
  );

  return (
    <div className="relative min-h-screen lg:pl-60">
      <div aria-hidden className="fixed inset-0 -z-10 bg-[linear-gradient(160deg,#eef0fb_0%,#e9ecf7_45%,#f1ecfa_100%)]">
        <Aurora />
        <div className="absolute inset-0 bg-grid opacity-60 mask-fade-b" />
      </div>
      {/* Desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 border-r border-white/60 bg-white/35 shadow-[8px_0_30px_-20px_rgba(49,46,129,0.35)] backdrop-blur-2xl lg:block">{sidebar}</aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-zinc-900/30 animate-fade-in" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 border-r border-white/60 bg-white/70 shadow-raised backdrop-blur-2xl animate-fade-in">{sidebar}</aside>
        </div>
      )}

      <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-3 border-b border-white/60 bg-white/40 px-4 backdrop-blur-xl sm:px-6">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setMobileOpen((o) => !o)}
            className="rounded-md p-1.5 text-zinc-600 hover:bg-zinc-100 lg:hidden"
            aria-label={mobileOpen ? "Close menu" : "Open menu"}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
          <span className="lg:hidden">
            <Logo />
          </span>
          <span className="hidden items-center gap-2 text-xs text-zinc-500 lg:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse-dot" />
            Screening engine online · CPU inference
          </span>
        </div>

        <div className="flex items-center gap-3">
          {user && (
            <div className="hidden text-right sm:block">
              <div className="text-[13px] font-medium leading-tight text-zinc-900">{user.full_name}</div>
              {user.role !== user.full_name && <div className="text-[11px] leading-tight text-zinc-500">{user.role}</div>}
            </div>
          )}
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-brand-500 to-violet-500 text-xs font-semibold text-white shadow-[0_6px_14px_-6px_rgba(99,102,241,0.8)] ring-2 ring-white/80">{initials}</div>
          <button
            onClick={handleLogout}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-zinc-600 transition-colors hover:bg-white/60 hover:text-zinc-900"
          >
            <LogOut className="h-4 w-4" />
            <span className="hidden sm:inline">Sign out</span>
          </button>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1280px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8 animate-fade-up">{children}</main>
    </div>
  );
}
