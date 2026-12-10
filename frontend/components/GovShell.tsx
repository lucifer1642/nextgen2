"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  BarChart3,
  Cpu,
  FileSearch,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  Users,
  X,
} from "lucide-react";
import { api, clearAuth, getStoredUser, getToken } from "@/services/api";
import { User } from "@/types";

function IndianFlag({ className = "" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 60 40"
      role="img"
      aria-label="Indian flag"
      className={className}
    >
      <path fill="#FF9933" d="M1 1h58v12.67H1z" />
      <path fill="#FFFFFF" d="M1 13.67h58v12.66H1z" />
      <path fill="#138808" d="M1 26.33h58V39H1z" />
      <circle cx="30" cy="20" r="5.4" fill="none" stroke="#000080" strokeWidth="1.2" />
      <path
        d="M30 14.7v10.6m-5.3-5.3h10.6m-9.05-3.75 7.5 7.5m0-7.5-7.5 7.5"
        fill="none"
        stroke="#000080"
        strokeWidth="0.7"
      />
      <rect x="0.6" y="0.6" width="58.8" height="38.8" rx="1.8" fill="none" stroke="rgba(255,255,255,0.5)" strokeWidth="1.2" />
    </svg>
  );
}

export default function GovShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [user, setUser] = useState<User | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const token = getToken();
    if (!token) {
      router.replace("/login");
      return;
    }
    const stored = getStoredUser();
    if (stored) setUser(stored);
    api.me().then(setUser).catch(() => {});
  }, [router]);

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {}
    clearAuth();
    router.push("/login");
  };

  const navItems = [
    { href: "/", label: "Dashboard", icon: LayoutDashboard },
    { href: "/verify", label: "Document Screening", icon: FileSearch },
    { href: "/history", label: "Verification History", icon: History },
    { href: "/analytics", label: "Analytics & Metrics", icon: BarChart3 },
    { href: "/models", label: "Model Monitoring", icon: Cpu },
    ...(user?.role === "Administrator" ? [{ href: "/admin", label: "Admin & Audit", icon: Users }] : []),
  ];

  return (
    <div className="min-h-screen flex flex-col">
      <div className="gov-tricolour-bar w-full sticky top-0 z-50" />

      <header className="bg-gradient-to-r from-[#071930] via-[#0B2545] to-[#13315C] text-white shadow-lg sticky top-[4px] z-40 border-b border-[#1E3A8A]">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(!mobileOpen)}
              className="lg:hidden p-2 rounded-md hover:bg-[#13315C]"
              aria-label="Toggle Menu"
            >
              {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
            <div className="w-10 h-10 rounded-full bg-gradient-to-br from-[#FF9933]/30 to-[#1E40AF]/40 border border-[#FF9933]/70 flex items-center justify-center shrink-0 shadow-inner">
              <ShieldCheck className="w-6 h-6 text-[#FF9933] animate-spin-3d" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold tracking-wide text-base sm:text-lg">IDSECURE AI</span>
                <IndianFlag className="h-4 w-6 shrink-0 rounded-sm shadow-sm" />
                <span className="hidden sm:inline-block text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded bg-[#1E40AF] text-blue-100 border border-blue-400/30">
                  Academic Prototype
                </span>
              </div>
              <p className="text-[11px] text-slate-300 hidden sm:block">
                Intelligent Document Screening • Explainable Verification • Decision-Support Portal
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {user && (
              <div className="hidden md:flex flex-col items-end text-right">
                <span className="text-sm font-medium text-white">{user.full_name}</span>
                <span className="text-[11px] text-[#FF9933] font-semibold uppercase tracking-wider">
                  {user.role}
                </span>
              </div>
            )}
            <button
              onClick={handleLogout}
              className="btn-3d flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#13315C] hover:bg-red-700/80 border border-slate-600"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span>Sign Out</span>
            </button>
          </div>
        </div>
      </header>

      <div className="flex-1 flex max-w-[1440px] w-full mx-auto">
        <aside
          className={`${
            mobileOpen ? "fixed inset-y-0 left-0 z-40 pt-20" : "hidden"
          } lg:block lg:static w-64 bg-gradient-to-b from-[#0B2545] to-[#07182E] text-slate-200 shrink-0 border-r border-slate-800 shadow-xl`}
        >
          <div className="p-4">
            <div className="text-[10px] uppercase tracking-widest text-slate-400 font-semibold px-3 mb-2">
              Portal Navigation
            </div>
            <nav className="space-y-1.5">
              {navItems.map((item) => {
                const active = pathname === item.href || (item.href !== "/" && pathname.startsWith(item.href));
                const Icon = item.icon;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-200 ${
                      active
                        ? "bg-gradient-to-r from-[#1E40AF] to-[#2563EB] text-white shadow-md border-l-4 border-[#FF9933] translate-x-1"
                        : "text-slate-300 hover:bg-[#13315C] hover:text-white hover:translate-x-1"
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </Link>
                );
              })}
            </nav>

            <div className="mt-8 p-3.5 rounded-xl bg-[#13315C]/80 border border-slate-700 text-xs text-slate-300 space-y-1.5 shadow-inner">
              <div className="flex items-center gap-1.5 text-[#FF9933] font-semibold">
                <Activity className="w-3.5 h-3.5" />
                <span>System Notice</span>
                <span aria-hidden="true" className="ml-auto h-1.5 w-1.5 rounded-full bg-[#138808]" />
              </div>
              <p className="leading-relaxed text-[11px] text-slate-300">
                Decision-support screening tool only. Does not connect to UIDAI, NSDL, or Passport Seva databases.
              </p>
            </div>
          </div>
        </aside>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 overflow-x-hidden animate-reveal-3d">{children}</main>
      </div>

      <footer className="bg-[#0B2545] text-slate-300 text-xs border-t border-slate-800 py-3 px-6">
        <div className="max-w-[1440px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>IDSecure AI — Academic Identity Document Screening Prototype (DPDP-Aligned Architecture)</span>
          <span className="text-slate-400">
            Not an Official Government Authority • Human Officer Review Required
          </span>
        </div>
      </footer>
    </div>
  );
}
