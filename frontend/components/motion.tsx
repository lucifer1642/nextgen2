"use client";

import React, { useEffect, useRef, useState } from "react";
import { cn } from "@/components/ui";

/* ------------------------------------------------------------------ Aurora
   Fixed, softly drifting colour blobs behind glass surfaces. Purely decorative. */
export function Aurora({ tone = "light", className }: { tone?: "light" | "dark"; className?: string }) {
  const dark = tone === "dark";
  return (
    <div aria-hidden className={cn("pointer-events-none absolute inset-0 overflow-hidden", className)}>
      <div className={cn("blob-a absolute -left-[12%] -top-[18%] h-[62vh] w-[62vh] rounded-full blur-[90px]", dark ? "bg-brand-600/45" : "bg-brand-300/55")} />
      <div className={cn("blob-b absolute -right-[10%] top-[8%] h-[58vh] w-[58vh] rounded-full blur-[100px]", dark ? "bg-violet-600/35" : "bg-violet-300/45")} />
      <div className={cn("blob-c absolute bottom-[-22%] left-[28%] h-[55vh] w-[55vh] rounded-full blur-[100px]", dark ? "bg-sky-500/25" : "bg-sky-200/60")} />
      {!dark && <div className="absolute right-[18%] top-[48%] h-[30vh] w-[30vh] rounded-full bg-pink-200/40 blur-[90px] blob-a" />}
    </div>
  );
}

/* ------------------------------------------------------------------ Reveal
   Adds .is-visible when the element scrolls into view (once). */
export function Reveal({
  children,
  className,
  delay = 0,
  as: Tag = "div",
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
  as?: React.ElementType;
}) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") {
      el.classList.add("is-visible");
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add("is-visible");
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.14, rootMargin: "0px 0px -6% 0px" }
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return (
    <Tag ref={ref} className={cn("reveal", className)} style={{ "--reveal-delay": `${delay}ms` } as React.CSSProperties}>
      {children}
    </Tag>
  );
}

/* ------------------------------------------------------------------ CountUp
   Animates a number from 0 when first visible. Keeps prefix/suffix and decimals. */
export function CountUp({ value, decimals = 0, prefix = "", suffix = "", duration = 1400, className }: { value: number; decimals?: number; prefix?: string; suffix?: string; duration?: number; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduce || typeof IntersectionObserver === "undefined") {
      setShown(value);
      return;
    }
    let raf = 0;
    const io = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        io.disconnect();
        const start = performance.now();
        const tick = (now: number) => {
          const t = Math.min(1, (now - start) / duration);
          const eased = 1 - Math.pow(1 - t, 4);
          setShown(value * eased);
          if (t < 1) raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      },
      { threshold: 0.4 }
    );
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [value, duration]);
  return (
    <span ref={ref} className={cn("tabular", className)}>
      {prefix}
      {shown.toFixed(decimals)}
      {suffix}
    </span>
  );
}

/* ------------------------------------------------------------------ TiltCard
   Gentle 3D tilt toward the cursor plus a spotlight. Disabled for coarse pointers and reduced motion. */
export function TiltCard({ children, className, max = 8 }: { children: React.ReactNode; className?: string; max?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const frame = useRef(0);
  const allowed = () =>
    typeof window !== "undefined" && window.matchMedia("(pointer: fine)").matches && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const onMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = ref.current;
    if (!el || !allowed()) return;
    const r = el.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width;
    const py = (e.clientY - r.top) / r.height;
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => {
      el.style.setProperty("--mx", `${px * 100}%`);
      el.style.setProperty("--my", `${py * 100}%`);
      el.style.transform = `perspective(1100px) rotateX(${((0.5 - py) * max).toFixed(2)}deg) rotateY(${((px - 0.5) * max).toFixed(2)}deg)`;
    });
  };
  const onLeave = () => {
    const el = ref.current;
    if (!el) return;
    cancelAnimationFrame(frame.current);
    el.style.transform = "perspective(1100px) rotateX(0deg) rotateY(0deg)";
  };
  return (
    <div
      ref={ref}
      onPointerMove={onMove}
      onPointerLeave={onLeave}
      className={cn("spotlight transition-transform duration-300 ease-out-expo will-change-transform [transform-style:preserve-3d]", className)}
    >
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ Spotlight
   Cursor-following glow for a grid of cards (no tilt). */
export function Spotlight({ children, className }: { children: React.ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  return (
    <div
      ref={ref}
      onPointerMove={(e) => {
        const el = ref.current;
        if (!el) return;
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${e.clientX - r.left}px`);
        el.style.setProperty("--my", `${e.clientY - r.top}px`);
      }}
      className={cn("spotlight", className)}
    >
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ WordRotator
   Cycles through words with a blur-in. Shows the first word for reduced motion. */
export function WordRotator({ words, interval = 2400, className }: { words: string[]; interval?: number; className?: string }) {
  const [i, setI] = useState(0);
  useEffect(() => {
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const id = setInterval(() => setI((n) => (n + 1) % words.length), interval);
    return () => clearInterval(id);
  }, [words.length, interval]);
  return (
    // The gradient/shimmer class goes on the animated word itself: background-clip:text does not
    // reach a transformed child, which would render the word invisible.
    <span className="relative inline-block" aria-live="polite">
      <span key={i} className={cn("animate-word inline-block", className)}>
        {words[i]}
      </span>
    </span>
  );
}
