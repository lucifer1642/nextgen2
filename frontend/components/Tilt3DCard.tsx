"use client";

import React, { useRef } from "react";

export default function Tilt3DCard({
  children,
  className = "",
  intensity = 7,
}: {
  children: React.ReactNode;
  className?: string;
  intensity?: number;
}) {
  const cardRef = useRef<HTMLDivElement>(null);
  const visualRef = useRef<HTMLDivElement>(null);
  const glareRef = useRef<HTMLDivElement>(null);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!cardRef.current || !visualRef.current || !glareRef.current) return;
    const rect = cardRef.current.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    const rx = (0.5 - py) * intensity;
    const ry = (px - 0.5) * intensity;
    visualRef.current.style.transition = "none";
    visualRef.current.style.transform = `perspective(1000px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) scale3d(1.015,1.015,1.015)`;
    glareRef.current.style.background = `radial-gradient(circle at ${px * 100}% ${py * 100}%, rgba(255,255,255,0.85), transparent 60%)`;
    glareRef.current.style.opacity = "0.14";
  };

  const handleMouseLeave = () => {
    if (!visualRef.current || !glareRef.current) return;
    visualRef.current.style.transition = "transform 220ms cubic-bezier(0.22, 1, 0.36, 1)";
    visualRef.current.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) scale3d(1,1,1)";
    glareRef.current.style.opacity = "0";
  };

  return (
    <div
      ref={cardRef}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      className={`relative ${className}`}
    >
      <div ref={visualRef} style={{ transformStyle: "preserve-3d" }} className="relative">
        <div
          ref={glareRef}
          className="pointer-events-none absolute inset-0 rounded-xl z-10 transition-opacity duration-200"
          style={{ opacity: 0 }}
        />
        {children}
      </div>
    </div>
  );
}
