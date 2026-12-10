import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "IDSecure AI — National Document Screening & Verification Portal",
  description: "Intelligent Document Screening. Explainable Verification. Secure Decisions. (Academic Prototype)",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
