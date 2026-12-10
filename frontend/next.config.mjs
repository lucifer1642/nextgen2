/** @type {import('next').NextConfig} */
// Where the FastAPI backend (nextgen.py serve) runs. On Vercel set the BACKEND_URL
// environment variable to the Hugging Face Space URL, e.g. https://<user>-nextgen2-api.hf.space
const BACKEND = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

if (process.env.VERCEL && !process.env.BACKEND_URL) {
  throw new Error(
    "BACKEND_URL is not set. In Vercel > Project > Settings > Environment Variables add " +
      "BACKEND_URL = https://<your-hf-username>-nextgen2-api.hf.space and redeploy."
  );
}

const nextConfig = {
  reactStrictMode: true,
  // One origin: the UI and the API are both served from this Next.js server.
  // /api/* is forwarded to the FastAPI backend.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND}/api/:path*` }];
  },
  experimental: { proxyTimeout: 180000 },
};

export default nextConfig;
