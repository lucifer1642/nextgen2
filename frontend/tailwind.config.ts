import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        gov: {
          navy: "#0B2545",
          navyLight: "#13315C",
          blue: "#1E40AF",
          saffron: "#FF9933",
          green: "#138808",
          bg: "#F8FAFC",
          border: "#CBD5E1",
        },
      },
    },
  },
  plugins: [],
};

export default config;
