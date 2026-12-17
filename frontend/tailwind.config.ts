import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        espresso: "var(--espresso)",
        chocolate: "var(--chocolate)",
        cocoa: "var(--cocoa)",
        "milk-choc": "var(--milk-choc)",
        sand: "var(--sand)",
        "sand-light": "var(--sand-light)",
        dune: "var(--dune)",
        caramel: "var(--caramel)",
        terracotta: "var(--terracotta)",
        verified: "var(--status-verified)",
        unverified: "var(--status-unverified)",
        violation: "var(--status-violation)",
      },
      fontFamily: {
        display: ["var(--font-display)", "Impact", "sans-serif"],
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        serif: ["var(--font-serif)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      borderRadius: {
        container: "26px",
        panel: "18px",
      },
      boxShadow: {
        container:
          "inset 0 1px 0 rgba(232, 213, 181, 0.08), inset 0 -24px 64px rgba(28, 15, 10, 0.55), 0 32px 80px -24px rgba(0, 0, 0, 0.75)",
        panel: "0 12px 32px -12px rgba(28, 15, 10, 0.55)",
        "caramel-glow": "0 0 28px -4px rgba(217, 143, 78, 0.45)",
      },
    },
  },
  plugins: [],
};

export default config;
