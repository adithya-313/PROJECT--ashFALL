// File: ui/vite.config.ts
// Purpose: Builds the console app and forwards /api/engine and /api/testbed to the two loopback APIs during
// development and preview, so the browser never needs CORS.

import { fileURLToPath, URL } from "node:url";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Both backends listen on the host's loopback only; these paths keep the browser same-origin.
const apiProxy = {
  "/api/engine": {
    target: "http://127.0.0.1:8100",
    changeOrigin: false,
    rewrite: (path: string) => path.replace(/^\/api\/engine/, ""),
  },
  "/api/testbed": {
    target: "http://127.0.0.1:8200",
    changeOrigin: false,
    rewrite: (path: string) => path.replace(/^\/api\/testbed/, ""),
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: apiProxy,
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
    proxy: apiProxy,
  },
});
