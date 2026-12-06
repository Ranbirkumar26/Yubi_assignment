import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The dev server proxies the API so the same relative URLs work in dev and when FastAPI serves dist/.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/v1": "http://127.0.0.1:8000", "/healthz": "http://127.0.0.1:8000" } },
  build: { outDir: "dist", sourcemap: false },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
