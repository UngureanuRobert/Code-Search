import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// While developing, the page is served by Vite and the API by `codesearch serve`;
// the proxy makes them look like one origin, as they are once the page is built.
const api = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": api, "/health": api } },
  test: { environment: "jsdom", restoreMocks: true },
});
