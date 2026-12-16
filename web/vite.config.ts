import { defineConfig } from "vite";

// The build goes straight into the Python package, which serves it.
export default defineConfig({
  build: { outDir: "../src/turnline/static", emptyOutDir: true },
  server: { proxy: { "/ws": { target: "ws://127.0.0.1:7860", ws: true }, "/api": "http://127.0.0.1:7860" } },
});
