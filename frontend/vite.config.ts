import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const host = process.env.METNAV_HOST ?? "127.0.0.1";
const port = Number(process.env.METNAV_PORT ?? 5173);
const apiTarget = process.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
const publicHost = process.env.METNAV_PUBLIC_HOST; // e.g. "203.0.113.1" (set when exposing publicly)

export default defineConfig({
  plugins: [react()],
  server: {
    host,
    port,
    strictPort: true,
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: true,
      },
    },
    // When exposed behind a forwarded public IP/port, point the HMR
    // websocket at the same host the browser used to load the page.
    hmr: publicHost
      ? { host: publicHost, clientPort: port, protocol: "ws" }
      : undefined,
  },
});
