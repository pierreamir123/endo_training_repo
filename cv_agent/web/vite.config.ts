import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Cornerstone's DICOM loader decodes in web workers: keep it out of pre-bundling, workers as ES modules.
export default defineConfig({
  plugins: [react()],
  optimizeDeps: { exclude: ["@cornerstonejs/dicom-image-loader"], include: [
    "dicom-parser", "loglevel", "@cornerstonejs/codec-libjpeg-turbo-8bit/decodewasmjs",
    "@cornerstonejs/codec-openjpeg/decodewasmjs", "@cornerstonejs/codec-charls/decodewasmjs",
    "@cornerstonejs/codec-libjxl/decodewasmjs", "@cornerstonejs/codec-openjph/wasmjs",
  ] },
  worker: { format: "es" },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:7861" } },
});
