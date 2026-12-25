// Runs the WebAssembly core off the main thread so sorting never blocks input.
import { createCore } from "./core.js";

const ready = fetch(new URL("./player_core.wasm", import.meta.url))
  .then((response) => {
    if (!response.ok) throw new Error("player_core.wasm is missing; run `node build.mjs`");
    return response.arrayBuffer();
  })
  .then(createCore);

self.onmessage = async ({ data }) => {
  try {
    const core = await ready;
    if (data.type === "prepare") {
      const started = performance.now();
      const tables = core.prepare(data.arrays, data.count, data.texels, data.threshold);
      self.postMessage(
        { type: "prepared", tables, ms: performance.now() - started },
        tables.map((table) => table.buffer),
      );
    } else if (data.type === "sort") {
      const started = performance.now();
      const indices = core.sort(data.time, data.row, data.offset, data.near, data.far);
      self.postMessage(
        { type: "sorted", id: data.id, time: data.time, frame: data.frame, indices, ms: performance.now() - started },
        [indices.buffer],
      );
    }
  } catch (error) {
    self.postMessage({ type: "error", message: String(error?.message ?? error) });
  }
};
