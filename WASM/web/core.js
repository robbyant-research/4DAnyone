// Thin wrapper over the WebAssembly core (src/lib.rs). Shared by the browser
// worker and the Node test, so it takes the module bytes instead of fetching.

export async function createCore(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports;
  const state = { count: 0, texels: 0, tables: null, scratch: null };

  const put = (array) => {
    const bytesLength = array.byteLength;
    const pointer = wasm.alloc(bytesLength);
    new Uint8Array(wasm.memory.buffer, pointer, bytesLength).set(
      new Uint8Array(array.buffer, array.byteOffset, bytesLength),
    );
    return [pointer, bytesLength];
  };

  /**
   * arrays: xyz, time, time_scale (Float32Array) and scale, left, right,
   * opacity (Uint16Array of half-float bits), as stored in the NPZ.
   * texels >= count is the texel count of the padded data textures.
   * Returns the four RGBA32F tables as copies the caller may transfer.
   */
  function prepare(arrays, count, texels, threshold) {
    const order = ["xyz", "time", "scale", "time_scale", "left", "right", "opacity"];
    const inputs = order.map((name) => put(arrays[name]));
    const tables = [0, 1, 2, 3].map(() => wasm.alloc(texels * 16));
    for (const table of tables) new Uint8Array(wasm.memory.buffer, table, texels * 16).fill(0);
    wasm.prepare(count, ...inputs.map(([pointer]) => pointer), -2 * Math.log(threshold), ...tables);
    for (const [pointer, length] of inputs) wasm.free(pointer, length);
    state.count = count;
    state.texels = texels;
    state.tables = tables;
    state.scratch = [wasm.alloc(count * 4), wasm.alloc(count * 4), wasm.alloc(count * 4)];
    return tables.map((table) => new Float32Array(wasm.memory.buffer, table, texels * 4).slice());
  }

  /** Indices of the Gaussians alive at `time`, farthest first, as a fresh Uint32Array. */
  function sort(time, row, offset, near, far) {
    const [t0, t1, , t3] = state.tables;
    const [depth, index, out] = state.scratch;
    const active = wasm.sort(
      state.count, t0, t1, t3, time, row[0], row[1], row[2], offset, near, far, 1 / 255, depth, index, out,
    );
    return new Uint32Array(wasm.memory.buffer, out, active).slice();
  }

  return { prepare, sort };
}
