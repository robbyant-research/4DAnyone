// Read the "4dgs-render/1" NPZ models written by save_render_model() in
// fdanyone/reconstruction/checkpoint.py. An NPZ is a ZIP of NPY arrays; entries
// are inflated one at a time, on demand, so skipped arrays cost nothing.

const TYPES = {
  "<f4": Float32Array,
  "<f2": Uint16Array, // half floats stay as raw bits; the GPU and the WASM core decode them
  "|u1": Uint8Array,
};

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Response(stream).arrayBuffer();
}

function directory(buffer) {
  const view = new DataView(buffer);
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error("Not a ZIP archive");
  const total = view.getUint16(end + 10, true);
  let offset = view.getUint32(end + 16, true);
  if (total === 0xffff || offset === 0xffffffff) throw new Error("ZIP64 archives are not supported");
  const entries = new Map();
  const decoder = new TextDecoder();
  for (let i = 0; i < total; i++) {
    if (view.getUint32(offset, true) !== 0x02014b50) throw new Error("Corrupt ZIP directory");
    const nameLength = view.getUint16(offset + 28, true);
    const extraLength = view.getUint16(offset + 30, true);
    const commentLength = view.getUint16(offset + 32, true);
    const entry = {
      method: view.getUint16(offset + 10, true),
      compressed: view.getUint32(offset + 20, true),
      size: view.getUint32(offset + 24, true),
      header: view.getUint32(offset + 42, true),
    };
    if (entry.compressed === 0xffffffff || entry.size === 0xffffffff || entry.header === 0xffffffff)
      throw new Error("ZIP64 entries are not supported");
    const name = decoder.decode(new Uint8Array(buffer, offset + 46, nameLength));
    entries.set(name.replace(/\.npy$/, ""), entry);
    offset += 46 + nameLength + extraLength + commentLength;
  }
  return entries;
}

function parseNpy(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== "NUMPY") throw new Error("Not an NPY array");
  const view = new DataView(buffer);
  const wide = bytes[6] >= 2;
  const length = wide ? view.getUint32(8, true) : view.getUint16(8, true);
  const start = (wide ? 12 : 10) + length;
  const header = new TextDecoder("latin1").decode(bytes.subarray(wide ? 12 : 10, start));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1];
  if (!descr || shape === undefined || /'fortran_order':\s*True/.test(header)) throw new Error("Unsupported NPY header");
  const Type = TYPES[descr];
  if (!Type) throw new Error(`Unsupported NPY dtype ${descr}`);
  const dims = shape.split(",").map((part) => part.trim()).filter(Boolean).map(Number);
  const count = dims.reduce((product, dim) => product * dim, 1);
  // slice() copies to an aligned buffer; NPY payloads start at arbitrary offsets.
  const data = new Type(buffer.slice(start, start + count * Type.BYTES_PER_ELEMENT));
  return { dtype: descr, shape: dims, data };
}

export function openNpz(buffer) {
  const entries = directory(buffer);
  const view = new DataView(buffer);
  async function array(name) {
    const entry = entries.get(name);
    if (!entry) throw new Error(`Model has no "${name}" array`);
    if (view.getUint32(entry.header, true) !== 0x04034b50) throw new Error("Corrupt ZIP entry");
    const start = entry.header + 30 + view.getUint16(entry.header + 26, true) + view.getUint16(entry.header + 28, true);
    const payload = new Uint8Array(buffer, start, entry.compressed);
    if (entry.method === 0) return parseNpy(payload.slice().buffer);
    if (entry.method !== 8) throw new Error("Unsupported ZIP compression");
    return parseNpy(await inflate(payload));
  }
  async function metadata() {
    const { data } = await array("metadata");
    const value = JSON.parse(new TextDecoder().decode(data));
    if (value.format !== "4dgs-render/1") throw new Error(`Unsupported model format ${value.format}`);
    return value;
  }
  return { names: [...entries.keys()], array, metadata };
}
