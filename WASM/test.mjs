// Checks the WebAssembly core against a float64 port of covariance4() and
// evaluate_conditional() from fdanyone/reconstruction/gaussian.py.
//   node test.mjs [models/chris.npz]
import { readFileSync } from "node:fs";
import { createCore } from "./web/core.js";
import { openNpz } from "./web/npz.js";

const path = process.argv[2] ?? new URL("./models/chris.npz", import.meta.url);
const file = readFileSync(path);
const archive = openNpz(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
const metadata = await archive.metadata();
const arrays = {};
for (const name of ["xyz", "time", "scale", "time_scale", "left", "right", "opacity"]) arrays[name] = (await archive.array(name)).data;
const count = arrays.xyz.length / 3;

const half = (bits) => {
  const sign = bits & 0x8000 ? -1 : 1, exponent = (bits >> 10) & 31, mantissa = bits & 1023;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
};
const unit = (q) => { const n = Math.max(Math.hypot(...q), 1e-12); return q.map((v) => v / n); };
const matmul = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)));

function reference(i) {
  const s = [0, 1, 2].map((k) => Math.exp(half(arrays.scale[i * 3 + k]))).concat(Math.exp(arrays.time_scale[i]));
  const [a, b, c, d] = unit([0, 1, 2, 3].map((k) => half(arrays.left[i * 4 + k])));
  const [p, q, r, w] = unit([0, 1, 2, 3].map((k) => half(arrays.right[i * 4 + k])));
  const l = [[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]];
  const m = [[p, q, r, w], [-q, p, -w, r], [-r, w, p, -q], [-w, -r, q, p]];
  const f = matmul(l, m).map((row) => row.map((v, j) => v * s[j]));
  const full = matmul(f, f[0].map((_, j) => f.map((row) => row[j])));
  const variance = full[3][3];
  const cross = [full[0][3], full[1][3], full[2][3]];
  const velocity = cross.map((v) => v / variance);
  const spatial = (x, y) => full[x][y] - cross[x] * velocity[y];
  return {
    velocity, variance,
    covariance: [spatial(0, 0), spatial(0, 1), spatial(0, 2), spatial(1, 1), spatial(1, 2), spatial(2, 2)],
    opacity: 1 / (1 + Math.exp(-half(arrays.opacity[i]))),
  };
}

const core = await createCore(readFileSync(new URL("./web/player_core.wasm", import.meta.url)));
const texels = Math.ceil(count / 2048) * 2048;
const threshold = metadata.config.marginal_threshold;
const copies = Object.fromEntries(Object.entries(arrays).map(([name, array]) => [name, array.slice()]));
let started = performance.now();
const [t0, t1, t2, t3] = core.prepare(copies, count, texels, threshold);
console.log(`prepare: ${count} Gaussians in ${(performance.now() - started).toFixed(0)} ms`);

let worst = 0;
const relative = (value, expected) => Math.abs(value - expected) / Math.max(Math.abs(expected), 1e-6);
for (let i = 0; i < count; i += 97) {
  const expected = reference(i), o = i * 4;
  const got = [t1[o], t1[o + 1], t1[o + 2], -0.5 / t1[o + 3], t2[o], t2[o + 1], t2[o + 2], t2[o + 3], t3[o], t3[o + 1], t3[o + 2]];
  const want = [...expected.velocity, expected.variance, ...expected.covariance, expected.opacity];
  const size = Math.max(...expected.covariance.map(Math.abs));
  got.forEach((value, k) => {
    // Off-diagonal covariance terms can be tiny; judge them against the Gaussian's own scale.
    const error = k >= 4 && k < 10 ? Math.abs(value - want[k]) / size : relative(value, want[k]);
    worst = Math.max(worst, error);
  });
}
console.log(`prepare: worst relative error vs float64 reference ${worst.toExponential(2)}`);
if (!(worst < 1e-4)) throw new Error("prepare disagrees with the reference");

// Sort: the same active set as the Python rule (marginal > threshold), in back-to-front order.
const camera = metadata.cameras[0], unitScale = metadata.config.space_scale;
const row = camera.w2c[2].slice(0, 3), offset = camera.w2c[2][3] / unitScale;
const near = metadata.config.near / unitScale, far = metadata.config.far / unitScale;
for (const frame of [0, 60, 120]) {
  const time = Math.fround(metadata.times[frame]);
  started = performance.now();
  const order = core.sort(time, row, offset, near, far);
  const elapsed = performance.now() - started;
  const expected = new Set();
  let borderline = 0;
  const depthOf = (i) => {
    const dt = time - t0[i * 4 + 3];
    return row[0] * (t0[i * 4] + t1[i * 4] * dt) + row[1] * (t0[i * 4 + 1] + t1[i * 4 + 1] * dt) + row[2] * (t0[i * 4 + 2] + t1[i * 4 + 2] * dt) + offset;
  };
  for (let i = 0; i < count; i++) {
    const dt = time - t0[i * 4 + 3];
    const marginal = Math.exp(t1[i * 4 + 3] * dt * dt);
    const z = depthOf(i);
    if (Math.abs(marginal - threshold) < 1e-4) borderline++;
    if (marginal > threshold && t3[i * 4 + 2] >= 1 / 255 && z > near && z < far) expected.add(i);
  }
  let missing = 0, inversions = 0;
  const seen = new Set(order);
  for (const i of expected) if (!seen.has(i)) missing++;
  const extra = order.length - (expected.size - missing);
  const step = (far - near) / 65535;
  for (let k = 1; k < order.length; k++) if (depthOf(order[k]) > depthOf(order[k - 1]) + step) inversions++;
  console.log(`sort frame ${frame}: ${order.length} active in ${elapsed.toFixed(1)} ms; missing ${missing}, extra ${extra} (borderline ${borderline}), inversions ${inversions}`);
  if (missing + extra > borderline || inversions) throw new Error("sort disagrees with the reference");
}
console.log("ok");
