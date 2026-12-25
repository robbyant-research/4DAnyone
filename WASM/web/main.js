// 4DGS player: loads an official "4dgs-render/1" NPZ and plays it entirely in
// the browser. The worker (WebAssembly) decides which Gaussians exist at the
// current time and sorts them; this thread draws them with WebGL2.
//
// URL options: ?model=<url>  ?sh=0..3  ?scale=<resolution factor>  ?frame=<n>&paused=1
import { initialPose, orbit, pan, viewOf, zoom } from "./camera.js";
import { openNpz } from "./npz.js";
import { dataSize, Renderer } from "./renderer.js";

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const params = new URLSearchParams(location.search);
const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform));

const state = {
  model: null, // { metadata, count, times, fps, config, archive }
  pose: null,
  frame: 0,
  playing: !params.has("paused"),
  clock: 0, // playback position in frames, fractional
  background: 0,
  scale: Number(params.get("scale")) || 1,
  busy: false, // a sort request is in flight
  requested: "", // key of the last sort request
  shown: null, // { frame, time } of the order currently on the GPU
  dirty: true,
  stats: { draws: 0, since: performance.now(), fps: 0, sort: 0, active: 0 },
};

let renderer;
let worker;
let requestId = 0;

function report(message, fraction) {
  $("overlay").hidden = message === null;
  if (message !== null) $("message").textContent = message;
  $("progress").style.visibility = fraction === undefined ? "hidden" : "visible";
  if (fraction !== undefined) $("progress").firstElementChild.style.width = `${Math.round(fraction * 100)}%`;
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return response.arrayBuffer();
  const chunks = [];
  const reader = response.body.getReader();
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    report(`Downloading model… ${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`, Math.min(1, received / total));
  }
  return new Blob(chunks).arrayBuffer();
}

function startWorker() {
  worker?.terminate();
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onerror = (event) => report(`Worker failed: ${event.message}`);
}

function once(type) {
  return new Promise((resolve, reject) => {
    const listener = ({ data }) => {
      if (data.type === "error") reject(new Error(data.message));
      else if (data.type === type) resolve(data);
      else return;
      worker.removeEventListener("message", listener);
    };
    worker.addEventListener("message", listener);
  });
}

async function load(buffer, title) {
  report("Reading model…");
  state.model = null;
  const archive = openNpz(buffer);
  const metadata = await archive.metadata();
  const names = ["xyz", "time", "scale", "time_scale", "left", "right", "opacity", "dc"];
  const arrays = {};
  for (const name of names) arrays[name] = (await archive.array(name)).data;
  const count = arrays.xyz.length / 3;
  const { width, height } = dataSize(count);

  report(`Preparing ${count.toLocaleString()} Gaussians…`);
  startWorker();
  const { dc, ...inputs } = arrays;
  const prepared = once("prepared");
  worker.postMessage(
    { type: "prepare", arrays: inputs, count, texels: width * height, threshold: metadata.config.marginal_threshold },
    Object.values(inputs).map((array) => array.buffer),
  );
  const { tables } = await prepared;
  renderer.setModel(tables, dc);
  worker.onmessage = onSorted;

  state.model = { metadata, archive, count, title, times: metadata.times, fps: fraction(metadata.fps), config: metadata.config };
  state.pose = initialPose(metadata.cameras);
  state.frame = Math.min(Number(params.get("frame")) || 0, metadata.times.length - 1);
  state.clock = state.frame;
  state.busy = false;
  state.requested = "";
  state.shown = null;
  $("seek").max = metadata.times.length - 1;

  // Offer every degree the model stores; start lower on phones, where the
  // 15-term colour table is the largest allocation by far.
  const select = $("sh");
  select.replaceChildren(...Array.from({ length: metadata.degree + 1 }, (_, degree) => new Option(degree ? `Degree ${degree}` : "Off", degree)));
  const wanted = params.has("sh") ? Number(params.get("sh")) : mobile ? 0 : metadata.degree;
  select.value = 0;
  report(null);
  document.title = `${title} · 4DGS Player`;
  await setHarmonics(Math.max(0, Math.min(metadata.degree, wanted)));
}

// "25" or "30000/1001"
function fraction(text) {
  const [top, bottom] = String(text).split("/").map(Number);
  return bottom ? top / bottom : top;
}

async function setHarmonics(degree) {
  const { model } = state;
  if (!model) return;
  if (degree > 0 && !renderer.maxShDegree) {
    report("Loading view-dependent colour…");
    const { data } = await model.archive.array("sh");
    if (state.model !== model) return;
    if (!renderer.setHarmonics(data, model.metadata.degree)) degree = 0;
    report(null);
  }
  renderer.shDegree = degree;
  $("sh").value = degree;
  state.dirty = true;
}

function resize() {
  const ratio = Math.min(window.devicePixelRatio || 1, 2) * state.scale;
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    state.dirty = true;
  }
}

function currentView() {
  return viewOf(state.pose, canvas.width, canvas.height, state.model.config.space_scale);
}

function onSorted({ data }) {
  if (data.type === "error") return report(data.message);
  if (data.type !== "sorted") return;
  state.busy = false;
  if (data.id !== requestId) return; // a model switch made this stale
  renderer.setOrder(data.indices);
  state.shown = { frame: data.frame, time: data.time };
  state.stats.sort = data.ms;
  state.stats.active = data.indices.length;
  state.dirty = true;
}

function tick(now) {
  requestAnimationFrame(tick);
  const { model } = state;
  if (!model) return;
  resize();
  if (state.playing) {
    state.clock += ((now - (state.last ?? now)) / 1000) * model.fps;
    state.clock %= model.times.length;
    state.frame = Math.floor(state.clock);
  }
  state.last = now;

  const { space_scale: unit, near, far } = model.config;
  const view = currentView();
  // Depth order depends on the frame and on where the camera looks from.
  const key = `${state.frame}|${view.rows[2].map((v) => v.toFixed(4))}|${view.translation[2].toFixed(3)}`;
  if (!state.busy && key !== state.requested) {
    state.busy = true;
    state.requested = key;
    worker.postMessage({
      type: "sort", id: ++requestId, frame: state.frame, time: model.times[state.frame],
      row: view.rows[2], offset: view.translation[2], near: near / unit, far: far / unit,
    });
  }
  if (state.dirty && state.shown) {
    // Draw the frame the GPU order was built for, from the newest camera.
    renderer.draw(view, state.shown.time, near / unit, far / unit, state.background);
    state.dirty = false;
    state.stats.draws++;
    $("seek").value = state.shown.frame;
    $("clock").textContent = `${state.shown.time.toFixed(2)}s · ${state.shown.frame + 1}/${model.times.length}`;
  }
  const { stats } = state;
  if (now - stats.since >= 500) {
    stats.fps = (stats.draws * 1000) / (now - stats.since);
    stats.draws = 0;
    stats.since = now;
    $("stats").innerHTML =
      `<b>${model.title}</b>\n${model.count.toLocaleString()} Gaussians · ${stats.active.toLocaleString()} drawn\n` +
      `${canvas.width}×${canvas.height} · <b>${stats.fps.toFixed(0)}</b> fps · sort ${stats.sort.toFixed(1)} ms`;
  }
}

// --- input ---------------------------------------------------------------
const pointers = new Map();
let pinch = null;

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, button: event.button });
  pinch = null;
});
canvas.addEventListener("pointermove", (event) => {
  const pointer = pointers.get(event.pointerId);
  if (!pointer || !state.pose) return;
  const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
  pointer.x = event.clientX;
  pointer.y = event.clientY;
  const size = canvas.clientHeight;
  if (pointers.size === 1) {
    if (pointer.button === 2 || pointer.button === 1 || event.shiftKey) state.pose = pan(state.pose, dx / size, dy / size);
    else state.pose = orbit(state.pose, (dx / size) * Math.PI, (dy / size) * Math.PI);
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const span = Math.hypot(a.x - b.x, a.y - b.y), middle = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    if (pinch) {
      state.pose = zoom(state.pose, pinch.span / Math.max(span, 1));
      state.pose = pan(state.pose, (middle.x - pinch.middle.x) / size, (middle.y - pinch.middle.y) / size);
    }
    pinch = { span, middle };
  }
  state.dirty = true;
});
for (const type of ["pointerup", "pointercancel"])
  canvas.addEventListener(type, (event) => {
    pointers.delete(event.pointerId);
    pinch = null;
  });
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  if (state.pose) state.pose = zoom(state.pose, Math.exp(event.deltaY * 0.001));
  state.dirty = true;
}, { passive: false });
canvas.addEventListener("contextmenu", (event) => event.preventDefault());
canvas.addEventListener("dblclick", () => {
  if (state.model) state.pose = initialPose(state.model.metadata.cameras);
  state.dirty = true;
});

function setPlaying(value) {
  state.playing = value;
  $("play").textContent = value ? "❚❚" : "▶";
}
$("play").addEventListener("click", () => setPlaying(!state.playing));
$("seek").addEventListener("input", (event) => {
  setPlaying(false);
  state.frame = Number(event.target.value);
  state.clock = state.frame;
});
$("sh").addEventListener("change", (event) => setHarmonics(Number(event.target.value)));
$("scale").addEventListener("change", (event) => { state.scale = Number(event.target.value); });
$("background").addEventListener("change", (event) => { state.background = Number(event.target.value); state.dirty = true; });
$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (event) => event.target.files[0] && openFile(event.target.files[0]));
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => {
  event.preventDefault();
  if (event.dataTransfer.files[0]) openFile(event.dataTransfer.files[0]);
});
window.addEventListener("keydown", (event) => {
  if (!state.model) return;
  if (event.code === "Space") { event.preventDefault(); setPlaying(!state.playing); }
  const step = event.code === "ArrowRight" ? 1 : event.code === "ArrowLeft" ? -1 : 0;
  if (step) {
    setPlaying(false);
    const frames = state.model.times.length;
    state.frame = (state.frame + step + frames) % frames;
    state.clock = state.frame;
  }
});

async function openFile(file) {
  try {
    await load(await file.arrayBuffer(), file.name.replace(/\.npz$/i, ""));
  } catch (error) {
    report(String(error?.message ?? error));
  }
}

// Read-only hooks for automated checks.
window.player = { state, get renderer() { return renderer; } };

(async () => {
  try {
    renderer = new Renderer(canvas);
    setPlaying(state.playing);
    if ([...$("scale").options].some((option) => Number(option.value) === state.scale)) $("scale").value = state.scale;
    requestAnimationFrame(tick);
    const url = params.get("model") || "models/chris.npz";
    const buffer = await download(url);
    await load(buffer, url.split("/").pop().split("?")[0].replace(/\.npz$/i, ""));
  } catch (error) {
    report(`${error?.message ?? error}\n\nDrop a .npz model here, or use "Open .npz".`);
  }
})();
