// Static file server for the player. No dependencies.
//   node serve.mjs [--port 8080] [--host 127.0.0.1]
// Use --host 0.0.0.0 to open the player from a phone on the same network.
import { createReadStream, statSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const option = (name, fallback) => {
  const index = process.argv.indexOf(`--${name}`);
  return index > 0 ? process.argv[index + 1] : fallback;
};
const port = Number(option("port", 8080));
const host = option("host", "127.0.0.1");
const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".npz": "application/octet-stream",
  ".json": "application/json",
};

createServer((request, response) => {
  let path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
  if (path.endsWith("/")) path += "index.html";
  // Same layout as the deployed site: the page at the root, models beside it.
  const base = join(root, path.startsWith("/models/") ? "models" : "web") + sep;
  const file = normalize(join(base, path.replace(/^\/models\//, "")));
  const allowed = file.startsWith(base);
  let size;
  try {
    const stats = allowed && statSync(file);
    if (!stats || !stats.isFile()) throw new Error("not a file");
    size = stats.size;
  } catch {
    response.writeHead(404, { "Content-Type": "text/plain" }).end("Not found");
    return;
  }
  response.writeHead(200, {
    "Content-Type": types[extname(file)] ?? "application/octet-stream",
    "Content-Length": size,
    "Cache-Control": "no-cache",
  });
  createReadStream(file).pipe(response);
}).listen(port, host, () => console.log(`4DGS player: http://${host === "0.0.0.0" ? "localhost" : host}:${port}/`));
