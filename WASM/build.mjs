// Build the Rust core to WebAssembly and place it beside the web player.
// Requires: rustup target add wasm32-unknown-unknown
import { spawnSync } from "node:child_process";
import { copyFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const result = spawnSync("cargo", ["build", "--release", "--target", "wasm32-unknown-unknown"], {
  cwd: root,
  stdio: "inherit",
});
if (result.status !== 0) process.exit(result.status ?? 1);
const built = join(root, "target", "wasm32-unknown-unknown", "release", "player_core.wasm");
const output = join(root, "web", "player_core.wasm");
copyFileSync(built, output);
console.log(`web/player_core.wasm  ${statSync(output).size} bytes`);
