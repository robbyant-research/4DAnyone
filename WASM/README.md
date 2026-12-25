# Browser 4DGS player

Plays a 4DAnyone 4DGS model (`checkpoints/latest.npz`, format `4dgs-render/1`)
entirely in the browser. No GPU server: the page downloads the model once and
renders it on the viewer's own device, so a phone can play it.

The official viewer (`python reconstruct.py view`) renders each frame with CUDA
on the server and streams images, one viewer per scene. This player is a client
side alternative for playback only; training and generation are unchanged.

## Run

```bash
# 1. An example model (30 MB) from the official release
curl -L -o models/chris.npz \
  "https://huggingface.co/AntResearch/4DAnyone/resolve/main/data/4dgs/examples/chris.npz"

# 2. Serve and open http://127.0.0.1:8080/
node serve.mjs
```

To open it from a phone on the same network: `node serve.mjs --host 0.0.0.0`,
then browse to `http://<computer-ip>:8080/`.

Drag to orbit, scroll or pinch to zoom, right-drag / Shift-drag / two fingers to
pan, double-click to reset, Space to play or pause, arrow keys to step frames.
Drop another `.npz` on the page to load it.

URL options: `?model=<url>`, `?sh=0..3`, `?scale=<resolution factor>`,
`?frame=<n>&paused=1`.

## Build

`web/player_core.wasm` is built from `src/lib.rs`:

```bash
rustup target add wasm32-unknown-unknown
node build.mjs
node test.mjs        # checks the core against a float64 port of the Python math
```

## How it works

| Step | Where | What |
| --- | --- | --- |
| Load | `web/npz.js` | Unzips the NPZ in the browser; arrays are inflated on demand. |
| Prepare, once | `src/lib.rs` `prepare` | Each 4D Gaussian becomes a 3D covariance, a velocity and a temporal variance, as in `covariance4()`. |
| Per frame | `src/lib.rs` `sort` | Keeps the Gaussians that exist at the current time and sorts them back to front. Runs in a worker. |
| Draw | `web/renderer.js` | WebGL2 instanced quads. Position, opacity, projection and colour are computed in the vertex shader from data textures. |

The shader follows the official CUDA path: the same marginal threshold, the same
perspective projection with 0.3 px dilation, `alpha = min(0.999, opacity *
exp(-power))` with the 1/255 cutoff, and spherical harmonics up to degree 3.

Only the Gaussians alive at the current time are drawn. For the `chris` example
that is 40,000 to 67,000 of 514,636 per frame.

## Limits

- Not compared pixel by pixel against the CUDA renderer.
- Depth is sorted per Gaussian for the whole image; the CUDA rasteriser sorts
  per 16 px tile. Results can differ slightly where large Gaussians overlap.
- No ground grid.
- View-dependent colour needs a 46 MB texture for the example model. It is off
  by default on phones; turn it on from the menu.
