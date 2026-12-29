# solpi-visual v2 + Full SoL-Studio

Unified 3D visual reconstruction & resident-engine harness fusing **[NVlabs SoL-Studio](https://github.com/NVlabs/SoL-Pi/tree/main/src/studio)** (resident Blender / MuJoCo / Chromium MCP server + 26 linked workflows) with **`solpi-visual` v2** (Pi 1.12+ native extension, `magnify-v2`, and `visual_prescreen`).

Works across **Pi 1.12+**, **Claude Code**, **Codex CLI**, and **OpenCode** (via standard stdio MCP).

## What's Inside

1. **Full SoL-Studio (`studio/`)**:
   - Resident **Blender** (`blender -b --factory-startup`), **Headless Chromium/WebGL**, and **MuJoCo** engines kept warm between tool calls.
   - All 26 upstream SoL-Studio workflow profiles (`core`, `w01`–`w20`, `w10-code`, `pcbfix`, `workbook`, `delivery`) plus Claude Code & Codex plugin manifests (`.claude-plugin/`, `.agents/plugins/`).
   - **Fused `visual` MCP profile** (`solstudio visual`, v2.5.0) exposes `blender`, `visual_audit`, `probe_pixel`, `autofit`, `magnify`, `three`, `web` and `mujoco`. The Pi extension reads the same schema.
     - **Blender reconstruction** uses calibrated measurements, a multi-view CPU fit and a shared Cycles session. See [the workflow below](#blender-reconstruction).
     - **`three`** supports three modes:
       1. `script` + `cam`: runs `tkit check` (ThreeKnife Z-up metric Three.js + BVH spatial/grounding gates + warm RTX GPU daemon) and returns `check_report.json` summary + `board.jpg`/`render.png`.
       2. `glb`: instant multi-angle orbit preview of any `.glb`/`.gltf` via built-in offline Three.js 0.180 viewer.
       3. `html`: opens custom workspace Three.js pages with offline Three.js modules automatically served at `/_studio/three/build/three.module.js` and `/_studio/three/examples/jsm/`.
     - Every `blender`, `three`, and `web` look automatically saves `.studio/last_blender_look.png`, `.studio/last_three_look.png`, and `.studio/last_web_look.png` so the agent can immediately inspect local discrepancies with `magnify` (`side_by_side` or `diff_heatmap`) without re-rendering.
     - Set `STUDIO_WEBGL_GPU=1` to use hardware GPU WebGL instead of SwiftShader software WebGL.
   - `studio/install.sh` auto-provisions Python 3.12 via `uv` when system `python3 < 3.12`, and `browser_server.cjs` auto-detects system Chrome/Chromium when `SKIP_BROWSER=1` is used.

2. **`solpi-visual` v2 Pi Extension (`src/`)**:
   - **`localEditScope`**, **`magnify` (`magnify-v2`)**, **`awaitRender`**: all 3 original visual reconstruction insights, with `magnify-v2` upgraded to support PNG/JPEG/WebP, `normalized` `[0..1]` bounding boxes, `side_by_side`, and `diff_heatmap` (with `MAE`/`PSNR`).
   - **`studio: true` bridge**: automatically mounts SoL-Studio's resident engine bridge inside Pi (no extra `--extension` flags; deduplicates `magnify` cleanly so Pi keeps typed `outputSchema` for `codemode`).
   - **`visualPrescreen: true` (Pi 1.11+ native classifier)**: calls `ctx.modelRegistry.classify()` (e.g. `@cf/cloudflare/clef-2`, OpenAI/Copilot decision models, or `"type": "classifier"` entries in `models.json`) and rolls exact usage into Pi's ledger via `pi.appendUsage()`.

---

## Quick Start

### 1. Install SoL-Studio runtime (`~/.local/bin/solstudio`)

Requires Node.js >= 22.19 and Python 3.12+ (or `uv` on PATH, which automatically creates a Python 3.12 venv).

```bash
git clone https://github.com/soul667/solpi-visual.git
cd solpi-visual/studio

# Use existing system Chrome/Chromium (fast, no 200 MB Chromium download):
SKIP_BROWSER=1 ./install.sh

# Or download Playwright's bundled Chromium:
./install.sh
```

Verify the MCP server & resident browser end-to-end (no API key needed):

```bash
cd ..
studio/.venv/bin/python studio/tests/check_connection.py
```

### 2. Use in Pi 1.12+

```bash
npm install --global --ignore-scripts @earendil-works/pi-coding-agent@latest
pi install https://github.com/soul667/solpi-visual --approve
```

Create `.pi/solpi-visual.json` in your 3D project (or `~/.pi/agent/solpi-visual.json` for global defaults):

```json
{
  "version": 2,
  "localEditScope": true,
  "magnify": true,
  "awaitRender": true,
  "studio": true,
  "studioProfile": "visual",
  "visualPrescreen": false,
  "defaultImageFormat": "png",
  "defaultMaxSide": 1024
}
```

Validate config before running:

```bash
node scripts/check-solpi-visual-config.mjs --config .pi/solpi-visual.json --require-core-enabled
```

### 3. Use in Claude Code / Codex CLI / OpenCode

**Start the visual profile with your scene directory as the workspace**

```bash
# Claude Code
claude mcp add --transport stdio --scope local solstudio -- solstudio visual --workspace "$PWD"

# Codex CLI
codex mcp add solstudio -- solstudio visual --workspace "$PWD"
```

**Or install the SoL-Studio plugin marketplace directly:**

```bash
# Claude Code
claude plugin marketplace add soul667/solpi-visual
claude plugin install sol-studio@sol-studio-marketplace

# Codex CLI
codex plugin marketplace add soul667/solpi-visual
codex plugin add sol-studio@sol-studio-marketplace
```

---

## Blender reconstruction

Run `studio/install.sh` after upgrading to install OpenCV headless and plyfile. Restart the client so it picks up the schema. If using a tool allowlist, include `blender`, `probe_pixel`, `autofit`, `visual_audit` and `magnify`. The optional ProxyRecon 0.3 native wheel accelerates plane fitting, distance transforms and triangle rasterization. Install a compatible build in the Studio environment with `uv pip install --python studio/.venv/bin/python /path/to/wheel.whl` or set `STUDIO_PROXY_NATIVE` to the compiled extension. Without it, NumPy and OpenCV run the same workflow on CPU.

### Calibration

Use an undistorted pinhole image and a metric, Z-up world. The camera path supplies `width`, `height`, `fx`, optional `fy,cx,cy`, and `frames`. A frame has a unique numeric `t`, reference `image` and Blender **camera-to-world** pose (`matrix_4x4` or `position` and `quaternion_wxyz`). Intrinsics may be per frame. A vertical `fov_y_deg` also works. Convert raw COLMAP extrinsics and align scale first. Pixels are zero based with a half-pixel center. Boxes are normalized full-image [left, top, right, bottom] from the upper left, right and bottom exclusive. Keep all inputs under the workspace.

### Measure before modeling

Call `probe_pixel` on a world-space PLY or an aligned depth map. For a single pixel, use `"pixel":[420,310]` in place of `bbox_norm`. For depth use `"depth":"inputs/z.npy"` in place of `point_cloud`. Optical-axis depth defaults to metres for floating point NPY and millimetres for uint16 PNG or NPY. Override with `depth_scale` in metres per unit.

```json
{"camera_path":"inputs/camera_path.json","t":0,"point_cloud":"inputs/scene.ply","bbox_norm":[0.30,0.42,0.50,0.55]}
```

Check `pixel`, `offset_px` and `coverage` for holes. The result gives the back-projected point, observed percentile bounds and a RANSAC plane. `height_z_m` is the fitted center height and is omitted as null for near-vertical or weakly supported planes. The PLY path projects vertices into a nearest-depth buffer and caches two calibrated views.

### Fit one independent mesh

Call `autofit` with at least two fitting cameras and one binary object mask per view at the calibrated resolution. A separate held-out camera checks the result. Masks must already exist. Optional aligned depth maps supply surface residuals.

```json
{
  "camera_path":"inputs/camera_path.json", "file":"outputs/scene.blend",
  "object":"Cabinet", "pin_mode":"bottom", "apply":false,
  "views":[
    {"t":0,"mask":"inputs/m0.png","depth":"inputs/z0.npy"},
    {"t":3,"mask":"inputs/m3.png","depth":"inputs/z3.npy"},
    {"t":6,"mask":"inputs/m6.png","holdout":true}
  ]
}
```

The CPU solver caches static background depth and minimizes shared silhouette IoU loss, symmetric contour distance and optional depth error. It tries bounded, progressively finer steps and accepts only strict improvements on fitting views. Default bounds are ±12 cm along world X/Y, ±15° about Z and ±20% along the object's heading axes. Limit the free variables with `parameters` (subset of `tx,ty,yaw,sx,sy,sz`). Pinning preserves the **original** bottom or top Z. Check initial contact with `probe_pixel` first.

Review `accepted_losses`, per-view residuals, `bounds_hit` and `warnings`. A large residual at a bound calls for inspecting structure and mask coverage. `apply:true` updates only a warning-free independent static mesh in memory, never saves the file and returns the previous matrix. A warning or held-out regression blocks application. A fitted projection alone cannot verify hidden geometry or contact.

### Audit, then recheck only the repaired region

```json
{"camera_path":"inputs/camera_path.json","file":"outputs/scene.blend","window_px":96,"top_hotspots":2}
```

`visual_audit` runs optional Blender code once and audits the calibrated views without advancing the timeline. Cycles defaults to 96 samples, adaptive 0.01, AgX, accurate OIDN and persistent data. The output includes the exposure animation warning, PSNR, gain-normalized PSNR, block SSIM, MAE, Δluma, Δrgb and ΔS. The integral image ranks all integer windows and suppresses overlaps. `grid` remains available to size rectangular windows. JPEG cards use 4:4:4. The last panel shows cyan reference edges, amber render edges and white matches. ΔS above +8 percentage points flags oversaturation.

The selected pixel is on an error-weighted visible contour when available. Compare it with the largest visible residual contributions before selecting a part. A search boundary, weak region support or an instance calls for review. The second layer excludes every face of the selected object. A CPU search projects 1,089 world translations against the background depth and checks the best on withheld edge blocks. `search_ms` excludes layer construction and validation. Confirm single-view candidates from another camera. Evaluated modifier faces, transparent surfaces and render-only visibility can differ from the original mesh. Use `geometry:false` to skip inspection or `mode:"existing"` to compare saved full frames.

Pass the chosen `t` in `times` and its `bbox_norm` in `roi_norm`. The following example uses a 96×96 border on a 960×640 image.

```json
{"camera_path":"inputs/camera_path.json","times":[15],"roi_norm":[0,0.5,0.1,0.65]}
```

Cycles keeps the original camera and renders only that film region. Existing mode crops both full images. ROI filenames remain separate from full frames. Use full views to validate global changes. In one live server, two consecutive non-improvements of the leading hotspot (three observations with at least 70% overlap) produce `progress.hint="STALL_SWITCH_HOTSPOT"`. Change `track_id` or set `reset_stall:true` to start a new comparison.

The geometry methods adapt ProxyRecon's pinned fitter, monotonic acceptance and native kernels. Hotspot inspection follows RSI-QA's integral-image selection, the RSI oriented contour solver and ModelKnife's Canny, saturation and film-border conventions.

## Configuration Keys (`solpi-visual.json`)

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | `1 \| 2` | `2` | Schema version (`1` remains backward compatible with NVlabs/SoL-Pi). |
| `localEditScope` | `boolean` | `false` | Focus each edit on one concrete visual discrepancy without breaking supported scene parts. |
| `magnify` | `boolean` | `false` | Register deterministic `magnify` (`magnify-v2`) with `outputSchema` for Pi `codemode`. |
| `awaitRender` | `boolean` | `false` | Await foreground render/build commands instead of polling-only turns. |
| `studio` | `boolean` | `false` | Mount the embedded SoL-Studio resident-engine bridge (`blender`, `web`, `mujoco`, or linked workflow). |
| `studioProfile` | `"core" \| "visual" \| "w17" \| "w10-code"` | `"core"` | SoL-Studio profile to mount in Pi (`core` pairs cleanly with native `magnify: true`). |
| `visualPrescreen` | `boolean` | `false` | Register `visual_prescreen` using Pi 1.11+ `ctx.modelRegistry.classify()` + `pi.appendUsage()`. |
| `visualPrescreenProvider` | `string` | auto | Optional classifier provider ID. |
| `visualPrescreenModel` | `string` | auto | Optional classifier model ID. |
| `defaultImageFormat` | `"png" \| "jpeg" \| "webp"` | `"png"` | Default encoding for `magnify` outputs. |
| `defaultMaxSide` | `integer` (64–4096) | `1024` | Default max output edge in pixels. |

## Tests

```bash
# TypeScript + magnify-v2 + Pi 1.12 controller tests
npm install --ignore-scripts --legacy-peer-deps
npm run check

# SoL-Studio live MCP tests (core + fused visual profile)
studio/.venv/bin/python studio/tests/check_connection.py
```

## Attribution

Fuses NVIDIA's MIT-licensed [NVlabs/SoL-Pi](https://github.com/NVlabs/SoL-Pi) (`src/studio` commit `9f54964` + `examples/solpi-visual`) with Pi 1.12+ upgrades and `magnify-v2`.
