# solpi-visual v2 + Full SoL-Studio

Unified 3D visual reconstruction & resident-engine harness fusing **[NVlabs SoL-Studio](https://github.com/NVlabs/SoL-Pi/tree/main/src/studio)** (resident Blender / MuJoCo / Chromium MCP server + 26 linked workflows) with **`solpi-visual` v2** (Pi 1.12+ native extension, `magnify-v2`, and `visual_prescreen`).

Works across **Pi 1.12+**, **Claude Code**, **Codex CLI**, and **OpenCode** (via standard stdio MCP).

## What's Inside

1. **Full SoL-Studio (`studio/`)**:
   - Resident **Blender** (`blender -b --factory-startup`), **Headless Chromium/WebGL**, and **MuJoCo** engines kept warm between tool calls.
   - All 26 upstream SoL-Studio workflow profiles (`core`, `w01`–`w20`, `w10-code`, `pcbfix`, `workbook`, `delivery`) plus Claude Code & Codex plugin manifests (`.claude-plugin/`, `.agents/plugins/`).
   - **Fused `visual` MCP profile (`solstudio visual`, v2.4.0)**: exposes **`visual_audit`**, `blender` (Workbench + Cycles OptiX/OIDN preview), `magnify` (`magnify-v2`), `three`, `web`, and `mujoco` in one MCP server — available identically in Codex CLI, Claude Code, OpenCode, Antigravity, and Pi 1.12+.
     - **`visual_audit` (Action-Fused 1-call audit)**: optionally runs a `bpy` edit, batch-renders calibrated views from `camera_path.json` in the warm resident Blender daemon (Cycles OptiX+OIDN with persistent BVH data, exact `matrix_4x4`/`fx` calibration), computes per-view & mean `PSNR / gain-norm PSNR / SSIM / MAE / Δluma / Δrgb`, audits exposure integrity (flags animated per-view exposure keyframes; enforces single fixed global exposure), and automatically returns a paired `[Render | Real Ref]` overview strip + top-K worst-MAE `[Render | Ref | |Diff| ×3 Heatmap]` hotspot cards in ONE call (also supports `mode="existing"` for pre-rendered folders).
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

**Fused MCP server (`visual_audit` + `blender` + `magnify` v2 + `three` + `web` + `mujoco`):**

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
