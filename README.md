# solpi-visual (v2 for Pi 1.12+)

Standalone visual scene-reconstruction extension for [Pi](https://github.com/earendil-works/pi) (`>= 1.8.0`, verified on **Pi 1.12.0**), upgraded from [NVlabs/SoL-Pi `examples/solpi-visual`](https://github.com/NVlabs/SoL-Pi/tree/main/examples/solpi-visual).

## What's New in v2

- **Standalone Pi Package**: install directly via `pi install https://github.com/soul667/solpi-visual --approve` without cloning the full `SoL-Pi` monorepo.
- **Pi 1.11 / 1.12 Native Integration**:
  - First-class `outputSchema` + `structuredContent` on tools for Pi `codemode` (`api()` discovery & typed script chaining).
  - Opt-in `visual_prescreen` tool powered by Pi 1.11+'s native image decision/classifier models (`ctx.modelRegistry.classify()`, e.g. Cloudflare `@cf/cloudflare/clef-2`, OpenAI/Copilot classifiers, or custom `"type": "classifier"` entries in `models.json`) with exact usage rolled into Pi's session ledger via `pi.appendUsage()`.
  - Clean multi-session config refresh on `session_start` without mutating mid-session system prompts (keeps prompt prefix cache intact).
  - Project-over-global config resolution: `<cwd>/.pi/solpi-visual.json` (when trusted) → `~/.pi/agent/solpi-visual.json` (via `getAgentDir()`), 100% backward compatible with `version: 1` configs.
- **Upgraded Deterministic `magnify` (`magnify-v2`)**:
  - Input support for **PNG, JPEG, and WebP** (with EXIF auto-orientation).
  - `bboxMode`: `"pixel"` (default) or `"normalized"` (`[0..1]` coordinates to avoid VLM pixel-offset errors).
  - `format`: `"png"` (default), `"jpeg"`, or `"webp"` (`quality` 1–100) to keep crops compact.
  - `compareMode`: `"separate"` (default), `"side_by_side"` (single composite render-vs-reference image), or `"diff_heatmap"` (side-by-side + deterministic pixel difference heatmap with `mae_norm` and `psnr_db` metrics — zero model cost).

## Install

Requirements: **Node.js >= 22.19**, **Pi >= 1.8.0** (recommended **1.12.0+**), and **Python 3.10+ with Pillow** (`python3 -m pip install Pillow`).

```bash
# Upgrade Pi to latest (1.12.0+)
npm install --global --ignore-scripts @earendil-works/pi-coding-agent@latest

# Install solpi-visual as a standalone Pi package
pi install https://github.com/soul667/solpi-visual --approve
```

## Configuration

Create `.pi/solpi-visual.json` in your 3D scene workspace (or `~/.pi/agent/solpi-visual.json` for global defaults):

```json
{
  "version": 2,
  "localEditScope": true,
  "magnify": true,
  "awaitRender": true,
  "visualPrescreen": false,
  "defaultImageFormat": "png",
  "defaultMaxSide": 1024
}
```

Validate your config before running:

```bash
node scripts/check-solpi-visual-config.mjs --config .pi/solpi-visual.json --require-core-enabled
```

### Options

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `version` | `1 \| 2` | `2` | Schema version (`1` is accepted for backward compatibility with NVlabs/SoL-Pi). |
| `localEditScope` | `boolean` | `false` | Focus each editing pass on one concrete visual discrepancy without breaking supported scene parts. |
| `magnify` | `boolean` | `false` | Register the deterministic `magnify` crop & comparison tool. |
| `awaitRender` | `boolean` | `false` | Await foreground render/build commands when no independent work exists, avoiding polling-only turns. |
| `visualPrescreen` | `boolean` | `false` | Register `visual_prescreen` using Pi 1.11+ `ctx.modelRegistry.classify()` + `pi.appendUsage()`. |
| `visualPrescreenProvider` | `string` | auto | Optional classifier provider ID (e.g. `"cloudflare-workers-ai"`, `"openai"`). |
| `visualPrescreenModel` | `string` | auto | Optional classifier model ID (e.g. `"@cf/cloudflare/clef-2"`). |
| `defaultImageFormat` | `"png" \| "jpeg" \| "webp"` | `"png"` | Default encoding for `magnify` outputs. |
| `defaultMaxSide` | `integer` (64–4096) | `1024` | Default max output edge in pixels. |

### Tool Examples

**Normalized-coordinate side-by-side + diff heatmap:**

```json
{
  "image": "renders/front.png",
  "bbox": [0.2, 0.3, 0.6, 0.8],
  "bboxMode": "normalized",
  "reference": "refs/front.jpg",
  "referenceBbox": [0.2, 0.3, 0.6, 0.8],
  "compareMode": "diff_heatmap",
  "format": "webp",
  "scale": 2
}
```

## Development & Tests

```bash
npm install --ignore-scripts --legacy-peer-deps
npm run check
```

## Attribution

Based on NVIDIA's MIT-licensed [NVlabs/SoL-Pi `examples/solpi-visual`](https://github.com/NVlabs/SoL-Pi).
