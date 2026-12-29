#!/usr/bin/env node
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

const ALLOWED_KEYS = new Set([
  "version",
  "localEditScope",
  "magnify",
  "awaitRender",
  "visualPrescreen",
  "visualPrescreenProvider",
  "visualPrescreenModel",
  "defaultImageFormat",
  "defaultMaxSide",
  "studio",
  "studioProfile",
]);
const BOOL_KEYS = ["localEditScope", "magnify", "awaitRender", "visualPrescreen", "studio"];
const FORMATS = new Set(["png", "jpeg", "webp"]);
const STUDIO_PROFILES = new Set(["core", "visual", "w17", "w10-code"]);

const args = process.argv.slice(2);
let configPath = ".pi/solpi-visual.json";
let requireCoreEnabled = false;
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === "--config" && args[i + 1]) {
    configPath = args[++i];
  } else if (args[i] === "--require-core-enabled") {
    requireCoreEnabled = true;
  }
}

const resolved = resolve(configPath);
if (!existsSync(resolved)) {
  console.error(JSON.stringify({ ok: false, error: `Config file not found: ${resolved}` }));
  process.exit(1);
}

try {
  const raw = JSON.parse(readFileSync(resolved, "utf8"));
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("Config must be a JSON object");
  }
  if (raw.version !== 1 && raw.version !== 2) {
    throw new Error("version must be 1 or 2");
  }
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_KEYS.has(key)) throw new Error(`unknown key: ${key}`);
  }
  for (const key of BOOL_KEYS) {
    if (raw[key] !== undefined && typeof raw[key] !== "boolean") {
      throw new Error(`${key} must be boolean`);
    }
  }
  if (raw.defaultImageFormat !== undefined && !FORMATS.has(raw.defaultImageFormat)) {
    throw new Error("defaultImageFormat must be png, jpeg, or webp");
  }
  if (raw.studioProfile !== undefined && !STUDIO_PROFILES.has(raw.studioProfile)) {
    throw new Error("studioProfile must be core, visual, w17, or w10-code");
  }
  if (
    raw.defaultMaxSide !== undefined &&
    (!Number.isInteger(raw.defaultMaxSide) || raw.defaultMaxSide < 64 || raw.defaultMaxSide > 4096)
  ) {
    throw new Error("defaultMaxSide must be an integer between 64 and 4096");
  }
  const coreEnabled = Boolean(raw.localEditScope && raw.magnify && raw.awaitRender);
  if (requireCoreEnabled && !coreEnabled) {
    throw new Error("Expected localEditScope, magnify, and awaitRender to all be true");
  }
  console.log(
    JSON.stringify({
      ok: true,
      config: resolved,
      version: raw.version,
      core_enabled: coreEnabled,
      studio: Boolean(raw.studio),
      studio_profile: raw.studioProfile ?? "core",
      visual_prescreen: Boolean(raw.visualPrescreen),
    }),
  );
} catch (err) {
  console.error(JSON.stringify({ ok: false, config: resolved, error: err instanceof Error ? err.message : String(err) }));
  process.exit(1);
}
