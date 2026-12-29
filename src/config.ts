import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { CONFIG_DIR_NAME, getAgentDir } from "@earendil-works/pi-coding-agent";

export type ImageOutputFormat = "png" | "jpeg" | "webp";

export interface SceneConfig {
  readonly version: 1 | 2;
  readonly localEditScope: boolean;
  readonly magnify: boolean;
  readonly awaitRender: boolean;
  readonly visualPrescreen: boolean;
  readonly visualPrescreenProvider?: string;
  readonly visualPrescreenModel?: string;
  readonly defaultImageFormat: ImageOutputFormat;
  readonly defaultMaxSide: number;
}

export const DEFAULT_CONFIG: SceneConfig = Object.freeze({
  version: 2,
  localEditScope: false,
  magnify: false,
  awaitRender: false,
  visualPrescreen: false,
  defaultImageFormat: "png",
  defaultMaxSide: 1024,
});

const BOOLEAN_FLAGS = ["localEditScope", "magnify", "awaitRender", "visualPrescreen"] as const;
const STRING_FIELDS = ["visualPrescreenProvider", "visualPrescreenModel"] as const;
const ALLOWED_KEYS = new Set<string>([
  "version",
  ...BOOLEAN_FLAGS,
  ...STRING_FIELDS,
  "defaultImageFormat",
  "defaultMaxSide",
]);
const ALLOWED_FORMATS = new Set<ImageOutputFormat>(["png", "jpeg", "webp"]);

export function parseSceneConfig(raw: unknown, sourceLabel: string): SceneConfig {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error(`${sourceLabel} must contain a JSON object`);
  }
  const obj = raw as Record<string, unknown>;
  if (obj.version !== 1 && obj.version !== 2) {
    throw new Error(`${sourceLabel}: version must be 1 or 2`);
  }
  for (const key of Object.keys(obj)) {
    if (!ALLOWED_KEYS.has(key)) {
      throw new Error(`${sourceLabel}: unknown key ${key}`);
    }
  }

  let localEditScope = DEFAULT_CONFIG.localEditScope;
  let magnify = DEFAULT_CONFIG.magnify;
  let awaitRender = DEFAULT_CONFIG.awaitRender;
  let visualPrescreen = DEFAULT_CONFIG.visualPrescreen;

  const boolValues: Record<(typeof BOOLEAN_FLAGS)[number], boolean> = {
    localEditScope,
    magnify,
    awaitRender,
    visualPrescreen,
  };
  for (const key of BOOLEAN_FLAGS) {
    if (obj[key] === undefined) continue;
    if (typeof obj[key] !== "boolean") {
      throw new Error(`${sourceLabel}: ${key} must be boolean`);
    }
    boolValues[key] = obj[key] as boolean;
  }

  let visualPrescreenProvider: string | undefined;
  let visualPrescreenModel: string | undefined;
  for (const key of STRING_FIELDS) {
    if (obj[key] === undefined) continue;
    if (typeof obj[key] !== "string" || obj[key].trim().length === 0) {
      throw new Error(`${sourceLabel}: ${key} must be a non-empty string`);
    }
    if (key === "visualPrescreenProvider") visualPrescreenProvider = obj[key].trim();
    if (key === "visualPrescreenModel") visualPrescreenModel = obj[key].trim();
  }

  let defaultImageFormat: ImageOutputFormat = DEFAULT_CONFIG.defaultImageFormat;
  if (obj.defaultImageFormat !== undefined) {
    if (typeof obj.defaultImageFormat !== "string" || !ALLOWED_FORMATS.has(obj.defaultImageFormat as ImageOutputFormat)) {
      throw new Error(`${sourceLabel}: defaultImageFormat must be one of png, jpeg, webp`);
    }
    defaultImageFormat = obj.defaultImageFormat as ImageOutputFormat;
  }

  let defaultMaxSide = DEFAULT_CONFIG.defaultMaxSide;
  if (obj.defaultMaxSide !== undefined) {
    if (typeof obj.defaultMaxSide !== "number" || !Number.isInteger(obj.defaultMaxSide) || obj.defaultMaxSide < 64 || obj.defaultMaxSide > 4096) {
      throw new Error(`${sourceLabel}: defaultMaxSide must be an integer between 64 and 4096`);
    }
    defaultMaxSide = obj.defaultMaxSide;
  }

  return Object.freeze({
    version: obj.version,
    localEditScope: boolValues.localEditScope,
    magnify: boolValues.magnify,
    awaitRender: boolValues.awaitRender,
    visualPrescreen: boolValues.visualPrescreen,
    ...(visualPrescreenProvider ? { visualPrescreenProvider } : {}),
    ...(visualPrescreenModel ? { visualPrescreenModel } : {}),
    defaultImageFormat,
    defaultMaxSide,
  });
}

export interface LoadedSceneConfig {
  readonly config: SceneConfig;
  readonly sourcePath: string | null;
}

/**
 * Resolve solpi-visual.json with project-over-global precedence (whole-file replacement, no merging):
 * 1. <cwd>/.pi/solpi-visual.json (only when projectTrusted is true)
 * 2. <agentDir>/solpi-visual.json (global Pi agent dir via getAgentDir())
 * 3. Built-in DEFAULT_CONFIG (all opt-in switches false)
 * Never reads or mutates sol-pi.json.
 */
export function loadSceneConfigWithSource(
  cwd: string,
  projectTrusted = true,
  agentDir: string = getAgentDir(),
): LoadedSceneConfig {
  if (projectTrusted) {
    const projectPath = join(cwd, CONFIG_DIR_NAME, "solpi-visual.json");
    if (existsSync(projectPath)) {
      const value: unknown = JSON.parse(readFileSync(projectPath, "utf8"));
      return { config: parseSceneConfig(value, projectPath), sourcePath: projectPath };
    }
  }
  const globalPath = join(agentDir, "solpi-visual.json");
  if (existsSync(globalPath)) {
    const value: unknown = JSON.parse(readFileSync(globalPath, "utf8"));
    return { config: parseSceneConfig(value, globalPath), sourcePath: globalPath };
  }
  return { config: DEFAULT_CONFIG, sourcePath: null };
}

export function loadSceneConfig(
  cwd: string,
  projectTrusted = true,
  agentDir?: string,
): SceneConfig {
  return loadSceneConfigWithSource(cwd, projectTrusted, agentDir).config;
}
