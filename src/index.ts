import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createBridge } from "../studio/ext/bridge.mjs";
import { loadSceneConfig, type SceneConfig } from "./config.ts";
import { createSceneController } from "./scene/index.ts";

function resolveStudioBridgeOptions(config: SceneConfig): {
  schemaFile: string;
  workflow: boolean;
  profile: string;
  excludeTools?: string[];
} {
  if (config.studioProfile === "w17") {
    return { schemaFile: "schema/studio_w17_tools.json", workflow: true, profile: "w17" };
  }
  if (config.studioProfile === "w10-code") {
    return { schemaFile: "schema/studio_film_tools.json", workflow: true, profile: "w10-code" };
  }
  if (config.studioProfile === "visual") {
    // Keep `three`, `blender`, `web`, `mujoco` from the fused visual MCP server, while letting
    // solpi-visual's native typed `magnify` (with Pi 1.12 outputSchema) handle magnify when enabled.
    return {
      schemaFile: "schema/studio_visual_tools.json",
      workflow: false,
      profile: "visual",
      excludeTools: config.magnify ? ["magnify"] : [],
    };
  }
  return { schemaFile: "schema/studio_tools.json", workflow: false, profile: "core" };
}

export default function solpiVisual(pi: ExtensionAPI): void {
  const controller = createSceneController(pi);
  let studioMounted = false;

  pi.on("session_start", (_event, ctx) => {
    const config = loadSceneConfig(ctx.cwd, ctx.isProjectTrusted());
    controller.updateConfig(config);
    if (config.studio && !studioMounted) {
      studioMounted = true;
      const registerStudio = createBridge(resolveStudioBridgeOptions(config));
      registerStudio(pi);
    }
  });
}
