import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { loadSceneConfig } from "./config.ts";
import { createSceneController } from "./scene/index.ts";

export default function solpiVisual(pi: ExtensionAPI): void {
  const controller = createSceneController(pi);
  pi.on("session_start", (_event, ctx) => {
    const config = loadSceneConfig(ctx.cwd, ctx.isProjectTrusted());
    controller.updateConfig(config);
  });
}
