import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";

const temporaryRoots = new Map<string, string>();

/** Isolated artifact root for solpi-visual crops and receipts. */
export function runtimeRoot(ctx: ExtensionContext): string {
  const sessionDir = ctx.sessionManager.getSessionDir();
  const sessionId = ctx.sessionManager.getSessionId();
  if (!/^[a-z0-9][a-z0-9._-]*$/iu.test(sessionId)) {
    throw new Error("solpi-visual requires a safe Pi session id");
  }
  if (sessionDir) return join(sessionDir, "solpi-visual", sessionId);
  let root = temporaryRoots.get(sessionId);
  if (!root) {
    root = mkdtempSync(join(tmpdir(), `solpi-visual-${sessionId}-`));
    temporaryRoots.set(sessionId, root);
  }
  return root;
}
