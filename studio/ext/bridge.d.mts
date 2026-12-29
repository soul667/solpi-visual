import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export interface BridgeOptions {
  schemaFile: string;
  command?: string;
  workflow?: boolean;
  profile?: string;
  excludeTools?: string[];
}

export function createBridge(options: BridgeOptions): (pi: ExtensionAPI) => void;
