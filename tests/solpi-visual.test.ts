import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_CONFIG, loadSceneConfigWithSource, parseSceneConfig } from "../src/config.ts";
import { createSceneController, scenePolicy } from "../src/scene/index.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function createTestImages(dir: string): { renderPath: string; refPath: string; webpPath: string } {
  const renderPath = join(dir, "render.png");
  const refPath = join(dir, "ref.jpg");
  const webpPath = join(dir, "sample.webp");
  execFileSync(
    "python3",
    [
      "-c",
      `
from PIL import Image, ImageDraw
im1 = Image.new("RGB", (200, 100), (20, 40, 60))
ImageDraw.Draw(im1).rectangle([40, 20, 120, 80], fill=(220, 80, 40))
im1.save(${JSON.stringify(renderPath)}, "PNG")
im2 = Image.new("RGB", (200, 100), (20, 40, 60))
ImageDraw.Draw(im2).rectangle([50, 20, 130, 80], fill=(220, 100, 40))
im2.save(${JSON.stringify(refPath)}, "JPEG", quality=95)
im1.save(${JSON.stringify(webpPath)}, "WEBP", quality=90)
`,
    ],
    { stdio: "pipe" },
  );
  return { renderPath, refPath, webpPath };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    rmSync(dir, { recursive: true, force: true });
  }
});

describe("solpi-visual config", () => {
  it("accepts v1 and v2 configs and rejects unknown keys", () => {
    const v1 = parseSceneConfig({ version: 1, localEditScope: true, magnify: true, awaitRender: true }, "v1.json");
    expect(v1.version).toBe(1);
    expect(v1.magnify).toBe(true);
    expect(v1.visualPrescreen).toBe(false);
    expect(v1.defaultImageFormat).toBe("png");

    const v2 = parseSceneConfig(
      {
        version: 2,
        magnify: true,
        studio: true,
        studioProfile: "visual",
        visualPrescreen: true,
        visualPrescreenProvider: "cloudflare-workers-ai",
        visualPrescreenModel: "@cf/cloudflare/clef-2",
        defaultImageFormat: "webp",
        defaultMaxSide: 768,
      },
      "v2.json",
    );
    expect(v2.studio).toBe(true);
    expect(v2.studioProfile).toBe("visual");
    expect(v2.visualPrescreen).toBe(true);
    expect(v2.defaultImageFormat).toBe("webp");
    expect(v2.defaultMaxSide).toBe(768);

    expect(() => parseSceneConfig({ version: 2, studioProfile: "invalid" }, "bad.json")).toThrow(/studioProfile/);
    expect(() => parseSceneConfig({ version: 2, unknownKey: true }, "bad.json")).toThrow(/unknown key/);
    expect(() => parseSceneConfig({ version: 3 }, "bad.json")).toThrow(/version must be 1 or 2/);
  });

  it("prefers trusted project config over global agentDir config", () => {
    const cwd = makeTempDir("solpi-cwd-");
    const agentDir = makeTempDir("solpi-agent-");
    mkdirSync(join(cwd, ".pi"), { recursive: true });
    writeFileSync(join(agentDir, "solpi-visual.json"), JSON.stringify({ version: 2, magnify: true }));
    writeFileSync(
      join(cwd, ".pi", "solpi-visual.json"),
      JSON.stringify({ version: 2, localEditScope: true, magnify: false }),
    );

    const trusted = loadSceneConfigWithSource(cwd, true, agentDir);
    expect(trusted.config.localEditScope).toBe(true);
    expect(trusted.config.magnify).toBe(false);

    const untrusted = loadSceneConfigWithSource(cwd, false, agentDir);
    expect(untrusted.config.magnify).toBe(true);
    expect(untrusted.config.localEditScope).toBe(false);
  });
});

describe("magnify.py v2", () => {
  const magnifyScript = fileURLToPath(new URL("../src/scene/magnify.py", import.meta.url));

  it("supports normalized bbox, webp input, side_by_side, diff_heatmap, and deterministic caching", () => {
    const dir = makeTempDir("solpi-mag-");
    const outRoot = join(dir, "out");
    const { renderPath, refPath, webpPath } = createTestImages(dir);

    // 1. WebP input + normalized bbox + JPEG output
    const raw1 = execFileSync(
      "python3",
      [
        magnifyScript,
        "--image",
        webpPath,
        "--bbox",
        "0.2",
        "0.2",
        "0.6",
        "0.8",
        "--bbox-mode",
        "normalized",
        "--scale",
        "2",
        "--format",
        "jpeg",
        "--output-root",
        outRoot,
      ],
      { encoding: "utf8" },
    );
    const res1 = JSON.parse(raw1);
    expect(res1.cached).toBe(false);
    expect(res1.images.crop.bbox).toEqual([40, 20, 120, 80]);
    expect(res1.images.crop.output_size).toEqual([160, 120]);
    expect(res1.images.crop.mime_type).toBe("image/jpeg");

    // 2. Identical call hits deterministic cache
    const raw2 = execFileSync(
      "python3",
      [
        magnifyScript,
        "--image",
        webpPath,
        "--bbox",
        "0.2",
        "0.2",
        "0.6",
        "0.8",
        "--bbox-mode",
        "normalized",
        "--scale",
        "2",
        "--format",
        "jpeg",
        "--output-root",
        outRoot,
      ],
      { encoding: "utf8" },
    );
    expect(JSON.parse(raw2).cached).toBe(true);

    // 3. diff_heatmap produces side_by_side + diff_heatmap with MAE/PSNR
    const raw3 = execFileSync(
      "python3",
      [
        magnifyScript,
        "--image",
        renderPath,
        "--bbox",
        "30",
        "10",
        "140",
        "90",
        "--reference",
        refPath,
        "--reference-bbox",
        "30",
        "10",
        "140",
        "90",
        "--compare-mode",
        "diff_heatmap",
        "--format",
        "webp",
        "--output-root",
        outRoot,
      ],
      { encoding: "utf8" },
    );
    const res3 = JSON.parse(raw3);
    expect(res3.compare_mode).toBe("diff_heatmap");
    expect(res3.images.side_by_side.mime_type).toBe("image/webp");
    expect(res3.images.diff_heatmap.metrics.mae_norm).toBeGreaterThan(0);
    expect(res3.images.diff_heatmap.metrics.psnr_db).toBeGreaterThan(0);
  });
});

describe("controller & visual_prescreen (Pi 1.12 API)", () => {
  it("registers policy, magnify, and visual_prescreen and rolls usage into pi.appendUsage", async () => {
    const dir = makeTempDir("solpi-ctrl-");
    const { renderPath, refPath } = createTestImages(dir);

    const hooks = new Map<string, (...args: any[]) => any>();
    const tools = new Map<string, any>();
    const appendUsage = vi.fn();
    const fakePi = {
      on: (event: string, fn: (...args: any[]) => any) => hooks.set(event, fn),
      registerTool: (def: any) => tools.set(def.name, def),
      appendUsage,
    };

    const controller = createSceneController(fakePi as any);
    controller.updateConfig({
      ...DEFAULT_CONFIG,
      localEditScope: true,
      magnify: true,
      awaitRender: true,
      visualPrescreen: true,
    });

    expect(tools.has("magnify")).toBe(true);
    expect(tools.has("visual_prescreen")).toBe(true);
    expect(scenePolicy({ ...DEFAULT_CONFIG, localEditScope: true, visualPrescreen: true })).toContain(
      "Low-cost visual prescreening",
    );

    const beforeAgent = hooks.get("before_agent_start")!;
    const injected = beforeAgent({ systemPrompt: "BASE" });
    expect(injected.systemPrompt).toContain("[SoL-Pi Visual]");

    const classify = vi.fn().mockResolvedValue({
      api: "cloudflare-workers-ai-system-one",
      provider: "cloudflare-workers-ai",
      model: "@cf/cloudflare/clef-2",
      stopReason: "stop",
      usage: { input: 320, output: 12, cacheRead: 0, cacheWrite: 0, totalTokens: 332, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0.0005 } },
      answers: {
        coarse_pass: { type: "bool", probability: 0.87 },
        defect_severity: { type: "choice", choice: "minor", probabilities: { minor: 0.8 }, confidence: 0.8 },
        alignment_quality: { type: "score", score: 4, confidence: 0.9 },
      },
    });

    const prescreenTool = tools.get("visual_prescreen");
    const res = await prescreenTool.execute(
      "call-1",
      { render: renderPath, reference: refPath, focus: "table edge" },
      undefined,
      undefined,
      {
        cwd: dir,
        modelRegistry: {
          getAvailableOfType: vi.fn().mockResolvedValue([
            {
              type: "classifier",
              provider: "cloudflare-workers-ai",
              id: "@cf/cloudflare/clef-2",
              input: ["text", "image"],
            },
          ]),
          classify,
        },
      },
    );

    expect(classify).toHaveBeenCalledTimes(1);
    expect(appendUsage).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: "solpi-visual:prescreen",
        provider: "cloudflare-workers-ai",
        model: "@cf/cloudflare/clef-2",
      }),
    );
    expect(res.structuredContent.pass).toBe(true);
    expect(res.structuredContent.severity).toBe("minor");
    expect(res.structuredContent.alignment_score).toBe(4);
  });
});
