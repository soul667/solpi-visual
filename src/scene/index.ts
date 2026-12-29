import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import type { ClassifierApi, ClassifierModel, ImageContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { SceneConfig } from "../config.ts";
import { runtimeRoot } from "../runtime-paths.ts";
import {
  AWAIT_RENDER_POLICY,
  LOCAL_EDIT_SCOPE,
  MAGNIFY_POLICY,
  STUDIO_BRIDGE_POLICY,
  VISUAL_PRESCREEN_POLICY,
} from "./policies.ts";

const execFileAsync = promisify(execFile);
const script = fileURLToPath(new URL("./magnify.py", import.meta.url));
const MAX_OUTPUT_BYTES = 3_750_000;

const coordinate = () => Type.Number({ minimum: 0 });
const bbox = () => Type.Tuple([coordinate(), coordinate(), coordinate(), coordinate()]);

const MagnifyReceiptImageSchema = Type.Object({
  output_path: Type.String(),
  source_sha256: Type.Optional(Type.String()),
  bbox: Type.Optional(Type.Array(Type.Integer())),
  actual_scale: Type.Optional(Type.Array(Type.Number())),
  output_size: Type.Array(Type.Integer()),
  coordinate_space: Type.Optional(Type.String()),
  mime_type: Type.String(),
  metrics: Type.Optional(
    Type.Object({
      mae_norm: Type.Number(),
      psnr_db: Type.Number(),
    }),
  ),
});

const MagnifyOutputSchema = Type.Object({
  artifact_id: Type.String(),
  receipt: Type.String(),
  cached: Type.Boolean(),
  compare_mode: Type.Union([
    Type.Literal("separate"),
    Type.Literal("side_by_side"),
    Type.Literal("diff_heatmap"),
  ]),
  images: Type.Record(Type.String(), MagnifyReceiptImageSchema),
});

const PrescreenOutputSchema = Type.Object({
  provider: Type.String(),
  model: Type.String(),
  pass: Type.Boolean(),
  pass_probability: Type.Number(),
  severity: Type.String(),
  severity_confidence: Type.Number(),
  alignment_score: Type.Number(),
  alignment_confidence: Type.Number(),
  images_checked: Type.Array(Type.String()),
});

type MagnifyReceipt = {
  artifact_id: string;
  receipt: string;
  cached: boolean;
  compare_mode: "separate" | "side_by_side" | "diff_heatmap";
  images: Record<
    string,
    {
      output_path: string;
      mime_type: string;
      output_size: number[];
      source_sha256?: string;
      bbox?: number[];
      actual_scale?: number[];
      coordinate_space?: string;
      metrics?: { mae_norm: number; psnr_db: number };
    }
  >;
};

export function scenePolicy(config: SceneConfig): string {
  return [
    config.localEditScope ? LOCAL_EDIT_SCOPE : "",
    config.magnify ? MAGNIFY_POLICY : "",
    config.awaitRender ? AWAIT_RENDER_POLICY : "",
    config.visualPrescreen ? VISUAL_PRESCREEN_POLICY : "",
    config.studio ? STUDIO_BRIDGE_POLICY : "",
  ]
    .filter(Boolean)
    .join("\n\n");
}

function guessMimeType(filePath: string): string {
  switch (extname(filePath).toLowerCase()) {
    case ".png":
      return "image/png";
    case ".jpg":
    case ".jpeg":
      return "image/jpeg";
    case ".webp":
      return "image/webp";
    default:
      throw new Error(`Unsupported image extension for ${filePath}; expected .png, .jpg, .jpeg, or .webp`);
  }
}

async function resolveImageClassifier(
  ctx: ExtensionContext,
  config: SceneConfig,
): Promise<ClassifierModel<ClassifierApi>> {
  if (config.visualPrescreenProvider && config.visualPrescreenModel) {
    const explicit = ctx.modelRegistry.findOfType(
      "classifier",
      config.visualPrescreenProvider,
      config.visualPrescreenModel,
    );
    if (!explicit) {
      throw new Error(
        `Configured classifier ${config.visualPrescreenProvider}/${config.visualPrescreenModel} not found in Pi model registry`,
      );
    }
    if (!explicit.input.includes("image")) {
      throw new Error(
        `Configured classifier ${explicit.provider}/${explicit.id} does not support image inputs`,
      );
    }
    return explicit;
  }

  const available = await ctx.modelRegistry.getAvailableOfType("classifier");
  const imageCapable = available.find((m) => m.input.includes("image"));
  if (!imageCapable) {
    throw new Error(
      "No image-capable classifier model is available. Configure a classifier in ~/.pi/agent/models.json (Pi 1.11+) or set visualPrescreenProvider/visualPrescreenModel in solpi-visual.json.",
    );
  }
  return imageCapable;
}

export interface SceneController {
  updateConfig(config: SceneConfig): void;
}

/**
 * Opt-in prompt guidance, deterministic magnify/compare tool, and Pi 1.11+ decision-model prescreen.
 * Never overrides the shell, never mutates mid-session system prompts, and never hides failures.
 */
export function createSceneController(pi: ExtensionAPI): SceneController {
  let activeConfig: SceneConfig | null = null;
  let hookRegistered = false;
  const registeredTools = new Set<string>();

  function ensurePromptHook(): void {
    if (hookRegistered) return;
    hookRegistered = true;
    pi.on("before_agent_start", (event) => {
      if (!activeConfig) return;
      const policy = scenePolicy(activeConfig);
      if (!policy) return;
      return {
        systemPrompt: `${event.systemPrompt}\n\n[SoL-Pi Visual]\n${policy}`,
      };
    });
  }

  function ensureMagnifyTool(): void {
    if (registeredTools.has("magnify")) return;
    registeredTools.add("magnify");

    pi.registerTool({
      name: "magnify",
      label: "Magnify / compare existing image",
      description:
        "Crop and interpolate an existing single-frame PNG/JPEG/WebP image without rendering or generating detail. " +
        "Supports pixel or normalized [0..1] bounding boxes, PNG/JPEG/WebP output, and paired reference inspection " +
        "(separate, side_by_side, or diff_heatmap with MAE/PSNR). Use only when the full image is insufficient.",
      parameters: Type.Object({
        image: Type.String({ description: "Source image path, relative to the working directory or absolute" }),
        bbox: bbox(),
        bboxMode: Type.Optional(
          Type.Union([Type.Literal("pixel"), Type.Literal("normalized")], {
            description: "Coordinate mode: 'pixel' (default) or 'normalized' in [0, 1]",
          }),
        ),
        scale: Type.Optional(Type.Number({ minimum: 1, maximum: 8, description: "Interpolation scale, default 2" })),
        interpolation: Type.Optional(
          Type.Union([
            Type.Literal("nearest"),
            Type.Literal("bilinear"),
            Type.Literal("bicubic"),
            Type.Literal("lanczos"),
          ]),
        ),
        maxSide: Type.Optional(
          Type.Integer({
            minimum: 1,
            maximum: 4096,
            description: "Maximum output edge in pixels; defaults to config defaultMaxSide (1024)",
          }),
        ),
        format: Type.Optional(
          Type.Union([Type.Literal("png"), Type.Literal("jpeg"), Type.Literal("webp")], {
            description: "Output encoding format; defaults to config defaultImageFormat ('png')",
          }),
        ),
        quality: Type.Optional(
          Type.Integer({ minimum: 1, maximum: 100, description: "JPEG/WebP quality (1-100), default 88" }),
        ),
        compareMode: Type.Optional(
          Type.Union([Type.Literal("separate"), Type.Literal("side_by_side"), Type.Literal("diff_heatmap")], {
            description:
              "Paired comparison layout when reference is supplied: 'separate' (default), 'side_by_side' (single combined image), or 'diff_heatmap' (side-by-side + absolute pixel diff heatmap + MAE/PSNR)",
          }),
        ),
        reference: Type.Optional(Type.String({ description: "Optional reference image path for paired inspection" })),
        referenceBbox: Type.Optional(bbox()),
      }),
      outputSchema: MagnifyOutputSchema,
      async execute(_id, params, signal, _onUpdate, ctx) {
        signal?.throwIfAborted();
        if (!activeConfig?.magnify) {
          throw new Error("magnify is disabled in the current session's solpi-visual.json");
        }
        if ((params.reference === undefined) !== (params.referenceBbox === undefined)) {
          throw new Error("reference and referenceBbox must be supplied together; framing may differ");
        }
        const compareMode = params.compareMode ?? "separate";
        if (compareMode !== "separate" && params.reference === undefined) {
          throw new Error(`compareMode '${compareMode}' requires both reference and referenceBbox`);
        }

        const outFormat = params.format ?? activeConfig.defaultImageFormat;
        const maxSide = params.maxSide ?? activeConfig.defaultMaxSide;
        const args = [
          script,
          "--image",
          resolve(ctx.cwd, params.image),
          "--bbox",
          ...params.bbox.map(String),
          "--bbox-mode",
          params.bboxMode ?? "pixel",
          "--scale",
          String(params.scale ?? 2),
          "--interpolation",
          params.interpolation ?? "bicubic",
          "--max-side",
          String(maxSide),
          "--format",
          outFormat,
          "--quality",
          String(params.quality ?? 88),
          "--compare-mode",
          compareMode,
          "--output-root",
          join(runtimeRoot(ctx), "magnify"),
        ];
        if (params.reference !== undefined && params.referenceBbox !== undefined) {
          args.push(
            "--reference",
            resolve(ctx.cwd, params.reference),
            "--reference-bbox",
            ...params.referenceBbox.map(String),
          );
        }

        // Argument-vector execution: filenames never become shell code. No provider call.
        const { stdout } = await execFileAsync("python3", args, {
          cwd: ctx.cwd,
          signal,
          timeout: 30_000,
          maxBuffer: 256 * 1024,
        });
        const receipt = JSON.parse(stdout) as MagnifyReceipt;
        const content: Array<{ type: "text"; text: string } | ImageContent> = [
          { type: "text", text: stdout.trim() },
        ];
        for (const [name, image] of Object.entries(receipt.images)) {
          signal?.throwIfAborted();
          const buf = await readFile(image.output_path);
          if (buf.length > MAX_OUTPUT_BYTES) {
            throw new Error(`Magnify output exceeds ${MAX_OUTPUT_BYTES} bytes; reduce bbox/scale or use jpeg/webp`);
          }
          const metricsNote = image.metrics
            ? ` (MAE=${image.metrics.mae_norm}, PSNR=${image.metrics.psnr_db}dB)`
            : "";
          content.push({
            type: "text",
            text: `${name}: deterministic crop/comparison from existing pixels${metricsNote}; see receipt for coordinates.`,
          });
          content.push({ type: "image", data: buf.toString("base64"), mimeType: image.mime_type });
        }
        return { content, details: receipt, structuredContent: receipt };
      },
    });
  }

  function ensurePrescreenTool(): void {
    if (registeredTools.has("visual_prescreen")) return;
    registeredTools.add("visual_prescreen");

    pi.registerTool({
      name: "visual_prescreen",
      label: "Low-cost visual prescreen (Pi classifier)",
      description:
        "Triage a rendered 3D frame (optionally alongside a reference image) using a low-cost Pi 1.11+ image decision/classifier model " +
        "(ctx.modelRegistry.classify) and record exact usage in the session ledger via pi.appendUsage().",
      parameters: Type.Object({
        render: Type.String({ description: "Path to rendered image (PNG/JPEG/WebP)" }),
        reference: Type.Optional(Type.String({ description: "Optional path to reference image for comparison" })),
        focus: Type.Optional(
          Type.String({ description: "Short description of what geometry, alignment, or appearance check to focus on" }),
        ),
      }),
      outputSchema: PrescreenOutputSchema,
      async execute(_id, params, signal, _onUpdate, ctx) {
        signal?.throwIfAborted();
        if (!activeConfig?.visualPrescreen) {
          throw new Error("visual_prescreen is disabled in the current session's solpi-visual.json");
        }
        const model = await resolveImageClassifier(ctx, activeConfig);
        const imagePaths = [resolve(ctx.cwd, params.render)];
        if (params.reference) imagePaths.push(resolve(ctx.cwd, params.reference));

        const images: ImageContent[] = [];
        for (const p of imagePaths) {
          signal?.throwIfAborted();
          const buf = await readFile(p);
          if (buf.length > MAX_OUTPUT_BYTES) {
            throw new Error(`Image ${p} exceeds ${MAX_OUTPUT_BYTES} bytes; use magnify or resize first`);
          }
          images.push({ type: "image", data: buf.toString("base64"), mimeType: guessMimeType(p) });
        }

        const result = await ctx.modelRegistry.classify(
          model,
          {
            state: {
              task: "3D scene reconstruction visual prescreen",
              render_image: params.render,
              ...(params.reference ? { reference_image: params.reference } : {}),
              ...(params.focus ? { focus: params.focus } : {}),
              image_order: params.reference ? ["render", "reference"] : ["render"],
            },
            images,
            questions: {
              coarse_pass: {
                type: "bool",
                instructions:
                  "Does the rendered 3D scene pass coarse visual inspection without missing major objects, severe misalignment, or broken lighting?",
                criteria: {
                  true: "Main objects, layout, framing, and lighting look broadly consistent with the target/reference.",
                  false: "Obvious defect present: missing object, major pose/scale mismatch, clipping, or broken render.",
                },
              },
              defect_severity: {
                type: "choice",
                instructions: "Classify the severity of visual discrepancy in the rendered image.",
                criteria: {
                  none: "No meaningful discrepancy visible at full-frame resolution.",
                  minor: "Small local detail, texture, or slight offset that may warrant a targeted magnify check.",
                  major: "Clear pose, scale, occlusion, lighting, or missing-object defect requiring immediate edit.",
                  broken: "Blank, corrupted, severely clipped, or completely misaligned render.",
                },
              },
              alignment_quality: {
                type: "score",
                instructions: "Rate overall geometric and visual alignment from 1 (broken) to 5 (closely matched).",
                criteria: [
                  "1: Completely wrong layout or broken render",
                  "2: Major objects missing or strongly misaligned",
                  "3: Coarse layout matches but noticeable pose/scale/material errors remain",
                  "4: Good alignment with only minor local discrepancies",
                  "5: Closely matched geometry, framing, and appearance",
                ],
              },
            },
          },
          { signal },
        );

        if (result.usage) {
          pi.appendUsage({
            kind: "solpi-visual:prescreen",
            provider: String(result.provider),
            model: result.model,
            usage: result.usage,
            note: params.focus ? `prescreen:${params.focus.slice(0, 64)}` : "prescreen",
          });
        }

        if (result.stopReason !== "stop") {
          throw new Error(`visual_prescreen classifier failed (${result.stopReason}): ${result.errorMessage ?? "unknown error"}`);
        }

        const coarse = result.answers.coarse_pass;
        const severity = result.answers.defect_severity;
        const alignment = result.answers.alignment_quality;
        if (coarse?.type !== "bool" || severity?.type !== "choice" || alignment?.type !== "score") {
          throw new Error("visual_prescreen received unexpected classifier answer schema");
        }

        const summary = {
          provider: String(result.provider),
          model: result.model,
          pass: coarse.probability >= 0.5,
          pass_probability: Number(coarse.probability.toFixed(4)),
          severity: severity.choice,
          severity_confidence: Number(severity.confidence.toFixed(4)),
          alignment_score: alignment.score,
          alignment_confidence: Number(alignment.confidence.toFixed(4)),
          images_checked: imagePaths,
        };

        return {
          content: [{ type: "text", text: JSON.stringify(summary, null, 2) }],
          details: summary,
          structuredContent: summary,
        };
      },
    });
  }

  return {
    updateConfig(config: SceneConfig): void {
      activeConfig = config;
      ensurePromptHook();
      if (config.magnify) ensureMagnifyTool();
      if (config.visualPrescreen) ensurePrescreenTool();
    },
  };
}
