/** Visual editing, crop inspection, render-wait, and decision-model guidance. */

export const LOCAL_EDIT_SCOPE =
  "Local edit scope strategy:\n" +
  "After your first full-scene observation, focus each editing pass on one highest-impact concrete visual discrepancy or one coupled cause. " +
  "In the progress message you would already write before an edit, briefly name the target and the existing objects or parameters you intend to change or add. " +
  "Prefer a targeted edit to the existing implementation over redesigning unrelated components. " +
  "Preserve already supported components unless new evidence identifies a concrete defect or dependency; if an edit must expand, state that evidence briefly in the same normal workflow and proceed. " +
  "Add missing required objects when needed; preserving supported components must not block completing the original task. " +
  "Camera corrections are allowed when supported by the reference and must not be blocked merely to keep edits local. " +
  "This strategy does not change stopping conditions, required objects, views, validation, acceptance criteria or the original task. " +
  "Do not add a model turn, render, image read, checkpoint or bookkeeping file solely to follow this strategy.";

export const MAGNIFY_POLICY =
  "Local visual evidence before uncertain local edits:\n" +
  "If a discrepancy is confined to a small region and the existing full-frame view does not let you reliably choose the needed correction, " +
  "use the provided deterministic magnify tool to crop that region from an existing image, then inspect that crop before making the local edit. " +
  "If useful, inspect the corresponding reference region too, selecting the corresponding region independently in each image (or using compareMode='side_by_side' / 'diff_heatmap' for paired inspection) while retaining original-image coordinates and whole-scene context. " +
  "Necessary reads of these crops are allowed; reuse existing rendered images and do not render a new full image merely to create a crop. " +
  "A crop can clarify existing pixels but cannot reveal hidden geometry or create new detail. " +
  "Do not repeatedly magnify an unchanged region, and do not use magnification when the original view already makes the issue clear. " +
  "Local improvement must preserve the full scene and the original final evaluation views. Actual crop use is optional when no such ambiguity occurs; it must not be claimed if no crop was consumed.";

export const AWAIT_RENDER_POLICY =
  "When launching a render/build command and you have no independent work to perform meanwhile, keep it in the foreground and await its final tool result. " +
  "Use the existing tool's supported timeout options to allow enough time for the operation; omit an optional timeout only when the documented tool semantics support waiting without that limit. " +
  "Do not detach the command solely to spend subsequent model turns polling its status. " +
  "If genuinely independent work is available, the remaining allocation lease is insufficient, or supported foreground waiting cannot safely cover the operation, use the normal asynchronous or recovery workflow. " +
  "Preserve error handling, required observations, final validation and the original task stopping conditions. " +
  "Do not add a model turn, render, image read or bookkeeping file solely to comply with this scheduling strategy.";

export const VISUAL_PRESCREEN_POLICY =
  "Low-cost visual prescreening:\n" +
  "When checking routine intermediate renders or multi-view batches for coarse pass/fail defects (missing geometry, major alignment shift, severe lighting/clipping failure), " +
  "you may call visual_prescreen first to triage with a low-cost image decision model before pulling full high-resolution renders into the main context. " +
  "Always inspect the actual render or magnify crop yourself before declaring final visual sign-off or diagnosing subtle geometry errors.";

export const STUDIO_BRIDGE_POLICY =
  "SoL-Studio resident engines (Blender, Three.js / WebGL, MuJoCo) & fused visual_audit:\n" +
  "Resident engine tools (`blender`, `visual_audit`, `three`, `web`, `mujoco`, or linked `chain_start`/`look` workflows) keep scene state loaded between calls and return previews in the same tool call. " +
  "With the visual profile, measure calibrated depth or world PLY using `probe_pixel` before modeling. For one mesh with 2+ calibrated instance masks, preview pinned `autofit` and check held-out views before adopting changes. " +
  "Use `visual_audit` for calibrated multi-view edits with one fixed global exposure. Review cyan reference and amber render edges, saturation warnings and object hits. Confirm single-view shifts independently. Recheck a hotspot with its t and bbox_norm as roi_norm, then check full views. On STALL_SWITCH_HOTSPOT switch regions or reconsider structure. " +
  "Use `magnify` (`compareMode='side_by_side'` or `'diff_heatmap'`) when inspecting specific fine details (e.g. reference signage/text or an exact sub-region not covered by auto-hotspots).";
