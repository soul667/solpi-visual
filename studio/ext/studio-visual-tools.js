// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
// Pi extension for the fused SoL-Studio + solpi-visual v2 profile (blender, web, mujoco, magnify).
import { createBridge } from "./bridge.mjs";

export default createBridge({ schemaFile: "schema/studio_visual_tools.json", profile: "visual" });
