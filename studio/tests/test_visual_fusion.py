#!/usr/bin/env python3
"""End-to-end MCP test for the fused `solstudio visual` profile (Blender + magnify-v2)."""
import asyncio
import json
import os
import shutil
import unittest
from PIL import Image, ImageDraw
from client import session


class VisualFusionMCPTest(unittest.TestCase):
    def test_visual_profile_blender_and_magnify(self):
        async def run():
            async with session("visual") as (client, ws):
                listed = await client.list_tools()
                names = sorted(t.name for t in listed.tools)
                self.assertEqual(names, ["blender", "magnify", "mujoco", "web"])

                ref_path = ws / "ref.png"
                im = Image.new("RGB", (320, 240), (30, 35, 45))
                ImageDraw.Draw(im).rectangle([80, 60, 240, 180], fill=(210, 120, 60))
                im.save(ref_path, "PNG")

                # 1. Test magnify directly on ref.png with normalized bbox + webp output
                res_mag = await client.call_tool(
                    "magnify",
                    {
                        "image": "ref.png",
                        "bbox": [0.25, 0.25, 0.75, 0.75],
                        "bboxMode": "normalized",
                        "scale": 2,
                        "format": "webp",
                    },
                )
                self.assertFalse(res_mag.isError, res_mag.content)
                imgs = [b for b in res_mag.content if b.type == "image"]
                self.assertEqual(len(imgs), 1)
                self.assertEqual(imgs[0].mimeType, "image/webp")

                # 2. If Blender is installed, test resident Blender -> last_blender_look.png -> magnify diff_heatmap
                if shutil.which(os.environ.get("STUDIO_BLENDER") or "blender"):
                    code = (
                        "import bpy\n"
                        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                        "bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))\n"
                        "bpy.ops.object.camera_add(location=(0, -6, 2), rotation=(1.25, 0, 0))\n"
                        "bpy.context.scene.camera = bpy.context.active_object\n"
                    )
                    res_bl = await client.call_tool(
                        "blender",
                        {"code": code, "look": {"times": [0], "size": [320, 240]}},
                    )
                    self.assertFalse(res_bl.isError, res_bl.content)
                    bl_imgs = [b for b in res_bl.content if b.type == "image"]
                    self.assertEqual(len(bl_imgs), 1)
                    last_look = ws / ".studio" / "last_blender_look.png"
                    self.assertTrue(last_look.is_file(), "expected .studio/last_blender_look.png to be saved")

                    res_diff = await client.call_tool(
                        "magnify",
                        {
                            "image": ".studio/last_blender_look.png",
                            "bbox": [0.1, 0.1, 0.9, 0.9],
                            "bboxMode": "normalized",
                            "reference": "ref.png",
                            "referenceBbox": [0.1, 0.1, 0.9, 0.9],
                            "compareMode": "diff_heatmap",
                            "format": "png",
                            "scale": 1,
                        },
                    )
                    self.assertFalse(res_diff.isError, res_diff.content)
                    diff_imgs = [b for b in res_diff.content if b.type == "image"]
                    self.assertEqual(len(diff_imgs), 2)
                    receipt = json.loads(res_diff.content[0].text)
                    self.assertIn("diff_heatmap", receipt["images"])
                    self.assertGreaterEqual(receipt["images"]["diff_heatmap"]["metrics"]["mae_norm"], 0)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
