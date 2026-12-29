#!/usr/bin/env python3
"""End-to-end MCP test for the fused `solstudio visual` profile (Blender + Three.js + magnify-v2)."""
import asyncio
import json
import os
import shutil
import unittest
from PIL import Image, ImageDraw
from client import session


THREE_TEST_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><style>html,body,canvas{margin:0;width:100%;height:100%;overflow:hidden;}</style>
<script type="importmap">{"imports":{"three":"/_studio/three/build/three.module.js"}}</script>
</head><body><canvas id="c"></canvas><script type="module">
import * as THREE from 'three';
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setSize(320, 240, false);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1e232d);
const cam = new THREE.PerspectiveCamera(45, 320 / 240, 0.1, 100);
cam.position.set(0, 1.5, 4); cam.lookAt(0, 0, 0);
scene.add(new THREE.DirectionalLight(0xffffff, 2.0));
scene.add(new THREE.AmbientLight(0xffffff, 0.4));
const cube = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.4, 1.4), new THREE.MeshStandardMaterial({ color: 0xd2783c }));
scene.add(cube);
window.renderAt = (t = 0) => { cube.rotation.y = Number(t) * Math.PI; renderer.render(scene, cam); };
window.renderAt(0);
window.__THREE_READY = true;
</script></body></html>
"""


class VisualFusionMCPTest(unittest.TestCase):
    def test_visual_profile_blender_three_and_magnify(self):
        async def run():
            async with session("visual") as (client, ws):
                listed = await client.list_tools()
                names = sorted(t.name for t in listed.tools)
                self.assertEqual(names, ["autofit", "blender", "magnify", "mujoco", "probe_pixel", "three", "visual_audit", "web"])

                ref_path = ws / "ref.png"
                im = Image.new("RGB", (320, 240), (30, 35, 45))
                ImageDraw.Draw(im).rectangle([80, 60, 240, 180], fill=(210, 120, 60))
                im.save(ref_path, "PNG")

                # 1. Test offline Three.js HTML rendering via `three` (using /_studio/three/) -> last_three_look.png -> magnify
                (ws / "three_scene.html").write_text(THREE_TEST_HTML, encoding="utf-8")
                res_three_html = await client.call_tool(
                    "three",
                    {
                        "html": "three_scene.html",
                        "size": [320, 240],
                        "wait_for": "window.__THREE_READY === true",
                        "look": {"times": [0, 0.25]},
                    },
                )
                self.assertFalse(res_three_html.isError, res_three_html.content)
                self.assertEqual(len([b for b in res_three_html.content if b.type == "image"]), 1)
                last_three = ws / ".studio" / "last_three_look.png"
                self.assertTrue(last_three.is_file(), "expected .studio/last_three_look.png after three html look")

                res_three_diff = await client.call_tool(
                    "magnify",
                    {
                        "image": ".studio/last_three_look.png",
                        "bbox": [0.05, 0.1, 0.45, 0.9],
                        "bboxMode": "normalized",
                        "reference": "ref.png",
                        "referenceBbox": [0.1, 0.1, 0.9, 0.9],
                        "compareMode": "diff_heatmap",
                        "format": "webp",
                        "scale": 1,
                    },
                )
                self.assertFalse(res_three_diff.isError, res_three_diff.content)
                self.assertEqual(len([b for b in res_three_diff.content if b.type == "image"]), 2)
                three_receipt = json.loads(res_three_diff.content[0].text)
                self.assertIn("diff_heatmap", three_receipt["images"])

                # 2. If Blender is installed: Blender -> export .glb -> `three(glb=...)` orbit preview + `magnify`
                if shutil.which(os.environ.get("STUDIO_BLENDER") or "blender"):
                    code = (
                        "import bpy\n"
                        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                        "bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))\n"
                        "bpy.ops.object.camera_add(location=(0, -6, 2), rotation=(1.25, 0, 0))\n"
                        "bpy.context.scene.camera = bpy.context.active_object\n"
                        "bpy.ops.export_scene.gltf(filepath='outputs/cube.glb', export_format='GLB')\n"
                    )
                    res_bl = await client.call_tool(
                        "blender",
                        {"code": code, "look": {"times": [0], "size": [320, 240]}},
                    )
                    self.assertFalse(res_bl.isError, res_bl.content)
                    self.assertTrue((ws / ".studio" / "last_blender_look.png").is_file())
                    self.assertTrue((ws / "outputs" / "cube.glb").is_file())

                    # Instant Three.js GLB multi-angle orbit preview
                    res_glb = await client.call_tool(
                        "three",
                        {"glb": "outputs/cube.glb", "orbitAngles": [0.0, 0.5], "size": [320, 240]},
                    )
                    self.assertFalse(res_glb.isError, res_glb.content)
                    self.assertEqual(len([b for b in res_glb.content if b.type == "image"]), 1)

                # 3. Test fused `visual_audit` (mode='existing': 2 views + exact hotspot localization + overview + 2 heatmaps)
                (ws / "inputs" / "images").mkdir(parents=True, exist_ok=True)
                (ws / "outputs" / "renders").mkdir(parents=True, exist_ok=True)
                for idx, box_xy in [(0, (20, 20, 120, 100)), (3, (180, 130, 300, 220))]:
                    ref_im = Image.new("RGB", (320, 240), (90, 100, 110))
                    pred_im = Image.new("RGB", (320, 240), (90, 100, 110))
                    ImageDraw.Draw(ref_im).rectangle(box_xy, fill=(230, 60, 40))
                    ref_im.save(ws / "inputs" / "images" / f"ref_{idx:02d}.jpg", "JPEG", quality=95)
                    pred_im.save(ws / "outputs" / "renders" / f"view_{idx:02d}.png", "PNG")
                cam_doc = {
                    "width": 320,
                    "height": 240,
                    "eval_views": [0, 3],
                    "frames": [
                        {"t": 0, "orig_name": "REF00", "image": "inputs/images/ref_00.jpg",
                         "position": [0, -6, 2], "quaternion_wxyz": [0.81, 0.58, 0.0, 0.0], "fov_y_deg": 45.0},
                        {"t": 3, "orig_name": "REF03", "image": "inputs/images/ref_03.jpg",
                         "position": [2, -6, 2], "quaternion_wxyz": [0.81, 0.58, 0.0, 0.0], "fov_y_deg": 45.0},
                    ],
                }
                (ws / "inputs" / "camera_path.json").write_text(json.dumps(cam_doc), encoding="utf-8")
                res_va = await client.call_tool(
                    "visual_audit",
                    {
                        "camera_path": "inputs/camera_path.json",
                        "mode": "existing",
                        "renders_dir": "outputs/renders",
                        "top_hotspots": 2,
                        "format": "jpeg",
                    },
                )
                self.assertFalse(res_va.isError, res_va.content)
                va_payload = json.loads(res_va.content[0].text)
                self.assertEqual(va_payload["n_views"], 2)
                self.assertEqual(len(va_payload["top_hotspots"]), 2)
                # 1 overview image + 2 hotspot diff_heatmap cards = 3 images in ONE tool call
                self.assertEqual(len([b for b in res_va.content if b.type == "image"]), 3)
                self.assertTrue((ws / ".studio" / "last_visual_audit.jpg").is_file())

                # 4. If Blender is installed: test fused `visual_audit` (mode='blender' + animated exposure warning check)
                if shutil.which(os.environ.get("STUDIO_BLENDER") or "blender"):
                    anim_code = (
                        "import bpy\n"
                        "S = bpy.context.scene\n"
                        "S.view_settings.exposure = -0.5\n"
                        "S.view_settings.keyframe_insert(data_path='exposure', frame=1)\n"
                        "S.view_settings.exposure = 0.5\n"
                        "S.view_settings.keyframe_insert(data_path='exposure', frame=25)\n"
                    )
                    res_va_bl = await client.call_tool(
                        "visual_audit",
                        {
                            "camera_path": "inputs/camera_path.json",
                            "mode": "blender",
                            "code": anim_code,
                            "engine": "workbench",
                            "size": [320, 240],
                            "top_hotspots": 1,
                            "save_renders_dir": "outputs/va_renders",
                        },
                    )
                    self.assertFalse(res_va_bl.isError, res_va_bl.content)
                    va_bl_payload = json.loads(res_va_bl.content[0].text)
                    self.assertEqual(va_bl_payload["n_views"], 2)
                    self.assertTrue(va_bl_payload["exposure_audit"]["exposure_animated"])
                    self.assertEqual(va_bl_payload["exposure_audit"]["status"], "ANIMATED_WARNING")
                    self.assertTrue((ws / "outputs" / "va_renders" / "view_00.png").is_file())
                    self.assertTrue((ws / "outputs" / "va_renders" / "view_03.png").is_file())
                    self.assertEqual(len([b for b in res_va_bl.content if b.type == "image"]), 2)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
