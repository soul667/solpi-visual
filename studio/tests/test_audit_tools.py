"""Deterministic CPU checks and real resident Blender MCP regression tests."""

import io
import json
import os
import shutil
import sys
import unittest

import numpy as np
from client import ROOT, session, text
from PIL import Image, JpegImagePlugin

sys.path.insert(0, str(ROOT / "server"))
import audit_mesh as geom
import measurement as metric
import visual_audit as audit


def frame(t, x):
    return dict(t=t, position=[x, 0, 3], quaternion_wxyz=[1, 0, 0, 0], image="ref.png")


CP = dict(width=160, height=120, fx=170, frames=[frame(0, 0), frame(1, 0.85), frame(2, -0.85)])
BUILD = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0,0,.5))
ob = bpy.context.object
ob.name = 'Crate'
ob.data.materials.append(bpy.data.materials.new('Wood'))
bpy.ops.mesh.primitive_plane_add(size=12,location=(0,0,-.1))
bpy.context.object.name='Floor'
dark=bpy.data.materials.new('Dark')
dark.diffuse_color=(.002,.002,.002,1)
bpy.context.object.data.materials.append(dark)
s=bpy.context.scene
s.render.use_border=s.render.use_crop_to_border=True
s.render.border_min_x=.2
s.render.border_max_y=.6
s.render.resolution_x=411
s.cycles.samples=33
s.cycles.diffuse_bounces=4
s.view_settings.exposure=.25
"""


def views(ws, tx=0.06, ty=0, yaw=0, sx=1, sy=1, sz=1, conflict=False):
    # Independent analytic ray/box intersections. The target is translated 6 cm along X.
    observations = []
    for f in CP["frames"]:
        t, eye = f["t"], f["position"][0]
        y, x = np.indices((120, 160))
        dx, dy = (x + 0.5 - 80) / 170, (60 - y - 0.5) / 170
        ang = np.radians(yaw)
        cs, sn = np.cos(ang), np.sin(ang)
        x0, y0 = eye - (-tx if conflict and t == 2 else tx), -ty
        x0, y0 = cs * x0 + sn * y0, -sn * x0 + cs * y0
        dx, dy = cs * dx + sn * dy, -sn * dx + cs * dy
        a, b = (-sx / 2 - x0) / dx, (sx / 2 - x0) / dx
        c, d = (-sy / 2 - y0) / dy, (sy / 2 - y0) / dy
        near = np.maximum(3 - sz, np.maximum(np.minimum(a, b), np.minimum(c, d)))
        far = np.minimum(3, np.minimum(np.maximum(a, b), np.maximum(c, d)))
        mask = near <= far
        Image.fromarray(mask).save(ws / f"mask{t}.png")
        np.save(ws / f"z{t}.npy", np.where(mask, near, 0).astype("f"))
        observations.append(dict(t=t, mask=f"mask{t}.png", depth=f"z{t}.npy", holdout=t == 2))
    return observations


class AuditChecks(unittest.TestCase):
    def test_exact_and_tied(self):
        a = np.zeros((14, 20, 3))
        b = a.copy()
        b[3:7, 4:8] = b[9:13, 13:17] = 160
        self.assertEqual(
            [v["bbox_px"] for v in audit.worst_boxes(a, b, (4, 4), 2)], [[4, 3, 8, 7], [13, 9, 17, 13]]
        )
        b = np.random.default_rng(1).integers(0, 256, a.shape)
        brute = np.array([[b[y : y + 5, x : x + 6].sum() for x in range(15)] for y in range(10)])
        y, x = np.unravel_index(brute.argmax(), brute.shape)
        self.assertEqual(audit.worst_boxes(a, b, (6, 5), 1)[0]["bbox_px"], [x, y, x + 6, y + 5])

    def test_color_jpeg_and_edges(self):
        a = np.zeros((32, 48, 3), np.uint8)
        a[:, 3:17, :] = 255
        b = np.roll(a, 8, axis=1)
        im = audit.edge_overlay(Image.fromarray(a), Image.fromarray(b))
        self.assertIn((0, 229, 255), set(im.get_flattened_data()))
        self.assertIn((255, 145, 0), set(im.get_flattened_data()))
        encoded = audit.encode_pil(im)[0]
        self.assertEqual(JpegImagePlugin.get_sampling(Image.open(io.BytesIO(encoded))), 0)
        self.assertEqual(
            audit.compute_view_metrics(
                Image.new("RGB", (20, 20), "white"), Image.new("RGB", (20, 20), "red")
            )["warnings"],
            ["OVERSATURATED"],
        )

    def test_projection_roundtrip_and_depth(self):
        f = dict(t=3, position=[0.1, 1, 3], quaternion_wxyz=[0.81, 0.58, 0, 0], cx=74, cy=59, fy=150)
        cam = metric.camera(CP, f)
        self.assertTrue(np.allclose(cam.project(cam.world(12, 37, 2)), [12, 37, 2]))
        c = metric.camera(CP, CP["frames"][0])
        mesh = np.array(
            [[[-0.5, -0.5, 0], [0.5, -0.5, 0], [0, 0.5, 0]], [[-0.5, -0.5, 1], [0.5, -0.5, 1], [0, 0.5, 1]]]
        )
        z, ids = geom.raster(c, mesh)
        self.assertAlmostEqual(z[60, 80], 2, places=5)
        self.assertEqual(ids[60, 80], 1)
        self.assertTrue(np.isinf(z[0, 0]))

    def test_vertical_plane_and_empty_hits(self):
        u, v = np.meshgrid(np.arange(10), np.arange(10))
        wall = np.stack((u, v, u * 0 + 2.0), axis=2).reshape(-1, 3)[:, [0, 2, 1]]
        self.assertIsNone(metric.plane(wall, 0.005)["height_z_m"])
        cam = metric.camera(CP, CP["frames"][0])
        z, ids = geom.raster(cam, np.zeros((0, 3, 3)))
        self.assertTrue(np.isinf(z).all())
        self.assertTrue((ids == -1).all())

    def test_progress_reset(self):
        a = dict(t=0, bbox_px=[0, 0, 32, 32], cell_mae=0.4)
        p = audit.progress(audit.progress(None, a), a)
        self.assertIsNone(p["hint"])
        self.assertIsNone(audit.progress(p, {**a, "cell_mae": 0.3})["hint"])
        self.assertIsNone(audit.progress(p, {**a, "t": 1})["hint"])
        self.assertIsNone(audit.progress(p, {**a, "bbox_px": [32, 32, 64, 64]})["hint"])
        self.assertEqual(audit.progress(p, a)["hint"], "STALL_SWITCH_HOTSPOT")


class Tools(unittest.IsolatedAsyncioTestCase):
    async def call(self, c, name, **args):
        r = await c.call_tool(name, dict(camera_path="cam.json", **args))
        self.assertFalse(r.isError, text(r))
        return json.loads(r.content[0].text)

    async def test_existing_and_probes(self):
        async with session("visual") as (c, ws):
            (ws / "cam.json").write_text(json.dumps(CP))
            Image.new("RGB", (160, 120), "gray").save(ws / "ref.png")
            a = np.full((120, 160, 3), 128, dtype="u1")
            a[54:70, 65:81] = [200, 0, 0]
            Image.fromarray(a).save(ws / "pred.png")
            args = dict(
                times=[0],
                roi_norm=[0.2, 0.2, 0.8, 0.8],
                mode="existing",
                window_px=16,
                render_paths={"0": "pred.png"},
                top_hotspots=1,
            )
            for n in range(3):
                r = await self.call(c, "visual_audit", **args)
                self.assertEqual(r["top_hotspots"][0]["bbox_px"], [65, 54, 81, 70])
                self.assertEqual(r["progress"]["no_gain_rounds"], n)
                self.assertEqual(r["scope"], "roi")
                self.assertIn("OVERSATURATED", r["top_hotspots"][0]["warnings"])
            self.assertEqual(r["progress"]["hint"], "STALL_SWITCH_HOTSPOT")
            r = await self.call(c, "visual_audit", **args, reset_stall=True)
            self.assertEqual(r["progress"]["no_gain_rounds"], 0)
            z = np.full((120, 160), 2000, np.uint16)
            z[60, 80] = 0
            Image.fromarray(z).save(ws / "depth.png")
            r = await self.call(c, "probe_pixel", depth="depth.png", t=0, pixel=[80, 60])
            self.assertEqual(r["offset_px"], 1)
            self.assertAlmostEqual(r["world_xyz_m"][2], 1, places=5)
            self.assertAlmostEqual(r["plane"]["height_z_m"], 1, places=5)
            pts = [f"{x / 100} {y / 100} 1" for x in range(-20, 21) for y in range(-20, 21)]
            pts.append("0 0 0")
            (ws / "cloud.ply").write_text(
                f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n" + "\n".join(pts) + "\n"
            )
            r = await self.call(
                c, "probe_pixel", point_cloud="cloud.ply", t=0, bbox_norm=[0.35, 0.35, 0.65, 0.65]
            )
            self.assertAlmostEqual(r["plane"]["height_z_m"], 1, places=5)
            self.assertEqual(r["source_type"], "world_ply")
            for invalid in (
                dict(pixel=[-1, 0], depth="depth.png"),
                dict(pixel=[0, 0], depth="../outside.npy"),
                dict(pixel=[0, 0], point_cloud="cloud.ply", radius_px=0),
            ):
                r = await c.call_tool("probe_pixel", dict(camera_path="cam.json", t=0, **invalid))
                self.assertTrue(r.isError)
            for invalid in (dict(roi_norm=[0, 1, 1, 0]), dict(roi_norm=[0, 0, 1, 1], engine="workbench")):
                r = await c.call_tool("visual_audit", dict(camera_path="cam.json", **invalid))
                self.assertTrue(r.isError)

    @unittest.skipUnless(shutil.which(os.getenv("STUDIO_BLENDER", "blender")), "requires Blender")
    async def test_blender(self):
        async with session("visual") as (c, ws):
            (ws / "cam.json").write_text(json.dumps(CP))
            ref = np.zeros((120, 160, 3), np.uint8)
            ref[17:103, 43:128] = 255
            Image.fromarray(ref).save(ws / "ref.png")
            r = await self.call(
                c,
                "visual_audit",
                times=[0],
                code=BUILD,
                top_hotspots=1,
                roi_norm=[0.2, 0.25, 0.8, 0.75],
                window_px=96,
            )
            self.assertEqual(r["blender"]["samples"], 96)
            self.assertEqual(r["per_view"][0]["region_px"], [32, 30, 128, 90])
            with Image.open(ws / r["per_view"][0]["render_path"]) as im:
                self.assertEqual(im.size, (96, 60))
            # The Workbench pass produces a visible silhouette even without lights.
            r = await self.call(
                c, "visual_audit", times=[0], engine="workbench", window_px=120, top_hotspots=1
            )
            g = r["top_hotspots"][0]["geometry"]
            self.assertEqual(g["front"]["object"], "Crate", g)
            self.assertEqual(g["front"]["material"], "Wood")
            self.assertEqual(g["behind"]["object"], "Floor")
            self.assertEqual(g["trials"], 1089)
            self.assertIn(g["status"], ("candidate", "review"))
            self.assertGreater(g["delta_world_m"][0], 0)
            check = """
assert s.render.use_border and s.render.use_crop_to_border
assert abs(s.render.border_min_x-.2)<1e-6 and abs(s.render.border_max_y-.6)<1e-6
assert s.render.resolution_x==411 and s.cycles.samples==33 and s.cycles.diffuse_bounces==4
assert abs(s.view_settings.exposure-.25)<1e-6 and not s.camera
"""
            a = dict(views=views(ws), object="Crate")
            r = await self.call(c, "autofit", **a)
            self.assertFalse(r["applied"])
            self.assertAlmostEqual(r["tx_m"], 0.06, delta=0.012)
            self.assertAlmostEqual(r["pivot_m"][2], 0)
            self.assertLess(r["loss_after"], r["loss_before"])
            self.assertTrue(np.all(np.diff(r["accepted_losses"]) < 0))
            check_r = await c.call_tool("blender", dict(code=check + "assert abs(ob.location.x)<1e-6"))
            self.assertFalse(check_r.isError, text(check_r))
            q = await self.call(c, "autofit", **a, parameters=["tx"], max_shift_m=0.01, apply=True)
            self.assertFalse(q["applied"])
            self.assertIn("PARAMETER_AT_BOUND", q["warnings"])
            clipped = await self.call(
                c,
                "autofit",
                object="Crate",
                views=views(ws, tx=0.35),
                parameters=["tx"],
                max_shift_m=0.02,
                apply=True,
            )
            self.assertIn("TOPOLOGY_MISMATCH_CHECK_STRUCTURE", clipped["warnings"])
            self.assertFalse(clipped["applied"])
            bad = await self.call(
                c, "autofit", views=views(ws, conflict=True), object="Crate", parameters=["tx"], apply=True
            )
            self.assertIn("HOLDOUT_REGRESSION", bad["warnings"])
            self.assertFalse(bad["applied"])
            multi = views(ws, tx=0.06, ty=-0.03, yaw=5.625, sx=1.1, sy=0.9, sz=1.05)
            fitted = await self.call(c, "autofit", views=multi, object="Crate")
            self.assertAlmostEqual(fitted["tx_m"], 0.06, delta=0.01, msg=fitted)
            self.assertAlmostEqual(fitted["ty_m"], -0.03, delta=0.01, msg=fitted)
            self.assertAlmostEqual(fitted["yaw_deg"], 5.625, delta=1, msg=fitted)
            self.assertTrue(np.allclose(fitted["scale"], [1.1, 0.9, 1.05], atol=0.02), fitted)
            self.assertTrue(fitted["views"][2]["after"]["iou"] > 0.97)
            self.assertAlmostEqual(fitted["delta_world"][2][3], 0.0, places=6)
            a["views"] = views(ws)
            r = await self.call(c, "autofit", **a, parameters=["tx"], pin_mode="top", apply=True)
            self.assertAlmostEqual(r["pivot_m"][2], 1)
            self.assertTrue(r["applied"], r)
            check_r = await c.call_tool("blender", dict(code="assert abs(ob.location.x-.06)<.01"))
            self.assertFalse(check_r.isError, text(check_r))


if __name__ == "__main__":
    unittest.main()
