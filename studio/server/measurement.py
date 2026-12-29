"""Metric, aligned RGB-D and world-space PLY probes for the visual profile."""

import importlib.util
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image


def _native():
    """Use ProxyRecon's ABI3 extension when installed. Never import from the scene workspace."""
    path = os.environ.get("STUDIO_PROXY_NATIVE")
    if path:
        spec = importlib.util.spec_from_file_location("proxy_recon_native", path)
        if spec is None:
            raise ImportError("STUDIO_PROXY_NATIVE must name the ProxyRecon Python extension")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    try:
        import proxy_recon_native

        return proxy_recon_native
    except ModuleNotFoundError as exc:
        if exc.name != "proxy_recon_native":
            raise
        return None


native = _native()


def box_pixels(box, width, height):
    """Half-open, top-left xyxy. Snap round-tripped integer boundaries before floor/ceil."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("expected 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    rect = [
        math.floor(x0 * width + 1e-8),
        math.floor(y0 * height + 1e-8),
        math.ceil(x1 * width - 1e-8),
        math.ceil(y1 * height - 1e-8),
    ]
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("empty pixel rectangle")
    return rect


@dataclass(frozen=True)
class Camera:
    w: int
    h: int
    fx: float
    fy: float
    cx: float
    cy: float
    pose: np.ndarray  # OpenCV camera to Z-up world, positive camera z forward

    def scaled(self, width, height):
        sx, sy = width / self.w, height / self.h
        return Camera(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, self.pose)

    def crop(self, rect):
        x, y, r, b = map(int, rect)
        return Camera(r - x, b - y, self.fx, self.fy, self.cx - x, self.cy - y, self.pose)

    def project(self, xyz):
        p = (xyz - self.pose[:3, 3]) @ self.pose[:3, :3]
        z = p[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[..., 0] * self.fx / z + self.cx - 0.5, p[..., 1] * self.fy / z + self.cy - 0.5, z

    def world(self, x, y, z):
        p = np.stack(((x + 0.5 - self.cx) * z / self.fx, (y + 0.5 - self.cy) * z / self.fy, z), axis=-1)
        return p @ self.pose[:3, :3].T + self.pose[:3, 3]


def frame_at(cp, t):
    matches = [f for f in cp["frames"] if float(f["t"]) == float(t)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one calibrated frame at t={t}")
    return matches[0]


def camera(cp, f):
    w, h = int(cp.get("width", 960)), int(cp.get("height", 640))

    def param(key, default=None):
        return f.get(key, cp.get(key, default))

    if param("fx") is not None:
        fx = float(param("fx"))
        fy = float(param("fy", fx))
    else:
        fx = fy = h / (2 * math.tan(math.radians(float(param("fov_y_deg", 50))) / 2))
    if f.get("matrix_4x4"):
        pose = np.array(f["matrix_4x4"], dtype=float)
    else:
        q = np.array(f["quaternion_wxyz"], dtype=float)
        if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
            raise ValueError("invalid quaternion")
        a, x, y, z = q / np.linalg.norm(q)
        pose = np.eye(4)
        pose[:3, 3] = f["position"]
        pose[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * a), 2 * (x * z + y * a)],
            [2 * (x * y + z * a), 1 - 2 * (x * x + z * z), 2 * (y * z - x * a)],
            [2 * (x * z - y * a), 2 * (y * z + x * a), 1 - 2 * (x * x + y * y)],
        ]
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("expected a rigid Blender camera-to-world matrix")
    cx, cy = float(param("cx", w / 2)), float(param("cy", h / 2))
    if min(w, h, fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all() or max(w, h) > 16384:
        raise ValueError("invalid camera calibration")
    return Camera(w, h, fx, fy, cx, cy, pose @ np.diag([1, -1, -1, 1]))


def load_map(path, cam, *, mask=False, scale=None):
    if path.lower().endswith(".npy"):
        a = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            a = np.asarray(image.convert("L") if mask else image)
    if a.shape != (cam.h, cam.w):
        raise ValueError(f"expected aligned {cam.w}x{cam.h} single-channel data, got {a.shape}")
    if mask:
        if not np.isfinite(a).all():
            raise ValueError("invalid mask values")
        return a > (0.5 if a.max() <= 1 else 127)
    if scale is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError("depth_scale must be positive and finite")
    if scale is None:
        if a.dtype.kind == "f":
            scale = 1
        elif a.dtype == np.uint16:
            scale = 0.001
        else:
            raise ValueError("specify depth_scale in metres per stored unit for this integer depth map")
    z = a.astype(np.float32) * float(scale)
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    return z


def cloud_map(path, cam):
    stat = os.stat(path)
    return _cloud_z(
        path, stat.st_mtime_ns, stat.st_size, cam.w, cam.h, cam.fx, cam.fy, cam.cx, cam.cy, cam.pose.tobytes()
    )


@lru_cache(maxsize=2)
def _cloud_z(path, mtime_ns, size, w, h, fx, fy, cx, cy, pose):
    from plyfile import PlyData, PlyElementParseError

    cam = Camera(w, h, fx, fy, cx, cy, np.frombuffer(pose, float).reshape(4, 4))
    # Memory-map triangle face lists instead of decoding millions of unused polygons.
    try:
        cloud = PlyData.read(path, mmap="r", known_list_len={"face": {"vertex_indices": 3}})["vertex"]
    except PlyElementParseError:
        cloud = PlyData.read(path, mmap="r")["vertex"]
    zbuf = np.full((cam.h, cam.w), np.inf, np.float32)
    for i in range(0, cloud.count, 250000):
        xyz = np.stack([cloud[k][i : i + 250000] for k in "xyz"], axis=-1)
        u, v, z = cam.project(xyz)
        valid = (z > 0) & (u >= -0.5) & (v >= -0.5) & (u < cam.w - 0.5) & (v < cam.h - 0.5)
        np.minimum.at(zbuf, ((v[valid] + 0.5).astype(int), (u[valid] + 0.5).astype(int)), z[valid])
    zbuf[~np.isfinite(zbuf)] = np.nan
    return zbuf


def plane(points, tolerance):
    if len(points) < 12:
        return None
    rng = np.random.default_rng(0)
    p = np.ascontiguousarray(
        points if len(points) <= 8192 else points[rng.choice(len(points), 8192, replace=False)],
        dtype=np.float64,
    )
    triples = rng.integers(len(p), size=(192, 3), dtype=np.int64)
    if native is not None:
        fit = native.plane_fit_ransac_svd(p, triples, tolerance)
        if fit is None:
            return None
        center, normal = fit
    else:
        a, b, c = p[triples].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        length = np.linalg.norm(normals, axis=1)
        valid = length > 1e-10
        if not valid.any():
            return None
        normals = normals[valid] / length[valid, None]
        offsets = (normals * a[valid]).sum(axis=1)
        support = np.abs(np.einsum("ij,kj->ik", p, normals) - offsets) <= tolerance
        n = np.argmax(support.sum(axis=0))
        center, normal = a[valid][n], normals[n]
    core = p[np.abs((p - center) @ normal) <= tolerance]
    if len(core) < 6:
        return None
    center = core.mean(axis=0)
    _, sv, vt = np.linalg.svd(core - center, full_matrices=False)
    if sv[1] < 1e-7:
        return None
    normal = vt[-1] if vt[-1, 2] >= 0 else -vt[-1]
    errors = np.abs((points - center) @ normal)
    good = errors <= tolerance
    horizontal = bool(normal[2] >= math.cos(math.radians(15)))
    if not good.any():
        return None
    return dict(
        center_world=center.tolist(),
        normal=normal.tolist(),
        offset_m=-float(normal @ center),
        inlier_fraction=round(float(good.mean()), 4),
        inliers=int(good.sum()),
        rms_m=float(np.sqrt(np.mean(errors[good] ** 2))),
        height_z_m=float(center[2]) if horizontal and good.mean() >= 0.5 else None,
    )


def probe(a, cp, resolve):
    f = frame_at(cp, a["t"])
    cam = camera(cp, f)
    if ("pixel" in a) == ("bbox_norm" in a):
        raise ValueError("provide exactly one of pixel or bbox_norm")
    source = a.get("point_cloud") or a.get("depth") or f.get("depth")
    if not source or (a.get("point_cloud") and a.get("depth")):
        raise ValueError("provide one aligned depth map or world-space point_cloud")
    cloud = bool(a.get("point_cloud"))
    z = (
        cloud_map(resolve(source), cam)
        if cloud
        else load_map(
            resolve(source), cam, scale=a.get("depth_scale", f.get("depth_scale", cp.get("depth_scale")))
        )
    )
    if "pixel" in a:
        u, v = a["pixel"]
        if u >= cam.w or v >= cam.h:
            raise ValueError("pixel outside calibrated image")
        radius = a.get("radius_px", 6)
        box = [max(0, u - radius), max(0, v - radius), min(cam.w, u + radius + 1), min(cam.h, v + radius + 1)]
    else:
        box = box_pixels(a["bbox_norm"], cam.w, cam.h)
        u, v = (box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2
    x0, y0, x1, y1 = box
    y, x = np.where(np.isfinite(z[y0:y1, x0:x1]))
    if not len(x):
        raise ValueError("no valid depth in requested region")
    x += x0
    y += y0
    idx = np.argmin((x - u) ** 2 + (y - v) ** 2)
    points = cam.world(x, y, z[y, x])
    fit = plane(points, a.get("tolerance_m", 0.01))
    return dict(
        t=f["t"],
        source=source,
        source_type="world_ply" if cloud else "aligned_z",
        units="m",
        bbox_px=box,
        requested_center=[u, v],
        pixel=[int(x[idx]), int(y[idx])],
        offset_px=float(np.hypot(x[idx] - u, y[idx] - v)),
        depth_m=float(z[y[idx], x[idx]]),
        world_xyz_m=points[idx].tolist(),
        valid_count=len(x),
        coverage=round(len(x) / ((x1 - x0) * (y1 - y0)), 4),
        observed_bounds_m=np.percentile(points, [2, 98], axis=0).tolist(),
        plane=fit,
        backend="ProxyRecon Rust" if native is not None else "NumPy",
    )
