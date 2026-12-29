"""CPU geometry shared by hotspot inspection and pinned multi-view fitting."""

import math
from time import perf_counter

import cv2 as cv
import numpy as np

if __package__:
    from .measurement import camera, frame_at, load_map, native
else:
    from measurement import camera, frame_at, load_map, native


class Mesh:
    """Flat evaluated triangles plus face provenance. Arrays cross Blender IPC as bytes."""

    def __init__(self, data):
        self.xyz = np.frombuffer(data["xyz"], np.float32).reshape(-1, 3, 3)
        self.keys = np.frombuffer(data["keys"], np.int32).reshape(-1, 3)
        self.objects = data["objects"]
        if len(self.xyz) != len(self.keys) or len(self.xyz) >= 2**24:
            raise ValueError("invalid or oversized mesh snapshot")

    def hit(self, cam, x, y, depth, ids):
        idx = ids[y, x]
        if idx < 0:
            return None
        obj, face, slot = self.keys[idx]
        info = self.objects[obj]
        z = float(depth[y, x])
        return dict(
            object=info["name"],
            instance=info["instance"],
            id=int(obj),
            face=int(face),
            face_space=info["face_space"],
            material_slot=int(slot),
            material=info["materials"][slot] if 0 <= slot < len(info["materials"]) else None,
            depth_m=round(z, 6),
            world_xyz_m=cam.world(x, y, z).round(6).tolist(),
        )


def _project_triangles(cam, xyz):
    """Clip at Blender's near plane before perspective divide, retaining source IDs."""
    p = np.einsum("...j,jk->...k", xyz - cam.pose[:3, 3], cam.pose[:3, :3]).astype(np.float32)
    near = 0.02
    inside = p[:, :, 2] >= near
    all_in = inside.all(axis=1)
    # Reject triangles wholly outside the current film tile before near clipping.
    x, y, z = p.transpose(2, 0, 1)
    onscreen = inside.any(1)
    for coord, f, c, end in ((x, cam.fx, cam.cx, cam.w), (y, cam.fy, cam.cy, cam.h)):
        onscreen &= (coord * f + c * z >= 0).any(1) & (coord * f + (c - end) * z <= 0).any(1)
    ids = np.flatnonzero(all_in & onscreen)
    extra, indices = [], []
    for idx in np.flatnonzero(onscreen & ~all_in):
        poly = []
        for a, b in zip(p[idx][[-1, 0, 1]], p[idx]):
            if (a[2] >= near) != (b[2] >= near):
                poly.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
            if b[2] >= near:
                poly.append(b)
        for i in range(2, len(poly)):
            extra.append([poly[0], poly[i - 1], poly[i]])
            indices.append(idx)
    p = p[ids]
    if extra:
        p = np.concatenate((p, extra))
        ids = np.concatenate((ids, indices))
    inv = 1 / p[:, :, 2]
    u = p[:, :, 0] * cam.fx * inv + (cam.cx - 0.5)
    v = p[:, :, 1] * cam.fy * inv + (cam.cy - 0.5)
    area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (v[:, 1] - v[:, 0]) * (u[:, 2] - u[:, 0])
    lo = np.maximum(0, np.ceil(u.min(1)))
    hi = np.minimum(cam.w - 1, np.floor(u.max(1)))
    top = np.maximum(0, np.ceil(v.min(1)))
    bot = np.minimum(cam.h - 1, np.floor(v.max(1)))
    keep = (lo <= hi) & (top <= bot) & (np.abs(area) > 1e-8)
    bounds = [a[keep].astype(np.int32) for a in (lo, hi, top, bot)]
    return u[keep], v[keep], inv[keep], area[keep], bounds, ids[keep]


def raster(cam, xyz):
    """Depth in metres and index of the frontmost triangle, perspective correct."""
    return _draw(cam, _project_triangles(cam, xyz))


def _draw(cam, projected, exclude=None):
    z = np.full((cam.h, cam.w), np.inf, np.float32)
    index = np.full(z.shape, -1, np.int32)
    u, v, inv, area, bounds, ids = projected
    if exclude is not None:
        keep = ~exclude[ids]
        u, v, inv, area, ids = (arr[keep] for arr in (u, v, inv, area, ids))
        bounds = [a[keep] for a in bounds]
    if not len(ids):
        return z, index
    if native is not None:
        # Reuse ProxyRecon's auxiliary vector channel to retain the winning triangle.
        aux = np.zeros((len(ids), 3), np.float32)
        aux[:, 0] = ids
        out = np.full((*z.shape, 3), -1, np.float32)
        args = [np.ascontiguousarray(a[:, i]) for i in range(3) for a in (u, v, inv)]
        native.rasterize_tris(*args, area, *bounds, aux, 1, z, np.zeros(z.shape, np.uint8), out)
        index[:] = out[:, :, 0]
        # The ProxyRecon kernel skips subpixel triangles.
        remaining = np.flatnonzero(np.abs(area) <= 0.5)
    else:
        remaining = np.arange(len(ids))
    if len(remaining):
        _raster_numpy(z, index, u, v, inv, area, bounds, ids, remaining)
    index[z > 250] = -1
    z[z > 250] = np.inf
    return z, index


def _raster_numpy(z, index, u, v, inv, area, bounds, ids, remaining):
    """Vectorized fallback. Bound temporary storage even for triangles crossing the camera."""
    x0, x1, y0, y1 = bounds
    width = x1 - x0 + 1
    counts = width[remaining].astype(np.int64) * (y1 - y0 + 1)[remaining]
    ends = np.cumsum(counts)
    for start in range(0, int(ends[-1]), 160000):
        pos = np.arange(start, min(start + 160000, ends[-1]))
        which = np.searchsorted(ends, pos, side="right")
        i = remaining[which]
        off = pos - ends[which] + counts[which]
        x = x0[i] + off % width[i]
        y = y0[i] + off // width[i]
        dx, dy = x - u[i, 0], y - v[i, 0]
        b1 = (dx * (v[i, 2] - v[i, 0]) - dy * (u[i, 2] - u[i, 0])) / area[i]
        b2 = (dy * (u[i, 1] - u[i, 0]) - dx * (v[i, 1] - v[i, 0])) / area[i]
        b0 = 1 - b1 - b2
        depth = (1 / np.maximum(1e-6, b0 * inv[i, 0] + b1 * inv[i, 1] + b2 * inv[i, 2])).astype(np.float32)
        keep = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4) & (depth < z[y, x])
        x, y, i, depth = (a[keep] for a in (x, y, i, depth))
        np.minimum.at(z, (y, x), depth)
        win = depth == z[y, x]
        index[y[win], x[win]] = ids[i[win]]


def edt(mask):
    a = np.ascontiguousarray(mask, np.uint8)
    if native is not None:
        return native.edt_2d(a)
    return cv.distanceTransform(1 - a, cv.DIST_L2, 5)


def edges(im):
    gray = cv.GaussianBlur(np.asarray(im.convert("L")), (3, 3), 0)
    dx, dy = (cv.Sobel(gray, cv.CV_32F, i, 1 - i) for i in (1, 0))
    normal = np.rint(cv.phase(dx, dy) * (8 / np.pi)).astype(np.uint8) & 7
    return cv.Canny(gray, 45, 130) > 0, normal


def _fields(im):
    # RSI contour solver, 8 unsigned orientations, neighboring bins allowed.
    e, d = edges(im)
    maps = []
    for k in range(8):
        diff = (d - k) % 8
        mask = e & ((diff == 0) | (diff == 1) | (diff == 7))
        maps.append(np.minimum(11, cv.distanceTransform((~mask).astype("u1"), cv.DIST_L2, 3)))
    return np.array(maps)


def _search(cam, points, dirs, fields, background, reach):
    """Trial 11x11x9 world offsets in parallel over a fixed sample of visible edges."""
    d = np.mgrid[-5:6, -5:6, -4:5].reshape(3, -1).T.astype("f") * [reach / 5, reach / 5, reach / 4]
    delta = d.astype("f") @ cam.pose[:3, :3].astype("f")
    p = ((points - cam.pose[:3, 3]) @ cam.pose[:3, :3]).astype("f")
    z = p[None, :, 2] + delta[:, None, 2]
    inv = 1 / np.maximum(z, 0.02)
    x = (p[None, :, 0] + delta[:, None, 0]) * (cam.fx * inv) + (cam.cx - 0.5)
    y = (p[None, :, 1] + delta[:, None, 1]) * (cam.fy * inv) + (cam.cy - 0.5)
    valid = (z >= 0.02) & (x >= 0) & (y >= 0) & (x <= cam.w - 1) & (y <= cam.h - 1)
    bg = cv.remap(background, x, y, cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT)
    valid &= z <= bg + 0.002
    score = cv.remap(
        fields.reshape(-1, cam.w),
        x,
        y + dirs.astype("f") * cam.h,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    score[~valid] = 18
    loss = score.mean(axis=1)
    return d, loss, loss + 0.055 * np.linalg.norm(d, axis=1) / reach


def hotspot_geometry(mesh, cam, ref, pred, box):
    """Two distinct object layers, not the front and back faces of a single solid."""
    start = perf_counter()
    x0, y0, x1, y1 = box
    pad = 32
    rect = [max(0, x0 - pad), max(0, y0 - pad), min(cam.w, x1 + pad), min(cam.h, y1 + pad)]
    l, t, r, b = rect
    view = cam.crop(rect)
    projected = _project_triangles(view, mesh.xyz)
    front, idx = _draw(view, projected)
    result = {"status": "no_hit", "applied": False}
    if not (idx >= 0).any():
        return result
    owners = np.where(idx >= 0, mesh.keys[idx, 0], -1)
    edge, direction = edges(pred.crop(rect))
    region = np.zeros_like(edge)
    region[y0 - t : y1 - t, x0 - l : x1 - l] = True
    # Prefer the visible side of a depth discontinuity to an occluded background wall.
    padded = np.pad(owners, 1, mode="edge")
    depth_pad = np.pad(front, 1, mode="edge")
    boundary = np.zeros_like(edge)
    for dx, dy in ((1, 0), (0, 1), (1, 2), (2, 1)):
        crop = np.s_[dy : dy + view.h, dx : dx + view.w]
        boundary |= (padded[crop] != owners) & (depth_pad[crop] > front + 0.002)
    boundary &= idx >= 0
    near_edge = cv.dilate(edge.astype("u1"), np.ones((3, 3), np.uint8)) > 0
    elig = region & boundary & near_edge
    if not elig.any():
        elig = region & boundary
    if not elig.any():
        elig = region & (idx >= 0)
    y, x = np.where(elig)
    if not len(x):
        return result
    error = np.abs(np.asarray(ref.crop(rect), np.int16) - np.asarray(pred.crop(rect), np.int16)).mean(2)
    weight = cv.blur(error.astype("f"), (5, 5))[y, x] + 0.1
    # Separate the hit on an edge from the objects accounting for most residual mass.
    valid = region & (owners >= 0)
    masses = np.bincount(owners[valid], weights=error[valid])
    total = max(float(error[region].sum()), 1.0)
    result["visible_residuals"] = [
        {"object": mesh.objects[i]["name"], "fraction": round(float(masses[i]) / total, 3)}
        for i in np.argsort(-masses)[:3]
        if masses[i] > 0
    ]
    pick = int(np.bincount(owners[y, x], weights=weight).argmax())
    j = np.argmax(np.where(owners[y, x] == pick, weight, -1))
    px, py = int(x[j]), int(y[j])
    chosen = mesh.keys[:, 0] == pick
    # Re-rasterizing without this object skips *every* one of its surfaces. At each
    # foreground pixel this gives the nearest distinct ID, elsewhere the front layer.
    bg, rest = _draw(view, projected, exclude=chosen)
    result.update(
        pixel=[px + l, py + t],
        front=mesh.hit(view, px, py, front, idx),
        behind=mesh.hit(view, px, py, bg, rest),
        layers_ms=round((perf_counter() - start) * 1000, 2),
    )
    visible = owners == pick
    support = cv.dilate(visible.astype("u1"), np.ones((3, 3), np.uint8)) > 0
    y, x = np.where(edge & support & region)
    fields = _fields(ref.crop(rect))
    if len(x) < 20 or fields.min() >= 11:
        result["status"] = "insufficient_edges"
        return result
    # Borrow depth from the adjacent selected pixel for Canny's outer edge.
    depth = cv.erode(np.where(visible, front, np.inf).astype("f"), np.ones((3, 3), np.uint8))
    z = np.where(visible[y, x], front[y, x], depth[y, x])
    points = view.world(x, y, z)
    dirs = direction[y, x]
    hold = ((x // 13 + 2 * (y // 13)) % 4) == 1
    sample = np.flatnonzero(~hold)
    if len(sample) < 16 or hold.sum() < 8:
        result["status"] = "insufficient_validation_edges"
        return result
    sample = sample[np.linspace(0, len(sample) - 1, min(len(sample), 180)).astype(int)]
    reach = min(0.12, 14 * float(np.median(z)) / max(cam.fx, cam.fy))
    prep = perf_counter()
    d, loss, regularized = _search(view, points[sample], dirs[sample], fields, bg, reach)
    ranked = np.argsort(regularized)
    search = perf_counter()
    base = len(d) // 2
    best = ranked[0]
    target = mesh.xyz[chosen]

    def validate(move):
        zm, _ = raster(view, target + move)
        mask = (zm < np.inf) & (zm <= bg + 0.002)
        mask = cv.dilate(mask.astype("u1"), np.ones((3, 3), np.uint8))
        u, v, zz = view.project(points[hold] + move)
        ix, iy = np.rint(u).astype(int), np.rint(v).astype(int)
        valid = (ix >= 0) & (iy >= 0) & (ix < view.w) & (iy < view.h) & (zz > 0.02)
        ix, iy = ix.clip(0, view.w - 1), iy.clip(0, view.h - 1)
        valid &= (mask[iy, ix] > 0) & (zz <= bg[iy, ix] + 0.002)
        return float(np.where(valid, fields[dirs[hold], iy, ix], 18).mean()), float(valid.mean())

    before, _ = validate(d[base])
    after, coverage = validate(d[best])
    supported = loss[best] < loss[base] and after < before * 0.97 and coverage >= 0.95
    warnings = []
    if np.max(np.abs(d[best])) >= reach * 0.999:
        warnings.append("SEARCH_BOUND")
    if masses[pick] / total < 0.15:
        warnings.append("MINOR_REGION_SUPPORT")
    if mesh.objects[pick]["instance"]:
        warnings.append("SHARED_INSTANCE")
    result.update(
        warnings=warnings,
        search_bound_m=round(reach, 6),
        status=("review" if warnings else "candidate") if supported else "unconfirmed",
        trials=len(d),
        search_ms=round((search - prep) * 1000, 2),
        total_ms=round((perf_counter() - start) * 1000, 2),
        train_px=[round(float(loss[base]), 3), round(float(loss[best]), 3)],
        held_edge_px=[round(before, 3), round(after, 3)],
        retained=round(coverage, 3),
        delta_world_m=d[best].round(6).tolist() if supported else None,
        caution="Single-view edge hypothesis. Check another view before editing.",
    )
    return result


def boundary(mask):
    a = mask.astype("u1")
    return (a - cv.erode(a, np.ones((3, 3), np.uint8))) > 0


class Observation:
    """Pinned fitter inputs. Static scene occlusion is rendered once per calibrated view."""

    def __init__(self, cp, spec, background, resolve):
        f = frame_at(cp, spec["t"])
        cam = camera(cp, f)
        mask = load_map(resolve(spec["mask"]), cam, mask=True)
        depth_file = spec.get("depth") or f.get("depth")
        self.depth = None
        if depth_file:
            scale = spec.get("depth_scale", f.get("depth_scale", cp.get("depth_scale")))
            self.depth = load_map(resolve(depth_file), cam, scale=scale)
        self.holdout = spec.get("holdout", False)
        self.t = f["t"]
        # Score the union of the projected box and observed mask at native resolution.
        self.cam = cam
        self.bg = raster(cam, background)[0]
        self.mask = mask
        self.area = int(mask.sum())
        self.edge = boundary(mask)
        if self.area < 16 or not self.edge.any():
            raise ValueError(f"empty, tiny or unbounded instance mask at t={self.t}")
        self.distance = edt(self.edge)
        self.yy, self.xx = np.where(self.edge)
        self.rect = [self.xx.min(), self.yy.min(), self.xx.max() + 1, self.yy.max() + 1]

    def score(self, xyz):
        u, v, z = self.cam.project(xyz)
        if not np.all(z >= 0.02):
            return {"loss": 30.0, "iou": 0.0, "edge_px": 30.0, "coverage": 0.0, "depth_mm": None}
        x, y, r, b = self.rect
        x = max(0, min(x, int(np.floor(u.min()))) - 3)
        y = max(0, min(y, int(np.floor(v.min()))) - 3)
        r = min(self.cam.w, max(r, int(np.ceil(u.max())) + 1) + 3)
        b = min(self.cam.h, max(b, int(np.ceil(v.max())) + 1) + 3)
        region = np.s_[y:b, x:r]
        depth = raster(self.cam.crop((x, y, r, b)), xyz)[0]
        vis = np.isfinite(depth) & (depth <= self.bg[region] + 0.002)
        edge = boundary(vis)
        if not edge.any():
            return {"loss": 30.0, "iou": 0.0, "edge_px": 30.0, "coverage": 0.0, "depth_mm": None}
        overlap = vis & self.mask[region]
        n = int(overlap.sum())
        iou = n / max(int(vis.sum()) + self.area - n, 1)
        # Symmetric truncated Chamfer prevents tiny visible fragments winning.
        d = self.distance[region][edge]
        other = cv.distanceTransform((~edge).astype("u1"), cv.DIST_L2, 5)[self.yy - y, self.xx - x]
        gap = 0.5 * (np.minimum(d, 30).mean() + np.minimum(other, 30).mean())
        coverage = n / max(int(vis.sum()), 1)
        loss = 2.0 * (1 - iou) + 0.055 * gap
        depth_mm = None
        if self.depth is not None:
            measured = self.depth[region]
            ok = overlap & np.isfinite(measured)
            if ok.sum() >= 12:
                err = np.abs(depth[ok] - measured[ok])
                depth_mm = float(np.median(err) * 1000)
                loss += 0.5 * float(np.mean(np.minimum(err / 0.04, 2)))
            else:
                loss += 1.0
        return dict(loss=float(loss), iou=iou, edge_px=float(gap), coverage=coverage, depth_mm=depth_mm)


def autofit(mesh, cp, a, resolve):
    """Joint, bounded CPU coordinate search. Accept only strictly better fine-resolution trials."""
    start = perf_counter()
    matches = [i for i, obj in enumerate(mesh.objects) if obj["name"] == a["object"]]
    if len(matches) != 1 or mesh.objects[matches[0]]["instance"]:
        raise ValueError("select one unique, non-instanced mesh object")
    obj = mesh.objects[matches[0]]
    select = mesh.keys[:, 0] == matches[0]
    target, background = mesh.xyz[select].astype(float), mesh.xyz[~select]
    if not len(target):
        raise ValueError("object has no triangles")
    obs = [Observation(cp, s, background, resolve) for s in a["views"]]
    train = [v for v in obs if not v.holdout]
    if len({v.t for v in obs}) != len(obs) or len(train) < 2:
        raise ValueError("use at least two fitting views, with unique t for every view")
    if not any(np.linalg.norm(train[0].cam.pose[:3, 3] - v.cam.pose[:3, 3]) > 0.001 for v in train[1:]):
        raise ValueError("fitting views need a nonzero camera baseline")
    pin = a.get("pin_mode", "bottom")
    # Scale along the object's heading, rotate about world Z. Anchor min/max Z exactly.
    world = np.array(obj["matrix"])
    angle = math.atan2(world[1, 0], world[0, 0])

    def yaw(theta):
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    axis = yaw(angle)
    aligned = target.reshape(-1, 3) @ axis
    lo, hi = aligned.min(0), aligned.max(0)
    pivot = axis @ ((lo + hi) / 2)
    pivot[2] = lo[2] if pin == "bottom" else hi[2]
    labels = ["tx", "ty", "yaw", "sx", "sy", "sz"]
    vary = a.get("parameters", labels)
    limits = np.array(
        [a.get("max_shift_m", 0.12)] * 2
        + [math.radians(a.get("max_yaw_deg", 15))]
        + [a.get("max_scale_delta", 0.20)] * 3
    )
    active = [i for i, k in enumerate(labels) if k in vary]

    def transform(q):
        m = np.eye(4)
        m[:3, :3] = yaw(q[2]) @ axis @ np.diag(1 + q[3:]) @ axis.T
        m[:3, 3] = pivot + [q[0], q[1], 0] - m[:3, :3] @ pivot
        return m

    def moved(q):
        mat = transform(q)
        return target @ mat[:3, :3].T + mat[:3, 3]

    def evaluate(q, views):
        xyz = moved(q)
        return [v.score(xyz) for v in views]

    def loss(scores):
        return sum(s["loss"] for s in scores) / len(scores)

    q = np.zeros(6)
    initial = evaluate(q, obs)
    before = loss([s for s, v in zip(initial, obs) if not v.holdout])
    best = before
    accepted = [best]
    evals = 1
    for step in (1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128):
        for _ in range(2):
            changed = False
            for i in active:
                base = q.copy()
                for sign in (1, -1):
                    trial = base.copy()
                    trial[i] += sign * step * limits[i]
                    if abs(trial[i]) > limits[i] + 1e-12:
                        continue
                    value = loss(evaluate(trial, train))
                    evals += 1
                    if value < best - 1e-8:
                        q, best = trial, value
                        accepted.append(best)
                        changed = True
            if not changed:
                break
    final = evaluate(q, obs)
    flags = []
    at_bound = [labels[i] for i in active if abs(q[i]) >= 0.99 * limits[i]]
    if at_bound:
        flags.append("PARAMETER_AT_BOUND")
    if any(s["edge_px"] > 4 or s["iou"] < 0.70 for s in final):
        flags.append("TOPOLOGY_MISMATCH_CHECK_STRUCTURE" if at_bound else "CHECK_MASK_OR_STRUCTURE")
    if any(s["coverage"] < 0.55 for s in final + initial):
        flags.append("LOW_MASK_COVERAGE")
    if any(v.holdout and y["loss"] > x["loss"] + 1e-7 for v, x, y in zip(obs, initial, final)):
        flags.append("HOLDOUT_REGRESSION")
    if any(v.depth is not None and s["depth_mm"] is None for v, s in zip(obs, final)):
        flags.append("INSUFFICIENT_DEPTH")
    if best >= before:
        flags.append("NO_GAIN")

    def report(score):
        return {k: round(v, 6) if v is not None else None for k, v in score.items()}

    return dict(
        object=obj["name"],
        pin_mode=pin,
        pivot_m=pivot.tolist(),
        applied=False,
        status="review" if flags else "improved",
        warnings=flags,
        bounds_hit=at_bound,
        tx_m=q[0],
        ty_m=q[1],
        yaw_deg=math.degrees(q[2]),
        scale=(1 + q[3:]).tolist(),
        delta_world=transform(q).tolist(),
        matrix_world=(transform(q) @ world).tolist(),
        loss_before=before,
        loss_after=best,
        accepted_losses=accepted,
        evaluations=evals,
        holdout_count=len(obs) - len(train),
        views=[
            dict(t=v.t, holdout=v.holdout, before=report(x), after=report(y))
            for v, x, y in zip(obs, initial, final)
        ],
        backend="ProxyRecon Rust" if native is not None else "NumPy",
        fit_seconds=round(perf_counter() - start, 4),
    )
