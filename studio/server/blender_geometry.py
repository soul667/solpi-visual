"""Read-only dependency graph export and guarded adoption of a fitted transform."""

import bpy
import numpy as np
from mathutils import Matrix


def snapshot():
    dg = bpy.context.evaluated_depsgraph_get()
    objects, xyz, keys = [], [], []
    for inst in dg.object_instances:
        ob = inst.object
        if (
            ob.type not in {"MESH", "CURVE", "FONT", "SURFACE"}
            or ob.hide_render
            or not ob.visible_camera
            or not inst.show_self
        ):
            continue
        temporary = ob.type != "MESH"
        mesh = ob.to_mesh() if temporary else ob.data
        try:
            if not mesh or not len(mesh.polygons):
                continue
            mesh.calc_loop_triangles()
            n = len(mesh.loop_triangles)
            verts = np.empty((len(mesh.vertices), 3), np.float32)
            tris = np.empty((n, 3), np.int32)
            face = np.empty(n, np.int32)
            slots = np.empty(len(mesh.polygons), np.int32)
            mesh.vertices.foreach_get("co", verts.ravel())
            mesh.loop_triangles.foreach_get("vertices", tris.ravel())
            mesh.loop_triangles.foreach_get("polygon_index", face)
            mesh.polygons.foreach_get("material_index", slots)
            mat = np.array(inst.matrix_world, np.float64)
            xyz.append(((verts @ mat[:3, :3].T + mat[:3, 3])[tris]).astype(np.float32))
            keys.append(np.column_stack((np.full_like(face, len(objects)), face, slots[face])))
            objects.append(
                dict(
                    name=ob.original.name,
                    instance=bool(inst.is_instance),
                    matrix=mat.tolist(),
                    face_space="evaluated" if temporary or ob.modifiers else "original",
                    materials=[s.material.name if s.material else None for s in ob.material_slots],
                )
            )
        finally:
            if temporary:
                ob.to_mesh_clear()
    return dict(
        objects=objects, xyz=b"".join(a.tobytes() for a in xyz), keys=b"".join(a.tobytes() for a in keys)
    )


def adopt(spec):
    obj = bpy.context.scene.objects.get(spec["object"])
    if (
        obj is None
        or obj.type != "MESH"
        or obj.parent
        or obj.children
        or obj.constraints
        or obj.animation_data
        or obj.library
        or obj.modifiers
        or obj.data.shape_keys
    ):
        raise ValueError(
            "apply requires an independent static mesh without hierarchy, constraints or modifiers"
        )
    if not np.allclose(np.array(obj.matrix_world), spec["before"], atol=1e-6, rtol=0):
        raise ValueError("scene changed since snapshot")
    old = obj.matrix_world.copy()
    try:
        obj.matrix_world = Matrix(spec["after"])
        bpy.context.view_layer.update()
        if not np.allclose(np.array(obj.matrix_world), spec["after"], atol=1e-5, rtol=0):
            raise ValueError("Blender cannot represent this fitted matrix without shear")
    except Exception:
        obj.matrix_world = old
        bpy.context.view_layer.update()
        raise
