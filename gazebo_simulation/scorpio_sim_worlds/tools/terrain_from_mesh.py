"""Terrain meshes for a Gazebo world from a photogrammetry mesh and orthophoto (Blender script).

Writes <name>_visual.glb (decimated, orthophoto projected from above) and <name>_collision.stl, in the
input's coordinates. The orthophoto is a GeoTIFF or any image with --ortho-origin and --ortho-res.

  blender -b --factory-startup --python terrain_from_mesh.py -- \
    --input Model3D_mesh1.ply --ortho orthophoto.tif --output meshes/ --name erc2026"""

import argparse
import math
import os
import struct
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, help="mesh: .ply, .obj or .fbx")
    p.add_argument(
        "--ortho", required=True, help="orthophoto in the mesh's frame (GeoTIFF)"
    )
    p.add_argument(
        "--ortho-origin",
        type=float,
        nargs=2,
        default=None,
        help="x y of the orthophoto's top-left corner [m] (default: from the GeoTIFF)",
    )
    p.add_argument(
        "--ortho-res",
        type=float,
        default=None,
        help="orthophoto pixel size [m] (default: from the GeoTIFF)",
    )
    p.add_argument("--output", required=True, help="output directory for the meshes")
    p.add_argument("--name", required=True, help="file name prefix, e.g. erc2026")
    p.add_argument(
        "--visual-tris", type=int, default=100000, help="triangles in the visual mesh"
    )
    p.add_argument(
        "--collision-tris",
        type=int,
        default=25000,
        help="triangles in the collision mesh",
    )
    p.add_argument(
        "--texture-res",
        type=float,
        default=0.02,
        help="texture pixel size [m] (the orthophoto is downscaled to it)",
    )
    p.add_argument(
        "--smooth-angle",
        type=float,
        default=50.0,
        help="edges sharper than this stay sharp in the visual mesh [deg]",
    )
    return p.parse_args(argv)


def geotiff_georef(path):
    """(x of the left edge, y of the top edge, pixel size) from a GeoTIFF's first IFD."""
    with open(path, "rb") as f:
        data = f.read(
            1 << 20
        )  # tags sit at the start of the files GDAL / Metashape / ODM write
    bo = {b"II": "<", b"MM": ">"}[data[:2]]
    (ifd,) = struct.unpack(bo + "I", data[4:8])
    (count,) = struct.unpack(bo + "H", data[ifd : ifd + 2])
    tags = {}
    for i in range(count):
        tag, typ, n, value = struct.unpack(
            bo + "HHII", data[ifd + 2 + 12 * i : ifd + 14 + 12 * i]
        )
        if (
            tag in (33550, 33922) and typ == 12
        ):  # ModelPixelScale, ModelTiepoint (DOUBLE)
            tags[tag] = struct.unpack(bo + "%dd" % n, data[value : value + 8 * n])
    if 33550 not in tags or 33922 not in tags:
        raise RuntimeError(
            f"{path} has no GeoTIFF georeference, pass --ortho-origin and --ortho-res"
        )
    sx, sy = tags[33550][:2]
    i, j, _, x, y, _ = tags[33922][:6]
    if abs(sx - sy) > 1e-9:
        raise RuntimeError(f"{path}: non-square pixels ({sx} x {sy})")
    return x - i * sx, y + j * sy, sx


def load_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise RuntimeError(f"Unsupported mesh format: {path}")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    ob = max(meshes, key=lambda o: len(o.data.polygons))
    # Clean up photogrammetry faults and bake the object's transform in
    ob.data.validate()
    ob.data.transform(ob.matrix_world)
    ob.matrix_world.identity()
    for attr in [a.name for a in ob.data.color_attributes]:
        ob.data.color_attributes.remove(ob.data.color_attributes[attr])
    for uv in list(ob.data.uv_layers):
        ob.data.uv_layers.remove(uv)
    ob.data.materials.clear()
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    print(
        f"{ob.name}: {len(co)} vertices, {tris} triangles, bounds {co.min(0).round(2)} .. {co.max(0).round(2)}"
    )
    return ob, co, tris


def copy_object(ob, name):
    new = ob.copy()
    new.data = ob.data.copy()
    new.name = new.data.name = name
    bpy.context.scene.collection.objects.link(new)
    return new


def decimate(ob, tris, target):
    m = ob.modifiers.new("decimate", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = min(1.0, target / tris)
    m.use_collapse_triangulate = True
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=m.name)
    ob.data.validate()  # collapsing leaves a few degenerate faces


def report_error(ob, reference_bvh, co):
    bvh = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
    lo, hi = co.min(0), co.max(0)
    rng = np.random.default_rng(0)
    top = float(hi[2]) + 10.0
    errors = []
    for x, y in rng.uniform(lo[:2], hi[:2], size=(20000, 2)):
        origin, down = Vector((x, y, top)), Vector((0, 0, -1))
        a, b = reference_bvh.ray_cast(origin, down)[0], bvh.ray_cast(origin, down)[0]
        if a is not None and b is not None:
            errors.append(abs(a.z - b.z))
    p = np.percentile(errors, [50, 90, 99])
    tris = sum(len(poly.vertices) - 2 for poly in ob.data.polygons)
    print(
        f"{ob.name}: {tris} triangles, height error vs. input p50 {p[0]:.3f} p90 {p[1]:.3f} p99 {p[2]:.3f} m"
    )


def ortho_material(args, name):
    image = bpy.data.images.load(os.path.abspath(args.ortho))
    w, h = image.size
    if args.ortho_origin is not None and args.ortho_res is not None:
        x0, y_top, res = args.ortho_origin[0], args.ortho_origin[1], args.ortho_res
    else:
        x0, y_top, res = geotiff_georef(args.ortho)
    extent = (x0, y_top - h * res, w * res, h * res)  # left, bottom, width, height [m]
    # Packed copy: the glTF exporter would otherwise re-read the unscaled image from its file
    pixels = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    image = bpy.data.images.new(f"{name}_ortho", w, h, alpha=False)
    image.pixels.foreach_set(pixels)
    scale = res / args.texture_res
    if scale < 1.0:
        image.scale(max(1, round(w * scale)), max(1, round(h * scale)))
    image.pack()
    print(
        f"Orthophoto {w} x {h} at {res:.4f} m, x {extent[0]:.2f} .. {extent[0] + extent[2]:.2f}, "
        f"y {extent[1]:.2f} .. {extent[1] + extent[3]:.2f}; texture {image.size[0]} x {image.size[1]}"
    )
    material = bpy.data.materials.new(f"{name}_ground")
    if material.node_tree is None:  # Blender < 5: materials start without nodes
        material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 1.0
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    material.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return material, extent


def planar_uvs(ob, extent):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", idx)
    left, bottom, width, height = extent
    uv = np.stack(
        [(co[idx, 0] - left) / width, (co[idx, 1] - bottom) / height], 1
    ).astype(np.float32)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())


def select_only(ob):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def main():
    args = parse_args()
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source, co, tris = load_mesh(args.input)
    reference = BVHTree.FromObject(source, bpy.context.evaluated_depsgraph_get())
    os.makedirs(args.output, exist_ok=True)

    visual = copy_object(source, f"{args.name}_visual")
    decimate(visual, tris, args.visual_tris)
    report_error(visual, reference, co)
    material, extent = ortho_material(args, args.name)
    planar_uvs(visual, extent)
    visual.data.materials.append(material)
    select_only(visual)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(args.smooth_angle))
    path = os.path.join(args.output, f"{args.name}_visual.glb")
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_yup=False,  # Gazebo reads glTF as z-up, without the Y-up conversion the format specifies
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_jpeg_quality=85,
        export_apply=True,
    )
    print(f"Wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

    collision = copy_object(source, f"{args.name}_collision")
    decimate(collision, tris, args.collision_tris)
    report_error(collision, reference, co)
    select_only(collision)
    path = os.path.join(args.output, f"{args.name}_collision.stl")
    bpy.ops.wm.stl_export(
        filepath=path,
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
        ascii_format=False,
    )
    print(
        f"Wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB), {time.time() - started:.0f} s"
    )


main()
