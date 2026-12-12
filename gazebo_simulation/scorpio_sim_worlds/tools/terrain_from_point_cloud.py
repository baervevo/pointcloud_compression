"""Terrain meshes for a Gazebo world from a point-cloud scan (Blender script).

Reduces the scan to a 2.5D height grid (overhangs become solid) and writes <name>_visual.glb (textured
with the scan's intensity) and <name>_collision.stl, in the scan's coordinates. Input: a .blend with the
points as a mesh object, or a .ply.

  blender -b --python terrain_from_point_cloud.py -- --input scan.blend --output meshes/ --name arch2025"""

import argparse
import os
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
    p.add_argument(
        "--input", required=True, help=".blend with the point-cloud object, or a .ply"
    )
    p.add_argument(
        "--object",
        default="",
        help="point-cloud object in the .blend (default: most vertices)",
    )
    p.add_argument("--output", required=True, help="output directory for the meshes")
    p.add_argument("--name", required=True, help="file name prefix, e.g. arch2025")
    p.add_argument("--grid", type=float, default=0.1, help="height grid cell size [m]")
    p.add_argument(
        "--percentile",
        type=float,
        default=0.9,
        help="height of a cell: this quantile of its points",
    )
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
        "--texture-res", type=float, default=0.05, help="texture pixel size [m]"
    )
    p.add_argument(
        "--color",
        type=float,
        nargs=3,
        default=(0.72, 0.50, 0.34),
        help="ground colour (linear RGB)",
    )
    return p.parse_args(argv)


def load_points(args):
    """Points (N x 3) and intensities (N, or None) in world coordinates."""
    if args.input.lower().endswith(".ply"):
        bpy.ops.wm.ply_import(filepath=args.input)
        ob = bpy.context.selected_objects[0]
    else:
        with bpy.data.libraries.load(args.input) as (src, dst):
            dst.objects = [args.object] if args.object else list(src.objects)
        meshes = [o for o in dst.objects if o is not None and o.type == "MESH"]
        if not meshes:
            raise RuntimeError(f"No mesh object in {args.input}")
        ob = max(meshes, key=lambda o: len(o.data.vertices))
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    co = (co @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
    intensity = None
    if "intensity" in me.attributes and me.attributes["intensity"].domain == "POINT":
        intensity = np.empty(n, np.float32)
        me.attributes["intensity"].data.foreach_get("value", intensity)
    print(f"{ob.name}: {n} points, bounds {co.min(0).round(2)} .. {co.max(0).round(2)}")
    return co, intensity


def shifted(a, dy, dx):
    """a shifted by (dy, dx), edges repeated."""
    p = np.pad(a, 1, mode="edge")
    return p[1 + dy : 1 + dy + a.shape[0], 1 + dx : 1 + dx + a.shape[1]]


def fill_holes(a):
    """NaN cells take the mean of their known 8-neighbours, ring by ring inwards."""
    a = a.copy()
    known = ~np.isnan(a)
    while not known.all():
        values = np.where(known, a, 0.0)
        s = sum(shifted(values, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        c = sum(
            shifted(known.astype(float), dy, dx)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        )
        new = ~known & (c > 0)
        a[new] = s[new] / c[new]
        known |= new
    return a


def height_grid(co, args):
    res = args.grid
    x0 = np.floor(co[:, 0].min() / res) * res
    y0 = np.floor(co[:, 1].min() / res) * res
    ix = ((co[:, 0] - x0) / res).astype(int)
    iy = ((co[:, 1] - y0) / res).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    cell = iy * nx + ix
    order = np.lexsort((co[:, 2], cell))
    z_sorted = co[order, 2]
    count = np.bincount(cell, minlength=nx * ny)
    start = np.searchsorted(cell[order], np.arange(nx * ny))
    known = count > 0
    h = np.full(nx * ny, np.nan)
    pick = start + np.floor(args.percentile * (count - 1)).astype(int)
    h[known] = z_sorted[pick[known]]
    print(
        f"Height grid {nx} x {ny} at {res} m, {100 * (1 - known.mean()):.1f} % of the cells empty"
    )
    h = fill_holes(h.reshape(ny, nx))
    h = np.median(
        np.stack([shifted(h, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), axis=0
    )
    return h, x0, y0


def box_blur(a, r):
    for axis in (0, 1):
        pad = [(r + 1, r) if ax == axis else (0, 0) for ax in (0, 1)]
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        n = c.shape[axis]
        a = (
            np.take(c, np.arange(2 * r + 1, n), axis=axis)
            - np.take(c, np.arange(0, n - 2 * r - 1), axis=axis)
        ) / (2 * r + 1)
    return a


def texture(co, intensity, size_x, size_y, x0, y0, args):
    """Ground texture: the scan's intensity, smoothed, as shading of args.color."""
    tr = args.texture_res
    tw, th = int(round(size_x / tr)), int(round(size_y / tr))
    shade = np.full((th, tw), 1.0)
    if intensity is not None:
        ix = np.clip(((co[:, 0] - x0) / tr).astype(int), 0, tw - 1)
        iy = np.clip(((co[:, 1] - y0) / tr).astype(int), 0, th - 1)
        cell = iy * tw + ix
        count = np.bincount(cell, minlength=tw * th).reshape(th, tw).astype(float)
        total = np.bincount(
            cell, np.log1p(np.maximum(intensity, 0)), minlength=tw * th
        ).reshape(th, tw)

        def smooth(a, r):
            return box_blur(box_blur(a, r), r)

        # Normalised convolution: smooths and fills the holes, large gaps from a wider kernel
        c_small, c_large = smooth(count, 2), smooth(count, 12)
        mean = np.where(
            c_small > 0.3,
            smooth(total, 2) / np.maximum(c_small, 1e-6),
            smooth(total, 12) / np.maximum(c_large, 1e-6),
        )
        lo, hi = np.percentile(mean[c_small > 0.3], [2, 98])
        shade = 0.70 + 0.45 * np.clip((mean - lo) / (hi - lo), 0, 1)
    pixels = np.ones((th, tw, 4), np.float32)
    pixels[..., :3] = np.clip(
        np.array(args.color)[None, None, :] * shade[..., None], 0, 1
    )
    image = bpy.data.images.new(f"{args.name}_ground", tw, th, alpha=False)
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    print(f"Texture {tw} x {th} at {tr} m")
    return image


def grid_mesh(name, h, x0, y0, res):
    ny, nx = h.shape
    xs, ys = np.meshgrid(x0 + np.arange(nx) * res, y0 + np.arange(ny) * res)
    verts = np.stack([xs.ravel(), ys.ravel(), h.ravel()], 1).astype(np.float32)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    quads = np.stack([i, i + 1, i + 1 + nx, i + nx], 1).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    loop_verts = verts[quads.ravel()]
    uv = np.stack(
        [
            (loop_verts[:, 0] - x0) / ((nx - 1) * res),
            (loop_verts[:, 1] - y0) / ((ny - 1) * res),
        ],
        1,
    )
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.ravel())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, 2 * len(quads)


def decimate(ob, grid_tris, target):
    m = ob.modifiers.new("decimate", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = min(1.0, target / grid_tris)
    m.use_collapse_triangulate = True
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=m.name)


def report_error(ob, h, x0, y0, res):
    bvh = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
    rng = np.random.default_rng(0)
    errors = []
    top = float(h.max()) + 10.0
    for r, c in rng.integers([0, 0], h.shape, size=(20000, 2)):
        hit = bvh.ray_cast(
            Vector((x0 + c * res, y0 + r * res, top)), Vector((0, 0, -1))
        )
        if hit[0] is not None:
            errors.append(abs(hit[0].z - h[r, c]))
    p = np.percentile(errors, [50, 90, 99])
    tris = sum(len(poly.vertices) - 2 for poly in ob.data.polygons)
    print(
        f"{ob.name}: {tris} triangles, height error vs. grid p50 {p[0]:.3f} p90 {p[1]:.3f} p99 {p[2]:.3f} m"
    )


def select_only(ob):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def main():
    args = parse_args()
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    co, intensity = load_points(args)
    h, x0, y0 = height_grid(co, args)
    res = args.grid
    size_x, size_y = (h.shape[1] - 1) * res, (h.shape[0] - 1) * res
    print(
        f"Terrain x {x0:.2f} .. {x0 + size_x:.2f}, y {y0:.2f} .. {y0 + size_y:.2f}, z {h.min():.2f} .. {h.max():.2f}"
    )
    os.makedirs(args.output, exist_ok=True)

    visual, grid_tris = grid_mesh(f"{args.name}_visual", h, x0, y0, res)
    decimate(visual, grid_tris, args.visual_tris)
    report_error(visual, h, x0, y0, res)
    material = bpy.data.materials.new(f"{args.name}_ground")
    if material.node_tree is None:  # Blender < 5: materials start without nodes
        material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 1.0
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = texture(co, intensity, size_x, size_y, x0, y0, args)
    material.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    visual.data.materials.append(material)
    select_only(visual)
    path = os.path.join(args.output, f"{args.name}_visual.glb")
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_yup=False,  # Gazebo reads glTF as z-up, without the Y-up conversion the format specifies
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_apply=True,
    )
    print(f"Wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

    collision, grid_tris = grid_mesh(f"{args.name}_collision", h, x0, y0, res)
    decimate(collision, grid_tris, args.collision_tris)
    report_error(collision, h, x0, y0, res)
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
