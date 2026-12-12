"""Export a scene of the old Unity simulation (~/rover_simulation) for a Gazebo world.

Writes the terrain as a .ply plus a baked orthophoto (input of terrain_from_mesh.py), the scene's OBJ
meshes, and manifest.json with every object's pose, mesh and material, all in Gazebo's frame.
Gazebo (x, y, z) = Unity (x, z, y); an OBJ vertex (x, y, z) is (-x, z, y) in Gazebo.
Needs UnityPy, numpy, Pillow and PyYAML.

  python3 world_from_unity.py --project ~/rover_simulation --scene Assets/Scenes/ARC2026.unity \
    --name arc2026 --crop -48 52 -42 58 --output out/"""

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import yaml
from PIL import Image

BUILTIN_MESHES = {
    10202: "Cube",
    10206: "Cylinder",
    10207: "Sphere",
    10209: "Plane",
    10210: "Quad",
}
# Unity -> Gazebo axes (a mirror; applied on both sides of a matrix it gives a proper transform)
P = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
TERRAIN_HEIGHT_MAX = 32766.0  # a TerrainData height sample of 1.0


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--project", required=True, help="Unity project directory")
    p.add_argument("--scene", required=True, help="scene, relative to --project")
    p.add_argument("--name", required=True, help="file name prefix, e.g. arc2026")
    p.add_argument("--output", required=True, help="output directory")
    p.add_argument(
        "--crop",
        type=float,
        nargs=4,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
        help="terrain area to export, Gazebo x/y [m] (default: the whole terrain)",
    )
    p.add_argument(
        "--ortho-res", type=float, default=0.02, help="orthophoto pixel size [m]"
    )
    p.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="regular expressions of object paths to leave out (e.g. the rover: ^/scorpio8)",
    )
    return p.parse_args()


# --- Unity YAML ---------------------------------------------------------------------------------


def load_unity_yaml(path):
    """{fileID: (class name, body dict, stripped)} of a .unity / .prefab file."""
    text = open(path, encoding="utf-8").read()
    docs = {}
    for m in re.finditer(
        r"^--- !u!\d+ &(-?\d+)( stripped)?\n(.*?)(?=^--- |\Z)", text, re.S | re.M
    ):
        fid, stripped, body = m.groups()
        d = yaml.safe_load(body) or {}
        cls = next(iter(d))
        docs[int(fid)] = (cls, d[cls] or {}, bool(stripped))
    return docs


class Assets:
    """GUID -> asset path, from the .meta files."""

    def __init__(self, project):
        self.paths = {}
        for meta in glob.glob(
            os.path.join(project, "Assets", "**", "*.meta"), recursive=True
        ):
            with open(meta, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("guid:"):
                        self.paths[line.split()[1]] = meta[: -len(".meta")]
                        break

    def path(self, guid):
        return self.paths.get(guid)

    def material(self, guid):
        """(colour rgba, texture path or None) of a .mat (built-in / package ones: white)."""
        path = self.path(guid)
        if not path or not path.endswith(".mat"):
            return [1.0, 1.0, 1.0, 1.0], None
        mat = next(b for c, b, _ in load_unity_yaml(path).values() if c == "Material")
        props = mat.get("m_SavedProperties", {})
        tex = None
        for entry in props.get("m_TexEnvs", []):
            for key in ("_MainTex", "_BaseMap"):
                if key in entry and entry[key]["m_Texture"].get("guid"):
                    tex = self.path(entry[key]["m_Texture"]["guid"])
        colour = [1.0, 1.0, 1.0, 1.0]
        for entry in props.get("m_Colors", []):
            for key in ("_Color", "_BaseColor"):
                if key in entry:
                    c = entry[key]
                    colour = [c["r"], c["g"], c["b"], c["a"]]
        return colour, tex


def quat_matrix(q):
    x, y, z, w = q["x"], q["y"], q["z"], q["w"]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def local_matrix(tf):
    m = np.eye(4)
    s = tf["m_LocalScale"]
    m[:3, :3] = quat_matrix(tf["m_LocalRotation"]) @ np.diag([s["x"], s["y"], s["z"]])
    p = tf["m_LocalPosition"]
    m[:3, 3] = [p["x"], p["y"], p["z"]]
    return m


def apply_modifications(docs, mods):
    """Applies a PrefabInstance's m_Modifications (transform and m_Name/m_IsActive) to a prefab's docs."""
    for mod in mods:
        target = mod["target"]["fileID"]
        path, value = mod["propertyPath"], mod.get("value")
        if target not in docs:
            continue
        body = docs[target][1]
        field, _, comp = path.partition(".")
        if field in ("m_LocalPosition", "m_LocalRotation", "m_LocalScale") and comp:
            body.setdefault(field, {})[comp] = float(value)
        elif field in ("m_Name",):
            body[field] = value
        elif field == "m_IsActive":
            body[field] = int(value)


class Scene:
    """Objects of a scene (prefab instances expanded): name, world matrix (Unity), mesh, materials."""

    def __init__(self, path, assets):
        self.assets = assets
        self.objects = []
        docs = load_unity_yaml(path)
        self._walk(docs, parent_matrix=None, parent_tf=0, active=True, prefix="")

    def _walk(self, docs, parent_matrix, parent_tf, active, prefix):
        transforms = {
            fid: body
            for fid, (cls, body, stripped) in docs.items()
            if cls == "Transform" and not stripped
        }
        gos = {fid: body for fid, (cls, body, _) in docs.items() if cls == "GameObject"}
        comps = {}
        for fid, (cls, body, stripped) in docs.items():
            if not stripped and "m_GameObject" in body:
                comps.setdefault(body["m_GameObject"]["fileID"], []).append((cls, body))

        def visit(tf_id, matrix_parent, active_parent, path):
            tf = transforms[tf_id]
            go = gos.get(tf["m_GameObject"]["fileID"], {})
            name = go.get("m_Name", "?")
            act = active_parent and bool(go.get("m_IsActive", 1))
            m = (
                matrix_parent if matrix_parent is not None else np.eye(4)
            ) @ local_matrix(tf)
            here = f"{path}/{name}"
            mesh, materials = None, []
            for cls, body in comps.get(tf["m_GameObject"]["fileID"], []):
                if cls == "MeshFilter":
                    mesh = body["m_Mesh"]
                elif cls == "MeshRenderer" and body.get("m_Enabled", 1):
                    materials = [x.get("guid") for x in body.get("m_Materials", [])]
            if act and mesh is not None:
                self._add(here, m, mesh, materials)
            for child in tf.get("m_Children", []):
                if child["fileID"] in transforms:
                    visit(child["fileID"], m, act, here)
            # Prefab instances parented here
            for pi_id, (cls, body, _) in docs.items():
                if (
                    cls == "PrefabInstance"
                    and body["m_Modification"]["m_TransformParent"]["fileID"] == tf_id
                ):
                    self._prefab(body, m, act, here)

        roots = [
            fid
            for fid, tf in transforms.items()
            if tf.get("m_Father", {}).get("fileID", 0) == parent_tf
        ]
        for fid in roots:
            visit(fid, parent_matrix, active, prefix)
        if parent_tf == 0:  # top-level prefab instances
            for cls, body, _ in docs.values():
                if (
                    cls == "PrefabInstance"
                    and body["m_Modification"]["m_TransformParent"]["fileID"] == 0
                ):
                    self._prefab(body, parent_matrix, active, prefix)

    def _prefab(self, inst, parent_matrix, active, prefix):
        src = self.assets.path(inst["m_SourcePrefab"]["guid"])
        mods = inst["m_Modification"]["m_Modifications"]
        if src is None:
            return
        if src.lower().endswith(".obj"):
            # A model prefab: one mesh at the instance's transform
            tf = {
                "m_LocalPosition": {"x": 0.0, "y": 0.0, "z": 0.0},
                "m_LocalRotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                "m_LocalScale": {"x": 1.0, "y": 1.0, "z": 1.0},
            }
            name, act = os.path.basename(src), active
            for mod in mods:
                field, _, comp = mod["propertyPath"].partition(".")
                if field in tf and comp:
                    tf[field][comp] = float(mod["value"])
                elif field == "m_Name":
                    name = mod["value"]
                elif field == "m_IsActive":
                    act = act and bool(int(mod["value"]))
            m = (
                parent_matrix if parent_matrix is not None else np.eye(4)
            ) @ local_matrix(tf)
            if act:
                self._add(
                    f"{prefix}/{name}",
                    m,
                    {"guid": inst["m_SourcePrefab"]["guid"], "fileID": 0},
                    [],
                )
        elif src.endswith(".prefab"):
            docs = load_unity_yaml(src)
            apply_modifications(docs, mods)
            self._walk(docs, parent_matrix, 0, active, prefix)
        # Anything else (e.g. the rover's URDF prefab, GUI) is not scenery

    def _add(self, path, m, mesh, materials):
        if mesh.get("guid", "").startswith("0000000000000000e"):
            kind = BUILTIN_MESHES.get(mesh["fileID"], f"builtin-{mesh['fileID']}")
        else:
            kind = self.assets.path(mesh["guid"])
            if kind is None or not kind.lower().endswith(".obj"):
                print(f"skipping {path}: its mesh is not an OBJ", file=sys.stderr)
                return
        self.objects.append(
            {"path": path, "matrix": m, "mesh": kind, "materials": materials}
        )


# --- Frames ---------------------------------------------------------------------------------------


def to_gazebo(m):
    """Unity world matrix -> (xyz, rpy, scale) in Gazebo's frame (rotation and scale, no shear)."""
    a = P @ m[:3, :3] @ P
    t = P @ m[:3, 3]
    scale = np.linalg.norm(a, axis=0)
    r = a / scale
    if np.abs(r.T @ r - np.eye(3)).max() > 1e-4:
        print("warning: sheared transform, scale is approximate", file=sys.stderr)
    roll = math.atan2(r[2, 1], r[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    yaw = math.atan2(r[1, 0], r[0, 0])
    return t.tolist(), [roll, pitch, yaw], scale.tolist()


def write_obj(src, dst):
    """Copies an OBJ into Gazebo's axes: (x, y, z) -> (-x, z, y), normals too; no materials."""
    out = []
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v ") or line.startswith("vn "):
                tag, *xyz = line.split()
                x, y, z = (float(v) for v in xyz[:3])
                out.append(f"{tag} {-x:.6f} {z:.6f} {y:.6f}\n")
            elif line.startswith("f ") and not any(o.startswith("f ") for o in out):
                out += ["usemtl default\n", line]
            elif line.startswith(("vt ", "f ", "o ", "g ", "s ")):
                out.append(line)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(
            f"# {os.path.basename(src)} from the Unity simulation, in Gazebo's axes\n"
        )
        f.write("mtllib default.mtl\n")
        f.writelines(out)
    # One plain material (the SDF sets the colours), so Gazebo's OBJ loader does not warn
    with open(
        os.path.join(os.path.dirname(dst), "default.mtl"), "w", encoding="utf-8"
    ) as f:
        f.write("newmtl default\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\n")


# --- Terrain --------------------------------------------------------------------------------------


def find_terrain(scene_docs):
    """(TerrainData guid, Unity position) of the scene's (first) terrain."""
    for cls, body, _ in scene_docs.values():
        if cls == "Terrain":
            go = body["m_GameObject"]["fileID"]
            guid = body["m_TerrainData"]["guid"]
            for cls2, tf, _ in scene_docs.values():
                if (
                    cls2 == "Transform"
                    and tf.get("m_GameObject", {}).get("fileID") == go
                ):
                    p = tf["m_LocalPosition"]
                    return guid, np.array([p["x"], p["y"], p["z"]])
    return None, None


def unity_guid(raw):
    """A GUID as a serialized file stores it (16 bytes) -> its .meta text form."""
    return "".join(f"{b & 0xF:x}{b >> 4:x}" for b in raw)


def load_terrain(path, assets):
    import UnityPy

    env = UnityPy.load(path)
    externals = []
    for f in env.files.values():
        externals = [unity_guid(e.guid) for e in getattr(f, "externals", [])]
    data, splats = None, {}
    for obj in env.objects:
        if obj.type.name == "TerrainData":
            data = obj.read_typetree()
        elif obj.type.name == "Texture2D":
            splats[obj.path_id] = (
                np.asarray(obj.read().image.convert("RGBA"), np.float32) / 255
            )
    hm = data["m_Heightmap"]
    res = hm["m_Resolution"]
    heights = (
        np.array(hm["m_Heights"], np.float32).reshape(res, res) / TERRAIN_HEIGHT_MAX
    )
    scale = hm["m_Scale"]
    size = np.array([scale["x"] * (res - 1), scale["y"], scale["z"] * (res - 1)])
    sd = data["m_SplatDatabase"]
    # Splat weights, rows south -> north like the heightmap (UnityPy's images are top-down)
    weights = np.concatenate(
        [splats[t["m_PathID"]][::-1] for t in sd["m_AlphaTextures"]], axis=2
    )
    layers = []
    for ref in sd["m_TerrainLayers"]:
        lpath = assets.path(externals[ref["m_FileID"] - 1])
        layer = next(iter(load_unity_yaml(lpath).values()))[1]
        tex = assets.path(layer["m_DiffuseTexture"]["guid"])
        rmin, rmax = layer["m_DiffuseRemapMin"], layer["m_DiffuseRemapMax"]
        layers.append(
            {
                "name": os.path.basename(lpath),
                "texture": tex,
                "tile": (layer["m_TileSize"]["x"], layer["m_TileSize"]["y"]),
                "offset": (layer["m_TileOffset"]["x"], layer["m_TileOffset"]["y"]),
                "remap": (
                    np.array([rmin["x"], rmin["y"], rmin["z"]], np.float32),
                    np.array([rmax["x"], rmax["y"], rmax["z"]], np.float32),
                ),
            }
        )
    return heights, size, weights[..., : len(layers)], layers


def bilinear(img, u, v):
    """Samples img (rows = v) at continuous texel coordinates, clamped."""
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1)
    v = np.clip(v, 0, h - 1)
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    fu = (u - u0)[..., None]
    fv = (v - v0)[..., None]
    return (
        img[v0, u0] * (1 - fu) * (1 - fv)
        + img[v0, u1] * fu * (1 - fv)
        + img[v1, u0] * (1 - fu) * fv
        + img[v1, u1] * fu * fv
    )


def write_grid_ply(path, xs, ys, grid):
    """A height grid (rows = ys, columns = xs) as a binary PLY of two triangles per cell."""
    gx, gy = np.meshgrid(xs, ys)
    verts = np.stack([gx, gy, grid], axis=-1).reshape(-1, 3).astype(np.float32)
    nr, nc = grid.shape
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.concatenate(
        [np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    ).astype(np.int32)
    with open(path, "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode()
        )
        f.write(verts.tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"] = 3
        rec["i"] = faces
        f.write(rec.tobytes())


def layer_textures(layers, res):
    """Each layer's tinted diffuse texture (rows = v, bottom up), box-filtered to res [m] per pixel."""
    textures = []
    for layer in layers:
        img = Image.open(layer["texture"]).convert("RGB")
        px = max(4, int(round(layer["tile"][0] / res)))
        if px < img.width:
            img = img.resize(
                (px, max(4, int(round(layer["tile"][1] / res)))), Image.BOX
            )
        t = np.asarray(img, np.float32)[::-1] / 255
        lo, hi = layer["remap"]
        textures.append(lo + t * (hi - lo))
    return textures


def bake_ortho(weights, layers, origin, size, x0, y_top, w, h, res, paint=None):
    """Orthophoto (w x h px of res [m], top-left x0, y_top) of a terrain's splat layers.

    paint(px, py, colour) may change each block of pixels afterwards."""
    textures = layer_textures(layers, res)
    out = np.zeros((h, w, 3), np.uint8)
    na = weights.shape[0]
    for row0 in range(0, h, 256):
        rows = np.arange(row0, min(h, row0 + 256))
        px, py = np.meshgrid(
            x0 + (np.arange(w) + 0.5) * res, y_top - (rows + 0.5) * res
        )
        su = (px - origin[0]) / size[0] * na - 0.5
        sv = (py - origin[2]) / size[2] * na - 0.5
        wts = bilinear(weights, su, sv)
        col = np.zeros(px.shape + (3,), np.float32)
        for k, (layer, tex) in enumerate(zip(layers, textures)):
            th, tw = tex.shape[:2]
            u = ((px - origin[0]) / layer["tile"][0] + layer["offset"][0]) * tw
            v = ((py - origin[2]) / layer["tile"][1] + layer["offset"][1]) * th
            u, v = np.mod(u - 0.5, tw), np.mod(v - 0.5, th)
            # One wrapped row and column, so bilinear sampling tiles seamlessly
            col += wts[..., k : k + 1] * bilinear(
                np.pad(tex, ((0, 1), (0, 1), (0, 0)), mode="wrap"), u, v
            )
        if paint is not None:
            col = paint(px, py, col)
        out[rows] = np.clip(col * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def export_terrain(args, scene_docs, assets, outdir):
    guid, origin = find_terrain(scene_docs)
    if guid is None:
        print("no terrain in the scene", file=sys.stderr)
        return None
    heights, size, weights, layers = load_terrain(assets.path(guid), assets)
    res = heights.shape[0]
    dx = size[0] / (res - 1)
    dz = size[2] / (res - 1)
    xs = origin[0] + np.arange(res) * dx
    zs = origin[2] + np.arange(res) * dz
    if args.crop:
        x0, x1, y0, y1 = args.crop
    else:
        x0, x1, y0, y1 = xs[0], xs[-1], zs[0], zs[-1]
    ci = np.nonzero((xs >= x0 - 1e-6) & (xs <= x1 + 1e-6))[0]
    ri = np.nonzero((zs >= y0 - 1e-6) & (zs <= y1 + 1e-6))[0]
    grid = heights[np.ix_(ri, ci)] * size[1] + origin[1]
    ply = os.path.join(outdir, f"{args.name}_terrain.ply")
    write_grid_ply(ply, xs[ci], zs[ri], grid)
    print(
        f"terrain: {len(ci)} x {len(ri)} samples ({dx:.3f} m), x {xs[ci[0]]:.2f}..{xs[ci[-1]]:.2f}, "
        f"y {zs[ri[0]]:.2f}..{zs[ri[-1]]:.2f}, z {grid.min():.2f}..{grid.max():.2f}"
    )
    for layer in layers:
        print(
            f"layer {layer['name']}: {os.path.basename(layer['texture'])}, tile {layer['tile']} m"
        )
    r = args.ortho_res
    ox0, oy_top = xs[ci[0]], zs[ri[-1]]
    w = int(round((xs[ci[-1]] - ox0) / r))
    h = int(round((oy_top - zs[ri[0]]) / r))
    out = bake_ortho(weights, layers, origin, size, ox0, oy_top, w, h, r)
    ortho = os.path.join(outdir, f"{args.name}_ortho.png")
    Image.fromarray(out).save(ortho)
    print(f"orthophoto: {w} x {h} px at {r} m, top-left ({ox0:.3f}, {oy_top:.3f})")
    return ply, ortho, (ox0, oy_top, r)


def main():
    args = parse_args()
    project = os.path.expanduser(args.project)
    assets = Assets(project)
    scene_path = os.path.join(project, args.scene)
    out = os.path.abspath(args.output)
    os.makedirs(os.path.join(out, "terrain"), exist_ok=True)
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)

    scene = Scene(scene_path, assets)
    manifest = []
    for obj in scene.objects:
        if any(re.search(e, obj["path"]) for e in args.exclude):
            continue
        xyz, rpy, scale = to_gazebo(obj["matrix"])
        entry = {"path": obj["path"], "xyz": xyz, "rpy": rpy, "scale": scale}
        if obj["mesh"].lower().endswith(".obj"):
            stem = re.sub(
                r"[^a-z0-9]+",
                "_",
                os.path.splitext(os.path.basename(obj["mesh"]))[0].lower(),
            )
            write_obj(obj["mesh"], os.path.join(out, "meshes", stem + ".obj"))
            entry["mesh"] = f"meshes/{stem}.obj"
            entry["source"] = os.path.relpath(obj["mesh"], project)
        else:
            entry["mesh"] = obj["mesh"]
        mats = []
        for guid in obj["materials"]:
            colour, tex = assets.material(guid)
            mats.append(
                {
                    "material": os.path.relpath(assets.path(guid), project)
                    if assets.path(guid)
                    else guid,
                    "colour": colour,
                    "texture": os.path.relpath(tex, project) if tex else None,
                }
            )
        entry["materials"] = mats
        manifest.append(entry)
        print(
            f"{obj['path']}: {entry['mesh']} xyz {np.round(xyz, 3).tolist()} "
            f"rpy {np.round(np.degrees(rpy), 2).tolist()} deg scale {np.round(scale, 4).tolist()}"
        )
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    result = export_terrain(
        args, load_unity_yaml(scene_path), assets, os.path.join(out, "terrain")
    )
    if result:
        ply, ortho, (x0, y_top, r) = result
        print(
            "\nnext: blender -b --factory-startup --python terrain_from_mesh.py -- "
            f"--input {ply} --ortho {ortho} --ortho-origin {x0:.4f} {y_top:.4f} --ortho-res {r} "
            f"--output <model>/meshes --name {args.name}"
        )


if __name__ == "__main__":
    main()
