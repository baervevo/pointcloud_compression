"""The arc2026 world's terrain and structure meshes, from the Unity simulation's ARC2026 scene.

On top of world_from_unity.py (same requirements): shrinks the field to a floor and berm KEEP beyond
the fencing line, repaints the fencing line clean and smoothed (also written as fence_area.csv),
shrinks the lava tube and its trench by TUBE_SHRINK (printing the lava_tube model's new poses), and
bakes the scene's scale and box-projected UVs into the structure OBJs.

  python3 arc2026_field.py --project ~/rover_simulation --models ../models --output ~/.cache/arc2026_build"""

import argparse
import contextlib
import io
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world_from_unity as wfu  # noqa: E402

SCENE = "Assets/Scenes/ARC2026.unity"
FENCE_LAYER = "NewLayer.terrainlayer"
KEEP = 2.0  # Unity terrain kept out to this far beyond the fencing line [m]
BLEND = 1.5  # ... blended into the new floor over this distance [m]
FLOOR_MARGIN = 6.0  # flat floor out to here beyond the fencing line [m]
BERM_HEIGHT = 3.0  # [m]
BERM_WIDTH = 4.5  # [m]
HALF = 32.0  # half the side of the terrain square around the fencing area's centre [m]
HARMONICS = 6
LINE_WIDTH = 0.3  # [m]
LINE_COLOUR = np.array([0.10, 0.36, 0.80], np.float32)
TUBE_GROUP = "/Real tubsko"  # the scene's lava tube group
TUBE_MESH = TUBE_GROUP + "/Tuba v3"
TUBE_SHRINK = 0.8  # lava tube (and its trench) scale against the scene's
TUBE_MARGIN = (
    1.0  # terrain scaled with the tube: its footprint (plan view) plus this [m]
)
FOOTPRINT_RES = 0.2  # raster of that footprint [m]
LAVA_TUBE_MODEL_POSE = (
    -10.2,
    13.41,
    0.0,
    -0.871333,
)  # x y z yaw of model://lava_tube in the world
STRUCTURE_TILE = 1.0  # regolith texture tile on the structures [m]
TEXTURE_PX = 512  # regolith texture size (one tile)
# Structure meshes: Unity OBJ, model file, scale the scene gives it (Gazebo axes)
STRUCTURES = [
    (
        "Assets/Meshes/Tuba v3.obj",
        "lava_tube/meshes/lava_tube.obj",
        (1.1414 * TUBE_SHRINK,) * 3,
    ),
    (
        "Assets/Meshes/AIRLOCK BETTER.obj",
        "airlock/meshes/airlock_corridor.obj",
        (1.0, 0.4, 0.9),
    ),
    ("Assets/Meshes/Iglo.obj", "airlock/meshes/airlock_dome.obj", (2.9,) * 3),
]


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--project", required=True, help="Unity project directory")
    p.add_argument("--models", required=True, help="scorpio_sim_worlds/models")
    p.add_argument(
        "--output", required=True, help="directory for the terrain .ply and orthophoto"
    )
    p.add_argument(
        "--ortho-res", type=float, default=0.02, help="orthophoto pixel size [m]"
    )
    return p.parse_args()


# --- Fencing line ---------------------------------------------------------------------------------


def fit_circle(x, y):
    a = np.c_[2 * x, 2 * y, np.ones_like(x)]
    cx, cy, c = np.linalg.lstsq(a, x ** 2 + y ** 2, rcond=None)[0]
    return cx, cy, math.sqrt(c + cx ** 2 + cy ** 2)


def fencing_line(weight, origin, size):
    """Centre and radius function r(angle) of the painted line: a fitted circle, then a Fourier series."""
    na = weight.shape[0]
    mask = weight > 0.3

    def shift_all(m, op):
        out = m.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                out = op(out, np.roll(np.roll(m, dr, 0), dc, 1))
        return out

    filled = shift_all(mask, np.logical_and)
    for _ in range(3):
        filled = shift_all(filled, np.logical_or)
    rows, cols = np.nonzero(mask & ~filled)
    x = origin[0] + (cols + 0.5) * size[0] / na
    y = origin[2] + (rows + 0.5) * size[2] / na
    cx, cy, radius = fit_circle(x, y)
    keep = np.abs(np.hypot(x - cx, y - cy) - radius) < 4.0
    cx, cy, radius = fit_circle(x[keep], y[keep])
    x, y = x[keep], y[keep]
    ang = np.arctan2(y - cy, x - cx)
    r = np.hypot(x - cx, y - cy)
    centres, radii = [], []
    for a0 in np.radians(np.arange(0, 360, 2)):
        m = np.abs((ang - a0 + math.pi) % (2 * math.pi) - math.pi) < math.radians(1)
        if m.any():
            centres.append(a0)
            radii.append(np.median(r[m]))
    centres = np.array(centres)
    basis = [np.ones_like(centres)]
    for k in range(1, HARMONICS + 1):
        basis += [np.cos(k * centres), np.sin(k * centres)]
    coef = np.linalg.lstsq(np.stack(basis, 1), np.array(radii), rcond=None)[0]

    def radius_at(a):
        out = coef[0] * np.ones_like(a)
        for k in range(1, HARMONICS + 1):
            out = out + coef[2 * k - 1] * np.cos(k * a) + coef[2 * k] * np.sin(k * a)
        return out

    resid = np.array(radii) - radius_at(centres)
    print(
        f"fencing line: centre ({cx:.2f}, {cy:.2f}), radius {coef[0]:.2f} "
        f"({radius_at(np.linspace(0, 2 * math.pi, 361)).min():.2f}.."
        f"{radius_at(np.linspace(0, 2 * math.pi, 361)).max():.2f}), "
        f"painted line within {np.abs(resid).max():.2f} m of the smoothed one"
    )
    return (cx, cy), radius_at


def remove_layer(weights, k):
    """Splat weights with layer k removed and the others filled in from around, renormalized."""
    mask = weights[..., k] > 0.002
    mask = mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0)
    mask = mask | np.roll(mask, 1, 1) | np.roll(mask, -1, 1)
    g = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2)
    g /= g.sum()

    def blur(a):
        a = np.apply_along_axis(lambda v: np.convolve(v, g, mode="same"), 0, a)
        return np.apply_along_axis(lambda v: np.convolve(v, g, mode="same"), 1, a)

    known = (~mask).astype(np.float32)
    out = weights.copy()
    out[..., k] = 0
    norm = blur(known)
    for j in range(weights.shape[2]):
        if j != k:
            filled = blur(weights[..., j] * known) / np.maximum(norm, 1e-6)
            out[..., j] = np.where(mask, filled, weights[..., j])
    total = out.sum(axis=2, keepdims=True)
    return out / np.maximum(total, 1e-6)


# --- Structures -----------------------------------------------------------------------------------


def obj_vertices(src):
    """An OBJ's vertices in Gazebo's axes ((x, y, z) -> (-x, z, y))."""
    out = []
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                x, y, z = (float(v) for v in line.split()[1:4])
                out.append((-x, z, y))
    return np.array(out)


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def footprint(verts, faces, margin):
    """inside(x, y): whether points lie within margin of the mesh's plan view."""
    lo = verts[:, :2].min(0) - margin - FOOTPRINT_RES
    n = np.ceil(
        (verts[:, :2].max(0) + margin + FOOTPRINT_RES - lo) / FOOTPRINT_RES
    ).astype(int)
    grid = np.zeros((n[1], n[0]), bool)
    for f in faces:
        for i in range(1, len(f) - 1):
            a, b, c = verts[[f[0], f[i], f[i + 1]], :2]
            steps = (
                int(
                    max(np.linalg.norm(b - a), np.linalg.norm(c - a))
                    / (FOOTPRINT_RES / 2)
                )
                + 2
            )
            u, v = np.meshgrid(np.linspace(0, 1, steps), np.linspace(0, 1, steps))
            k = u + v <= 1
            pts = a + np.outer(u[k], b - a) + np.outer(v[k], c - a)
            ij = ((pts - lo) / FOOTPRINT_RES).astype(int)
            grid[ij[:, 1], ij[:, 0]] = True
    rad = int(math.ceil(margin / FOOTPRINT_RES))
    dil = np.zeros_like(grid)
    for dr in range(-rad, rad + 1):
        for dc in range(-rad, rad + 1):
            if dr * dr + dc * dc <= rad * rad:
                dil |= np.roll(np.roll(grid, dr, 0), dc, 1)

    def inside(x, y):
        i = ((y - lo[1]) / FOOTPRINT_RES).astype(int)
        j = ((x - lo[0]) / FOOTPRINT_RES).astype(int)
        ok = (i >= 0) & (i < n[1]) & (j >= 0) & (j < n[0])
        out = np.zeros(np.shape(x), bool)
        out[ok] = dil[i[ok], j[ok]]
        return out

    return inside


def obj_faces(src):
    out = []
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("f "):
                out.append([int(c.split("/")[0]) - 1 for c in line.split()[1:]])
    return out


def lava_tube_layout(project, assets, floor):
    """The tube's footprint test, its scaling centre and the lava_tube model's new poses."""
    with contextlib.redirect_stderr(
        io.StringIO()
    ):  # its notes on the rover prefab's meshes
        scene = wfu.Scene(os.path.join(project, SCENE), assets)
    objs = {o["path"]: o for o in scene.objects}
    xyz, rpy, scale = wfu.to_gazebo(objs[TUBE_MESH]["matrix"])
    v = obj_vertices(os.path.join(project, STRUCTURES[0][0])) * scale
    w = (rot_rpy(*rpy) @ v.T).T + xyz
    inside = footprint(
        w, obj_faces(os.path.join(project, STRUCTURES[0][0])), TUBE_MARGIN
    )
    (x0, y0), (x1, y1) = w[:, :2].min(0), w[:, :2].max(0)
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, floor])
    mx, my, mz, myaw = LAVA_TUBE_MODEL_POSE
    c, s = math.cos(myaw), math.sin(myaw)
    poses = {}
    for path, o in objs.items():
        if not path.startswith(TUBE_GROUP + "/") or path.endswith("/AR Tag"):
            continue
        p, r, _ = wfu.to_gazebo(o["matrix"])
        p = centre + TUBE_SHRINK * (np.array(p) - centre)
        d = p - (mx, my, mz)
        rel = (c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2])
        yaw = (r[2] - myaw + math.pi) % (2 * math.pi) - math.pi
        poses[path[len(TUBE_GROUP) + 1 :]] = (rel, (r[0], r[1], yaw))
    print(
        f"lava tube: x {x0:.2f}..{x1:.2f}, y {y0:.2f}..{y1:.2f}, scaled by "
        f"{TUBE_SHRINK} about ({centre[0]:.2f}, {centre[1]:.2f}, {centre[2]:.3f}); lava_tube model poses:"
    )
    for name, (rel, r) in poses.items():
        print(f"  {name}: {' '.join(f'{a:.4f}' for a in (*rel, *r))}")
    return inside, centre, poses


def convert_structure(src, dst, scale):
    """A Unity OBJ in Gazebo's axes, scaled, with box-projected UVs in metres / STRUCTURE_TILE."""
    verts, normals, faces = [], [], []
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                x, y, z = (float(v) for v in t[1:4])
                verts.append(np.array([-x, z, y]) * scale)
            elif t[0] == "vn":
                x, y, z = (float(v) for v in t[1:4])
                n = (
                    np.array([-x, z, y]) / scale
                )  # normals transform with the inverse scale
                normals.append(n / np.linalg.norm(n))
            elif t[0] == "f":
                corners = []
                for c in t[1:]:
                    parts = c.split("/")
                    vn = int(parts[2]) - 1 if len(parts) > 2 and parts[2] else None
                    corners.append((int(parts[0]) - 1, vn))
                faces.append(corners)
    verts = np.array(verts)
    out_vt, out_f = [], []
    for corners in faces:
        p = verts[[c[0] for c in corners]]
        n = np.zeros(3)
        for i in range(1, len(p) - 1):  # polygon normal (Newell-like, by fan)
            n += np.cross(p[i] - p[0], p[i + 1] - p[0])
        axis = int(np.argmax(np.abs(n)))
        a, b = [i for i in range(3) if i != axis]
        refs = []
        for (vi, vni), q in zip(corners, p):
            out_vt.append((q[a] / STRUCTURE_TILE, q[b] / STRUCTURE_TILE))
            vt = len(out_vt)
            refs.append(
                f"{vi + 1}/{vt}/{vni + 1}" if vni is not None else f"{vi + 1}/{vt}"
            )
        out_f.append("f " + " ".join(refs))
    with open(dst, "w", encoding="utf-8") as f:
        f.write(
            f'# "{os.path.basename(src)}" from the Unity simulation (rover_simulation), made by '
            "tools/arc2026_field.py:\n# in Gazebo axes ((x, y, z) -> (-x, z, y)), the scene's scale "
            f"{' '.join(f'{s:g}' for s in scale)} baked in, box-projected UVs at "
            f"{STRUCTURE_TILE:g} m\nmtllib default.mtl\n"
        )
        f.writelines(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in verts)
        f.writelines(f"vt {u:.5f} {v:.5f}\n" for u, v in out_vt)
        f.writelines(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n" for n in normals)
        f.write("usemtl default\n")
        f.writelines(line + "\n" for line in out_f)
    lo, hi = verts.min(0), verts.max(0)
    print(
        f"{dst}: {len(verts)} vertices, {len(faces)} faces, "
        f"{hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} x {hi[2] - lo[2]:.2f} m"
    )


def regolith_texture(weights, layers, inside):
    """One STRUCTURE_TILE tile of the plain floor, from the layers' median weights."""
    w = np.median(weights[inside], axis=0)
    tex = np.zeros((TEXTURE_PX, TEXTURE_PX, 3), np.float32)
    used = []
    for wk, layer in zip(w, layers):
        if wk < 0.01:
            continue
        if layer["tile"] != (STRUCTURE_TILE, STRUCTURE_TILE):
            print(
                f"  regolith: {layer['name']} (weight {wk:.2f}) left out, its tile differs"
            )
            continue
        img = (
            Image.open(layer["texture"])
            .convert("RGB")
            .resize((TEXTURE_PX,) * 2, Image.BOX)
        )
        lo, hi = layer["remap"]
        tex += wk * (lo + np.asarray(img, np.float32) / 255 * (hi - lo))
        used.append((layer["name"], round(float(wk), 2)))
    tex /= sum(wk for _, wk in used)
    print(f"regolith texture from {used}")
    return Image.fromarray(np.clip(tex * 255 + 0.5, 0, 255).astype(np.uint8))


def main():
    args = parse_args()
    project = os.path.expanduser(args.project)
    models = os.path.abspath(args.models)
    out = os.path.abspath(os.path.expanduser(args.output))
    os.makedirs(out, exist_ok=True)
    assets = wfu.Assets(project)
    guid, origin = wfu.find_terrain(wfu.load_unity_yaml(os.path.join(project, SCENE)))
    heights, size, weights, layers = wfu.load_terrain(assets.path(guid), assets)
    k_fence = next(i for i, layer in enumerate(layers) if layer["name"] == FENCE_LAYER)
    (cx, cy), radius_at = fencing_line(weights[..., k_fence], origin, size)

    # Terrain: Unity's heights near the fencing area, the new floor and berm beyond
    res = heights.shape[0]
    xs = origin[0] + np.arange(res) * size[0] / (res - 1)
    ys = origin[2] + np.arange(res) * size[2] / (res - 1)
    ci = np.nonzero(np.abs(xs - cx) <= HALF)[0]
    ri = np.nonzero(np.abs(ys - cy) <= HALF)[0]
    unity = heights[np.ix_(ri, ci)] * size[1] + origin[1]
    gx, gy = np.meshgrid(xs[ci], ys[ri])
    r = np.hypot(gx - cx, gy - cy)
    beyond = r - radius_at(np.arctan2(gy - cy, gx - cx))
    floor = float(np.median(unity[r < 10]))
    berm = np.clip((beyond - FLOOR_MARGIN) / BERM_WIDTH, 0, 1)
    new = floor + BERM_HEIGHT * (1 - np.cos(math.pi * berm)) / 2
    t = np.clip((beyond - KEEP) / BLEND, 0, 1)
    t = t * t * (3 - 2 * t)
    # The tube's trench, scaled with it; leftover footprint around it is floor
    inside, tc, _ = lava_tube_layout(project, assets, floor)
    sx = tc[0] + (gx - tc[0]) / TUBE_SHRINK
    sy = tc[1] + (gy - tc[1]) / TUBE_SHRINK
    src_in = inside(sx, sy)
    here_in = inside(gx, gy)
    hsrc = wfu.bilinear(
        heights[..., None] * size[1] + origin[1],
        (sx - origin[0]) / size[0] * (res - 1),
        (sy - origin[2]) / size[2] * (res - 1),
    )[..., 0]
    unity = np.where(
        src_in,
        floor + TUBE_SHRINK * (hsrc - floor),
        np.where(here_in, floor, unity),
    )
    grid = (1 - t) * unity + t * new
    ply = os.path.join(out, "arc2026_terrain.ply")
    wfu.write_grid_ply(ply, xs[ci], ys[ri], grid)
    print(
        f"terrain: {len(ci)} x {len(ri)} samples, x {xs[ci[0]]:.2f}..{xs[ci[-1]]:.2f}, "
        f"y {ys[ri[0]]:.2f}..{ys[ri[-1]]:.2f}, z {grid.min():.2f}..{grid.max():.2f}, floor {floor:.3f}"
    )

    # Orthophoto without the painted band, with the clean line
    clean = remove_layer(weights, k_fence)
    rr = args.ortho_res
    x0, y_top = xs[ci[0]], ys[ri[-1]]
    w = int(round((xs[ci[-1]] - x0) / rr))
    h = int(round((y_top - ys[ri[0]]) / rr))

    def paint(px, py, col):
        d = np.abs(np.hypot(px - cx, py - cy) - radius_at(np.arctan2(py - cy, px - cx)))
        a = np.clip((LINE_WIDTH / 2 - d) / rr + 0.5, 0, 1)[..., None]
        # Paint on the ground: keeps a little of its grain
        grain = col.mean(axis=2, keepdims=True) / max(float(col.mean()), 1e-3)
        return col * (1 - a) + a * LINE_COLOUR * (0.85 + 0.15 * grain)

    ortho = os.path.join(out, "arc2026_ortho.png")
    Image.fromarray(
        wfu.bake_ortho(clean, layers, origin, size, x0, y_top, w, h, rr, paint)
    ).save(ortho)
    print(f"orthophoto: {w} x {h} px at {rr} m, top-left ({x0:.4f}, {y_top:.4f})")

    with open(os.path.join(models, "arc2026", "fence_area.csv"), "w") as f:
        f.write(
            "# ARC2026 fencing area: the centreline of the blue line painted on the arc2026 terrain\n"
            f"# ({LINE_WIDTH:g} m wide), every 2 degrees around its centre ({cx:.2f}, {cy:.2f}), in the arc2026\n"
            "# world frame [m]. Closed polygon; the area for fencing is inside it. Made by\n"
            "# tools/arc2026_field.py from the Unity scene's hand-painted line, smoothed.\n"
            "x,y\n"
        )
        for a in np.radians(np.arange(0, 360, 2)):
            rad = float(radius_at(np.array([a]))[0])
            f.write(f"{cx + rad * math.cos(a):.3f},{cy + rad * math.sin(a):.3f}\n")

    # Structures, and their texture
    for src, dst, scale in STRUCTURES:
        convert_structure(
            os.path.join(project, src), os.path.join(models, dst), np.array(scale)
        )
    na = weights.shape[0]
    sx, sy = np.meshgrid(
        origin[0] + (np.arange(na) + 0.5) * size[0] / na,
        origin[2] + (np.arange(na) + 0.5) * size[2] / na,
    )
    sr = np.hypot(sx - cx, sy - cy) - radius_at(np.arctan2(sy - cy, sx - cx))
    texture = regolith_texture(weights, layers, sr < -1.0)
    for model in ("lava_tube",):
        texture.save(
            os.path.join(models, model, "materials", "textures", "regolith.jpg"),
            quality=90,
        )

    print(
        "\nnext: blender -b --factory-startup --python terrain_from_mesh.py -- "
        f"--input {ply} --ortho {ortho} --ortho-origin {x0:.4f} {y_top:.4f} --ortho-res {rr} "
        f"--texture-res {rr} --output {models}/arc2026/meshes --name arc2026"
    )


if __name__ == "__main__":
    main()
