#!/usr/bin/env python3
"""
gen_3d_models.py - Phase 10 Task 16: Generate coarse 3D car meshes from sprite heightmaps.

Reads PBR assets from assets/pbr/cars/<model>/ (albedo/heightmap/normalmap/roughness/metalness),
tessellates the billboard quad into an NxM grid (default 5x5 ~50 polys), displaces vertices
by the heightmap, computes normals from height gradients, UV-unwraps from sprite coords,
bakes PBR texture info, writes .glb + material.json per car model.

Usage:
    python3 tools/gen_3d_models.py --input assets/pbr/cars --output <cache_dir> \
        [--grid 5] [--height-scale 0.2] [--model MODEL]

No external dependencies beyond numpy + PIL.
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gltf'))
from gltf_io import write_glb, read_glb


# ---------------- image loading ----------------

def load_grayscale(path):
    img = Image.open(path).convert('L')
    return np.array(img, dtype=np.float32) / 255.0


def load_rgba(path):
    img = Image.open(path).convert('RGBA')
    return np.array(img, dtype=np.float32) / 255.0


# ---------------- pixel sampling ----------------

def world_to_pixel(wx, wy, width, height):
    px = (wx / width + 0.5) * width
    py = (wy / height + 0.5) * height
    return px, py


def sample_grid(grid, x, y):
    """Bilinear sample of 2D array at float coords x,y in [0, size-1]. Grid shape (H, W)."""
    h, w = grid.shape
    x = min(max(x, 0.0), float(w - 1))
    y = min(max(y, 0.0), float(h - 1))
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (
        grid[y0, x0] * (1 - fx) * (1 - fy)
        + grid[y0, x1] * fx * (1 - fy)
        + grid[y1, x0] * (1 - fx) * fy
        + grid[y1, x1] * fx * fy
    )


# ---------------- mesh generation ----------------

def content_bbox(alpha_grid, width, height):
    """Pixel bbox (x0, y0, x1, y1) of opaque sprite content, or full sprite."""
    if alpha_grid is None:
        return 0.0, 0.0, float(width - 1), float(height - 1)
    mask = alpha_grid > 0.1
    if not mask.any():
        return 0.0, 0.0, float(width - 1), float(height - 1)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return float(cols[0]), float(rows[0]), float(cols[-1]), float(rows[-1])


def generate_mesh(width, height, grid, height_grid, height_scale, alpha_grid=None):
    """Build a closed displaced-slab mesh over the sprite's content bbox.

    world coordinates (Y-up, as glTF):
        x: sprite X centered on the sprite, covering the content bbox
        y: heightmap * height_scale (up); the flat bottom polygon sits at y=0
        z: sprite Y centered on the sprite, covering the content bbox

    A top-down sprite thus lies flat on the XZ ground plane: sprite X is
    the car's length, sprite Y its width (wheels on both sides resting on
    the ground), and the heightmap relief rises toward the sky (+Y).
    Emitting (x, spriteY, height) instead rolls the car 90 degrees onto
    its side in any Y-up viewer.

    The slab is closed: displaced top grid, a flat bottom polygon at y=0
    (reversed winding, normals -Y), and a perimeter skirt joining top edge
    to bottom edge with outward normals - a single heightfield sheet reads
    as hollow/paper-thin from any side angle.

    Returns (positions, normals, texcoords, indices, bbox) flat lists + bbox.
    """
    n = grid
    m = grid
    bx0, by0, bx1, by1 = content_bbox(alpha_grid, width, height)

    # Grid columns/rows in world units, spanning only the content bbox so
    # the skirt hugs the car silhouette instead of the transparent margin.
    xs = [(bx0 - width / 2.0) + (i / (n - 1)) * (bx1 - bx0) for i in range(n)]
    ys = [(by0 - height / 2.0) + (j / (m - 1)) * (by1 - by0) for j in range(m)]

    positions = []
    for j in range(m):
        for i in range(n):
            wx = xs[i]
            wy = ys[j]
            px, py = world_to_pixel(wx, wy, width, height)
            h = sample_grid(height_grid, px, py)
            wh = h * height_scale
            positions.extend([wx, wh, wy])

    normals = compute_normals(height_grid, width, height, positions, xs, ys, n, m, height_scale)

    texcoords = []
    for j in range(m):
        for i in range(n):
            u = xs[i] / width + 0.5
            v = ys[j] / height + 0.5
            texcoords.extend([u, v])

    # Winding [v00,v01,v10] faces +Y after the (x, height, spriteY) swizzle:
    # (v01-v00)=+Z, (v10-v00)=+X, and ZxX=+Y.
    indices = []
    for j in range(m - 1):
        for i in range(n - 1):
            v00 = j * n + i
            v10 = j * n + (i + 1)
            v01 = (j + 1) * n + i
            v11 = (j + 1) * n + (i + 1)
            indices.extend([v00, v01, v10, v10, v01, v11])

    # Bottom polygon: flat grid at y=0, reversed winding (faces -Y).
    bottom_base = len(positions) // 3
    for j in range(m):
        for i in range(n):
            positions.extend([xs[i], 0.0, ys[j]])
            normals.extend([0.0, -1.0, 0.0])
            texcoords.extend([xs[i] / width + 0.5, ys[j] / height + 0.5])
    for j in range(m - 1):
        for i in range(n - 1):
            v00 = bottom_base + j * n + i
            v10 = bottom_base + j * n + (i + 1)
            v01 = bottom_base + (j + 1) * n + i
            v11 = bottom_base + (j + 1) * n + (i + 1)
            indices.extend([v00, v10, v01, v10, v11, v01])

    # Perimeter skirt: top edge down to the bottom polygon, outward normals.
    loop = ([(i, 0) for i in range(n)]
            + [(n - 1, j) for j in range(1, m)]
            + [(i, m - 1) for i in range(n - 2, -1, -1)]
            + [(0, j) for j in range(m - 2, 0, -1)])
    cx = 0.5 * (xs[0] + xs[-1])
    cz = 0.5 * (ys[0] + ys[-1])
    skirt_top_base = len(positions) // 3
    for (i, j) in loop:
        src = (j * n + i) * 3
        ox, oz = positions[src] - cx, positions[src + 2] - cz
        ln = math.sqrt(ox * ox + oz * oz) or 1.0
        ox, oz = ox / ln, oz / ln
        positions.extend([positions[src], positions[src + 1], positions[src + 2]])
        normals.extend([ox, 0.0, oz])
        texcoords.extend([texcoords[(j * n + i) * 2], texcoords[(j * n + i) * 2 + 1]])
    skirt_bot_base = len(positions) // 3
    for (i, j) in loop:
        src = (j * n + i) * 3
        ox, oz = positions[src] - cx, positions[src + 2] - cz
        ln = math.sqrt(ox * ox + oz * oz) or 1.0
        ox, oz = ox / ln, oz / ln
        positions.extend([positions[src], 0.0, positions[src + 2]])
        normals.extend([ox, 0.0, oz])
        texcoords.extend([texcoords[(j * n + i) * 2], texcoords[(j * n + i) * 2 + 1]])
    for k in range(len(loop)):
        a = k
        b = (k + 1) % len(loop)
        ta, tb = skirt_top_base + a, skirt_top_base + b
        ba, bb = skirt_bot_base + a, skirt_bot_base + b
        indices.extend([ta, tb, ba, tb, bb, ba])

    return positions, normals, texcoords, indices, (bx0, by0, bx1, by1)


def compute_normals(height_grid, width, height, positions, xs, ys, n, m, height_scale):
    """Compute per-vertex normals from displaced height field using central differences."""
    normals = []
    hg = height_grid
    dx_world = (xs[-1] - xs[0]) / max(1, n - 1)
    dy_world = (ys[-1] - ys[0]) / max(1, m - 1)
    for j in range(m):
        for i in range(n):
            # Height at center and neighbors
            px, py = world_to_pixel(xs[i], ys[j], width, height)
            h_c = sample_grid(hg, px, py)

            if i + 1 < n:
                px_r, _ = world_to_pixel(xs[i + 1], ys[j], width, height)
                h_r = sample_grid(hg, px_r, py)
            else:
                h_r = h_c
            if i - 1 >= 0:
                px_l, _ = world_to_pixel(xs[i - 1], ys[j], width, height)
                h_l = sample_grid(hg, px_l, py)
            else:
                h_l = h_c
            if j + 1 < m:
                _, py_d = world_to_pixel(xs[i], ys[j + 1], width, height)
                h_d = sample_grid(hg, px, py_d)
            else:
                h_d = h_c
            if j - 1 >= 0:
                _, py_u = world_to_pixel(xs[i], ys[j - 1], width, height)
                h_u = sample_grid(hg, px, py_u)
            else:
                h_u = h_c

            dzdx = ((h_r - h_l) / (2.0 * dx_world)) * height_scale
            dzdy = ((h_d - h_u) / (2.0 * dy_world)) * height_scale

            # Normal = normalize(-dzdx, 1, -dzdy): height is +Y (up), sprite Y is +Z
            nz = -dzdy
            nx = -dzdx
            ny = 1.0
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length > 1e-5:
                normals.extend([nx / length, ny / length, nz / length])
            else:
                normals.extend([0.0, 1.0, 0.0])
    return normals


# ---------------- main processing ----------------

def process_model(model_dir, out_dir, grid, height_scale):
    """Generate .glb for a model from its PBR assets in model_dir.
    Writes to out_dir / model_name / {model_name}.glb and material meta JSON.
    Returns meta dict (or None if skipped)."""
    model_name = os.path.basename(model_dir)

    def find(name):
        return os.path.join(model_dir, f"{model_name}_{name}.png")

    albedo_path = find("albedo")
    heightmap_path = find("heightmap")
    normalmap_path = find("normalmap")
    roughness_path = find("roughness")
    metalness_path = find("metalness")
    material_path = find("material.json")

    if not os.path.exists(heightmap_path):
        print(f"[skip] {model_name}: no heightmap")
        return None

    # Cache check: does out_dir/model_name/model_name.glb already exist?
    glb_path = os.path.join(out_dir, model_name, f"{model_name}.glb")
    if os.path.exists(glb_path):
        print(f"[cache] {model_name} -> {glb_path} (already generated)")
        return {"model": model_name, "cached": True}

    # Load dimensions + alpha (content bbox) from albedo if available
    alpha_grid = None
    if os.path.exists(albedo_path):
        albedo = Image.open(albedo_path).convert('RGBA')
        w, h = albedo.size
        alpha_grid = np.array(albedo, dtype=np.float32)[:, :, 3] / 255.0
    else:
        hm = Image.open(heightmap_path).convert('L')
        w, h = hm.size

    height_grid = load_grayscale(heightmap_path)

    positions, normals, texcoords, indices, bbox = generate_mesh(
        w, h, grid, height_grid, height_scale, alpha_grid)

    material = {"roughness": 0.3, "metalness": 1.0, "base_color": [1.0, 1.0, 1.0, 1.0]}
    if os.path.exists(material_path):
        try:
            with open(material_path) as f:
                m = json.load(f)
            material["roughness"] = m.get("roughness", material["roughness"])
            material["metalness"] = m.get("metalness", material["metalness"])
            material["base_color"] = [1.0, 1.0, 1.0, 1.0]
        except Exception as e:
            print(f"[warn] {model_name}: bad material.json: {e}")

    glb_bytes = write_glb(positions, normals, texcoords, indices, material)

    model_out = os.path.join(out_dir, model_name)
    os.makedirs(model_out, exist_ok=True)

    glb_path = os.path.join(model_out, f"{model_name}.glb")
    with open(glb_path, 'wb') as f:
        f.write(glb_bytes)

    # RMSH sidecar (fast-load binary for viewer/engine)
    bin_path = os.path.join(model_out, f"{model_name}.bin")
    write_rmsh(bin_path, positions, normals if normals else None,
               texcoords if texcoords else None, indices,
               material.get("roughness", 0.3), material.get("metalness", 1.0))

    meta = {
        "model": model_name,
        "grid": grid,
        "height_scale": height_scale,
        "width": w,
        "height": h,
        "vertices": len(positions) // 3,
        "triangles": len(indices) // 3,
        "content_bbox": list(bbox),
        "albedo": os.path.basename(albedo_path) if os.path.exists(albedo_path) else None,
        "heightmap": os.path.basename(heightmap_path),
        "normalmap": os.path.basename(normalmap_path) if os.path.exists(normalmap_path) else None,
        "roughness": os.path.basename(roughness_path) if os.path.exists(roughness_path) else None,
        "metalness": os.path.basename(metalness_path) if os.path.exists(metalness_path) else None,
        "material": material,
    }
    meta_path = os.path.join(model_out, f"{model_name}.json")
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"[ok] {model_name}: {len(positions)//3} verts, {len(indices)//3} tris -> {glb_path}")
    return meta


# ---------------- main CLI ----------------

def write_rmsh(path, positions, normals, texcoords, indices, roughness, metalness):
    """Write a minimal .bin sidecar for the reG2 model viewer/engine.

    Format: header + [positions(n*3)] [normals(n*3 if hasNormals)] [texcoords(n*2 if hasTexcoords)] [indices(t*3 u32)].
    Positions/normals are Y-up (x=spriteX, y=height, z=spriteY), same as the .glb.
    Header: magic 'RMSH', version 1, vertexCount, indexCount, hasNormals, hasTexcoords, roughness, metalness.
    """
    n_verts = len(positions) // 3
    n_idx = len(indices)  # number of u32 indices (triangles * 3)

    has_normals = normals is not None and len(normals) > 0
    has_texcoords = texcoords is not None and len(texcoords) > 0

    header = struct.pack(
        '<4sIIIBBff',
        b'RMSH',    # magic
        1,         # version
        n_verts,   # vertexCount
        n_idx,     # indexCount (triangles*3)
        has_normals,  # 0/1
        has_texcoords,  # 0/1
        roughness, metalness
    )

    data = header
    # positions: vertexCount * 3 f32
    data += struct.pack(f'<{n_verts * 3}f', *positions)
    if has_normals:
        data += struct.pack(f'<{n_verts * 3}f', *normals)
    if has_texcoords:
        data += struct.pack(f'<{n_verts * 2}f', *texcoords)
    # indices: indexCount u32
    data += struct.pack(f'<{len(indices)}I', *indices)

    with open(path, 'wb') as f:
        f.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of PBR car model dirs (assets/pbr/cars)")
    parser.add_argument("--output", required=True, help="Output dir (per-user cache; e.g. ~/.cache/reG2/models)")
    parser.add_argument("--grid", type=int, default=5, help="Tessellation grid size (default 5 => ~50 polys)")
    parser.add_argument("--height-scale", type=float, default=0.2, help="Height displacement multiplier")
    parser.add_argument("--model", default=None, help="Single model name to process")
    args = parser.parse_args()

    inp_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = sorted([d for d in inp_dir.iterdir() if d.is_dir()])
    if args.model:
        model_dirs = [d for d in model_dirs if d.name == args.model]

    print(f"Found {len(model_dirs)} model dirs in {inp_dir}")
    count = 0
    for md in model_dirs:
        try:
            result = process_model(str(md), str(out_dir), args.grid, args.height_scale)
            if result:
                count += 1
        except Exception as e:
            print(f"[fail] {md.name}: {e}")

    print(f"Generated {count}/{len(model_dirs)} models in {out_dir}")


if __name__ == "__main__":
    main()
