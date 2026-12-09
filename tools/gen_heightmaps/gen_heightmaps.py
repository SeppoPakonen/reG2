#!/usr/bin/env python3
"""
gen_heightmaps.py - Phase 2: Generate PBR map sets for extracted car sprites.

Input: RGBA PNG sprites from sprite_export.py, named `<model>_<rotation>.png`
(e.g. `2_00.png` for GTA2 car model 2, rotation 0 = nose up).

Output (the layout tools/gen_3d_models.py and tools/model_viewer expect):

    <output>/<model>/<model>_albedo.png       (sprite, transposed so the
    <output>/<model>/<model>_heightmap.png     car's length runs along +X
    <output>/<model>/<model>_normalmap.png     and the nose points +X,
    <output>/<model>/<model>_roughness.png     matching the test cars)
    <output>/<model>/<model>_metalness.png
    <output>/<model>/<model>_material.json

Height comes from the alpha channel (blurred, so sprite edges bevel);
the normal map is derived from that heightfield. Bodywork is smooth and
metallic inside the silhouette.

Usage:
    python3 tools/gen_heightmaps/gen_heightmaps.py --input assets/extracted/sprites/ \
        --output assets/pbr/cars/ [--model car_02]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def make_heightmap(alpha):
    """Height from alpha: opaque car body high, transparent surround low."""
    height = alpha.filter(ImageFilter.GaussianBlur(1.5))
    return height


def make_normalmap(height):
    """Tangent-space normal map from the heightfield (Sobel gradient).

    Stored as RGB with B=255; the viewer uploads the RG channels it needs.
    """
    h = np.array(height, dtype=np.float32) / 255.0
    gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nx, ny = -gx * 10, -gy * 10
    nz = np.ones_like(h)
    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= np.maximum(mag, 1e-5)
    ny /= np.maximum(mag, 1e-5)
    rgb = np.dstack([(np.stack([nx, ny], axis=-1) + 1.0) / 2.0 * 255.0,
                     np.full(h.shape, 255, np.float32)]).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def process_sprite(src, out_dir):
    """Write one model's PBR set under out_dir/<model>/. Returns model name."""
    stem = Path(src).stem                       # e.g. "2_00"
    model_id = stem.rsplit("_", 1)[0]           # e.g. "2"
    model = f"car_{int(model_id):02d}" if model_id.isdigit() else model_id

    img = Image.open(src).convert("RGBA")
    # GTA2 rotation-0 sprites are portrait with the nose up; rotate 90 deg
    # clockwise so length runs along sprite X and the nose points +X,
    # like the synthetic test cars.
    if img.height > img.width:
        img = img.transpose(Image.Transpose.ROTATE_270)  # 90 deg clockwise: nose up -> +X

    alpha = img.split()[3]
    model_dir = Path(out_dir) / model
    model_dir.mkdir(parents=True, exist_ok=True)

    img.save(model_dir / f"{model}_albedo.png")
    height = make_heightmap(alpha)
    height.save(model_dir / f"{model}_heightmap.png")
    make_normalmap(height).save(model_dir / f"{model}_normalmap.png")
    # Satin bodywork inside the silhouette (roughness ~0.55, metalness
    # ~0.35): glossier values blow out to white under the viewer's light.
    alpha.point(lambda a: 255 - int(a * 115 / 255)).filter(
        ImageFilter.GaussianBlur(1)).save(model_dir / f"{model}_roughness.png")
    alpha.point(lambda a: int(a * 90 / 255)).filter(
        ImageFilter.GaussianBlur(1)).save(model_dir / f"{model}_metalness.png")
    material = {"roughness": 0.55, "metalness": 0.35, "heightScale": 0.15}
    with open(model_dir / f"{model}_material.json", "w") as f:
        json.dump(material, f, indent=2)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of extracted PNG sprites")
    parser.add_argument("--output", required=True, help="Output directory for PBR assets (e.g. assets/pbr/cars)")
    parser.add_argument("--model", default=None, help="Only process this model (e.g. car_02)")
    args = parser.parse_args()

    inp_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(f for f in os.listdir(inp_dir) if f.endswith(".png"))
    print(f"Found {len(png_files)} PNG sprite files in {inp_dir}")

    models = []
    for fname in png_files:
        src = inp_dir / fname
        stem = Path(src).stem
        model_id = stem.rsplit("_", 1)[0]
        model = f"car_{int(model_id):02d}" if model_id.isdigit() else model_id
        if args.model and model != args.model:
            continue
        models.append(process_sprite(src, out_dir))
        print(f"[ok] {model} -> {out_dir / model}")

    manifest = {
        "tool": "gen_heightmaps",
        "method": "alpha_heightfield",
        "input": str(inp_dir),
        "models": models,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"PBR generation complete: {len(models)} models written to {out_dir}")


if __name__ == "__main__":
    main()
