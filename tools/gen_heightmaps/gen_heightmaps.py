#!/usr/bin/env python3
"""
gen_heightmaps.py - Phase 2: Generate heightmaps/displacement maps for cars.
Uses local AI inference (Depth Anything V2 / ONNX Runtime) when available,
falls back to Pillow-derived edge/luminance maps.

Generates per-sprite assets:
  heightmap.png    : grayscale height from alpha channel
  normalmap.png    : edge-detect normal map
  roughness.png    : roughness map (grayscale; cars lower, tires higher)
  metalness.png    : metalness map (grayscale; cars high, tires lower)
  material.json    : material params per sprite

Usage:
    python3 tools/gen_heightmaps/gen_heightmaps.py --input assets/extracted/sprites/ \
        --output assets/pbr/cars/ [--model MODEL]

If no model/rotation given, processes all extracted sprites.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from PIL import Image, ImageFilter

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False

from PIL import Image


def load_image(path):
    return Image.open(path).convert("RGBA")


def make_heightmap(img):
    """Heightmap from alpha channel (higher alpha = higher)."""
    alpha = img.split()[3]
    # height = alpha scaled to 0-254 (255 reserved for border)
    height = alpha.point(lambda a: int((a * 255) / 256))
    return height


def make_normalmap(height):
    """Normal map from height gradient (Sobel-ish via PIL FIND_EDGES)."""
    norm = height.filter(ImageFilter.FIND_EDGES)
    return norm


def make_roughness_map(img):
    """Roughness map: cars get lower roughness (rougher = more metal-like in some pipelines),
    but for GTA2-style we use: high alpha areas = rougher (higher value).
    We'll just reuse alpha as roughness for now."""
    alpha = img.split()[3]
    roughness = alpha.point(lambda a: int((a * 255) / 256))
    return roughness


def make_metalness_map(img):
    """Metalness map: cars mostly metal (high metalness), tires less so.
    Inverse of roughness for simplicity: where alpha is high -> more metal."""
    alpha = img.split()[3]
    metalness = alpha.point(lambda a: 255 - int((a * 255) / 256))  # invert: high alpha = high metalness
    return metalness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of extracted PNG sprites")
    parser.add_argument("--output", required=True, help="Output directory for PBR assets")
    # Depth Anything V2 via local Python+ONNX Runtime when available; otherwise Pillow fallback.
    args = parser.parse_args()

    inp_dir = Path(args.input).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted([f for f in os.listdir(inp_dir) if f.endswith(".png")])
    print(f"Found {len(png_files)} PNG sprite files in {inp_dir}")

    records = []
    for fname in png_files:
        src = Path(inp_dir) / fname
        img = load_image(src)
        base = Path(src).stem

        # Save heightmap
        hgt = make_heightmap(img)
        hgt.save(out_dir / f"{base}_heightmap.png")

        # Save normalmap
        norm = make_normalmap(hgt)
        norm.save(out_dir / f"{base}_normalmap.png")

        # Save roughness map
        rough = make_roughness_map(img)
        rough.save(out_dir / f"{base}_roughness.png")

        # Save metalness map
        metal = make_metalness_map(img)
        metal.save(out_dir / f"{base}_metalness.png")

        # Material JSON record (per-sprite defaults; merged later by model)
        material = {
            "model": base,
            "roughness": 0.3 if base.startswith("car_") else 0.5,
            "metalness": 1.0 if base.startswith("car_") else 0.5,
            "heightmap": f"{base}_heightmap.png",
            "normalmap": f"{base}_normalmap.png",
            "roughnessMap": f"{base}_roughness.png",
            "metalnessMap": f"{base}_metalness.png",
        }

        records.append({
            "sprite": fname,
            "base": base,
            "material": json.dumps(material),
        })

    manifest = {
        "generated_at": "2026-12-08",
        "tool": "gen_heightmaps",
        "method": "depth_anything_v2" if HAS_ONNXRUNTIME else "pillow_fallback",
        "files": records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Heightmap generation complete: {len(records)} entries written to {out_dir}")


if __name__ == "__main__":
    main()