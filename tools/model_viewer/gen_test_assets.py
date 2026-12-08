#!/usr/bin/env python3
"""Generate synthetic top-down PBR test assets for the model viewer.

Writes one subdirectory per test car under assets/pbr/cars/, each with
albedo/heightmap/normalmap/roughness/metalness PNGs (128x128), drawn as a
TOP-DOWN car sprite (the GTA2 view): rounded-rectangle body, roof with
windshield/rear-glass bands, four corner wheels, headlights and taillights.
The heightmap has the roof as the raised bump, wheels low, glass slightly
below roof level, so the tessellated model is a bumpy top-down slab.
Five variants (colour, proportions, material) so the viewer's model
cycling (Left/Right) has something to switch between.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent.parent / "assets" / "pbr" / "cars"
W, H = 128, 128


def lighten(rgb, f=1.12):
    return tuple(min(255, int(c * f)) for c in rgb[:3]) + rgb[3:]


def car_shapes(draw, spec, fills):
    """Draw one map of the car. fills: dict with body/roof/glass/wheel/light/sign
    fill values (colour tuple for albedo, gray level for the L maps)."""
    x0, y0, x1, y1 = spec["body"]
    draw.rounded_rectangle(spec["body"], radius=spec["radius"], fill=fills["body"])

    # Wheels first (body overlaps their inner edge afterwards? no: wheels protrude,
    # so draw them after the body but they only cover the protruding part visually
    # because the body fill is drawn under them at the overlap).
    for wb in spec["wheels"]:
        draw.rounded_rectangle(wb, radius=3, fill=fills["wheel"])

    # Roof
    draw.rounded_rectangle(spec["roof"], radius=8, fill=fills["roof"])
    # Glass bands front (right) and rear (left) of the roof
    rx0, ry0, rx1, ry1 = spec["roof"]
    draw.rectangle([rx1, ry0 + 3, rx1 + 7, ry1 - 3], fill=fills["glass"])
    draw.rectangle([rx0 - 7, ry0 + 3, rx0, ry1 - 3], fill=fills["glass"])

    # Headlights (front edge) and taillights (rear edge)
    if fills.get("headlight") is not None:
        draw.rectangle([x1 - 5, y0 + 9, x1 - 1, y0 + 17], fill=fills["headlight"])
        draw.rectangle([x1 - 5, y1 - 17, x1 - 1, y1 - 9], fill=fills["headlight"])
        draw.rectangle([x0 + 1, y0 + 9, x0 + 5, y0 + 17], fill=fills["taillight"])
        draw.rectangle([x0 + 1, y1 - 17, x0 + 5, y1 - 9], fill=fills["taillight"])

    # Taxi sign on the roof
    if spec.get("taxi_sign"):
        sx = (rx0 + rx1) // 2 - 6
        sy = (ry0 + ry1) // 2 - 5
        draw.rounded_rectangle([sx, sy, sx + 12, sy + 10], radius=2, fill=fills["sign"])


def wheel_boxes(body, inset=16):
    x0, y0, x1, y1 = body
    w, h = 12, 10
    return [
        [x0 + inset, y0 - 4, x0 + inset + w, y0 + h - 4],          # rear-left (top)
        [x1 - inset - w, y0 - 4, x1 - inset, y0 + h - 4],          # front-left
        [x0 + inset, y1 - h + 4, x0 + inset + w, y1 + 4],          # rear-right
        [x1 - inset - w, y1 - h + 4, x1 - inset, y1 + 4],          # front-right
    ]


def generate(name, body_color, body_box, roof_box, radius=14, taxi_sign=False,
             rough_body=70, metal_body=200,
             material=None):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    spec = {
        "body": body_box,
        "roof": roof_box,
        "radius": radius,
        "wheels": wheel_boxes(body_box),
        "taxi_sign": taxi_sign,
    }
    glass_rgb = (35, 45, 60, 255)

    # --- Albedo ---
    albedo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(albedo)
    car_shapes(draw, spec, {
        "body": body_color, "roof": lighten(body_color), "glass": glass_rgb,
        "wheel": (18, 18, 18, 255),
        "headlight": (240, 230, 180, 255), "taillight": (200, 30, 30, 255),
        "sign": (20, 20, 20, 255),
    })
    albedo.save(out / f"{name}_albedo.png")

    # --- Heightmap: roof highest, glass just below, wheels low ---
    height = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(height)
    car_shapes(draw, spec, {
        "body": 150, "roof": 220, "glass": 185, "wheel": 60,
        "headlight": 150, "taillight": 150, "sign": 245,
    })
    height = height.filter(ImageFilter.GaussianBlur(1.5))
    height.save(out / f"{name}_heightmap.png")

    # --- Normalmap: derive from heightmap (Sobel-ish); pack RG8 ---
    h_arr = np.array(height, dtype=np.float32) / 255.0
    gx = np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)
    gy = np.roll(h_arr, -1, axis=0) - np.roll(h_arr, 1, axis=0)
    nx, ny = -gx * 10, -gy * 10
    nz = np.ones_like(h_arr)
    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= np.maximum(mag, 1e-5)
    ny /= np.maximum(mag, 1e-5)
    normal_8bit = (((np.stack([nx, ny], axis=-1) + 1.0) / 2.0) * 255.0).astype(np.uint8)
    # Stored as RGB with B=255 (the viewer uploads RG from the decoded RGBA;
    # Pillow no longer supports a native 2-channel "RG" mode).
    rgb = np.dstack([normal_8bit, np.full(normal_8bit.shape[:2], 255, np.uint8)])
    Image.fromarray(rgb, "RGB").save(out / f"{name}_normalmap.png")

    # --- Roughness / metalness ---
    for fname, fills in (
        ("roughness", {"body": rough_body, "roof": max(10, rough_body - 15), "glass": 25,
                       "wheel": 205, "headlight": 35, "taillight": 35, "sign": 60}),
        ("metalness", {"body": metal_body, "roof": metal_body, "glass": 40,
                       "wheel": 60, "headlight": 120, "taillight": 120, "sign": 30}),
    ):
        img = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(img)
        car_shapes(draw, spec, fills)
        img = img.filter(ImageFilter.GaussianBlur(1))
        img.save(out / f"{name}_{fname}.png")

    # --- material.json ---
    material = material or {"roughness": 0.3, "metalness": 0.8, "heightScale": 0.15}
    with open(out / f"{name}_material.json", "w") as f:
        json.dump(material, f, indent=2)
    print(f"[ok] {name} -> {out}")


# test_car_01: red sedan.
generate(
    "test_car_01",
    body_color=(180, 40, 40, 255),
    body_box=[14, 38, 114, 90], roof_box=[48, 45, 82, 83],
    material={"roughness": 0.3, "metalness": 0.8, "heightScale": 0.15},
)

# test_car_02: blue wagon (longer, longer roof).
generate(
    "test_car_02",
    body_color=(40, 80, 200, 255),
    body_box=[10, 36, 118, 92], roof_box=[44, 43, 90, 85], radius=12,
    rough_body=55, metal_body=190,
    material={"roughness": 0.25, "metalness": 0.9, "heightScale": 0.15},
)

# test_car_03: green hatchback (shorter, roof extends to the rear).
generate(
    "test_car_03",
    body_color=(50, 170, 80, 255),
    body_box=[20, 36, 110, 92], roof_box=[46, 43, 100, 85],
    rough_body=120, metal_body=110,
    material={"roughness": 0.5, "metalness": 0.4, "heightScale": 0.12},
)

# test_car_04: yellow taxi (boxy body, roof sign).
generate(
    "test_car_04",
    body_color=(230, 180, 30, 255),
    body_box=[16, 36, 112, 92], roof_box=[48, 44, 82, 84], radius=7,
    taxi_sign=True,
    rough_body=90, metal_body=220,
    material={"roughness": 0.35, "metalness": 0.7, "heightScale": 0.18},
)

# test_car_05: purple coupe (short, wide, small roof, polished).
generate(
    "test_car_05",
    body_color=(140, 50, 180, 255),
    body_box=[18, 40, 110, 88], roof_box=[52, 47, 78, 81], radius=16,
    rough_body=40, metal_body=240,
    material={"roughness": 0.2, "metalness": 0.95, "heightScale": 0.1},
)

print(f"Generated top-down test assets under {ROOT}")
