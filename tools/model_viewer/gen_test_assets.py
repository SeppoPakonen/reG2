#!/usr/bin/env python3
"""Generate synthetic PBR test assets for model viewer testing.

Writes one subdirectory per test car under assets/pbr/cars/, each with
albedo/heightmap/normalmap/roughness/metalness PNGs (128x128) and a
material.json. test_car_01 is the original reference asset; the rest are
variants (colour, proportions, material) so the viewer's model cycling
(Left/Right) has something to switch between.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent.parent / "assets" / "pbr" / "cars"
W, H = 128, 128


def generate(name, body_color, cabin_color, body_box, cabin_box, wheel_boxes,
             wheel_color=(20, 20, 20, 255),
             rough_body=80, rough_cabin=30, rough_wheel=180,
             metal_body=200, metal_cabin=20, metal_wheel=100,
             boxy=False, material=None):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)

    def body(draw, img_kind):
        if boxy:
            draw.rounded_rectangle(body_box, radius=10, fill=img_kind)
        else:
            draw.ellipse(body_box, fill=img_kind)

    # --- Albedo: car-shaped sprite with alpha ---
    albedo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(albedo)
    body(draw, body_color)
    draw.rectangle(cabin_box, fill=cabin_color)
    for wb in wheel_boxes:
        draw.ellipse(wb, fill=wheel_color)
    albedo.save(out / f"{name}_albedo.png")

    # --- Heightmap: alpha/shape-based height ---
    height = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(height)
    body(draw, 200)
    draw.rectangle(cabin_box, fill=120)
    for wb in wheel_boxes:
        draw.ellipse(wb, fill=60)
    x0, y0, x1, y1 = cabin_box
    draw.rectangle([x0 + 5, y0 + 10, x1 - 5, y0 + 18], fill=180)
    height = height.filter(ImageFilter.GaussianBlur(1))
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
    for fname, fills in (("roughness", (rough_body, rough_cabin, rough_wheel)),
                         ("metalness", (metal_body, metal_cabin, metal_wheel))):
        img = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(img)
        body(draw, fills[0])
        draw.rectangle(cabin_box, fill=fills[1])
        for wb in wheel_boxes:
            draw.ellipse(wb, fill=fills[2])
        img = img.filter(ImageFilter.GaussianBlur(1))
        img.save(out / f"{name}_{fname}.png")

    # --- material.json ---
    material = material or {"roughness": 0.3, "metalness": 0.8, "heightScale": 0.15}
    with open(out / f"{name}_material.json", "w") as f:
        json.dump(material, f, indent=2)
    print(f"[ok] {name} -> {out}")


# test_car_01: the original reference asset (unchanged recipe).
generate(
    "test_car_01",
    body_color=(180, 40, 40, 255), cabin_color=(80, 120, 200, 220),
    body_box=[20, 30, 108, 98], cabin_box=[35, 40, 93, 60],
    wheel_boxes=[[22, 55, 42, 75], [86, 55, 106, 75]],
    material={"roughness": 0.3, "metalness": 0.8, "heightScale": 0.15},
)

# test_car_02: blue sedan, larger cabin, glossier paint.
generate(
    "test_car_02",
    body_color=(40, 80, 200, 255), cabin_color=(200, 220, 255, 220),
    body_box=[18, 28, 110, 100], cabin_box=[32, 36, 96, 64],
    wheel_boxes=[[20, 58, 40, 78], [88, 58, 108, 78]],
    rough_body=60, rough_cabin=40, rough_wheel=200,
    metal_body=180, metal_cabin=10, metal_wheel=80,
    material={"roughness": 0.25, "metalness": 0.9, "heightScale": 0.15},
)

# test_car_03: green hatchback, shorter body, matte paint.
generate(
    "test_car_03",
    body_color=(50, 170, 80, 255), cabin_color=(30, 60, 40, 220),
    body_box=[24, 34, 104, 92], cabin_box=[38, 42, 90, 62],
    wheel_boxes=[[26, 56, 44, 74], [84, 56, 102, 74]],
    rough_body=120, rough_cabin=60, rough_wheel=220,
    metal_body=100, metal_cabin=30, metal_wheel=60,
    material={"roughness": 0.5, "metalness": 0.4, "heightScale": 0.12},
)

# test_car_04: yellow boxy taxi, square wheels, high metalness body.
generate(
    "test_car_04",
    body_color=(230, 180, 30, 255), cabin_color=(30, 30, 40, 230),
    body_box=[22, 32, 106, 96], cabin_box=[36, 38, 92, 64],
    wheel_boxes=[[24, 60, 42, 80], [86, 60, 104, 80]],
    wheel_color=(15, 15, 15, 255),
    rough_body=90, rough_cabin=50, rough_wheel=190,
    metal_body=220, metal_cabin=15, metal_wheel=90,
    boxy=True,
    material={"roughness": 0.35, "metalness": 0.7, "heightScale": 0.18},
)

# test_car_05: purple coupe, low wide body, polished metal.
generate(
    "test_car_05",
    body_color=(140, 50, 180, 255), cabin_color=(220, 200, 255, 200),
    body_box=[16, 36, 112, 92], cabin_box=[40, 44, 80, 62],
    wheel_boxes=[[22, 54, 40, 72], [88, 54, 106, 72]],
    rough_body=40, rough_cabin=25, rough_wheel=160,
    metal_body=240, metal_cabin=25, metal_wheel=110,
    material={"roughness": 0.2, "metalness": 0.95, "heightScale": 0.1},
)

print(f"Generated test assets under {ROOT}")
