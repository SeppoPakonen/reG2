#!/usr/bin/env python3
"""Generate synthetic PBR test assets for model viewer testing."""
import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = "/home/sblo/SeppoPakonen/reG2/assets/pbr/cars/test_car_01"
OUT_PATH = Path(OUT_DIR)
OUT_PATH.mkdir(parents=True, exist_ok=True)

W, H = 128, 128

# --- Albedo: simple car-shaped sprite with alpha ---
albedo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
draw = ImageDraw.Draw(albedo)
draw.ellipse([20, 30, 108, 98], fill=(180, 40, 40, 255))
draw.rectangle([35, 40, 93, 60], fill=(80, 120, 200, 220))
draw.ellipse([22, 55, 42, 75], fill=(20, 20, 20, 255))
draw.ellipse([86, 55, 106, 75], fill=(20, 20, 20, 255))
albedo.save(OUT_PATH / "test_car_01_albedo.png")

# --- Heightmap: alpha-based height ---
height = Image.new("L", (W, H), 0)
draw = ImageDraw.Draw(height)
draw.ellipse([20, 30, 108, 98], fill=200)
draw.rectangle([35, 40, 93, 60], fill=120)
draw.ellipse([22, 55, 42, 75], fill=60)
draw.ellipse([86, 55, 106, 75], fill=60)
draw.rectangle([40, 50, 88, 58], fill=180)
height = height.filter(ImageFilter.GaussianBlur(1))
height.save(OUT_PATH / "test_car_01_heightmap.png")

# --- Normalmap: derive from heightmap via Sobel-ish ---
h_arr = np.array(height, dtype=np.float32) / 255.0
gx = np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)
gy = np.roll(h_arr, -1, axis=0) - np.roll(h_arr, 1, axis=0)
nx = -gx * 10
ny = -gy * 10
nz = np.ones_like(h_arr)
mag = np.sqrt(nx*nx + ny*ny + nz*nz)
nx /= np.maximum(mag, 1e-5)
ny /= np.maximum(mag, 1e-5)
nz /= np.maximum(mag, 1e-5)
# Pack to RG16F: store normalized XY; shader reconstructs Z=sqrt(1-xx-yy)
normal_map = np.stack([nx, ny], axis=-1)  # shape (H,W,2)
# Scale from [-1,1] to [0,255] for 8-bit storage
normal_8bit = ((normal_map + 1.0) / 2.0 * 255.0).astype(np.uint8)
# Need to save as RG8 or RG16F. Let's do RG8 for compatibility
normal_img = Image.fromarray(normal_8bit, "RG")
normal_img.save(OUT_PATH / "test_car_01_normalmap.png")

# --- Roughness ---
rough = Image.new("L", (W, H), 0)
draw = ImageDraw.Draw(rough)
draw.ellipse([20, 30, 108, 98], fill=80)
draw.rectangle([35, 40, 93, 60], fill=30)
draw.ellipse([22, 55, 42, 75], fill=180)
draw.ellipse([86, 55, 106, 75], fill=180)
rough = rough.filter(ImageFilter.GaussianBlur(1))
rough.save(OUT_PATH / "test_car_01_roughness.png")

# --- Metalness ---
metal = Image.new("L", (W, H), 0)
draw = ImageDraw.Draw(metal)
draw.ellipse([20, 30, 108, 98], fill=200)
draw.rectangle([35, 40, 93, 60], fill=20)
draw.ellipse([22, 55, 42, 75], fill=100)
draw.ellipse([86, 55, 106, 75], fill=100)
metal = metal.filter(ImageFilter.GaussianBlur(1))
metal.save(OUT_PATH / "test_car_01_metalness.png")

# --- material.json ---
material = {"roughness": 0.3, "metalness": 0.8, "heightScale": 0.15}
with open(OUT_PATH / "test_car_01_material.json", "w") as f:
    json.dump(material, f, indent=2)

print(f"Generated test assets in {OUT_DIR}")