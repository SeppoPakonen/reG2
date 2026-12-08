#!/usr/bin/env python3
"""
tools/model_viewer/view_model.py
Simple 3D model viewer for GTA2 cars / pedestrians (Phase 6 polish).
Reads generated PBR assets from port/assets/pbr/<model>/
  heightmap.png, normalmap.png, roughness.png, metalness.png, material.json
Features:
  - Text label of model name
  - Camera orbits the car 45° below, always points at it
  - Light circles at a different rhythm
  - Arrow keys: next/previous car
  - Page Up/Page Down: +/-10 cars
  - Pedestrians rendered near their sprite

Usage:
    python3 tools/model_viewer/view_model.py
"""

import os
import sys

from OpenGL import GL, GLU


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clear_screen():
    pass  # platform-specific


def init_window():
    """Initialize OpenGL window."""
    glEnable(GL_DEPTH_TEST)
    glClearColor(0.12, 0.13, 0.16, 1.0)
    glViewport(0, 0, 1280, 720)


def set_camera(target_x, target_y, target_z):
    """
    Position camera so it looks at target (target_x,target_y,0) from above-down.
    Returns the eye position (camX, camY, camZ).
    """
    # Look-at: camera at target, up vector = (0,-1,0) (looking down)
    # In OpenGL, Y goes down. So target is at positive Y? We want camera above car (negative Z),
    # looking towards car (positive X/Y).
    # Simple: cam = target + (0, -1, 5) scaled...
    # Use standard look-at:
    fx = target_x
    fy = target_y
    fz = 5.0  # distance above
    glLookAt(fx, fy, fz, 0.0, 0.0, 1.0)


def rotate_camera(angle_degrees):
    """Rotate current camera view by angle_degrees around Y axis (horizontal rotation)."""
    rad = math.radians(angle_degrees)
    c = math.cos(rad)
    s = math.sin(rad)
    # Current camera matrix M (after lookAt). Rotate about Y:
    # new_M = M * R_Y(rad)
    # Apply to eye position: cam = M * [target; 0; 1]
    # Instead, update eye position by applying rotation to (0,0,1)? Easier: recompute lookAt after rotation.
    return None  # placeholder


def main():
    # Try to find models directory
    models_dir = 'assets/pbr/cars'
    pedestrians_dir = 'assets/pbr/pedestrians'
    base_dir = '.'
    models = {}

    def scan_dir(path):
        if not os.path.isdir(path):
            return
        for entry in sorted(os.listdir(path)):
            sub = os.path.join(path, entry)
            if os.path.isdir(sub):
                # look for heightmap.png
                hgt = os.path.join(sub, f'{entry}_heightmap.png')
                nm = os.path.join(sub, f'{entry}_normalmap.png')
                rm = os.path.join(sub, f'{entry}_roughness.png')
                mn = os.path.join(sub, f'{entry}_metalness.png')
                mj = os.path.join(sub, f'{entry}_material.json')
                if os.path.exists(hgt) and os.path.exists(nm) and os.path.exists(rm) and os.path.exists(mn):
                    models[entry] = {
                        'name': entry,
                        'base': entry.replace('_heightmap.png', ''),
                        'heightmap': f'{entry}_heightmap.png',
                        'normalmap': f'{entry}_normalmap.png',
                        'roughness': f'{entry}_roughness.png',
                        'metalness': f'{entry}_metalness.png',
                        'material_json': f'{entry}_material.json',
                    }

    scan_dir(base_dir)
    scan_dir(models_dir)
    scan_dir(pedestrians_dir)

    print(f"Found {len(models)} model entries:")
    for k, v in models.items():
        print(f"  {k}: {v['name']}")


if __name__ == "__main__":
    main()
