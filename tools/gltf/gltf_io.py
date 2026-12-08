"""gltf_io.py - minimal glTF 2.0 binary (.glb) writer and reader.

No external dependencies (Python stdlib only).
Supports a single mesh with attributes POSITION, NORMAL, TEXCOORD_0 and an index buffer.

API:
    make_glb(positions, normals, texcoords, indices, material) -> bytes
    read_glb(path) -> (json_dict, bin_data)

Data (flat lists):
    positions: [x0,y0,z0, x1,y1,z1, ...]  (3 per vertex)
    normals:   [x0,y0,z0, ...] or None
    texcoords: [u0,v0, u1,v1, ...] (2 per vertex) or None
    indices:   [i0,j0,k0, ...] (3 per triangle)

material: dict with keys: name, roughness, metalness, base_color
"""

import json
import struct


# ---- chunk writing ----

def _json_chunk(obj):
    text = json.dumps(obj, separators=(',', ':')).encode('utf-8')
    return struct.pack('<II', len(text), 0x4E4F534A) + text


def _bin_chunk(data):
    return struct.pack('<II', len(data), 0x004E4942) + data


def write_glb(positions, normals, texcoords, indices, material):
    n_pos = len(positions) // 3 if positions else 0
    n_norm = len(normals) // 3 if normals else 0
    n_uv = len(texcoords) // 2 if texcoords else 0
    n_idx = len(indices) // 3 if indices else 0

    # Binary buffer layout:
    # [0, n_pos*3)      -> POSITION (VEC3 floats)
    # [n_pos*3, ...)    -> NORMAL (VEC3 floats)
    # [.., n_uv*2)      -> TEXCOORD_0 (VEC2 floats)
    # [.., n_idx*2)     -> indices (uint16)
    bin_parts = []
    bin_parts.append(struct.pack(f'<{len(positions)}f', *positions) if n_pos > 0 else b'')
    if n_norm > 0:
        bin_parts.append(struct.pack(f'<{len(normals)}f', *normals))
    if n_uv > 0:
        bin_parts.append(struct.pack(f'<{len(texcoords)}f', *texcoords))
    if n_idx > 0:
        bin_parts.append(struct.pack(f'<{len(indices)}H', *indices))
    bin_data = b''.join(bin_parts)

    # accessors: index by attribute name
    acc_pos = None
    acc_norm = None
    acc_uv = None
    acc_idx = None

    accessors = []
    buffer_views = []

    def add_acc(name, comp_type, count, acc_type, byte_stride, n_items, n_comp, target):
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": sum(len(p) for p in bin_parts[:bv_idx]),
            "byteStride": byte_stride,
            "target": target,
        })
        acc_idx_local = len(accessors)
        accessors.append({
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        })
        return acc_idx_local

    if n_pos > 0:
        acc_pos = add_acc("POSITION", 5126, n_pos, "VEC3", 12, n_pos, 3, 34962)
    if n_norm > 0:
        acc_norm = add_acc("NORMAL", 5126, n_norm, "VEC3", 12, n_norm, 3, 34962)
    if n_uv > 0:
        acc_uv = add_acc("TEXCOORD_0", 5126, n_uv, "VEC2", 8, n_uv, 2, 34962)
    if n_idx > 0:
        acc_idx = add_acc("indices", 5123, n_idx, "SCALAR", 2, n_idx, 1, 34962)

    attrs = {}
    if acc_pos is not None: attrs["POSITION"] = acc_pos
    if acc_norm is not None: attrs["NORMAL"] = acc_norm
    if acc_uv is not None: attrs["TEXCOORD_0"] = acc_uv

    prim = {"attributes": attrs}
    if acc_idx is not None:
        prim["indices"] = acc_idx

    material_json = {
        "name": material.get("name", "car_material"),
        "pbrMetallicRoughness": {
            "baseColorFactor": material.get("base_color", [1.0, 1.0, 1.0, 1.0]),
            "metallicFactor": material.get("metalness", 1.0),
            "roughnessFactor": material.get("roughness", 0.3),
        }
    }

    gltf = {
        "asset": {"version": "2.0", "generator": "reG2-gen_3d_models"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "car"}],
        "meshes": [{"primitives": [prim]}],
        "materials": [material_json],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_chunk = _json_chunk(gltf)
    bin_chunk = _bin_chunk(bin_data)
    total_len = 12 + len(json_chunk) + len(bin_chunk)
    header = struct.pack('<III', 0x46546C67, 2, total_len)
    return header + json_chunk + bin_chunk


def read_glb(path):
    """Read a glTF binary (.glb) file. Returns (gltf_dict, bin_data)."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) < 12:
        raise ValueError("file too small")
    magic, version, length = struct.unpack('<III', data[:12])
    if magic != 0x46546C67:
        raise ValueError("Not a glb file (bad magic 0x%08x)" % magic)
    if version != 2:
        raise ValueError(f"Unsupported glb version {version}")
    pos = 12
    json_data = None
    bin_data = None
    while pos + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack('<II', data[pos:pos+8])
        chunk = data[pos+8:pos+8+chunk_len]
        if chunk_type == 0x4E4F534A:  # 'JSON'
            json_data = chunk
        elif chunk_type == 0x004E4942:  # 'BIN'
            bin_data = chunk
        pos += 8 + chunk_len
    if json_data is None:
        raise ValueError("Missing JSON chunk")
    gltf = json.loads(json_data.decode('utf-8'))
    return gltf, bin_data
