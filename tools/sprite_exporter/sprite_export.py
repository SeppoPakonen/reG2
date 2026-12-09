#!/usr/bin/env python3
"""
sprite_exporter.py - Build-time extraction tool (Phase 1).
Parses GTA2 .sty files to dump car sprites as derived PNG assets.
Reads .sty chunks: GBST header, CARI, SPRX, SPRB, PALB, PALX, PPAL, SPRG, DELX, DELS.
Writes PNG + manifest JSON to assets/extracted/sprites/.
Run via CMake target in tools/sprite_exporter/CMakeLists.txt.

Usage:
    python3 tools/sprite_exporter/sprite_export.py <sty_file> [--model MODEL] [--rotation ROT]
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from PIL import Image

# --- Type aliases matching GTA2 types ---
u8 = 'B'
u16 = 'H'
u32 = 'I'
s16 = 'h'
s32 = 'i'

# --- Constants from Source/gtx_0x106C.hpp ---
# sprite_index SPRX entry: u32 offset, u8 width, u8 height, s16 pad6
SPRX_ENTRY_FMT = '<IBBh'
SPRX_ENTRY_SIZE = struct.calcsize(SPRX_ENTRY_FMT)  # 8 bytes (32-bit)

# car_info fixed fields (0x0-0xD = 14 bytes). Then: remap[num_remaps], num_doors, doors[2*num_doors]
CAR_INFO_FMT = '<BBBBBBBBBBBBBB'  # 14 bytes: model,sprite,w,h,num_remaps,passengers,wreck,rating,
# front_wheel_offset,rear_wheel_offset,front_window_offset,rear_window_offset,info_flags,info_flags_2
CAR_INFO_FIXED_SIZE = struct.calcsize(CAR_INFO_FMT)  # should be 14

# palette_base (PALB chunk): 8 u16 = 16 bytes
PALB_FMT = '<8H'
PALB_SIZE = struct.calcsize(PALB_FMT)  # 16

# sprite_base (SPRB chunk): mCar, mPed, mCodeObj, mMapObj, mUser, mFont = 6 u16 = 12 bytes
SPRB_FMT = '<6H'
SPRB_SIZE = struct.calcsize(SPRB_FMT)  # 12

# Physical palette index lookup table size
PALX_COUNT = 16384

# delta_entry base: s16 mWhichSprite, u8 mDeltaCount, u8 mPad3 + 2*s16 mDelta = 4+2*delta_count bytes
DELX_ENTRY_BASE_FMT = '<hBB'


def read_u8(f): return struct.unpack('B', f.read(1))[0]


def read_u16(f): return struct.unpack('<H', f.read(2))[0]


def read_s16(f): return struct.unpack('<h', f.read(2))[0]


def read_u32(f): return struct.unpack('<I', f.read(4))[0]


def read_c_string(f, max_len=256):
    data = bytearray()
    for _ in range(max_len):
        b = f.read(1)
        if not b or b == b'\x00':
            break
        data.extend(b)
    return data.decode('ascii', errors='replace')


def parse_sty(filepath):
    """
    Parse GTA2 .sty file and extract all car-related data.
    Returns dict with car_info, sprite_index, sprite_base, palette_base,
    palette_index, physical_palettes, sprite_graphics, delta entries.
    """
    with open(filepath, 'rb') as f:
        # File header (Source/chunk.hpp file_header): char[4] type + u16 version = 6 bytes.
        file_header_data = f.read(6)
        if len(file_header_data) < 6:
            raise ValueError("File too small for header")
        ftype, fver = struct.unpack('<4sH', file_header_data)
        if ftype != b'GBST':
            raise ValueError(f"Invalid file type: {ftype!r}, expected GBST")
        if fver != 700:
            raise ValueError(f"Invalid version: {fver}, expected 700")

        # Accumulators
        raw_car_info = []  # before BuildCarInfoContainer processing
        sprite_index_list = []
        sprite_base1 = None  # mSpriteBase1 from SPRB
        palette_base1 = None  # mPaletteBase1 from PALB
        palette_index_list = []
        physical_palettes_data = b''
        sprite_graphics_data = b''
        delta_entries = []
        delta_store_data = b''

        while True:
            chunk_header_data = f.read(8)
            if len(chunk_header_data) < 8:
                break
            ctype, csize = struct.unpack('<4si', chunk_header_data)
            ctype_str = ctype.decode('ascii', errors='replace').strip('\x00')
            if csize == 0:
                continue
            chunk_data = f.read(csize)
            if len(chunk_data) < csize:
                raise ValueError(f"Chunk {ctype_str}: expected {csize} bytes, got {len(chunk_data)}")

            if ctype_str == 'CARI':
                # Parse all car_info entries in this chunk
                offset = 0
                while offset + CAR_INFO_FIXED_SIZE <= csize:
                    car_data = struct.unpack(CAR_INFO_FMT, chunk_data[offset:offset+CAR_INFO_FIXED_SIZE])
                    car = {
                        'model': car_data[0],
                        'sprite': car_data[1],
                        'w': car_data[2],
                        'h': car_data[3],
                        'num_remaps': car_data[4],
                        'passengers': car_data[5],
                        'wreck': car_data[6],
                        'rating': car_data[7],
                        'front_wheel_offset': car_data[8],
                        'rear_wheel_offset': car_data[9],
                        'front_window_offset': car_data[10],
                        'rear_window_offset': car_data[11],
                        'info_flags': car_data[12],
                        'info_flags_2': car_data[13],
                    }
                    # remap array (num_remaps bytes) at offset 0xE
                    remap_start = offset + CAR_INFO_FIXED_SIZE
                    if car['num_remaps'] > 0 and remap_start + car['num_remaps'] <= csize:
                        car['remap'] = list(chunk_data[remap_start:remap_start + car['num_remaps']])
                    else:
                        car['remap'] = []
                    
                    # num_doors byte
                    door_byte_off = remap_start + car['num_remaps']
                    if door_byte_off < csize:
                        car['num_doors'] = chunk_data[door_byte_off]
                    else:
                        car['num_doors'] = 0
                    
                    # doors array (2 bytes each): rx, ry
                    doors_start = door_byte_off + 1
                    doors_end = doors_start + car['num_doors'] * 2
                    car['doors'] = []
                    for d in range(car['num_doors']):
                        if doors_end <= csize:
                            car['doors'].append({
                                'rx': chunk_data[doors_start + d * 2],
                                'ry': chunk_data[doors_start + d * 2 + 1],
                            })
                    
                    raw_car_info.append(car)
                    
                    # Advance to next car_info entry (same size as current)
                    total_entry_size = CAR_INFO_FIXED_SIZE + car['num_remaps'] + 1 + car['num_doors'] * 2
                    offset += total_entry_size

            elif ctype_str == 'SPRX':
                # sprite_index entries: [u32 offset, u8 width, u8 height, s16 pad6]
                if csize % SPRX_ENTRY_SIZE != 0:
                    raise ValueError(f"SPRX size {csize} not multiple of {SPRX_ENTRY_SIZE}")
                count = csize // SPRX_ENTRY_SIZE
                for i in range(count):
                    entry_data = chunk_data[i*SPRX_ENTRY_SIZE:(i+1)*SPRX_ENTRY_SIZE]
                    off, w, h, pad = struct.unpack(SPRX_ENTRY_FMT, entry_data)
                    sprite_index_list.append({
                        'index': i,
                        'offset': off,
                        'width': w,
                        'height': h,
                        'pad6': pad,
                    })

            elif ctype_str == 'SPRB':
                if csize != SPRB_SIZE:
                    raise ValueError(f"SPRB size {csize} != {SPRB_SIZE}")
                sprite_base1 = struct.unpack(SPRB_FMT, chunk_data)
                # mSpriteBase1 has: mCar, mPed, mCodeObj, mMapObj, mUser
                # We care about mCar[0] = starting car sprite index

            elif ctype_str == 'PALB':
                if csize != PALB_SIZE:
                    raise ValueError(f"PALB size {csize} != {PALB_SIZE}")
                palette_base1 = struct.unpack(PALB_FMT, chunk_data)
                # mPaletteBase1: mTile, mSprite, mCarRemap, mPedRemap, mCodeObjRemap, mMapObjRemap, mUserRemap, mFontRemap
                # We care about mSprite = sprite palette base, mCarRemap = car palette remap

            elif ctype_str == 'PALX':
                if csize != PALX_COUNT * 2:
                    raise ValueError(f"PALX size {csize} != {PALX_COUNT*2}")
                palette_index_list = list(struct.unpack(f'<{PALX_COUNT}H', chunk_data))

            elif ctype_str == 'PPAL':
                physical_palettes_data = chunk_data

            elif ctype_str == 'SPRG':
                sprite_graphics_data = chunk_data

            elif ctype_str == 'DELX':
                offset = 0
                while offset + 4 <= csize:
                    which_sprite, delta_count, pad3 = struct.unpack(DELX_ENTRY_BASE_FMT, chunk_data[offset:offset+4])
                    entry = {
                        'which_sprite': which_sprite,
                        'delta_count': delta_count,
                        'pad3': pad3,
                        'deltas': [],
                    }
                    deltas_start = offset + 4
                    for d in range(delta_count):
                        if deltas_start + 2 <= csize:
                            delta_val = struct.unpack('<h', chunk_data[deltas_start:deltas_start+2])[0]
                            entry['deltas'].append(delta_val)
                            deltas_start += 2
                    delta_entries.append(entry)
                    offset = deltas_start

            elif ctype_str == 'DELS':
                delta_store_data = chunk_data

            # Other chunks: OBJI, TILE, FONB, OVLY, PSXT, SPEC, RECY - skip
            else:
                pass

        # --- Simulate BuildCarInfoContainer to compute actual sprite indices ---
        # Original code:
        # mCari = new car_info_container()
        # while total_len < chunk_size:
        #   car_info* pCarInfoIter = ...
        #   mCari->mCarInfo[pCarInfoIter->model] = pCarInfoIter
        #   if (pCarInfoIter->sprite != 0 && pCarInfoIter->sprite != 1)
        #       FatalError(...)
        #   if (pCarInfoIter->sprite) 
        #       total_sprite += last_car_sprite; last_car_sprite = pCarInfoIter->sprite;
        #   pCarInfoIter->sprite = total_sprite;
        #   ...add door info length...
        #   pCarInfoIter = next car_info

        total_sprite = 0
        last_car_sprite = 0
        car_info_by_model = {}

        for car in raw_car_info:
            model = car['model']
            raw_sprite = car['sprite']
            
            # Original: if sprite != 0 && sprite != 1 -> error
            # So raw sprite is always 0 or 1
            
            # After assignment: car.sprite = total_sprite (cumulative)
            if raw_sprite not in (0, 1):
                # Skip invalid
                total_entry_size = CAR_INFO_FIXED_SIZE + car['num_remaps'] + 1 + car['num_doors'] * 2
                continue
            
            # Simulate BuildCarInfoContainer logic:
            # if (pCarInfoIter->sprite) -> i.e., if raw_sprite != 0
            if raw_sprite != 0:
                total_sprite += last_car_sprite
            last_car_sprite = raw_sprite
            car['sprite'] = total_sprite  # This is now the actual sprite index
            car_info_by_model[model] = car
            
            total_entry_size = CAR_INFO_FIXED_SIZE + car['num_remaps'] + 1 + car['num_doors'] * 2

        # Compute actual sprite_index entries using GetSpriteTrueIndex logic
        # For car_2: true_index = sprite_idx + mSpriteBase2->mCar
        # SPRB/PALB chunk values are per-type COUNTS; ConvertToVirtualOffsets turns
        # base2 into cumulative offsets (base2[i] = sum of counts of types before i),
        # so mSpriteBase2->mCar is always 0 and mPaletteBase2->mCarRemap is
        # count(mTile) + count(mSprite).
        if sprite_base1 is None:
            raise ValueError("Missing SPRB chunk in .sty")
        
        def cumulative_offsets(counts):
            out = [0]
            for c in counts[:-1]:
                out.append(out[-1] + c)
            return out

        sprite_base2 = cumulative_offsets(sprite_base1)
        sprite_base2_car_offset = sprite_base2[0]  # mCar (always 0)

        # Build actual sprite_index map: for each model, compute true sprite_index
        model_sprites = {}  # model -> list of {index, offset, width, height}
        for model, car in car_info_by_model.items():
            sprite_idx = car['sprite']  # already cumulative from simulation
            true_sprite_index = sprite_idx + sprite_base2_car_offset
            
            if true_sprite_index >= len(sprite_index_list):
                # Try nearest
                continue
            
            si = sprite_index_list[true_sprite_index]
            model_sprites.setdefault(model, []).append({
                'index': true_sprite_index,
                'offset': si['offset'],
                'width': si['width'],
                'height': si['height'],
                'pad6': si['pad6'],
            })

        return {
            'raw_car_info': raw_car_info,
            'car_info_by_model': car_info_by_model,
            'sprite_index_list': sprite_index_list,
            'sprite_base1': sprite_base1,
            'sprite_base2': sprite_base2,
            'palette_base1': palette_base1,
            'palette_base2': cumulative_offsets(palette_base1) if palette_base1 else None,
            'palette_index': palette_index_list,
            'physical_palettes': physical_palettes_data,
            'sprite_graphics': sprite_graphics_data,
            'delta_entries': delta_entries,
            'delta_store': delta_store_data,
            'model_sprites': model_sprites,  # computed per-model sprite info
        }


def get_palette(physical_palettes, palette_index, pal_idx):
    """Get 256-color palette (768 bytes RGB) for given palette index.

    Physical palettes are stored interleaved in groups of 64: GetPalData's
    base offset points at colour 0 of the physical palette, and colour i
    sits 256 bytes (64 palettes' worth) further in (see the port's
    minimap_data.cpp ReadTile). Entries are BGRA quads.
    """
    if pal_idx >= len(palette_index):
        return bytes(768)
    phys_pal_idx = palette_index[pal_idx]
    base = 4 * ((phys_pal_idx & 63) + ((phys_pal_idx & 0xFFFFC0) << 8))
    palette = bytearray(768)
    for i in range(256):
        off = base + i * 256
        if off + 2 < len(physical_palettes):
            palette[i*3]   = physical_palettes[off+2]  # R
            palette[i*3+1] = physical_palettes[off+1]  # G
            palette[i*3+2] = physical_palettes[off]    # B
    return bytes(palette)


def apply_delta_pixels(base_pixels, delta_store, delta_entry, width, height, mirrored=False):
    """Apply sprite delta to base pixel buffer."""
    result = bytearray(base_pixels)
    if 'delta_offset' not in delta_entry or 'delta_len' not in delta_entry:
        return result
    
    p = delta_store[delta_entry['delta_offset']:delta_entry['delta_offset']+delta_entry['delta_len']]
    p_end = p + delta_entry['delta_len']
    
    if not mirrored:
        # ApplyToPixels: each entry = u16 offset, u8 length, then len bytes at offset
        p_idx = 0
        while p_idx + 3 <= len(p):
            offset = p[p_idx] | (p[p_idx+1] << 8)
            length = p[p_idx+2]
            p_idx += 3
            
            dst_offset = offset
            for i in range(length):
                if p_idx - 3 + i >= len(p):
                    break
                dst_pos = dst_offset + i
                if 0 <= dst_pos < len(result):
                    result[dst_pos] = p[p_idx - 3 + i]
            # Note: the original C code uses lodsw + rep movsb which is more complex
            # this is a simplified approximation
    else:
        # ApplyMirroredToPixels - reverse write
        pass
    
    return result


def extract_car_sprites(data, model_filter=None, remap_cycle=False):
    """
    Extract base car sprites for all models (or filtered model).
    Returns list of dicts with model, rotation, pixels_rgb, width, height.
    Scope: base sprite only (rotation 0); deltas not applied here (runtime).
    """
    model_sprites = data['model_sprites']
    sprite_index_list = data['sprite_index_list']
    palette_base1 = data['palette_base1']
    palette_index = data['palette_index']
    physical_palettes = data['physical_palettes']
    sprite_graphics = data['sprite_graphics']

    if palette_base1 is None:
        raise ValueError("Missing PALB chunk")
    sprite_graphics_data = data['sprite_graphics']
    if not sprite_graphics_data:
        raise ValueError("Missing SPRG chunk")

    results = []

    # Car remap palettes (body colours): cycle through them so extracted
    # cars aren't all remap 0 (blue).
    remap_count = data['palette_base1'][2] if data.get('palette_base1') else 1

    for ordinal, (model_name, sprites) in enumerate(sorted(model_sprites.items(), key=lambda kv: kv[0])):
        if model_filter and model_name != model_filter:
            continue

        # Use first sprite per model (base sprite)
        if not sprites:
            continue
        sprite_info = sprites[0]  # base sprite
        spr_idx = sprite_info['index']
        offset = sprite_info['offset']
        width = sprite_info['width']
        height = sprite_info['height']

        if spr_idx >= len(sprite_index_list):
            continue

        # Read raw pixel data from sprite_graphics
        # Sprite data is organized as width pixels per row, rows = height
        # Each sprite occupies width bytes per row in the 256-wide buffer
        raw_pixels = bytearray()
        if offset + height * 256 <= len(sprite_graphics):
            for y in range(height):
                row_start = offset + y * 256
                row_end = row_start + width
                if row_end <= len(sprite_graphics):
                    raw_pixels.extend(sprite_graphics[row_start:row_end])
                else:
                    raw_pixels.extend(bytes(width))
        else:
            # fallback
            raw_pixels = bytes(width * height)

        # Get palette for this car. Runtime: car sprites are remapped with
        # GetTruePalette(car_remaps_3, remap) = remap + mPaletteBase2->mCarRemap;
        # remap 0 is the default color scheme.
        palette_base2 = data.get('palette_base2')
        remap = (ordinal % remap_count) if remap_cycle else 0
        pal_remap = palette_base2[2] if palette_base2 else 0  # mCarRemap slot (index 2)
        pal_idx = pal_remap + remap
        palette = get_palette(physical_palettes, palette_index, pal_idx)

        # Depalette: map 8-bit palette indices to RGBA. Index 0 is the
        # transparent color key in GTA2 sprites.
        rgba_pixels = bytearray()
        for px in raw_pixels:
            idx = px
            if idx * 3 + 2 < len(palette):
                rgba_pixels.extend(palette[idx*3:idx*3+3])
            else:
                rgba_pixels.extend(b'\x00\x00\x00')
            rgba_pixels.append(0 if idx == 0 else 255)

        results.append({
            'model': model_name,
            'rotation': 0,
            'width': width,
            'height': height,
            'pixels': bytes(rgba_pixels),
        })

    return results


def save_png(pixels, width, height, out_path):
    """Save RGBA pixel data as PNG."""
    img = Image.frombytes('RGBA', (width, height), pixels)
    img.save(out_path, 'PNG')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sty_file", help="Path to .sty game file (e.g., data/ste.sty)")
    parser.add_argument("--model", default=None, help="Car model name filter (e.g., 'car_00')")
    parser.add_argument("--remap-cycle", action="store_true", help="Cycle car remap palettes (body colours) across models")
    parser.add_argument("--output", default="assets/extracted/sprites", help="Output directory")
    args = parser.parse_args()

    sty_path = Path(args.sty_file)
    if not sty_path.exists():
        print(f"Style file not found: {sty_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parsing {sty_path}...")
    data = parse_sty(sty_path)
    print(f"  Cars parsed: {len(data['raw_car_info'])}, Models: {len(data['model_sprites'])}")

    print("Extracting car sprites...")
    extracted = extract_car_sprites(data, model_filter=args.model, remap_cycle=args.remap_cycle)
    print(f"  Extracted {len(extracted)} base sprite frames")

    for rec in extracted:
        out_file = out_dir / f"{rec['model']}_{rec['rotation']:02d}.png"
        save_png(rec['pixels'], rec['width'], rec['height'], out_file)

    # Write manifest.json
    manifest = {
        "generated_at": "2026-12-08",
        "tool": "sprite_exporter",
        "source_file": str(sty_path),
        "model_filter": args.model,
        "files": [
            {
                "model": r['model'],
                "rotation": r['rotation'],
                "width": r['width'],
                "height": r['height'],
            }
            for r in extracted
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Extraction complete: {len(extracted)} records written to {out_dir}")


if __name__ == "__main__":
    main()