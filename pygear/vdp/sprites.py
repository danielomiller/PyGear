"""Game Gear / SMS VDP sprite subsystem — SAT parsing, line collection, rendering.

Sprite Attribute Table (SAT)
-----------------------------
Base address: (R5 & 0x7E) << 7  — must be on a 128-byte boundary.

Layout
  Bytes   0 –  63  Y coordinates for sprites 0–63 (one byte each).
  Bytes 128 – 255  For each sprite N: X at 128+N*2, tile# at 128+N*2+1.

Y terminator
  If the Y byte equals 0xD0 (208), sprite processing stops.  No further
  sprites in the table are evaluated.

Y coordinate convention
  A sprite with Y value *y* is first visible on scanline y+1.
  The unsigned distance  dy = (line − (y+1)) & 0xFF  is the row offset
  within the sprite; the sprite is visible when dy < effective_height.

Heights and zoom
  R1 bit 1 (tall)  — 0 → 8-pixel-tall sprites; 1 → 16-pixel-tall sprites.
  R1 bit 0 (zoom)  — doubles both dimensions, so height becomes 16 or 32.
  In tall mode the tile number has bit 0 forced to 0 (upper tile); the
  lower half uses tile_num | 1.

Scanline limit
  At most 8 sprites per scanline are returned; if a 9th would match, the
  overflow flag is set and collection stops.

Sprite tile pattern base
  (R6 & 0x04) << 11  → 0x0000 or 0x2000.

Palette
  Sprites always use palette 1 (CRAM entries 16–31).
  Color index 0 is transparent.

Collision
  Set when two non-transparent sprite pixels share the same screen X.
  Detected across all sprites on the line regardless of draw order.
"""

import numpy as np

SPRITE_LIMIT = 8

# A scanline is handled as 256-bit integers, one per bitplane plus one for
# occupancy, with screen x=0 in the most significant bit.
LINE_BYTES = 32
_LINE_MASK = (1 << 256) - 1

# Each byte with every bit doubled, for zoomed sprites
_DOUBLED = [sum(3 << (2 * bit) for bit in range(8) if byte >> bit & 1)
            for byte in range(256)]


def sat_base(regs: bytearray) -> int:
    """Return the VRAM byte address of the SAT from register R5."""
    return (regs[5] & 0x7E) << 7


def parse_sat(vram: bytearray, regs: bytearray) -> list:
    """Read the full SAT and return a list of (y, x, tile_num) tuples.

    Stops early when Y == 0xD0 (terminator).  In tall mode (R1 bit 1)
    bit 0 of tile_num is cleared so the pair always starts on an even tile.
    Returns at most 64 entries.
    """
    base = sat_base(regs)
    tall = bool(regs[1] & 0x02)
    result = []
    for n in range(64):
        y = vram[(base + n) & 0x3FFF]
        if y == 0xD0:
            break
        xaddr    = base + 128 + n * 2
        x        = vram[ xaddr      & 0x3FFF]
        tile_num = vram[(xaddr + 1) & 0x3FFF]
        if tall:
            tile_num &= 0xFE          # force bit 0 clear for tall sprites
        result.append((y, x, tile_num))
    return result


def sprites_on_line(vram: bytearray, regs: bytearray, line: int,
                    sat: list | None = None) -> tuple:
    """Return (visible, overflow) for *line*.

    *visible* is a list of up to SPRITE_LIMIT (8) tuples
    (x, tile_num, dy) where dy is the zero-based row offset within the
    sprite's effective height (already accounts for zoom).
    *overflow* is True when more than 8 sprites would have matched.

    Pass *sat* (a pre-parsed result from parse_sat()) to avoid re-parsing
    the SAT on every scanline; the caller is responsible for cache validity.

    Height calculation
      base_h = 16 if tall (R1 bit 1) else 8
      height = base_h * 2 if zoom (R1 bit 0) else base_h
    """
    tall   = bool(regs[1] & 0x02)
    zoom   = bool(regs[1] & 0x01)
    base_h = 16 if tall else 8
    height = base_h * (2 if zoom else 1)

    if sat is None:
        sat = parse_sat(vram, regs)

    visible  = []
    overflow = False

    for y, x, tile_num in sat:
        dy = (line - (y + 1)) & 0xFF
        if dy >= height:
            continue
        if len(visible) == SPRITE_LIMIT:
            overflow = True
            break
        visible.append((x, tile_num, dy))

    return visible, overflow


def sprite_planes(vram: bytearray, regs: bytearray, line: int,
                  sat: list | None = None) -> tuple:
    """Rasterise all sprites visible on *line* into bitplanes.

    Returns (planes, overflow, collision).

    planes
      (p0, p1, p2, p3, occupied) as 256-bit integers, or None when no opaque
      sprite pixel is on screen.  decode_planes() turns them into pixels.

    overflow
      True when more than 8 sprites were visible on this line.

    collision
      True when two non-transparent sprite pixels share the same screen X.

    Tile row selection (tall + zoom)
      actual_row = dy >> 1  if zoom else dy          (range 0–7 or 0–15)
      In tall mode: actual_row < 8 → upper tile (tile_num & ~1, tile_row = actual_row)
                    actual_row ≥ 8 → lower tile (tile_num | 1,  tile_row = actual_row − 8)

    Zoom X
      Each of the 8 tile pixel columns occupies 2 consecutive screen columns.
    """
    visible, overflow = sprites_on_line(vram, regs, line, sat=sat)
    if not visible:
        return None, overflow, False

    tall      = regs[1] & 0x02
    zoom      = regs[1] & 0x01
    tile_base = (regs[6] & 0x04) << 11
    # Left shift that puts a sprite's leftmost pixel at screen x = 0
    align     = (240 if zoom else 248) + (8 if regs[0] & 0x08 else 0)

    p0 = p1 = p2 = p3 = occupied = 0
    collision = False

    for x, tile_num, dy in visible:
        row = dy >> 1 if zoom else dy
        if tall and row >= 8:
            tile_num |= 1                 # lower tile of the pair
            row -= 8

        # Tile rows are 4-byte aligned, so these reads never wrap
        addr = (tile_base + tile_num * 32 + row * 4) & 0x3FFF
        b0, b1, b2, b3 = vram[addr:addr + 4]
        opaque = b0 | b1 | b2 | b3
        if not opaque:
            continue
        if zoom:
            b0, b1, b2, b3 = _DOUBLED[b0], _DOUBLED[b1], _DOUBLED[b2], _DOUBLED[b3]
            opaque = _DOUBLED[opaque]

        shift = align - x
        if shift >= 0:
            mask = (opaque << shift) & _LINE_MASK
        else:
            mask = opaque >> -shift
        if mask & occupied:
            collision = True
            mask &= ~occupied             # first sprite wins
        if not mask:
            continue
        occupied |= mask
        if shift >= 0:
            p0 |= (b0 << shift) & mask
            p1 |= (b1 << shift) & mask
            p2 |= (b2 << shift) & mask
            p3 |= (b3 << shift) & mask
        else:
            p0 |= (b0 >> -shift) & mask
            p1 |= (b1 >> -shift) & mask
            p2 |= (b2 >> -shift) & mask
            p3 |= (b3 >> -shift) & mask

    planes = (p0, p1, p2, p3, occupied) if occupied else None
    return planes, overflow, collision


def decode_planes(lines: list) -> tuple:
    """Convert sprite_planes() results for several lines into pixel arrays.

    Returns (sp_cram, sp_has), each shaped (len(lines), 256): the CRAM index
    (16–31, or 0 where there is no sprite) and whether a sprite pixel exists.
    """
    empty = bytes(LINE_BYTES * 5)
    packed = b"".join([
        empty if planes is None
        else b"".join([p.to_bytes(LINE_BYTES, "big") for p in planes])
        for planes in lines
    ])
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)
                         .reshape(len(lines), 5, LINE_BYTES), axis=2)
    sp_cram = (bits[:, 0] | bits[:, 1] << 1 | bits[:, 2] << 2
               | bits[:, 3] << 3 | bits[:, 4] << 4)
    return sp_cram, bits[:, 4].astype(np.bool_)


def render_sprite_line(vram: bytearray, regs: bytearray, line: int,
                       sat: list | None = None) -> tuple:
    """Render one line; returns (sp_cram, sp_has, overflow, collision)."""
    planes, overflow, collision = sprite_planes(vram, regs, line, sat=sat)
    sp_cram, sp_has = decode_planes([planes])
    return sp_cram[0], sp_has[0], overflow, collision
