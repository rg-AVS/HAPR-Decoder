"""HAP frame decoding: HAP, HAP Alpha, HAP Q, HAP Q Alpha, HAP Alpha-Only,
HAP R (BC7) and HAP HDR / "HAP H" (BC6H).

A HAP frame is one or more *sections*. Each texture section names a texture
format (BC1/BC3/YCoCg-BC3/BC4/BC7/BC6H) and how its bytes were packed
(raw, Snappy, or split into chunks that are each raw or Snappy).
Block decompression itself is done by imagecodecs (bcdec).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import imagecodecs
import numpy as np

# fourcc -> (friendly name, has alpha, output kind)
CODECS = {
    "Hap1": ("HAP", False, "rgb8"),
    "Hap5": ("HAP Alpha", True, "rgba8"),
    "HapY": ("HAP Q", False, "rgb8"),
    "HapM": ("HAP Q Alpha", True, "rgba8"),
    "HapA": ("HAP Alpha-Only", True, "gray8"),
    "Hap7": ("HAP R", True, "rgba8"),
    "HapH": ("HAP HDR (HAP H)", False, "rgb32f"),
}

# Texture format (low nibble of section type)
TEX_BC1 = 0x0B
TEX_BC3 = 0x0E
TEX_YCOCG = 0x0F
TEX_BC4 = 0x01
TEX_BC7 = 0x0C
TEX_BC6U = 0x02
TEX_BC6S = 0x03

# Compressor (high nibble)
COMP_NONE = 0xA0
COMP_SNAPPY = 0xB0
COMP_CHUNKED = 0xC0

_KNOWN_FORMATS = {TEX_BC1, TEX_BC3, TEX_YCOCG, TEX_BC4, TEX_BC7, TEX_BC6U, TEX_BC6S}

SECTION_MULTI_IMAGE = 0x0D
SECTION_DECODE_INSTRUCTIONS = 0x01
SECTION_CHUNK_COMPRESSORS = 0x02
SECTION_CHUNK_SIZES = 0x03
SECTION_CHUNK_OFFSETS = 0x04


class HapError(Exception):
    """A frame could not be decoded."""


@dataclass
class Texture:
    fmt: int
    data: bytes


def _section(buf: memoryview, off: int) -> tuple[int, int, int]:
    """Return (type, body_start, body_end) for the section at *off*."""
    if off + 4 > len(buf):
        raise HapError("Frame is truncated (section header past end of data).")
    size = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16)
    kind = buf[off + 3]
    hdr = 4
    if size == 0:
        if off + 8 > len(buf):
            raise HapError("Frame is truncated (long section header).")
        size = struct.unpack_from("<I", buf, off + 4)[0]
        hdr = 8
    start = off + hdr
    end = start + size
    if end > len(buf):
        raise HapError("Frame is truncated (section larger than frame).")
    return kind, start, end


def _uncompress(comp: int, data: memoryview) -> bytes:
    if comp == 0x0A or comp == COMP_NONE:
        return bytes(data)
    if comp == 0x0B or comp == COMP_SNAPPY:
        return imagecodecs.snappy_decode(bytes(data))
    raise HapError(f"Unknown compressor 0x{comp:02X}.")


def _texture_from_section(buf: memoryview, kind: int, start: int, end: int) -> Texture:
    comp = kind & 0xF0
    fmt = kind & 0x0F
    body = buf[start:end]
    if comp in (COMP_NONE, COMP_SNAPPY):
        return Texture(fmt, _uncompress(comp, body))
    if comp != COMP_CHUNKED:
        raise HapError(f"Unknown section type 0x{kind:02X}.")

    # Chunked: decode-instructions container, then the chunk data.
    ikind, istart, iend = _section(body, 0)
    if ikind != SECTION_DECODE_INSTRUCTIONS:
        raise HapError("Chunked frame is missing its decode instructions.")
    compressors = sizes = offsets = None
    pos = istart
    while pos < iend:
        k, s, e = _section(body, pos)
        if k == SECTION_CHUNK_COMPRESSORS:
            compressors = bytes(body[s:e])
        elif k == SECTION_CHUNK_SIZES:
            sizes = struct.unpack(f"<{(e - s) // 4}I", body[s:e])
        elif k == SECTION_CHUNK_OFFSETS:
            offsets = struct.unpack(f"<{(e - s) // 4}I", body[s:e])
        pos = e
    if compressors is None or sizes is None or len(compressors) != len(sizes):
        raise HapError("Chunked frame has an incomplete chunk table.")

    data = body[iend:]
    parts = []
    running = 0
    for i, (c, n) in enumerate(zip(compressors, sizes)):
        o = offsets[i] if offsets is not None else running
        parts.append(_uncompress(c, data[o : o + n]))
        running += n
    return Texture(fmt, b"".join(parts))


def parse_frame(sample: bytes) -> list[Texture]:
    buf = memoryview(sample)
    kind, start, end = _section(buf, 0)
    if kind == SECTION_MULTI_IMAGE:
        textures = []
        pos = start
        while pos < end:
            k, s, e = _section(buf, pos)
            # The HAP spec says to skip section types we don't recognise.
            if (k & 0xF0) in (COMP_NONE, COMP_SNAPPY, COMP_CHUNKED) and (k & 0x0F) in _KNOWN_FORMATS:
                textures.append(_texture_from_section(buf, k, s, e))
            pos = e
        if not textures:
            raise HapError("Frame has no image section this decoder understands.")
        return textures
    return [_texture_from_section(buf, kind, start, end)]


def _pad4(n: int) -> int:
    return (n + 3) & ~3


def _decode_texture(tex: Texture, width: int, height: int) -> np.ndarray:
    pw, ph = _pad4(width), _pad4(height)
    if tex.fmt == TEX_BC1:
        out = imagecodecs.bcn_decode(tex.data, 1, shape=(ph, pw, 4))
    elif tex.fmt in (TEX_BC3, TEX_YCOCG):
        out = imagecodecs.bcn_decode(tex.data, 3, shape=(ph, pw, 4))
    elif tex.fmt == TEX_BC4:
        out = imagecodecs.bcn_decode(tex.data, 4, shape=(ph, pw))
    elif tex.fmt == TEX_BC7:
        out = imagecodecs.bcn_decode(tex.data, 7, shape=(ph, pw, 4))
    elif tex.fmt == TEX_BC6U:
        out = imagecodecs.bcn_decode(tex.data, 6, shape=(ph, pw, 3))
    elif tex.fmt == TEX_BC6S:
        out = imagecodecs.bcn_decode(tex.data, -6, shape=(ph, pw, 3))
    else:
        raise HapError(f"Unsupported texture format 0x{tex.fmt:X}.")
    return out[:height, :width]


def _ycocg_to_rgb(px: np.ndarray) -> np.ndarray:
    """Scaled YCoCg (HAP Q) -> RGB. Division truncates toward zero, as the HAP reference does."""
    p = px.astype(np.int32)
    scale = (p[..., 2] >> 3) + 1
    co = np.trunc((p[..., 0] - 128) / scale).astype(np.int32)
    cg = np.trunc((p[..., 1] - 128) / scale).astype(np.int32)
    y = p[..., 3]
    rgb = np.stack([y + co - cg, y + cg, y - co - cg], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def decode_frame(sample: bytes, width: int, height: int, keep_alpha: bool = True) -> np.ndarray:
    """Decode one HAP sample into an image array (top row first).

    Returns uint8 HxWx3 / HxWx4 / HxW, or float32 HxWx3 for HAP HDR.
    """
    textures = parse_frame(sample)
    colour = None
    alpha = None
    for tex in textures:
        img = _decode_texture(tex, width, height)
        if tex.fmt == TEX_BC4:
            alpha = img
        elif tex.fmt == TEX_YCOCG:
            colour = _ycocg_to_rgb(img)
        elif tex.fmt in (TEX_BC6U, TEX_BC6S):
            colour = img.astype(np.float32)
        elif tex.fmt == TEX_BC1:
            colour = img[..., :3]
        else:  # BC3 / BC7 carry their own alpha
            colour = img[..., :3]
            alpha = img[..., 3]

    if colour is None:  # HAP Alpha-Only
        if alpha is None:
            raise HapError("Frame contained no image data.")
        return np.ascontiguousarray(alpha)
    if keep_alpha and alpha is not None and colour.dtype == np.uint8:
        return np.ascontiguousarray(np.dstack([colour, alpha]))
    return np.ascontiguousarray(colour)
