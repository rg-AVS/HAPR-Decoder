"""Minimal HAP R (BC7) and HAP HDR (BC6H) encoder plus a streaming .mov writer.

Made for producing test clips. BC7 compression uses etcpak (pip install etcpak).
BC6H uses a small built-in encoder (single-region mode 11: 10-bit endpoints,
4-bit indices). It is valid BC6H, but simpler than a production encoder, so
expect slightly softer gradients than a commercial HAP HDR export.
"""

from __future__ import annotations

import struct

import imagecodecs
import numpy as np

# --------------------------------------------------------------------- BC6H
_BC6_WEIGHTS = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int64)


def _to_blocks(img: np.ndarray) -> np.ndarray:
    """HxWxC (H, W multiples of 4) -> (nblocks, 16, C), row-major block order."""
    h, w, c = img.shape
    b = img.reshape(h // 4, 4, w // 4, 4, c).transpose(0, 2, 1, 3, 4)
    return b.reshape(-1, 16, c)


def _bc6_unquant(v: np.ndarray) -> np.ndarray:
    """10-bit unsigned endpoint -> 16-bit interpolation space (BC6H spec)."""
    v = v.astype(np.int64)
    out = ((v << 16) + 0x8000) >> 10
    out = np.where(v == 0, 0, out)
    return np.where(v == 1023, 0xFFFF, out)


def encode_bc6h(rgb: np.ndarray) -> bytes:
    """Encode a float RGB image (H, W multiples of 4, values >= 0) to BC6H_UF16."""
    rgb = np.clip(np.nan_to_num(rgb.astype(np.float32)), 0.0, 65504.0)
    # BC6H interpolates the raw half-float bit patterns, so work in that space.
    half_bits = rgb.astype(np.float16).view(np.uint16).astype(np.int64)
    # Inverse of the decoder's final step  h = (x * 31) >> 6.
    x = (half_bits * 64 + 30) // 31
    blocks = _to_blocks(x)  # (n, 16, 3)
    n = blocks.shape[0]

    lo = blocks.min(axis=1)
    hi = blocks.max(axis=1)
    e0 = np.clip(np.floor(lo * 1024 / 65536), 0, 1023).astype(np.int64)
    e1 = np.clip(np.ceil(hi * 1024 / 65536), 0, 1023).astype(np.int64)
    u0 = _bc6_unquant(e0)[:, None, :]
    u1 = _bc6_unquant(e1)[:, None, :]

    # Pick the best of the 16 palette entries per pixel (exact search),
    # a batch of blocks at a time to keep memory modest on 4K+ frames.
    w0 = (64 - _BC6_WEIGHTS)[None, None, :, None]
    w1 = _BC6_WEIGHTS[None, None, :, None]
    idx = np.empty((n, 16), np.int64)
    step = 16384
    for s in range(0, n, step):
        pal = (u0[s : s + step, :, None, :] * w0 + u1[s : s + step, :, None, :] * w1 + 32) >> 6
        err = ((blocks[s : s + step, :, None, :] - pal) ** 2).sum(-1)  # (b,16,16)
        idx[s : s + step] = err.argmin(-1)

    # The first pixel's index is stored in 3 bits: its top bit must be 0.
    flip = idx[:, 0] >= 8
    idx[flip] = 15 - idx[flip]
    e0[flip], e1[flip] = e1[flip].copy(), e0[flip].copy()

    lo64 = np.full(n, 0b00011, np.uint64)  # mode 11
    hi64 = np.zeros(n, np.uint64)
    pos = 5
    for v in (e0[:, 0], e0[:, 1], e0[:, 2], e1[:, 0], e1[:, 1], e1[:, 2]):
        v = v.astype(np.uint64)
        if pos + 10 <= 64:
            lo64 |= v << np.uint64(pos)
        else:  # straddles the 64-bit boundary
            lo_bits = 64 - pos
            lo64 |= (v & np.uint64((1 << lo_bits) - 1)) << np.uint64(pos)
            hi64 |= v >> np.uint64(lo_bits)
        pos += 10
    # Indices start at bit 65 -> bit 1 of the high word.
    hpos = 1
    for p in range(16):
        bits = 3 if p == 0 else 4
        hi64 |= idx[:, p].astype(np.uint64) << np.uint64(hpos)
        hpos += bits

    out = np.empty((n, 2), "<u8")
    out[:, 0] = lo64
    out[:, 1] = hi64
    return out.tobytes()


# --------------------------------------------------------------------- BC7
def encode_bc7(rgba: np.ndarray) -> bytes:
    import etcpak  # optional dependency

    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    return etcpak.compress_bc7(rgba.tobytes(), rgba.shape[1], rgba.shape[0])


# --------------------------------------------------------------------- HAP sections
TEX_BC7 = 0x0C
TEX_BC6U = 0x02


def _section(kind: int, body: bytes) -> bytes:
    if len(body) < (1 << 24):
        return struct.pack("<I", len(body))[:3] + bytes([kind]) + body
    return b"\0\0\0" + bytes([kind]) + struct.pack("<I", len(body)) + body


def hap_frame(fmt: int, texture: bytes, chunks: int = 8, block_bytes: int = 16) -> bytes:
    """Wrap a texture as a HAP frame: Snappy-compressed, split into chunks so
    players can decompress in parallel. Chunks that don't shrink are stored raw."""
    nblocks = len(texture) // block_bytes
    chunks = max(1, min(chunks, nblocks))
    if chunks == 1:
        packed = imagecodecs.snappy_encode(texture)
        if len(packed) < len(texture):
            return _section(0xB0 | fmt, packed)
        return _section(0xA0 | fmt, texture)
    per = -(-nblocks // chunks) * block_bytes
    comps, sizes, data = bytearray(), [], []
    for start in range(0, len(texture), per):
        piece = texture[start : start + per]
        packed = imagecodecs.snappy_encode(piece)
        if len(packed) < len(piece):
            comps.append(0x0B)
            piece = packed
        else:
            comps.append(0x0A)
        sizes.append(len(piece))
        data.append(piece)
    instr = _section(0x02, bytes(comps)) + _section(0x03, struct.pack(f"<{len(sizes)}I", *sizes))
    return _section(0xC0 | fmt, _section(0x01, instr) + b"".join(data))


# --------------------------------------------------------------------- MOV writer
def _atom(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


_MATRIX = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)


class MovWriter:
    """Streams video samples into a QuickTime .mov (64-bit safe)."""

    def __init__(self, path: str, fourcc: str, width: int, height: int,
                 timescale: int, frame_duration: int, depth: int, compressor_name: str):
        self.f = open(path, "wb")
        self.fourcc, self.width, self.height = fourcc, width, height
        self.timescale, self.frame_duration = timescale, frame_duration
        self.depth, self.name = depth, compressor_name
        self.offsets: list[int] = []
        self.sizes: list[int] = []
        self.f.write(_atom(b"ftyp", b"qt  ", struct.pack(">I", 0x200), b"qt  "))
        self.mdat_pos = self.f.tell()
        self.f.write(struct.pack(">I4sQ", 1, b"mdat", 0))  # 64-bit size, patched on close

    def add(self, sample: bytes) -> None:
        self.offsets.append(self.f.tell())
        self.sizes.append(len(sample))
        self.f.write(sample)

    def close(self) -> None:
        end = self.f.tell()
        self.f.seek(self.mdat_pos + 8)
        self.f.write(struct.pack(">Q", end - self.mdat_pos))
        self.f.seek(end)
        self.f.write(self._moov())
        self.f.close()

    def _moov(self) -> bytes:
        n = len(self.sizes)
        dur = n * self.frame_duration
        w, h = self.width, self.height
        name = self.name.encode()[:31]
        entry = (b"\0" * 6 + struct.pack(">H", 1) + struct.pack(">HH", 0, 0) + b"appl"
                 + struct.pack(">II", 0, 1023) + struct.pack(">HH", w, h)
                 + struct.pack(">II", 0x480000, 0x480000) + struct.pack(">I", 0)
                 + struct.pack(">H", 1) + bytes([len(name)]) + name.ljust(31, b"\0")
                 + struct.pack(">hh", self.depth, -1))
        stsd = _atom(b"stsd", struct.pack(">II", 0, 1), _atom(self.fourcc.encode(), entry))
        stts = _atom(b"stts", struct.pack(">III", 0, 1, n), struct.pack(">I", self.frame_duration))
        stsc = _atom(b"stsc", struct.pack(">II", 0, 1), struct.pack(">III", 1, 1, 1))
        stsz = _atom(b"stsz", struct.pack(">III", 0, 0, n), struct.pack(f">{n}I", *self.sizes))
        co64 = _atom(b"co64", struct.pack(">II", 0, n), struct.pack(f">{n}Q", *self.offsets))
        stss = b""  # every HAP frame is a key frame: no stss means "all sync"
        stbl = _atom(b"stbl", stsd, stts, stsc, stsz, co64, stss)
        dref = _atom(b"dref", struct.pack(">II", 0, 1), _atom(b"alis", struct.pack(">I", 1)))
        minf = _atom(
            b"minf",
            _atom(b"vmhd", struct.pack(">I", 1), b"\0" * 8),
            _atom(b"hdlr", struct.pack(">I", 0), b"dhlralis", b"\0" * 12, b"\0"),
            _atom(b"dinf", dref),
            stbl,
        )
        mdhd = _atom(b"mdhd", struct.pack(">IIIIIHH", 0, 0, 0, self.timescale, dur, 0, 0))
        hdlr = _atom(b"hdlr", struct.pack(">I", 0), b"mhlrvide", b"\0" * 12, b"\0")
        tkhd = _atom(b"tkhd", struct.pack(">IIIIII", 0xF, 0, 0, 1, 0, dur), b"\0" * 8,
                     struct.pack(">hhhH", 0, 0, 0, 0), _MATRIX,
                     struct.pack(">II", w << 16, h << 16))
        trak = _atom(b"trak", tkhd, _atom(b"mdia", mdhd, hdlr, minf))
        mvhd = _atom(b"mvhd", struct.pack(">IIIII", 0, 0, 0, self.timescale, dur),
                     struct.pack(">IH", 0x10000, 0x100), b"\0" * 10, _MATRIX, b"\0" * 24,
                     struct.pack(">I", 2))
        return _atom(b"moov", mvhd, trak)


def pad4(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (h + 3) & ~3, (w + 3) & ~3
    if (ph, pw) == (h, w):
        return img
    pad = [(0, ph - h), (0, pw - w)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="edge")
