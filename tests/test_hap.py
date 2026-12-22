"""Self-contained tests: build small HAP .mov files in memory (HAP R, HAP HDR,
HAP Q Alpha, HAP Alpha-Only, chunked/snappy variants) and check the decoder
and exporter round-trip them.

Run with:  python -m pytest tests     (or simply: python tests/test_hap.py)
HAP R / HAP Q Alpha / Alpha-Only tests need the optional `etcpak` package
(pip install etcpak) to build their test textures.
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile

import imagecodecs
import numpy as np
import tifffile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hap_decoder.exporter import export_tiffs, inspect  # noqa: E402
from hap_decoder.hap import decode_frame  # noqa: E402

try:
    import etcpak
except ImportError:  # pragma: no cover
    etcpak = None


# ---------------------------------------------------------------- MOV writer
def _atom(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def write_mov(path: str, fourcc: str, width: int, height: int, samples: list[bytes],
              timescale: int = 30000, delta: int = 1001, depth: int = 32) -> None:
    ftyp = _atom(b"ftyp", b"qt  ", struct.pack(">I", 0x200), b"qt  ")
    mdat_body = b"".join(samples)
    mdat_offset = len(ftyp) + 8
    offsets, pos = [], mdat_offset
    for s in samples:
        offsets.append(pos)
        pos += len(s)
    n = len(samples)

    entry = (b"\0" * 6 + struct.pack(">H", 1) + b"\0" * 16
             + struct.pack(">HH", width, height) + struct.pack(">II", 0x480000, 0x480000)
             + b"\0" * 4 + struct.pack(">H", 1) + b"\0" * 32 + struct.pack(">hh", depth, -1))
    stsd = _atom(b"stsd", struct.pack(">II", 0, 1), _atom(fourcc.encode(), entry))
    stts = _atom(b"stts", struct.pack(">III", 0, 1, n) + struct.pack(">I", delta))
    stsc = _atom(b"stsc", struct.pack(">II", 0, 1) + struct.pack(">III", 1, 1, 1))
    stsz = _atom(b"stsz", struct.pack(">III", 0, 0, n) + struct.pack(f">{n}I", *map(len, samples)))
    stco = _atom(b"stco", struct.pack(">II", 0, n) + struct.pack(f">{n}I", *offsets))
    stbl = _atom(b"stbl", stsd, stts, stsc, stsz, stco)
    minf = _atom(b"minf", _atom(b"vmhd", b"\0" * 12), stbl)
    hdlr = _atom(b"hdlr", b"\0" * 8 + b"vide" + b"\0" * 12 + b"\0")
    mdhd = _atom(b"mdhd", struct.pack(">IIIII", 0, 0, 0, timescale, n * delta) + b"\0" * 4)
    trak = _atom(b"trak", _atom(b"mdia", mdhd, hdlr, minf))
    moov = _atom(b"moov", trak)
    with open(path, "wb") as f:
        f.write(ftyp + _atom(b"mdat", mdat_body) + moov)


# ------------------------------------------------------------ HAP packing
def section(kind: int, body: bytes) -> bytes:
    if len(body) < 1 << 24:
        return struct.pack("<I", len(body))[:3] + bytes([kind]) + body
    return b"\0\0\0" + bytes([kind]) + struct.pack("<I", len(body)) + body


def hap_section(fmt: int, tex: bytes, mode: str = "snappy", chunks: int = 1) -> bytes:
    if mode == "raw":
        return section(0xA0 | fmt, tex)
    if mode == "snappy":
        return section(0xB0 | fmt, imagecodecs.snappy_encode(tex))
    # chunked: alternate snappy / raw chunks to exercise both
    step = -(-len(tex) // chunks)
    pieces = [tex[i : i + step] for i in range(0, len(tex), step)]
    comps, sizes, data = [], [], b""
    for i, p in enumerate(pieces):
        if i % 2 == 0:
            p = imagecodecs.snappy_encode(p)
            comps.append(0x0B)
        else:
            comps.append(0x0A)
        sizes.append(len(p))
        data += p
    instr = section(0x02, bytes(comps)) + section(0x03, struct.pack(f"<{len(sizes)}I", *sizes))
    return section(0xC0 | fmt, section(0x01, instr) + data)


def enc(fn, img: np.ndarray) -> bytes:
    img = np.ascontiguousarray(img)
    return fn(img.tobytes(), img.shape[1], img.shape[0])


def pad4(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (h + 3) & ~3, (w + 3) & ~3
    pad = [(0, ph - h), (0, pw - w)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="edge")


def make_image(w: int, h: int, seed: int = 0) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = (x * 255 // max(w - 1, 1))
    img[..., 1] = (y * 255 // max(h - 1, 1))
    img[..., 2] = (128 + seed * 20) % 256
    img[..., 3] = ((x + y) * 255 // max(w + h - 2, 1))
    return img


W, H = 130, 74  # deliberately not a multiple of 4


def _check_close(a: np.ndarray, b: np.ndarray, tol: int) -> None:
    assert a.shape == b.shape, (a.shape, b.shape)
    diff = np.abs(a.astype(int) - b.astype(int)).max()
    assert diff <= tol, diff


def test_hap_r_bc7_chunked():
    if etcpak is None:
        return
    src = make_image(W, H)
    tex = enc(etcpak.compress_bc7, pad4(src))
    out = decode_frame(hap_section(0x0C, tex, "chunked", 3), W, H)
    assert out.shape == (H, W, 4)
    _check_close(out, src, 12)


def test_hap_q_alpha_multi_image():
    if etcpak is None:
        return
    src = make_image(W, H)
    p = pad4(src).astype(int)
    # Unscaled YCoCg packed into DXT5 the way HAP Q expects (scale = 1).
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    y = (r + 2 * g + b + 2) >> 2
    co = (r - b + 1) >> 1
    cg = (-r + 2 * g - b + 2) >> 2
    ycocg = np.stack([co + 128, cg + 128, np.zeros_like(y), y], -1).clip(0, 255).astype(np.uint8)
    colour = enc(etcpak.compress_bc3, ycocg)
    alpha_img = np.repeat(pad4(src)[..., 3:4], 4, axis=2).copy()
    alpha = enc(etcpak.compress_bc4, alpha_img)
    frame = section(0x0D, hap_section(0x0F, colour) + hap_section(0x01, alpha, "raw"))
    out = decode_frame(frame, W, H)
    assert out.shape == (H, W, 4)
    _check_close(out[..., 3], src[..., 3], 8)
    _check_close(out[..., :3], src[..., :3], 24)


def test_unknown_section_in_multi_image_is_skipped():
    pw, ph = (W + 3) // 4, (H + 3) // 4
    tex = bc6h_constant_block(300, 300, 300) * (pw * ph)
    frame = section(0x0D, section(0x7E, b"future data") + hap_section(0x02, tex))
    assert decode_frame(frame, W, H).shape == (H, W, 3)


def test_hap_alpha_only():
    if etcpak is None:
        return
    src = make_image(W, H)
    alpha_img = np.repeat(pad4(src)[..., 3:4], 4, axis=2).copy()
    out = decode_frame(hap_section(0x01, enc(etcpak.compress_bc4, alpha_img)), W, H)
    assert out.shape == (H, W)
    _check_close(out, src[..., 3], 8)


def bc6h_constant_block(r: int, g: int, b: int) -> bytes:
    """BC6H mode 11 block, both endpoints equal -> a flat colour (10-bit values)."""
    bits = 0b00011
    pos = 5
    for v in (r, g, b, r, g, b):
        bits |= (v & 0x3FF) << pos
        pos += 10
    return bits.to_bytes(16, "little")


def test_hap_hdr_bc6():
    pw, ph = (W + 3) // 4, (H + 3) // 4
    tex = bc6h_constant_block(600, 300, 100) * (pw * ph)
    out = decode_frame(hap_section(0x02, tex, "chunked", 4), W, H)
    assert out.shape == (H, W, 3) and out.dtype == np.float32
    px = out[0, 0]
    assert np.all(out == px) and px[0] > px[1] > px[2] > 0


def test_export_end_to_end():
    if etcpak is None:
        return
    with tempfile.TemporaryDirectory() as d:
        frames = [make_image(W, H, i) for i in range(7)]
        samples = [hap_section(0x0C, enc(etcpak.compress_bc7, pad4(f)), "snappy") for f in frames]
        mov = os.path.join(d, "clip.mov")
        write_mov(mov, "Hap7", W, H, samples)
        info = inspect(mov)
        assert (info.codec_name, info.width, info.height, info.frame_count) == ("HAP R", W, H, 7)
        assert info.frame_rate_text == "29.97 fps"
        seen = []
        folder, n = export_tiffs(mov, d, compression="lzw", on_progress=lambda p: seen.append(p.done))
        assert n == 7 and seen[-1] == 7
        files = sorted(os.listdir(folder))
        assert files[0] == "clip_00000.tif" and len(files) == 7
        img = tifffile.imread(os.path.join(folder, files[3]))
        assert img.shape == (H, W, 4)
        _check_close(img, frames[3], 12)

        # HDR clip -> float TIFF
        pw, ph = (W + 3) // 4, (H + 3) // 4
        hdr = os.path.join(d, "hdr.mov")
        write_mov(hdr, "HapH", W, H, [hap_section(0x02, bc6h_constant_block(500, 500, 500) * (pw * ph))] * 2,
                  timescale=25, delta=1, depth=24)
        folder, n = export_tiffs(hdr, d)
        img = tifffile.imread(os.path.join(folder, "hdr_00001.tif"))
        assert img.dtype == np.float32 and img.shape == (H, W, 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
