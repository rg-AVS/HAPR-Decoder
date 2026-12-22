"""Round-trip the built-in HAP R / HAP HDR encoder through the decoder."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hap_decoder.encode import TEX_BC6U, TEX_BC7, MovWriter, encode_bc6h, encode_bc7, hap_frame, pad4  # noqa: E402
from hap_decoder.exporter import export_tiffs, inspect  # noqa: E402
from hap_decoder.hap import decode_frame  # noqa: E402

W, H = 130, 74


def test_bc6h_roundtrip():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([x / W * 12 + 0.1, y / H + 0.1, np.full_like(x, 0.5)], -1)
    out = decode_frame(hap_frame(TEX_BC6U, encode_bc6h(pad4(img)), chunks=3), W, H)
    assert out.dtype == np.float32 and out.shape == (H, W, 3)
    assert (np.abs(out - img) / img).mean() < 0.02


def test_hapr_mov_roundtrip():
    try:
        import etcpak  # noqa: F401
    except ImportError:
        return
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 256, (H, W, 4), dtype=np.uint8) // 64 * 64 for _ in range(3)]
    with tempfile.TemporaryDirectory() as d:
        mov = os.path.join(d, "r.mov")
        w = MovWriter(mov, "Hap7", W, H, 2500, 100, 32, "Hap R")
        for f in frames:
            w.add(hap_frame(TEX_BC7, encode_bc7(pad4(f))))
        w.close()
        info = inspect(mov)
        assert (info.codec_name, info.frame_count, info.frame_rate_text) == ("HAP R", 3, "25 fps")
        folder, n = export_tiffs(mov, d)
        assert n == 3


def _hapr_clip(path, alpha_value_per_frame):
    w = MovWriter(path, "Hap7", W, H, 2500, 100, 32, "Hap R")
    for a in alpha_value_per_frame:
        img = np.zeros((H, W, 4), np.uint8)
        img[..., 0] = 200
        img[..., 3] = a
        w.add(hap_frame(TEX_BC7, encode_bc7(pad4(img))))
    w.close()


def test_alpha_detection():
    try:
        import etcpak  # noqa: F401
    except ImportError:
        return
    import tifffile

    from hap_decoder.exporter import scan_alpha

    with tempfile.TemporaryDirectory() as d:
        solid = os.path.join(d, "solid.mov")
        _hapr_clip(solid, [255, 254, 255, 255])  # BC7 rounding can leave 254
        fade = os.path.join(d, "fade.mov")
        _hapr_clip(fade, [255, 255, 255, 120])  # only the last frame is see-through
        assert scan_alpha(solid) is False
        assert scan_alpha(fade) is True

        folder, _ = export_tiffs(solid, d)
        assert tifffile.imread(os.path.join(folder, "solid_00000.tif")).shape == (H, W, 3)
        folder, _ = export_tiffs(solid, os.path.join(d, "keep"), detect_alpha=False)
        assert tifffile.imread(os.path.join(folder, "solid_00000.tif")).shape == (H, W, 4)
        folder, _ = export_tiffs(fade, d)
        assert tifffile.imread(os.path.join(folder, "fade_00000.tif")).shape == (H, W, 4)
