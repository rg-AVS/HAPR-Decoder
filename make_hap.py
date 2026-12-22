"""Make HAP R or HAP HDR test clips.

    python make_hap.py hapr  out_hapr.mov                     # built-in test pattern, with alpha
    python make_hap.py hapr  out.mov --no-alpha               # HAP R without alpha
    python make_hap.py haphdr out_hdr.mov                     # HDR test pattern (values up to 16.0)
    python make_hap.py hapr  out.mov --input source.mov       # convert any clip FFmpeg can read
    python make_hap.py haphdr out.mov --input shot.%04d.exr --fps 25

Options: --size 1920x1080  --fps 25  --seconds 2  --chunks 8
Converting from --input needs ffmpeg on the PATH. HAP R needs `pip install etcpak`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction

import numpy as np

from hap_decoder.encode import (
    TEX_BC6U,
    TEX_BC7,
    MovWriter,
    encode_bc6h,
    encode_bc7,
    hap_frame,
    pad4,
)


# ------------------------------------------------------------------ sources
def pattern_frames(width, height, count, hdr):
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = x / max(width - 1, 1), y / max(height - 1, 1)
    bars = [(1, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 0, 0)]
    for i in range(count):
        img = np.zeros((height, width, 3), np.float32)
        top = v < 0.5
        bar = np.minimum((u * len(bars)).astype(int), len(bars) - 1)
        img[top] = np.array(bars, np.float32)[bar[top]]
        mid = (v >= 0.5) & (v < 0.75)
        # Ramp: 0..1 for SDR; 0..16 (four stops over white) for HDR.
        peak = 16.0 if hdr else 1.0
        ramp = (u ** 2) * peak if hdr else u
        img[mid] = ramp[mid][:, None]
        low = v >= 0.75
        img[low] = np.stack([u, 1 - u, 0.5 + 0.5 * np.sin(u * 12)], -1)[low]
        # Moving square so you can see frames advance.
        cx = int((i / max(count - 1, 1)) * (width - height // 6))
        s = height // 6
        img[height // 4 - s // 2 : height // 4 + s // 2, cx : cx + s] = 4.0 if hdr else 1.0
        if hdr:
            yield img
        else:
            rgb8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
            # Alpha: horizontal fade from opaque to clear, square stays solid.
            alpha = ((1 - u * 0.9) * 255).astype(np.uint8)
            alpha[height // 4 - s // 2 : height // 4 + s // 2, cx : cx + s] = 255
            yield np.dstack([rgb8, alpha])


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets", "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"], Fraction(s["r_frame_rate"]), int(s.get("nb_read_packets") or 0)


def ffmpeg_frames(path, width, height, hdr, fps_in):
    pix = "gbrpf32le" if hdr else "rgba"
    cmd = ["ffmpeg", "-v", "error"]
    if fps_in:
        cmd += ["-framerate", str(fps_in)]
    cmd += ["-i", path, "-f", "rawvideo", "-pix_fmt", pix, "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * (12 if hdr else 4)
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            if hdr:
                g, b, r = np.frombuffer(buf, "<f4").reshape(3, height, width)
                yield np.dstack([r, g, b])
            else:
                yield np.frombuffer(buf, np.uint8).reshape(height, width, 4)
    finally:
        proc.stdout.close()
        proc.wait()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Make HAP R or HAP HDR .mov clips.")
    ap.add_argument("codec", choices=["hapr", "haphdr"])
    ap.add_argument("output")
    ap.add_argument("--input", help="Source clip or image sequence (read with ffmpeg)")
    ap.add_argument("--size", default="1920x1080", help="Test pattern size, e.g. 3840x2160")
    ap.add_argument("--fps", default=None, help="Frame rate, e.g. 25 or 30000/1001")
    ap.add_argument("--seconds", type=float, default=2.0, help="Test pattern length")
    ap.add_argument("--chunks", type=int, default=8, help="Chunks per frame (advanced)")
    ap.add_argument("--no-alpha", action="store_true", help="HAP R: flag the clip as RGB only")
    args = ap.parse_args()
    hdr = args.codec == "haphdr"

    if args.input:
        w, h, rate, total = probe(args.input)
        if args.fps:
            rate = Fraction(args.fps)
        frames = ffmpeg_frames(args.input, w, h, hdr, args.fps)
    else:
        w, h = (int(n) for n in args.size.lower().split("x"))
        rate = Fraction(args.fps or 25)
        total = max(1, round(float(rate) * args.seconds))
        frames = pattern_frames(w, h, total, hdr)

    if rate <= 0:
        rate = Fraction(25)
    timescale, delta = rate.numerator, rate.denominator
    if timescale < 600:  # use a finer clock for whole-number rates
        timescale, delta = timescale * 100, delta * 100

    if hdr:
        fourcc, depth, name, fmt = "HapH", 32, "Hap HDR", TEX_BC6U  # depth 32 matches Vidvox
    else:
        fourcc, depth, name, fmt = "Hap7", 24 if args.no_alpha else 32, "Hap R", TEX_BC7

    writer = MovWriter(args.output, fourcc, w, h, timescale, delta, depth, name)
    n = 0
    try:
        for img in frames:
            img = pad4(img)
            if hdr:
                tex = encode_bc6h(img)
            else:
                if args.no_alpha:
                    img = img.copy()
                    img[..., 3] = 255
                tex = encode_bc7(img)
            writer.add(hap_frame(fmt, tex, args.chunks))
            n += 1
            sys.stdout.write(f"\rFrame {n}" + (f" of {total}" if total else ""))
            sys.stdout.flush()
    finally:
        writer.close()
    print(f"\nWrote {n} frames of {name} ({w}x{h} @ {float(rate):.3f} fps) to {args.output}")


if __name__ == "__main__":
    main()
