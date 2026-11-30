"""Clip inspection and frame-by-frame TIFF export. No GUI code here, so the
same engine drives both the window and the command line."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import tifffile

from .hap import CODECS, decode_frame
from .mov import open_video_track

COMPRESSION = {
    "none": None,
    "lzw": "lzw",
    "deflate": "zlib",
}


class UnsupportedClip(Exception):
    pass


@dataclass
class ClipInfo:
    path: str
    fourcc: str
    codec_name: str
    width: int
    height: int
    frame_rate: Fraction
    frame_count: int
    duration_seconds: float
    has_alpha: bool
    output_kind: str
    file_size: int

    @property
    def frame_rate_text(self) -> str:
        fr = float(self.frame_rate)
        if fr <= 0:
            return "Unknown"
        return f"{fr:.3f}".rstrip("0").rstrip(".") + " fps"

    @property
    def duration_text(self) -> str:
        total = self.duration_seconds
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        fr = float(self.frame_rate) or 1
        frames = int(round((s - int(s)) * fr))
        if frames >= round(fr):
            frames = 0
            s = int(s) + 1
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d}:{frames:02d}  ({total:.2f} s)"

    @property
    def output_text(self) -> str:
        return {
            "rgb8": "8-bit RGB",
            "rgba8": "8-bit RGB + alpha",
            "gray8": "8-bit greyscale (alpha only)",
            "rgb32f": "32-bit float RGB (HDR)",
        }[self.output_kind]

    def bytes_per_frame(self) -> int:
        per_px = {"rgb8": 3, "rgba8": 4, "gray8": 1, "rgb32f": 12}[self.output_kind]
        return self.width * self.height * per_px


def inspect(path: str) -> ClipInfo:
    track = open_video_track(path)
    if track.fourcc not in CODECS:
        raise UnsupportedClip(
            f"This clip uses the '{track.fourcc}' codec, not HAP. "
            "Choose a HAP, HAP Alpha, HAP Q, HAP Q Alpha, HAP R or HAP HDR .mov file."
        )
    name, has_alpha, kind = CODECS[track.fourcc]
    # HAP R carries alpha in the codec itself; encoders flag RGB-only clips
    # with a 24-bit depth in the header.
    if track.fourcc == "Hap7" and track.depth == 24:
        has_alpha, kind = False, "rgb8"
    return ClipInfo(
        path=path,
        fourcc=track.fourcc,
        codec_name=name,
        width=track.width,
        height=track.height,
        frame_rate=track.frame_rate,
        frame_count=track.frame_count,
        duration_seconds=track.duration_seconds,
        has_alpha=has_alpha,
        output_kind=kind,
        file_size=os.path.getsize(path),
    )


@dataclass
class Progress:
    done: int
    total: int
    elapsed: float

    @property
    def fps(self) -> float:
        return self.done / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def seconds_left(self) -> float:
        return (self.total - self.done) / self.fps if self.fps > 0 else 0.0


def export_tiffs(
    path: str,
    out_dir: str,
    *,
    subfolder: bool = True,
    compression: str = "none",
    keep_alpha: bool = True,
    workers: int | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[str, int]:
    """Decode every frame of *path* to a TIFF. Returns (folder, frames written)."""
    track = open_video_track(path)
    info = inspect(path)
    base = os.path.splitext(os.path.basename(path))[0]
    target = os.path.join(out_dir, base) if subfolder else out_dir
    os.makedirs(target, exist_ok=True)

    total = track.frame_count
    digits = max(5, len(str(total)))
    comp = COMPRESSION[compression]
    alpha_out = keep_alpha and info.has_alpha
    workers = workers or min(8, os.cpu_count() or 2)

    def work(index: int, sample: bytes) -> None:
        img = decode_frame(sample, track.width, track.height, keep_alpha=alpha_out)
        extra = {}
        if img.ndim == 3:
            extra["photometric"] = "rgb"
            if img.shape[2] == 4:
                extra["extrasamples"] = ["unassalpha"]
        else:
            extra["photometric"] = "minisblack"
        name = f"{base}_{index:0{digits}d}.tif"
        tifffile.imwrite(os.path.join(target, name), img, compression=comp, **extra)

    start = time.monotonic()
    done = 0
    pending: deque = deque()
    with open(path, "rb") as f, ThreadPoolExecutor(workers) as pool:
        for i, (off, size) in enumerate(zip(track.sample_offsets, track.sample_sizes)):
            if cancel is not None and cancel.is_set():
                break
            f.seek(off)
            pending.append(pool.submit(work, i, f.read(size)))
            # Keep memory bounded: don't read too far ahead of the encoders.
            while len(pending) >= workers * 2 or (pending and pending[0].done()):
                pending.popleft().result()
                done += 1
                if on_progress:
                    on_progress(Progress(done, total, time.monotonic() - start))
        while pending:
            pending.popleft().result()
            done += 1
            if on_progress:
                on_progress(Progress(done, total, time.monotonic() - start))
    return target, done
