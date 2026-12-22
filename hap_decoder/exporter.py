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


# Alpha at or above this on every frame counts as "solid": encoders such as
# Vidvox's flag every HAP R clip as having alpha, and BC7 rounding leaves
# opaque pixels at 254-255 rather than exactly 255.
ALPHA_SOLID = 250


@dataclass
class Progress:
    done: int
    total: int
    elapsed: float
    phase: str = "converting"  # or "checking" (alpha scan)

    @property
    def fps(self) -> float:
        return self.done / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def seconds_left(self) -> float:
        return (self.total - self.done) / self.fps if self.fps > 0 else 0.0


def _frames(path, track, cancel, workers, fn, on_progress, phase):
    """Run fn(index, sample) over every frame in a thread pool, in order.
    fn may return True to stop early. Returns the number of frames done."""
    total = track.frame_count
    start = time.monotonic()
    done = 0
    stop = False
    pending: deque = deque()

    def finish_one():
        nonlocal done, stop
        if pending.popleft().result():
            stop = True
        done += 1
        if on_progress:
            on_progress(Progress(done, total, time.monotonic() - start, phase))

    with open(path, "rb") as f, ThreadPoolExecutor(workers) as pool:
        for i, (off, size) in enumerate(zip(track.sample_offsets, track.sample_sizes)):
            if stop or (cancel is not None and cancel.is_set()):
                break
            f.seek(off)
            pending.append(pool.submit(fn, i, f.read(size)))
            # Keep memory bounded: don't read too far ahead of the workers.
            while len(pending) >= workers * 2 or (pending and pending[0].done()):
                finish_one()
        while pending:
            finish_one()
    return done


def scan_alpha(
    path: str,
    *,
    workers: int | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    cancel: threading.Event | None = None,
) -> bool | None:
    """True if any frame has alpha below ALPHA_SOLID (stops at the first one),
    False if every frame is solid, None if cancelled or not applicable."""
    track = open_video_track(path)
    info = inspect(path)
    if info.output_kind != "rgba8":
        return None
    workers = workers or min(8, os.cpu_count() or 2)
    found = threading.Event()

    def check(index: int, sample: bytes) -> bool:
        if found.is_set():
            return True
        img = decode_frame(sample, track.width, track.height, keep_alpha=True)
        if img[..., 3].min() < ALPHA_SOLID:
            found.set()
        return found.is_set()

    done = _frames(path, track, cancel, workers, check, on_progress, "checking")
    if found.is_set():
        return True
    if done < track.frame_count:
        return None  # cancelled
    return False


def export_tiffs(
    path: str,
    out_dir: str,
    *,
    subfolder: bool = True,
    compression: str = "none",
    keep_alpha: bool = True,
    detect_alpha: bool = True,
    alpha_in_use: bool | None = None,
    workers: int | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[str, int]:
    """Decode every frame of *path* to a TIFF. Returns (folder, frames written).

    With detect_alpha, a clip whose alpha is solid on every frame is saved as
    RGB. Pass alpha_in_use if scan_alpha() has already been run.
    """
    track = open_video_track(path)
    info = inspect(path)
    workers = workers or min(8, os.cpu_count() or 2)
    alpha_out = keep_alpha and info.has_alpha
    if alpha_out and detect_alpha and info.output_kind == "rgba8":
        if alpha_in_use is None:
            alpha_in_use = scan_alpha(path, workers=workers, on_progress=on_progress, cancel=cancel)
            if alpha_in_use is None:  # cancelled during the check
                return "", 0
        alpha_out = alpha_in_use

    base = os.path.splitext(os.path.basename(path))[0]
    target = os.path.join(out_dir, base) if subfolder else out_dir
    os.makedirs(target, exist_ok=True)

    total = track.frame_count
    digits = max(5, len(str(total)))
    comp = COMPRESSION[compression]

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

    done = _frames(path, track, cancel, workers, work, on_progress, "converting")
    return target, done
