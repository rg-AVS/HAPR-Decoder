"""Minimal QuickTime / MP4 reader — just enough to pull HAP frames out of a .mov.

HAP frames are stored as ordinary video samples, so all we need from the
container is: the video track's codec (fourcc), its size, its timing and the
byte position + length of every sample.
"""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

# Atoms that only contain other atoms.
_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


class ContainerError(Exception):
    """The file is not a QuickTime/MP4 file we can read."""


@dataclass
class VideoTrack:
    fourcc: str
    width: int
    height: int
    depth: int
    timescale: int
    duration: int  # in timescale units
    sample_offsets: list[int] = field(default_factory=list)
    sample_sizes: list[int] = field(default_factory=list)
    sample_deltas: list[int] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return len(self.sample_offsets)

    @property
    def frame_rate(self) -> Fraction:
        if not self.sample_deltas or not self.timescale:
            return Fraction(0)
        delta = Counter(self.sample_deltas).most_common(1)[0][0]
        return Fraction(self.timescale, delta) if delta else Fraction(0)

    @property
    def duration_seconds(self) -> float:
        if self.timescale and sum(self.sample_deltas):
            return sum(self.sample_deltas) / self.timescale
        if self.timescale:
            return self.duration / self.timescale
        return 0.0


def _iter_atoms(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, kind = struct.unpack(">I4s", hdr)
        header = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, pos + size
        pos += size


def _read(f, start: int, end: int) -> bytes:
    f.seek(start)
    return f.read(end - start)


def _parse_trak(f, start: int, end: int) -> VideoTrack | None:
    boxes: dict[bytes, bytes] = {}

    def walk(s, e):
        for kind, body_start, body_end in _iter_atoms(f, s, e):
            if kind in _CONTAINERS:
                walk(body_start, body_end)
            elif kind in (b"hdlr", b"mdhd", b"stsd", b"stts", b"stsc", b"stsz", b"stco", b"co64"):
                boxes.setdefault(kind, _read(f, body_start, body_end))

    walk(start, end)

    hdlr = boxes.get(b"hdlr")
    if not hdlr or hdlr[8:12] != b"vide":
        return None

    mdhd = boxes[b"mdhd"]
    if mdhd[0] == 1:
        timescale, duration = struct.unpack(">IQ", mdhd[20:32])
    else:
        timescale, duration = struct.unpack(">II", mdhd[12:20])

    stsd = boxes[b"stsd"]
    entry = stsd[8:]
    fourcc = entry[4:8].decode("latin-1")
    # VisualSampleEntry: 8 hdr + 6 reserved + 2 dref + 16 version/vendor/quality
    width, height = struct.unpack(">HH", entry[32:36])
    depth = struct.unpack(">H", entry[82:84])[0] if len(entry) >= 84 else 0

    # Sample sizes
    stsz = boxes[b"stsz"]
    uniform, count = struct.unpack(">II", stsz[4:12])
    if uniform:
        sizes = [uniform] * count
    else:
        sizes = list(struct.unpack(f">{count}I", stsz[12 : 12 + 4 * count]))

    # Chunk offsets
    if b"co64" in boxes:
        co = boxes[b"co64"]
        n = struct.unpack(">I", co[4:8])[0]
        chunk_offsets = list(struct.unpack(f">{n}Q", co[8 : 8 + 8 * n]))
    else:
        co = boxes[b"stco"]
        n = struct.unpack(">I", co[4:8])[0]
        chunk_offsets = list(struct.unpack(f">{n}I", co[8 : 8 + 4 * n]))

    # Sample-to-chunk
    stsc = boxes[b"stsc"]
    n = struct.unpack(">I", stsc[4:8])[0]
    runs = [struct.unpack(">III", stsc[8 + 12 * i : 20 + 12 * i]) for i in range(n)]

    offsets: list[int] = []
    sample = 0
    for ci, chunk_off in enumerate(chunk_offsets):
        chunk_no = ci + 1
        per_chunk = 0
        for first, spc, _ in runs:
            if first <= chunk_no:
                per_chunk = spc
            else:
                break
        pos = chunk_off
        for _ in range(per_chunk):
            if sample >= count:
                break
            offsets.append(pos)
            pos += sizes[sample]
            sample += 1

    # Time-to-sample
    deltas: list[int] = []
    stts = boxes.get(b"stts")
    if stts:
        n = struct.unpack(">I", stts[4:8])[0]
        for i in range(n):
            c, d = struct.unpack(">II", stts[8 + 8 * i : 16 + 8 * i])
            deltas.extend([d] * c)

    return VideoTrack(
        fourcc=fourcc,
        width=width,
        height=height,
        depth=depth,
        timescale=timescale,
        duration=duration,
        sample_offsets=offsets,
        sample_sizes=sizes[: len(offsets)],
        sample_deltas=deltas[: len(offsets)],
    )


def open_video_track(path: str) -> VideoTrack:
    """Return the first video track in a .mov/.mp4 file."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        file_end = f.tell()
        moov = None
        for kind, s, e in _iter_atoms(f, 0, file_end):
            if kind == b"moov":
                moov = (s, e)
                break
        if moov is None:
            raise ContainerError(
                "This doesn't look like a QuickTime (.mov) file — no movie header found."
            )
        for kind, s, e in _iter_atoms(f, *moov):
            if kind == b"trak":
                track = _parse_trak(f, s, e)
                if track is not None:
                    return track
    raise ContainerError("The file has no video track.")
