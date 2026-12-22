# HAP to TIFF

Decodes HAP-family clips into one TIFF per frame, at the clip's own resolution,
with a simple window: pick a clip, pick a folder, read the clip details, watch
the progress bar.

| Codec | FourCC | TIFF written |
|---|---|---|
| HAP | `Hap1` | 8-bit RGB |
| HAP Alpha | `Hap5` | 8-bit RGB + alpha |
| HAP Q | `HapY` | 8-bit RGB |
| HAP Q Alpha | `HapM` | 8-bit RGB + alpha |
| HAP Alpha-Only | `HapA` | 8-bit greyscale |
| HAP R | `Hap7` | 8-bit RGB + alpha (RGB if the clip is flagged 24-bit) |
| HAP HDR ("HAP H") | `HapH` | 32-bit float RGB |

Alpha is written as straight (unassociated) alpha, as HAP stores it.

**Solid alpha is left out.** Some encoders, including Vidvox's, mark every HAP R
clip as having alpha, even RGB-only ones. Before converting a clip with alpha,
the decoder checks every frame. If no pixel's alpha is below 250 (out of 255),
it saves plain RGB TIFFs instead. The window runs this check as soon as a clip
is loaded and shows the result under **Alpha channel**. Turn it off under
Advanced, or with `--keep-solid-alpha` on the command line.
Odd sizes (not a multiple of 4) are cropped back to the true resolution.

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The window shows codec, resolution, frame rate, length, frame count, whether
the clip has alpha, and how much disk space the TIFFs will need. You can also
drag a `.mov` onto the window.

Command line, no window:

```bash
python main.py clip.mov D:\Stills --compression lzw
```

Frames are named `<clip>_00000.tif`, `<clip>_00001.tif`… inside a folder named
after the clip (turn this off with the checkbox or `--no-subfolder`).

## Making HAP R and HAP HDR test clips

`make_hap.py` writes HAP R (`Hap7`) and HAP HDR (`HapH`) .mov files, either from a
built-in test pattern or from any clip / image sequence FFmpeg can read.

```bash
pip install etcpak
```

```bash
python make_hap.py hapr test_hapr.mov
python make_hap.py hapr test_hapr_rgb.mov --no-alpha --size 3840x2160 --fps 50
python make_hap.py haphdr test_hdr.mov
python make_hap.py haphdr shot_hdr.mov --input shot.%04d.exr --fps 25
```

The HAP R pattern has an alpha fade; the HDR pattern has a ramp running up to
16.0 (four stops over white) and a 4.0 square. The HDR encoder is a simple
built-in one meant for test clips, not for show content. Converting from
`--input` needs `ffmpeg` on the PATH.

## Tests

```bash
pip install etcpak pytest
python -m pytest tests
```

The tests build HAP R, HAP HDR, HAP Q Alpha and Alpha-Only clips in memory
(plain, Snappy and chunked) and round-trip them through the decoder and exporter.

## Limits

- QuickTime `.mov` / `.mp4` containers only (not AVI).
- Decoding uses the CPU; a 4K HAP Q clip runs at roughly 10–25 frames a second
  depending on the machine and disk.
