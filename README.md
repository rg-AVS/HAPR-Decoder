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
