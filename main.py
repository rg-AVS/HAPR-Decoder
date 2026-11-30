"""HAP to TIFF — decode HAP / HAP Alpha / HAP Q / HAP Q Alpha / HAP R / HAP HDR
clips into one TIFF per frame at the clip's own resolution.

    python main.py                         # open the window
    python main.py clip.mov                # open the window with a clip loaded
    python main.py clip.mov D:\\Stills      # no window: convert straight away
"""

from __future__ import annotations

import argparse
import sys


def run_cli(args) -> int:
    from hap_decoder.exporter import export_tiffs, inspect

    info = inspect(args.clip)
    print(f"Codec        {info.codec_name} ({info.fourcc})")
    print(f"Resolution   {info.width} x {info.height}")
    print(f"Frame rate   {info.frame_rate_text}")
    print(f"Length       {info.duration_text}")
    print(f"Frames       {info.frame_count}")
    print(f"TIFF output  {info.output_text}")

    def show(p):
        width = 40
        filled = int(width * p.done / max(p.total, 1))
        bar = "#" * filled + "-" * (width - filled)
        sys.stdout.write(f"\r[{bar}] {p.done}/{p.total}  {p.fps:5.1f} fps")
        sys.stdout.flush()

    folder, n = export_tiffs(
        args.clip,
        args.output,
        subfolder=not args.no_subfolder,
        compression=args.compression,
        keep_alpha=not args.no_alpha,
        on_progress=show,
    )
    print(f"\nDone — {n} TIFFs saved to {folder}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode HAP clips to one TIFF per frame.")
    parser.add_argument("clip", nargs="?", help="HAP .mov to decode")
    parser.add_argument("output", nargs="?", help="Folder to save TIFFs to (skips the window)")
    parser.add_argument("--compression", choices=["none", "lzw", "deflate"], default="none")
    parser.add_argument("--no-subfolder", action="store_true",
                        help="Write straight into the output folder")
    parser.add_argument("--no-alpha", action="store_true", help="Drop the alpha channel")
    args = parser.parse_args()

    if args.clip and args.output:
        return run_cli(args)

    from hap_decoder.gui import run_gui

    return run_gui(args.clip)


if __name__ == "__main__":
    sys.exit(main())
