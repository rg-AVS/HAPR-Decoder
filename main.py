"""HAP to TIFF — decode HAP / HAP Alpha / HAP Q / HAP Q Alpha / HAP R / HAP HDR
clips into one TIFF per frame at the clip's own resolution.

    python main.py                         # open the window
    python main.py clip.mov                # open the window with a clip loaded
    python main.py clip.mov D:\\Stills      # no window: convert straight away
"""

from __future__ import annotations

import argparse
import os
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

    last = {"phase": None}

    def show(p):
        if last["phase"] not in (None, p.phase):
            sys.stdout.write("\n")
        last["phase"] = p.phase
        label = "Checking alpha " if p.phase == "checking" else "Converting     "
        width = 40
        filled = int(width * p.done / max(p.total, 1))
        bar = "#" * filled + "-" * (width - filled)
        sys.stdout.write(f"\r{label}[{bar}] {p.done}/{p.total}  {p.fps:5.1f} fps")
        sys.stdout.flush()

    folder, n = export_tiffs(
        args.clip,
        args.output,
        subfolder=not args.no_subfolder,
        compression=args.compression,
        keep_alpha=not args.no_alpha,
        detect_alpha=not args.keep_solid_alpha,
        on_progress=show,
    )
    if not folder:
        print("\nStopped before any frames were saved.")
        return 1
    print(f"\nDone — {n} TIFFs saved to {folder}")
    if last["phase"] and info.output_kind == "rgba8" and not args.no_alpha and not args.keep_solid_alpha:
        import tifffile

        first = sorted(f for f in os.listdir(folder) if f.endswith(".tif"))[0]
        if tifffile.TiffFile(os.path.join(folder, first)).pages[0].shape[-1] == 3:
            print("Saved as RGB: the alpha was solid on every frame (use --keep-solid-alpha to keep it).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode HAP clips to one TIFF per frame.")
    parser.add_argument("clip", nargs="?", help="HAP .mov to decode")
    parser.add_argument("output", nargs="?", help="Folder to save TIFFs to (skips the window)")
    parser.add_argument("--compression", choices=["none", "lzw", "deflate"], default="none")
    parser.add_argument("--no-subfolder", action="store_true",
                        help="Write straight into the output folder")
    parser.add_argument("--no-alpha", action="store_true", help="Drop the alpha channel")
    parser.add_argument("--keep-solid-alpha", action="store_true",
                        help="Keep the alpha channel even when it is solid on every frame")
    args = parser.parse_args()

    if args.clip and args.output:
        return run_cli(args)

    from hap_decoder.gui import run_gui

    return run_gui(args.clip)


if __name__ == "__main__":
    sys.exit(main())
