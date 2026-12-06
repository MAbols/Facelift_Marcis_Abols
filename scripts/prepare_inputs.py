"""
Prepare the original photos for FaceLift without changing the originals.

Usage:
    python scripts/prepare_inputs.py
    python scripts/prepare_inputs.py --input-dir data/raw --output-dir data/prepared --max-side 1600

For every photo in data/raw/ (jpg, jpeg, png, heic, heif) this script:
  1. rotates it upright according to the EXIF "Orientation" tag
     (phones store photos sideways and only set this tag);
  2. converts it to 8-bit RGB;
  3. shrinks it so the longest side is at most --max-side pixels
     (never enlarges);
  4. saves it as lossless PNG in data/prepared/ WITHOUT any metadata
     (removes GPS location, camera serial numbers, etc.).

It deliberately does NOT crop, align or remove the background: FaceLift does
that itself (face detection + background removal + alignment), and
scripts/run_reconstruction.py saves the result of that step as input.png.

Every step is logged to data/prepared/preprocessing_log.json.
"""

import argparse
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from common import IMAGE_EXTENSIONS, PREPARED_PHOTOS_DIR, RAW_PHOTOS_DIR, now_iso, relative_to_repo, write_json

EXIF_ORIENTATION_TAG = 0x0112

# Meaning of the EXIF orientation values, for the log.
ORIENTATION_NAMES = {
    1: "normal",
    2: "mirrored horizontally",
    3: "rotated 180°",
    4: "mirrored vertically",
    5: "mirrored + rotated 90° CCW",
    6: "rotated 90° CW",
    7: "mirrored + rotated 90° CW",
    8: "rotated 90° CCW",
}


def enable_heic_support() -> bool:
    """Let Pillow open iPhone HEIC/HEIF files, if pillow-heif is installed."""
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        return False
    register_heif_opener()
    return True


def sha256_of_file(path: Path) -> str:
    """Fingerprint of a file; lets anyone confirm the original was not modified."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_photo(source: Path, output_dir: Path, max_side: int) -> dict:
    """Prepare one photo and return a log entry describing what was done."""
    steps = []

    with Image.open(source) as original:
        original_format = original.format
        original_size = original.size
        original_mode = original.mode
        orientation = original.getexif().get(EXIF_ORIENTATION_TAG, 1)

        # 1. Rotate upright. exif_transpose returns a copy; the original file stays untouched.
        image = ImageOps.exif_transpose(original)

    if orientation != 1:
        steps.append(f"rotated upright using EXIF orientation {orientation} ({ORIENTATION_NAMES.get(orientation, 'unknown')})")

    # 2. Plain RGB. Transparent pixels (only possible in PNG) are put on white.
    if image.mode != "RGB":
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            white = Image.new("RGB", image.size, (255, 255, 255))
            white.paste(image, mask=image.getchannel("A"))
            image = white
        else:
            image = image.convert("RGB")
        steps.append(f"converted colour mode {original_mode} -> RGB")

    # 3. Shrink large photos. Faces in phone photos are far bigger than the
    #    512x512 crop FaceLift uses, so this loses no useful detail but makes
    #    face detection and background removal much faster.
    upright_size = image.size
    scale = min(1.0, max_side / max(upright_size))
    if scale < 1.0:
        new_size = (round(upright_size[0] * scale), round(upright_size[1] * scale))
        image = image.resize(new_size, Image.LANCZOS)
        steps.append(f"resized {upright_size[0]}x{upright_size[1]} -> {new_size[0]}x{new_size[1]} (Lanczos, factor {scale:.4f})")

    # 4. Save as PNG. Pillow writes no EXIF unless asked to, so metadata is dropped.
    output_path = output_dir / f"{source.stem}.png"
    image.save(output_path, format="PNG")
    steps.append("saved as lossless PNG without metadata (EXIF/GPS removed)")

    return {
        "original_file": relative_to_repo(source),
        "original_sha256": sha256_of_file(source),
        "original_format": original_format,
        "original_size_px": list(original_size),
        "exif_orientation": orientation,
        "prepared_file": relative_to_repo(output_path),
        "prepared_size_px": list(image.size),
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=RAW_PHOTOS_DIR, help="folder with original photos (default: data/raw)")
    parser.add_argument("--output-dir", type=Path, default=PREPARED_PHOTOS_DIR, help="folder for prepared copies (default: data/prepared)")
    parser.add_argument("--max-side", type=int, default=1600, help="longest side in pixels after resizing (default: 1600)")
    args = parser.parse_args()

    heic_supported = enable_heic_support()

    photos = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not photos:
        raise SystemExit(f"No photos found in {args.input_dir}. Put frontal.jpg and profile.jpg there.")

    if args.input_dir.resolve() == args.output_dir.resolve():
        raise SystemExit("Input and output folders must differ, so originals are never overwritten.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for photo in photos:
        if photo.suffix.lower() in {".heic", ".heif"} and not heic_supported:
            raise SystemExit(f"{photo.name} is HEIC, but pillow-heif is not installed: pip install pillow-heif")
        entry = prepare_photo(photo, args.output_dir, args.max_side)
        entries.append(entry)

        print(f"\n{entry['original_file']}  ->  {entry['prepared_file']}")
        for step in entry["steps"]:
            print(f"  - {step}")

    log_path = args.output_dir / "preprocessing_log.json"
    write_json(log_path, {
        "created": now_iso(),
        "script": "scripts/prepare_inputs.py",
        "settings": {"max_side_px": args.max_side},
        "note": "Cropping, background removal and alignment are done later by FaceLift itself; see input.png in each results folder.",
        "photos": entries,
    })
    print(f"\nLog written to {relative_to_repo(log_path)}")


if __name__ == "__main__":
    main()
