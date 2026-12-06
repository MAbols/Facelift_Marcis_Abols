"""
Render a reconstructed head (gaussians.ply) from chosen viewpoints and make
labelled screenshots for the README and ORTUS.

Usage:
    python scripts/render_views.py --run-dir results/frontal
    python scripts/render_views.py --run-dir results/profile --gif
    python scripts/render_views.py --run-dir results/frontal --views front yaw_plus45 below

Writes into <run-dir>/views/:
    <view>.png            plain render, e.g. front.png, yaw_plus45.png
    <view>_labelled.png   the same with a caption naming the source photo
    contact_sheet.png     source photo, FaceLift's aligned input and all views
    turntable.gif         (only with --gif) small looping animation

The Gaussians are rendered with FaceLift's own rasterizer
(gslrm.model.gaussians_renderer.render_opencv_cam); this script only chooses
the cameras. Needs an NVIDIA GPU.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import REPO_ROOT, make_facelift_importable, read_json, relative_to_repo

make_facelift_importable()

import torch  # noqa: E402

# Camera setup used by FaceLift's turntable video (get_turntable_cameras):
# distance from the head centre and horizontal field of view.
CAMERA_DISTANCE = 2.7
FIELD_OF_VIEW_DEG = 50.0

# FaceLift places the camera of the generated FRONT view at azimuth 270°,
# i.e. at (0, -2.7, 0) (camera index 2 in utils_folder/opencv_cameras.json,
# the first one used in inference.py). Yaw 0 below means that camera.
FRONT_AZIMUTH_DEG = 270.0

# Viewpoints to render: name -> (yaw°, pitch°, Latvian description for captions).
# Yaw turns the camera around the head (vertical axis); pitch raises (+) or
# lowers (-) it. Which yaw sign is the subject's left or right is checked on
# the renders and written in README.md.
VIEWS = {
    "front":       (0,    0,   "pretskats"),
    "yaw_plus45":  (45,   0,   "trīs ceturtdaļu skats"),
    "yaw_minus45": (-45,  0,   "trīs ceturtdaļu skats"),
    "yaw_plus90":  (90,   0,   "sānskats"),
    "yaw_minus90": (-90,  0,   "sānskats"),
    "below":       (30,  -25,  "no apakšas: žoklis un zods"),
    "back":        (180,  0,   "pakausis (ievadē nav redzams)"),
}

BACKGROUND = (1.0, 1.0, 1.0)  # white, as in FaceLift's renders


# --------------------------------------------------------------------------
# Cameras and rendering
# --------------------------------------------------------------------------

def orbit_camera(yaw_deg: float, pitch_deg: float, image_size: int):
    """
    Camera on a sphere around the head, looking at its centre.

    Same conventions as FaceLift's get_turntable_cameras(): the world z axis
    points up and cameras use OpenCV axes (x right, y down, z forward).

    Returns (camera_to_world 4x4 matrix, [fx, fy, cx, cy]).
    """
    if abs(pitch_deg) >= 89:
        raise ValueError("pitch must be between -89° and 89° (the camera would look straight up/down)")

    azimuth = np.deg2rad(FRONT_AZIMUTH_DEG + yaw_deg)
    elevation = np.deg2rad(pitch_deg)
    world_up = np.array([0.0, 0.0, 1.0])

    position = CAMERA_DISTANCE * np.array([
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ])
    forward = -position / np.linalg.norm(position)  # look at the origin
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = np.stack([right, -up, forward], axis=1)  # OpenCV: y points down
    camera_to_world[:3, 3] = position

    focal = image_size / (2 * np.tan(np.deg2rad(FIELD_OF_VIEW_DEG) / 2))
    intrinsics = np.array([focal, focal, image_size / 2, image_size / 2])
    return camera_to_world, intrinsics


def load_gaussians(ply_path: Path):
    """Load gaussians.ply with FaceLift's own loader (sh_degree 0, as in configs/gslrm.yaml)."""
    from gslrm.model.gaussians_renderer import GaussianModel

    gaussians = GaussianModel(sh_degree=0)
    gaussians.load_ply(str(ply_path))
    return gaussians.to("cuda")


def render(gaussians, yaw_deg: float, pitch_deg: float, image_size: int) -> Image.Image:
    from gslrm.model.gaussians_renderer import render_opencv_cam

    camera_to_world, intrinsics = orbit_camera(yaw_deg, pitch_deg, image_size)
    with torch.no_grad():
        output = render_opencv_cam(
            gaussians, image_size, image_size,
            torch.from_numpy(camera_to_world).float().cuda(),
            torch.from_numpy(intrinsics).float().cuda(),
            bg_color=BACKGROUND,
        )
    pixels = output["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


# --------------------------------------------------------------------------
# Captions and contact sheet
# --------------------------------------------------------------------------

def caption_font(size: int) -> ImageFont.FreeTypeFont:
    """DejaVu Sans ships with matplotlib and covers Latvian letters (ā, č, ē, ģ ...)."""
    try:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except (ImportError, OSError):
        return ImageFont.load_default(size=size)


def add_caption(image: Image.Image, lines: list[str]) -> Image.Image:
    """Return a copy of the image with text lines in a white bar below it."""
    # Start with a size relative to the image and shrink until the longest line fits.
    font_size = max(14, image.width // 32)
    font = caption_font(font_size)
    while font_size > 10 and max(font.getlength(line) for line in lines) > image.width - 16:
        font_size -= 1
        font = caption_font(font_size)
    line_height = font.size + 6
    captioned = Image.new("RGB", (image.width, image.height + line_height * len(lines) + 10), "white")
    captioned.paste(image, (0, 0))
    draw = ImageDraw.Draw(captioned)
    for i, line in enumerate(lines):
        draw.text((8, image.height + 5 + i * line_height), line, fill=(0, 0, 0), font=font)
    return captioned


def fit_into_square(image: Image.Image, size: int) -> Image.Image:
    """Shrink an image to fit a size x size white square, keeping proportions."""
    image = image.copy()
    image.thumbnail((size, size), Image.LANCZOS)
    square = Image.new("RGB", (size, size), "white")
    square.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return square


def make_contact_sheet(cells: list[tuple[Image.Image, str]], title: str, columns: int = 3, cell_size: int = 360) -> Image.Image:
    """Arrange (image, caption) pairs in a grid with a title on top."""
    captioned = [add_caption(fit_into_square(image, cell_size), [caption]) for image, caption in cells]
    cell_height = captioned[0].height
    rows = (len(captioned) + columns - 1) // columns

    title_font = caption_font(22)
    title_height = 44
    sheet = Image.new("RGB", (columns * cell_size, title_height + rows * cell_height), "white")
    ImageDraw.Draw(sheet).text((10, 10), title, fill=(0, 0, 0), font=title_font)
    for i, cell in enumerate(captioned):
        row, column = divmod(i, columns)
        sheet.paste(cell, (column * cell_size, title_height + row * cell_height))
    return sheet


def save_gif(gaussians, path: Path, frames: int = 36, size: int = 320) -> None:
    """Small 360° animation (yaw 0..360°) for the README."""
    images = [render(gaussians, yaw, 0, size) for yaw in np.linspace(0, 360, frames, endpoint=False)]
    images[0].save(path, save_all=True, append_images=images[1:], duration=80, loop=0, optimize=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="results folder made by run_reconstruction.py")
    parser.add_argument("--views", nargs="+", choices=list(VIEWS), default=list(VIEWS), help="views to render (default: all)")
    parser.add_argument("--size", type=int, default=768, help="render size in pixels (default: 768)")
    parser.add_argument("--gif", action="store_true", help="also save a small turntable.gif")
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    log = read_json(run_dir / "run_log.json")
    if log["status"] != "success":
        sys.exit(f"{relative_to_repo(run_dir)} has status '{log['status']}', so there is nothing to render.")
    if not torch.cuda.is_available():
        sys.exit("Rendering needs an NVIDIA GPU (CUDA).")

    source = log.get("original_photo") or Path(log["input_photo"]).name
    views_dir = run_dir / "views"
    views_dir.mkdir(exist_ok=True)

    gaussians = load_gaussians(run_dir / "gaussians.ply")
    print(f"Loaded {gaussians.get_xyz.shape[0]:,} Gaussians from {relative_to_repo(run_dir / 'gaussians.ply')}")

    sheet_cells = [
        (Image.open(REPO_ROOT / log["input_photo"]).convert("RGB"), f"Ievade: {source}"),
        (Image.open(run_dir / "input.png").convert("RGB"), "FaceLift apgriezta/izlīdzināta ievade"),
    ]

    for name in args.views:
        yaw, pitch, description = VIEWS[name]
        image = render(gaussians, yaw, pitch, args.size)
        image.save(views_dir / f"{name}.png")
        add_caption(image, [
            f"Ievade: {source}  |  FaceLift  |  {relative_to_repo(run_dir)}",
            f"Skats: yaw {yaw:+d}°, pitch {pitch:+d}° ({description})",
        ]).save(views_dir / f"{name}_labelled.png")
        sheet_cells.append((image, f"yaw {yaw:+d}°, pitch {pitch:+d}°"))
        print(f"  {name:12s} yaw {yaw:+4d}°  pitch {pitch:+3d}°  ->  {relative_to_repo(views_dir / name)}.png")

    make_contact_sheet(sheet_cells, f"FaceLift 3D rekonstrukcija; ievade: {source}").save(views_dir / "contact_sheet.png")
    print(f"Contact sheet: {relative_to_repo(views_dir / 'contact_sheet.png')}")

    if args.gif:
        save_gif(gaussians, views_dir / "turntable.gif")
        print(f"GIF: {relative_to_repo(views_dir / 'turntable.gif')}")


if __name__ == "__main__":
    main()
