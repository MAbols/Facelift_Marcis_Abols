"""
Run FaceLift on ONE prepared photo and save all results in their own folder.

Usage:
    python scripts/run_reconstruction.py --image data/prepared/frontal.png
    python scripts/run_reconstruction.py --image data/prepared/profile.png

    # Only check face detection and alignment (fast, no 3D reconstruction):
    python scripts/run_reconstruction.py --image data/prepared/profile.png --detect-only

    # Further attempts if the face in a photo is not detected. Each attempt
    # gets its own --run-name, so nothing is overwritten or mixed up:
    python scripts/run_reconstruction.py --image data/prepared/profile.png --min-confidence 0.5 --run-name profile_conf050
    python scripts/run_reconstruction.py --image data/prepared/profile.png --face-box 400 200 900 800 --run-name profile_manual_box
    python scripts/run_reconstruction.py --image data/prepared/profile.png --crop-mode none --run-name profile_no_crop

Pipeline (the same steps as external/FaceLift/inference.py):
  1. remove background (rembg), detect face (MTCNN), align to 512x512 -> input.png
  2. multi-view diffusion generates 6 views of the head                -> multiview.png
  3. GS-LRM turns the 6 views into 3D Gaussians                        -> gaussians.ply
  4. render the Gaussians from the 6 view directions                   -> output.png
  5. render a 360° turntable video                                     -> turntable.mp4
Plus detection.png (detected face boxes) and run_log.json (settings, face
detection result, timings, GPU memory, output files).

Differences from upstream inference.py (all listed in README.md):
  - Face detection is explicit. All detections and confidences are logged.
    If no face is found the run STOPS with an error. Upstream only prints a
    one-line warning, falls back to the whole uncropped image and still
    produces a 3D head, which is easy to mistake for a real result.
  - The face crop can actually be switched off (--crop-mode none). In
    upstream's command line --auto_crop is store_true with default True,
    so it can never be False.
  - On GPUs older than Ampere (e.g. Colab's T4), GS-LRM's attention layers use
    PyTorch's scaled_dot_product_attention instead of FlashAttention, whose
    kernels need compute capability 8.0+. Both compute exact attention.
  - The diffusion model is freed before GS-LRM is loaded, and GS-LRM runs
    under torch.no_grad() in eval mode, to fit Colab's 15 GB GPU / 12 GB RAM.
  - One photo per run, so every input has its own folder and log.
"""

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (
    FACELIFT_DIR, PREPARED_PHOTOS_DIR, RESULTS_DIR, git_commit, make_facelift_importable,
    now_iso, read_json, relative_to_repo, write_json,
)

make_facelift_importable()

import torch  # noqa: E402  (must come after FaceLift is on sys.path)
from utils_folder import face_utils  # noqa: E402  FaceLift's own preprocessing helpers

# Gaussian filtering applied before saving gaussians.ply.
# Copied unchanged from external/FaceLift/inference.py (process_single_image).
GAUSSIAN_FILTERS = dict(
    opacity_thres=0.04,
    scaling_thres=0.1,
    floater_thres=0.6,
    crop_bbx=[-0.91, 0.91, -0.91, 0.91, -1.0, 1.0],
    cam_origins=None,
    nearfar_percent=(0.0001, 1.0),
)

UPSTREAM_MIN_CONFIDENCE = 0.8  # threshold hard-coded in face_utils.select_face()
IMAGE_SIZE = 512               # FaceLift works at 512x512


class FaceNotDetectedError(RuntimeError):
    """Raised when no face passes the confidence threshold."""


class FixedBoxDetector:
    """
    Stand-in for MTCNN inside FaceLift's crop_face().

    crop_face() calls detector.detect() and then aligns the image around the
    box it gets back. Giving it a box we already chose (from logged MTCNN
    detections or typed in by hand) lets us reuse FaceLift's own alignment
    code unchanged.
    """

    def __init__(self, box):
        self.box = np.asarray(box, dtype=np.float32)

    def detect(self, image):
        return self.box[None, :], np.array([1.0], dtype=np.float32)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True, help="prepared photo, e.g. data/prepared/frontal.png")
    parser.add_argument("--run-name", help="name of the results folder (default: photo file name without extension)")
    parser.add_argument("--crop-mode", choices=["auto", "box", "none"], default="auto",
                        help="auto = MTCNN face detection (upstream default); box = use --face-box; "
                             "none = no face crop, whole photo squeezed to 512x512 (upstream's non-cropping path)")
    parser.add_argument("--min-confidence", type=float, default=UPSTREAM_MIN_CONFIDENCE,
                        help=f"MTCNN confidence a face must exceed (upstream: {UPSTREAM_MIN_CONFIDENCE})")
    parser.add_argument("--face-box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                        help="face box in pixels of the prepared photo; implies --crop-mode box")
    parser.add_argument("--seed", type=int, default=4, help="random seed for multi-view diffusion (upstream default: 4)")
    parser.add_argument("--guidance-scale", type=float, default=3.0, help="diffusion guidance scale (upstream default: 3.0)")
    parser.add_argument("--steps", type=int, default=50, help="diffusion steps (upstream default: 50)")
    parser.add_argument("--detect-only", action="store_true", help="stop after face detection and alignment")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing results folder")
    args = parser.parse_args()

    if args.face_box is not None:
        args.crop_mode = "box"
    if args.crop_mode == "box" and args.face_box is None:
        parser.error("--crop-mode box needs --face-box X1 Y1 X2 Y2")
    if not args.image.exists():
        parser.error(f"photo not found: {args.image}")
    args.run_name = args.run_name or args.image.stem
    return args


# --------------------------------------------------------------------------
# Step 1: background removal, face detection, alignment
# --------------------------------------------------------------------------

def remove_background(photo_rgb: np.ndarray) -> np.ndarray:
    """
    First half of FaceLift's preprocess_image(): cut out the person with
    rembg and paste them on a white background. Returns an RGB array.
    """
    rgba = Image.fromarray(face_utils.prepare_foreground_with_rembg(photo_rgb))
    white = Image.new("RGB", rgba.size, face_utils.DEFAULT_BACKGROUND_COLOR)
    return np.array(Image.alpha_composite(white.convert("RGBA"), rgba).convert("RGB"))


def detect_faces(image_rgb: np.ndarray) -> list[dict]:
    """Run FaceLift's MTCNN detector and return EVERY detection with its confidence."""
    boxes, confidences = face_utils.FACE_DETECTOR.detect(image_rgb)
    if boxes is None:
        return []
    return [
        {"box": [round(float(value), 1) for value in box], "confidence": round(float(confidence), 4)}
        for box, confidence in zip(boxes, confidences)
    ]


def choose_face(detections: list[dict], min_confidence: float) -> dict | None:
    """Same rule as face_utils.select_face(): largest face above the threshold."""
    candidates = [d for d in detections if d["confidence"] > min_confidence]
    if not candidates:
        return None

    def area(detection):
        x1, y1, x2, y2 = detection["box"]
        return (x2 - x1) * (y2 - y1)

    return max(candidates, key=area)


def save_detection_image(image_rgb: np.ndarray, detections: list[dict], chosen_box, path: Path, title: str) -> None:
    """Draw all face boxes (green = used, red = rejected) for documentation."""
    image = Image.fromarray(image_rgb).copy()
    draw = ImageDraw.Draw(image)
    line_width = max(2, image.width // 300)
    font = ImageFont.load_default(size=max(14, image.width // 40))

    for detection in detections:
        is_chosen = chosen_box is not None and detection["box"] == list(chosen_box)
        colour = (0, 170, 0) if is_chosen else (220, 0, 0)
        draw.rectangle(detection["box"], outline=colour, width=line_width)
        x1, y1 = detection["box"][:2]
        draw.text((x1, max(0, y1 - font.size - 4)), f"{detection['confidence']:.3f}", fill=colour, font=font)

    if chosen_box is not None and not any(d["box"] == list(chosen_box) for d in detections):
        draw.rectangle(list(chosen_box), outline=(0, 120, 255), width=line_width)  # manual box

    draw.rectangle([0, 0, image.width, font.size + 12], fill=(255, 255, 255))
    draw.text((6, 4), title, fill=(0, 0, 0), font=font)
    image.save(path)


def prepare_aligned_input(args: argparse.Namespace, run_dir: Path, log: dict) -> Image.Image:
    """Return the 512x512 image that goes into FaceLift, logging how it was made."""
    photo_rgb = np.array(Image.open(args.image).convert("RGB"))
    height, width = photo_rgb.shape[:2]
    detection_log = {"crop_mode": args.crop_mode, "photo_size_px": [width, height]}
    log["face_detection"] = detection_log

    if args.crop_mode == "none":
        # Upstream function for --auto_crop False: background removal, then a
        # plain resize to 512x512 that does NOT keep the aspect ratio.
        detection_log["method"] = "no face crop: face_utils.preprocess_image_without_cropping()"
        if width != height:
            stretch = (width / height)
            detection_log["warning"] = (
                f"photo is {width}x{height}; resizing to {IMAGE_SIZE}x{IMAGE_SIZE} distorts its proportions "
                f"(horizontal scale x{IMAGE_SIZE / width:.3f}, vertical x{IMAGE_SIZE / height:.3f}, aspect {stretch:.3f} -> 1)"
            )
            print("WARNING:", detection_log["warning"])
        return face_utils.preprocess_image_without_cropping(photo_rgb)

    background_removed = remove_background(photo_rgb)

    if args.crop_mode == "box":
        chosen_box = [float(v) for v in args.face_box]
        detections = []
        detection_log["method"] = "manual face box + FaceLift alignment (face_utils.crop_face)"
    else:
        detections = detect_faces(background_removed)
        chosen = choose_face(detections, args.min_confidence)
        chosen_box = chosen["box"] if chosen else None
        detection_log["method"] = "MTCNN on background-removed photo + FaceLift alignment (face_utils.crop_face)"
        detection_log["min_confidence"] = args.min_confidence
        detection_log["detections"] = detections

    detection_log["chosen_box"] = chosen_box
    title = f"{args.image.name}: " + (
        f"face box used ({args.crop_mode})" if chosen_box else f"NO FACE above confidence {args.min_confidence}"
    )
    save_detection_image(background_removed, detections, chosen_box, run_dir / "detection.png", title)

    if chosen_box is None:
        best = max((d["confidence"] for d in detections), default=None)
        raise FaceNotDetectedError(
            f"No face with confidence > {args.min_confidence} in {args.image.name}. "
            f"MTCNN found {len(detections)} candidate(s)"
            + (f", best confidence {best:.4f}." if best is not None else ".")
        )

    aligned, crop_parameters = face_utils.crop_face(
        background_removed,
        FixedBoxDetector(chosen_box),
        face_utils.FACE_SIZE,
        face_utils.FACE_CENTER,
        IMAGE_SIZE,
        face_utils.DEFAULT_BACKGROUND_COLOR,
    )
    detection_log["alignment"] = {key: round(float(value), 4) for key, value in crop_parameters.items()}
    return aligned


# --------------------------------------------------------------------------
# Steps 2-5: FaceLift models
# --------------------------------------------------------------------------

def free_gpu_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def use_pytorch_attention_on_older_gpus(model, device: torch.device) -> str:
    """
    FaceLift's GS-LRM always requests xformers FlashAttention kernels, which
    only exist for GPUs with compute capability 8.0+ (Ampere and newer).
    On older GPUs, switch every attention layer to the code path FaceLift
    already contains for this case: torch.nn.functional.scaled_dot_product_attention.
    """
    major, minor = torch.cuda.get_device_capability(device)
    if major >= 8:
        return f"xformers FlashAttention (upstream default; compute capability {major}.{minor})"

    from gslrm.model.utils_transformer import SelfAttention

    attention_layers = [module for module in model.modules() if isinstance(module, SelfAttention)]
    for layer in attention_layers:
        layer.use_flashatt_v2 = False
    return (f"PyTorch scaled_dot_product_attention in {len(attention_layers)} layers "
            f"(compute capability {major}.{minor} < 8.0, FlashAttention unavailable)")


def generate_multiview(aligned_input: Image.Image, args, device, model_paths) -> list[Image.Image]:
    """Step 2: multi-view diffusion. Returns all generated views (6 or 7)."""
    import inference as facelift  # external/FaceLift/inference.py

    mvdiffusion_path = model_paths[0]
    pipeline, generator, prompt_embeddings = facelift.initialize_mvdiffusion_pipeline(mvdiffusion_path, device)
    generator.manual_seed(args.seed)

    images = pipeline(
        aligned_input,
        None,
        prompt_embeds=prompt_embeddings,
        guidance_scale=args.guidance_scale,
        num_images_per_prompt=1,
        num_inference_steps=args.steps,
        generator=generator,
        eta=1.0,
    ).images

    del pipeline, prompt_embeddings  # free ~4 GB of GPU memory before GS-LRM
    free_gpu_memory()
    return images


def select_six_views(all_views: list[Image.Image]) -> list[Image.Image]:
    """Same view selection as upstream: drop the first image if 7 were generated."""
    if len(all_views) == 7:
        return all_views[1:]
    if len(all_views) == 6:
        return all_views
    raise ValueError(f"Unexpected number of views: {len(all_views)}")


def reconstruct_gaussians(views: list[Image.Image], device, model_paths, log: dict):
    """Step 3: GS-LRM. Returns the model output (Gaussians + renders)."""
    import inference as facelift
    from einops import rearrange
    from easydict import EasyDict

    _, gslrm_checkpoint, gslrm_config = model_paths
    model = facelift.initialize_gslrm_model(gslrm_checkpoint, gslrm_config, device)
    model.eval()  # as in the official HuggingFace demo app
    log["attention"] = use_pytorch_attention_on_older_gpus(model, device)
    print("Attention:", log["attention"])

    camera_intrinsics, camera_to_world = facelift.setup_camera_parameters(device)

    # Batch layout copied from upstream process_single_image().
    images = np.stack([np.array(view) for view in views], axis=0)
    images = torch.from_numpy(images).float()[None].to(device) / 255
    images = rearrange(images, "b v h w c -> b v c h w")
    index = torch.stack([
        torch.zeros(images.size(1)).long(),
        torch.arange(images.size(1)).long(),
    ], dim=-1)[None].to(device)

    batch = EasyDict({"image": images, "c2w": camera_to_world, "fxfycxcy": camera_intrinsics, "index": index})

    with torch.no_grad(), torch.autocast(enabled=True, device_type="cuda", dtype=torch.float16):
        result = model.forward(batch, create_visual=False, split_data=True)

    del model
    free_gpu_memory()
    return result


def save_view_renders(result, path: Path) -> None:
    """Step 4: the GS-LRM renders side by side (copied from upstream)."""
    from einops import rearrange

    renders = result.render[0].unsqueeze(0).detach()
    num_views = renders.size(1)
    if num_views > 10:
        renders = renders[:, :: num_views // 10, :, :, :]
    renders = rearrange(renders, "x v c h w -> (x h) (v w) c")
    renders = (renders.cpu().float().numpy() * 255.0).clip(0.0, 255.0).astype(np.uint8)
    Image.fromarray(renders).save(path)


def save_turntable(gaussians, path: Path) -> None:
    """Step 5: 360° turntable video (upstream render_turntable + imageseq2video)."""
    import inference as facelift
    from einops import rearrange
    from gslrm.model.gaussians_renderer import imageseq2video, render_turntable

    frames = render_turntable(gaussians, rendering_resolution=IMAGE_SIZE, num_views=facelift.DEFAULT_TURNTABLE_VIEWS)
    frames = rearrange(frames, "h (v w) c -> v h w c", v=facelift.DEFAULT_TURNTABLE_VIEWS)
    imageseq2video(np.ascontiguousarray(frames), str(path), fps=facelift.DEFAULT_TURNTABLE_FPS)


def save_side_by_side(images: list[Image.Image], path: Path) -> None:
    """Paste images in one row (used for multiview.png, like upstream)."""
    strip = Image.new("RGB", (IMAGE_SIZE * len(images), IMAGE_SIZE))
    for i, image in enumerate(images):
        strip.paste(image, (IMAGE_SIZE * i, 0))
    strip.save(path)


# --------------------------------------------------------------------------
# Logging helpers
# --------------------------------------------------------------------------

def original_photo_name(prepared_photo: Path) -> str | None:
    """Look up which original photo a prepared photo came from."""
    log_path = PREPARED_PHOTOS_DIR / "preprocessing_log.json"
    if not log_path.exists():
        return None
    for entry in read_json(log_path).get("photos", []):
        if Path(entry["prepared_file"]).name == prepared_photo.name:
            return Path(entry["original_file"]).name
    return None


class StepTimer:
    """Measures time and peak GPU memory of each pipeline step."""

    def __init__(self, log: dict):
        self.timings = log.setdefault("timings_s", {})
        self.memory = log.setdefault("peak_gpu_memory_gb", {})

    def run(self, name: str, function, *args, **kwargs):
        print(f"\n=== {name} ===")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output = function(*args, **kwargs)
        self.timings[name] = round(time.perf_counter() - start, 1)
        if torch.cuda.is_available():
            self.memory[name] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        print(f"    done in {self.timings[name]} s")
        return output


def describe_outputs(run_dir: Path) -> dict:
    return {
        file.name: {"file": relative_to_repo(file), "size_mb": round(file.stat().st_size / 1024**2, 2)}
        for file in sorted(run_dir.iterdir())
        if file.is_file() and file.name != "run_log.json"
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    run_dir = RESULTS_DIR / args.run_name

    if (run_dir / "run_log.json").exists() and not args.overwrite:
        sys.exit(f"{relative_to_repo(run_dir)} already has results. Use --overwrite or another --run-name.")
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.detect_only and not torch.cuda.is_available():
        sys.exit("FaceLift needs an NVIDIA GPU (CUDA). In Colab: Runtime > Change runtime type > T4 GPU.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    log = {
        "status": "running",
        "run_name": args.run_name,
        "input_photo": relative_to_repo(args.image),
        "original_photo": original_photo_name(args.image),
        "command": "python " + " ".join([relative_to_repo(Path(sys.argv[0]))] + sys.argv[1:]),
        "started": now_iso(),
        "settings": {
            "crop_mode": args.crop_mode,
            "min_confidence": args.min_confidence,
            "face_box": args.face_box,
            "seed": args.seed,
            "guidance_scale_2d": args.guidance_scale,
            "diffusion_steps": args.steps,
            "image_size": IMAGE_SIZE,
            "detect_only": args.detect_only,
        },
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "facelift_commit": git_commit(FACELIFT_DIR),
    }
    timer = StepTimer(log)

    try:
        aligned_input = timer.run("1_preprocess", prepare_aligned_input, args, run_dir, log)
        aligned_input.save(run_dir / "input.png")

        if not args.detect_only:
            import inference as facelift

            model_paths = timer.run("2_get_model_weights", facelift.get_model_paths)  # downloads ~9.3 GB the first time

            all_views = timer.run("3_multiview_diffusion", generate_multiview, aligned_input, args, device, model_paths)
            save_side_by_side(all_views, run_dir / "multiview.png")

            result = timer.run("4_gslrm_reconstruction", reconstruct_gaussians, select_six_views(all_views), device, model_paths, log)

            gaussians = result.gaussians[0].apply_all_filters(**GAUSSIAN_FILTERS)  # filters in place
            gaussians.save_ply(str(run_dir / "gaussians.ply"))
            log["num_gaussians"] = int(gaussians.get_xyz.shape[0])

            save_view_renders(result, run_dir / "output.png")
            timer.run("5_turntable_video", save_turntable, gaussians, run_dir / "turntable.mp4")

        log["status"] = "success_detect_only" if args.detect_only else "success"

    except FaceNotDetectedError as error:
        log["status"] = "failed_face_detection"
        log["error"] = str(error)
        print(f"\nFACE DETECTION FAILED: {error}")
        print(f"See {relative_to_repo(run_dir / 'detection.png')} and {relative_to_repo(run_dir / 'run_log.json')}")

    except Exception as error:
        log["status"] = "error"
        log["error"] = f"{type(error).__name__}: {error}"
        log["traceback"] = traceback.format_exc()
        raise

    finally:
        log["finished"] = now_iso()
        log["outputs"] = describe_outputs(run_dir)
        write_json(run_dir / "run_log.json", log)
        print(f"\nStatus: {log['status']}. Log: {relative_to_repo(run_dir / 'run_log.json')}")

    if log["status"] == "failed_face_detection":
        sys.exit(2)


if __name__ == "__main__":
    main()
