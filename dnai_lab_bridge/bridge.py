"""Serves DNAi to the Python functions panel of Didascalie.

    python -m dnai_lab_bridge            # runs DNAi on this computer
    python -m dnai_lab_bridge --cloud    # runs it on the cloud GPU worker
"""

import argparse
import hashlib
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from didascalie.com import Boolean, Enum, Float, Int, Result, register_seg, serve

from . import dnai

# The resolution DNAi's models run at. Finer images are downsampled to it.
MODEL_PIXEL_SIZE = 0.26
MODELS = {"Single model": "single", "Ensemble of 4 (4x slower)": "ensemble"}
# The RGB channels holding CldU then IdU, by the colour of CldU.
CLDU_CHANNELS = {"Green": [1, 0], "Red": [0, 1]}
CACHE_SIZE = 16

log = logging.getLogger("dnai-bridge")


def prepare(image: np.ndarray, pixel_size: float, cldu_colour: str = "Green"):
    """The two analog channels, CldU first, at DNAi's resolution, and their pixel size."""
    channels = image[:, :, CLDU_CHANNELS[cldu_colour]]
    if pixel_size >= MODEL_PIXEL_SIZE:
        return channels, pixel_size
    h, w = channels.shape[:2]
    ratio = pixel_size / MODEL_PIXEL_SIZE
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    return cv2.resize(channels, size, interpolation=cv2.INTER_AREA), pixel_size * w / size[0]


def to_masks(labelmap: np.ndarray, h: int, w: int, width: int = 3) -> dict:
    """Full-size CldU and IdU masks, `width` px around each fiber, each pixel
    going to its nearest analog."""
    labelmap = cv2.resize(labelmap, (w, h), interpolation=cv2.INTER_NEAREST)

    def distance(value):
        outside = (labelmap != value).astype(np.uint8)
        if outside.all():
            return np.full((h, w), np.inf, np.float32)
        return cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    cldu, idu = distance(1), distance(2)
    return {"CldU": (cldu <= width) & (cldu <= idu), "IdU": (idu <= width) & (idu < cldu)}


def save_csv(masks: dict, pixel_size: float, valid_only: bool, frame_name, frame_index,
             folder: Path) -> tuple[Path, int]:
    """Measures the fibers drawn on CldU and IdU. Returns the file and the fiber count."""
    from dnafiber.postprocess.core import refine_segmentation

    missing = [name for name in ("CldU", "IdU") if name not in masks]
    if missing:
        raise ValueError(f"The project has no label named {' or '.join(missing)}.")
    labelmap = np.zeros(masks["CldU"].shape, np.uint8)
    labelmap[masks["CldU"] > 0] = 1
    labelmap[masks["IdU"] > 0] = 2
    table = refine_segmentation(labelmap).to_df(
        pixel_size=pixel_size, img_name=frame_name, filter_invalid=valid_only
    )
    if table.empty:
        raise ValueError("No fibers to save in this frame.")
    # The error model does not run here: the column would read 0 for every fiber.
    table = table.drop(columns="Error probability")

    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{csv_label(frame_name, frame_index)}_{stamp}.csv"
    table.to_csv(path, index=False, encoding="utf-8-sig")  # so Excel reads "µm"
    return path, len(table)


def csv_label(frame_name: str | None, frame_index: int | None) -> str:
    """The frame as a file name: "dir/slide.czi#s0/t0/z0" gives "slide_s0_t0_z0"."""
    if not frame_name:
        return f"frame{frame_index}"
    path, _, plane = frame_name.partition("#")
    stem = Path(path.replace("\\", "/")).stem
    return re.sub(r"[^\w.-]+", "_", f"{stem}_{plane}").strip("._")[:100] or f"frame{frame_index}"


def register(run, row_name: str = "DNAi", pixel_size: float = 0.13,
             csv_folder: Path = Path("~/dnai-fibers").expanduser()) -> None:
    """Adds the DNAi and CSV rows to Didascalie. `run` is `dnai.segment` or a `Cloud`."""
    # Label maps of recent runs, so changing only the fiber width, or clicking
    # the same frame again, does not run DNAi again.
    results: dict[tuple, np.ndarray] = {}

    @register_seg(
        row_name,
        model=Enum(list(MODELS), label="Model"),
        pixel_size=Float(pixel_size, min=0.01, max=9.99, step=0.01, label="Pixel size",
                         hint="Micrometers per pixel of this image"),
        cldu_colour=Enum(list(CLDU_CHANNELS), label="CldU colour",
                         hint="As shown in the Channels panel. The other colour is IdU"),
        tta=Boolean(True, label="Test-time augmentation", hint="More robust, but slower"),
        valid_only=Boolean(True, label="Valid fibers only",
                           hint="Bicolor and tricolor or more. Off also keeps single-color fibers"),
        remove_errors=Boolean(False, label="Remove detected errors",
                              hint="Runs DNAi's error model, which takes extra time"),
        error_threshold=Float(0.5, min=0.01, max=1, step=0.05, label="Error threshold",
                              hint="With Remove detected errors: removes fibers at this probability or above"),
        fiber_width=Int(3, min=0, max=50, label="Fiber half-width",
                        hint="In pixels. Changing it does not run DNAi again"),
    )
    def run_dnai(image, model, pixel_size, cldu_colour, tta, valid_only, remove_errors,
                 error_threshold, fiber_width, frame_name):
        """Segments the DNA fibers of this frame."""
        started = time.monotonic()
        h, w = image.shape[:2]
        working, working_pixel_size = prepare(image, pixel_size, cldu_colour)
        settings = dict(
            pixel_size=working_pixel_size,
            model=MODELS[model],
            tta=tta,
            valid_only=valid_only,
            error_threshold=error_threshold if remove_errors else None,
        )
        key = (hashlib.sha256(working.tobytes()).hexdigest(), working.shape, *settings.items())
        log.info("%s: %d x %d, %s", frame_name or "Frame", w, h, settings)

        if key not in results:
            results[key] = run(working, **settings)
            if len(results) > CACHE_SIZE:
                del results[next(iter(results))]  # the oldest
        masks = to_masks(results[key], h, w, fiber_width)
        log.info("Done in %.1f s", time.monotonic() - started)
        return masks

    @register_seg(
        "Save output as csv",
        pixel_size=Float(pixel_size, min=0.01, max=9.99, step=0.01, label="Pixel size",
                         hint="Micrometers per pixel of this image"),
        valid_only=Boolean(True, label="Valid fibers only",
                           hint="Bicolor and tricolor or more. Off also keeps single-color fibers"),
    )
    def save_output_as_csv(image, masks, frame_index, frame_name, pixel_size, valid_only):
        """Saves the fibers drawn on CldU and IdU as a CSV file."""
        path, count = save_csv(masks, pixel_size, valid_only, frame_name, frame_index, csv_folder)
        log.info("Saved %s", path)
        # No masks returned: the ones in the editor stay as they are.
        return Result(message=f"Saved {count} fiber{'' if count == 1 else 's'} to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serves DNAi to Didascalie.")
    parser.add_argument("--cloud", action="store_true",
                        help="run DNAi on the cloud GPU worker instead of this computer "
                             "(needs DNAI_BRIDGE_URL and DNAI_BRIDGE_API_KEY)")
    parser.add_argument("--pixel-size", type=float, default=0.13,
                        help="the pixel size the Didascalie form starts with (µm/px)")
    parser.add_argument("--csv-folder", type=Path, default=Path("~/dnai-fibers"),
                        help="where Save output as csv writes")
    parser.add_argument("--port", type=int, default=5556)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.cloud:
        from .cloud import Cloud

        url, api_key = os.environ.get("DNAI_BRIDGE_URL"), os.environ.get("DNAI_BRIDGE_API_KEY")
        if not url or not api_key:
            parser.error("--cloud needs DNAI_BRIDGE_URL and DNAI_BRIDGE_API_KEY")
        run, row_name = Cloud(url, api_key), "DNAi (cloud GPU)"
        log.info("Running DNAi on %s", url)
    else:
        run, row_name = dnai.segment, "DNAi (this computer)"
        log.info("Loading DNAi ...")
        dnai.load_model("single")  # now rather than during the first frame
        log.info("Running DNAi on this computer")

    register(run, row_name, args.pixel_size, args.csv_folder.expanduser())
    # Loopback only: nobody else on the network can use this bridge.
    serve(port=args.port, host="tcp://127.0.0.1")


if __name__ == "__main__":
    main()
