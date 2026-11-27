"""Runs DNAi on one image. Used on this computer in local mode, and by the cloud worker."""

import io

import numpy as np

_models = {}  # loaded once, on first use


def load_model(name: str):
    """"single", "ensemble" (four models) or "errors" (the error detection model)."""
    if name not in _models:
        import torch
        from dnafiber.model.models_zoo import Models
        from dnafiber.model.utils import (
            _get_model,
            get_ensemble_models,
            get_error_detection_model,
        )

        if name == "single":
            _models[name] = _get_model(Models.UNET_SE_RESNET50)
        elif name == "ensemble":
            _models[name] = get_ensemble_models()
        elif name == "errors":
            # DNAi returns it on the CPU but feeds it inputs on the inference device.
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _models[name] = get_error_detection_model().to(device)
        else:
            raise ValueError(f"Unknown model {name!r}")
    return _models[name]


def segment(
    image: np.ndarray,
    pixel_size: float,
    model: str = "single",
    tta: bool = True,
    valid_only: bool = True,
    error_threshold: float | None = None,
) -> np.ndarray:
    """Label map of the fibers: 0 background, 1 CldU, 2 IdU.

    `image` is H x W x 2, CldU first. `valid_only` keeps the fibers with at least
    two colours. `error_threshold` removes the fibers the error model rates at or
    above it; None skips that model.
    """
    from dnafiber.data.preprocess import preprocess
    from dnafiber.deployment import run_one_file

    h, w = image.shape[:2]
    rgb = np.dstack([image, np.zeros((h, w), np.uint8)])
    fibers = run_one_file(
        preprocess(rgb, pixel_size=pixel_size, verbose=False),
        load_model(model),
        pixel_size=pixel_size,
        use_tta=tta,
        verbose=False,
        error_detection_model=None if error_threshold is None else load_model("errors"),
    )
    if valid_only:
        fibers = fibers.valid_copy()
    if error_threshold is not None:
        fibers = fibers.filter_errors(error_threshold)
    return fibers.get_labelmap(h, w, 1)


# How arrays travel between the bridge and the cloud worker.
def to_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, array=array)
    return buffer.getvalue()


def from_bytes(data: bytes) -> np.ndarray:
    with np.load(io.BytesIO(data), allow_pickle=False) as npz:
        return npz["array"]
