"""Deterministic image preprocessing, telemetry, perturbations, and heatmap overlays.

Kept strictly free of PyTorch, Polars, and DuckDB so FastAPI and Streamlit Cloud
share identical preprocessing transforms without offline-online skew.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DEFAULT_IMAGE_SIZE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_HEATMAP_STOPS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
_HEATMAP_COLORS = np.array(
    [
        [15.0, 12.0, 42.0],
        [108.0, 25.0, 108.0],
        [206.0, 68.0, 52.0],
        [245.0, 148.0, 32.0],
        [252.0, 245.0, 164.0],
    ],
    dtype=np.float32,
)


def resize_rgb_pil(img: Image.Image, image_size: int = DEFAULT_IMAGE_SIZE) -> Image.Image:
    """Convert an image to RGB and resize deterministically using bilinear sampling."""
    rgb = img.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return rgb


def preprocess_pil_image(img: Image.Image, image_size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Transform a PIL image into an NCHW float32 tensor normalized with ImageNet stats."""
    rgb = resize_rgb_pil(img, image_size=image_size)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def preprocess_image_bytes(
    raw_bytes: bytes,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> tuple[Image.Image, np.ndarray]:
    """Decode raw image bytes into a resized RGB PIL image and NCHW float32 tensor."""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb = resize_rgb_pil(opened, image_size=image_size)
    return rgb, preprocess_pil_image(rgb, image_size=image_size)


def compute_image_telemetry(
    img: Image.Image,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> dict[str, float]:
    """Extract deterministic luminance, contrast, and edge-density telemetry."""
    rgb = resize_rgb_pil(img, image_size=image_size)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    dy = np.abs(luma[1:, :] - luma[:-1, :])
    edge_density = float(0.5 * (dx.mean() + dy.mean()))
    return {
        "luminance_mean": float(luma.mean()),
        "luminance_std": float(arr.std()),
        "contrast_rms": float(luma.std()),
        "edge_density": edge_density,
    }


def apply_camera_perturbation(
    img: Image.Image,
    mode: str,
    severity: float,
    seed: int = 42,
) -> Image.Image:
    """Apply deterministic optical, exposure, noise, or codec degradation."""
    rgb = img.convert("RGB")
    sev = float(np.clip(severity, 0.0, 1.0))

    if mode == "clean" or sev == 0.0:
        return rgb
    if mode == "brightness_shift":
        factor = 1.0 + 0.65 * sev
        return ImageEnhance.Brightness(rgb).enhance(factor)
    if mode == "gaussian_blur":
        radius = max(0.1, 3.0 * sev)
        return rgb.filter(ImageFilter.GaussianBlur(radius=radius))
    if mode == "sensor_noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(rgb, dtype=np.float32)
        sigma = 38.0 * sev
        noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")
    if mode == "jpeg_compression":
        quality = int(max(10, round(95.0 - sev * 80.0)))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as compressed:
            return compressed.convert("RGB")

    raise ValueError(f"Unsupported perturbation mode: {mode}")


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Map a 2D [0, 1] float map to a 3-channel uint8 thermal RGB array."""
    clipped = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    flat = clipped.ravel()
    channels = [np.interp(flat, _HEATMAP_STOPS, _HEATMAP_COLORS[:, idx]) for idx in range(3)]
    rgb = np.stack(channels, axis=-1).reshape((*clipped.shape, 3))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def render_heatmap_overlay(
    base_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    threshold: float | None = None,
) -> Image.Image:
    """Overlay a spatial anomaly or Grad-CAM heatmap onto the base RGB image."""
    rgb = base_img.convert("RGB")
    hm_2d = np.squeeze(np.asarray(heatmap, dtype=np.float32))
    if hm_2d.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {hm_2d.shape}")

    hm_clipped = np.clip(hm_2d, 0.0, 1.0)
    hm_pil = Image.fromarray((hm_clipped * 255.0).astype(np.uint8), mode="L")
    hm_resized = np.asarray(
        hm_pil.resize(rgb.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    blend_alpha = float(np.clip(alpha, 0.0, 1.0))
    base_arr = np.asarray(rgb, dtype=np.float32)
    heat_rgb = colorize_heatmap(hm_resized).astype(np.float32)
    blended = np.clip(base_arr * (1.0 - blend_alpha) + heat_rgb * blend_alpha, 0.0, 255.0).astype(
        np.uint8
    )

    if threshold is not None:
        mask = hm_resized >= float(threshold)
        if np.any(mask):
            # Extract 4-neighbor interior boundary so threshold contours stay sharp over textures.
            padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
            eroded = (
                padded[1:-1, 1:-1]
                & padded[:-2, 1:-1]
                & padded[2:, 1:-1]
                & padded[1:-1, :-2]
                & padded[1:-1, 2:]
            )
            contour = mask & (~eroded)
            blended[contour] = np.array([0, 240, 255], dtype=np.uint8)

    return Image.fromarray(blended, mode="RGB")


def compute_decision_zone(defect_prob: float, tau_low: float, tau_high: float) -> str:
    """Route a calibrated defect probability into one of the three AOI triage zones."""
    if not (0.0 <= tau_low <= tau_high <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0.0 <= tau_low <= tau_high <= 1.0, got ({tau_low}, {tau_high})"
        )
    if defect_prob < tau_low:
        return "auto_pass"
    if defect_prob >= tau_high:
        return "auto_reject"
    return "human_qa_review"
