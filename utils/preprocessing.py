"""Image preprocessing and multi-digit segmentation utilities for MNIST recognition."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


class EmptyCanvasError(ValueError):
    """Raised when the submitted canvas does not contain any drawn strokes."""


class TooManyDigitsError(ValueError):
    """Raised when more than the maximum allowed digits are detected on the canvas."""


@dataclass
class SegmentedDigit:
    """Represents one segmented and MNIST-normalized digit extracted from the canvas."""

    flattened: np.ndarray  # shape (1, 784), float32 in [0, 1]
    normalized_2d: np.ndarray  # shape (28, 28), float32 in [0, 1]
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)


def decode_base64_image(image_data: str) -> Image.Image:
    """Decode a base64 image string or data URL into a PIL Image."""
    if not image_data or not isinstance(image_data, str):
        raise ValueError("Image data must be a non-empty base64 string.")

    payload = image_data.split(",", 1)[1] if "," in image_data else image_data
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()
    except Exception as exc:
        raise ValueError("Unable to decode image bytes.") from exc

    return image


def _to_mnist_grayscale(image: Image.Image) -> np.ndarray:
    """Convert PIL image to grayscale uint8 array with white strokes on black background."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(background, rgba)
        gray = composited.convert("L")
    else:
        gray = image.convert("L")

    arr = np.asarray(gray, dtype=np.uint8)

    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.mean(border_pixels)) > 127.0:
        gray = ImageOps.invert(gray)
        arr = np.asarray(gray, dtype=np.uint8)

    return arr


def _center_of_mass(arr: np.ndarray) -> Tuple[float, float]:
    """Compute (row, col) intensity-weighted center of mass for a 2D array."""
    total = float(arr.sum())
    if total <= 0.0:
        return arr.shape[0] / 2.0, arr.shape[1] / 2.0

    rows = np.arange(arr.shape[0], dtype=np.float64)[:, None]
    cols = np.arange(arr.shape[1], dtype=np.float64)[None, :]
    cy = float((arr * rows).sum() / total)
    cx = float((arr * cols).sum() / total)
    return cy, cx


def _normalize_digit_crop(crop_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Resize a cropped grayscale digit into centered 28x28 [0, 1] MNIST format."""
    # Boost peak foreground contrast so fast/faint strokes match crisp MNIST intensities.
    max_val = float(crop_arr.max())
    if max_val > 0.0:
        contrast_arr = np.clip((crop_arr.astype(np.float32) / max_val) * 255.0, 0.0, 255.0).astype(
            np.uint8
        )
    else:
        contrast_arr = crop_arr

    cropped = Image.fromarray(contrast_arr, mode="L")
    width, height = cropped.size

    if width >= height:
        new_w = 20
        new_h = max(1, int(round(height * (20.0 / width))))
    else:
        new_h = 20
        new_w = max(1, int(round(width * (20.0 / height))))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized_arr = np.asarray(resized, dtype=np.float32)

    # Gently thicken/brighten anti-aliased thin strokes from large canvases.
    nonzero = resized_arr > 15.0
    if np.any(nonzero):
        stroke_fill = float(np.count_nonzero(nonzero)) / float(new_w * new_h)
        gamma = 0.72 if stroke_fill < 0.28 else 0.85
        resized_arr = np.where(
            resized_arr > 0.0,
            255.0 * np.power(np.clip(resized_arr / 255.0, 0.0, 1.0), gamma),
            0.0,
        ).astype(np.float32)

    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas_28[top : top + new_h, left : left + new_w] = resized_arr

    cy, cx = _center_of_mass(canvas_28)
    raw_shift_y = int(round(13.5 - cy))
    raw_shift_x = int(round(13.5 - cx))

    # Clamp shifts so messy strokes with long tails never clip out of the 28x28 frame.
    min_shift_y = 1 - top
    max_shift_y = (27 - (top + new_h))
    min_shift_x = 1 - left
    max_shift_x = (27 - (left + new_w))
    shift_y = max(min_shift_y, min(max_shift_y, raw_shift_y)) if min_shift_y <= max_shift_y else 0
    shift_x = max(min_shift_x, min(max_shift_x, raw_shift_x)) if min_shift_x <= max_shift_x else 0

    shifted = np.zeros((28, 28), dtype=np.float32)
    src_y_start = max(0, -shift_y)
    src_y_end = min(28, 28 - shift_y)
    src_x_start = max(0, -shift_x)
    src_x_end = min(28, 28 - shift_x)

    dst_y_start = max(0, shift_y)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)
    dst_x_start = max(0, shift_x)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)

    if src_y_end > src_y_start and src_x_end > src_x_start:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = canvas_28[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]
    else:
        shifted = canvas_28

    normalized_2d = np.clip(shifted / 255.0, 0.0, 1.0).astype(np.float32)
    flattened = normalized_2d.reshape(1, 784)
    return flattened, normalized_2d


def _merge_overlapping_components(components: List[dict]) -> List[dict]:
    """Merge disconnected strokes belonging to the same digit (e.g., two-stroke 4, 5, 7)."""
    if len(components) <= 1:
        return components

    ordered = sorted(components, key=lambda c: c["x_min"])
    merged: List[dict] = [ordered[0]]

    for comp in ordered[1:]:
        prev = merged[-1]
        overlap_x = min(prev["x_max"], comp["x_max"]) - max(prev["x_min"], comp["x_min"])
        min_w = max(1, min(prev["width"], comp["width"]))
        max_w = max(prev["width"], comp["width"])
        overlap_ratio = overlap_x / min_w

        cx_prev = (prev["x_min"] + prev["x_max"]) / 2.0
        cx_comp = (comp["x_min"] + comp["x_max"]) / 2.0
        small_part = min(prev["area"], comp["area"]) < 0.35 * max(prev["area"], comp["area"])
        aligned_centers = abs(cx_prev - cx_comp) <= 0.45 * max_w

        should_merge = (overlap_ratio >= 0.35 and (aligned_centers or small_part)) or (
            small_part and overlap_x >= -4 and overlap_ratio >= 0.15
        )
        if should_merge:
            merged[-1] = {
                "x_min": min(prev["x_min"], comp["x_min"]),
                "x_max": max(prev["x_max"], comp["x_max"]),
                "y_min": min(prev["y_min"], comp["y_min"]),
                "y_max": max(prev["y_max"], comp["y_max"]),
                "area": prev["area"] + comp["area"],
                "labels": prev["labels"] | comp["labels"],
                "width": max(prev["x_max"], comp["x_max"]) - min(prev["x_min"], comp["x_min"]),
            }
        else:
            merged.append(comp)

    return merged


def _split_wide_touching_digit(crop_arr: np.ndarray) -> List[np.ndarray]:
    """Split a wide merged crop only if a clear vertical ink valley separates two digits."""
    h, w = crop_arr.shape
    if h == 0 or w < int(1.45 * h):
        return [crop_arr]

    col_ink = (crop_arr > 25).sum(axis=0)
    left_bound = max(1, int(w * 0.25))
    right_bound = min(w - 1, int(w * 0.75))
    if right_bound <= left_bound:
        return [crop_arr]

    mid_slice = col_ink[left_bound:right_bound]
    valley_col = left_bound + int(np.argmin(mid_slice))
    valley_val = int(col_ink[valley_col])
    peak_val = int(col_ink.max()) if col_ink.size else 0

    if peak_val > 0 and valley_val <= max(3, int(0.15 * peak_val)):
        left_crop = crop_arr[:, :valley_col]
        right_crop = crop_arr[:, valley_col:]
        if np.any(left_crop > 20) and np.any(right_crop > 20):
            return _split_wide_touching_digit(left_crop) + _split_wide_touching_digit(right_crop)

    return [crop_arr]


def _tight_crop(arr: np.ndarray) -> np.ndarray:
    """Trim empty border rows/columns around a grayscale digit crop."""
    mask = arr > 20
    if not np.any(mask):
        return arr
    ys, xs = np.where(mask)
    return arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def preprocess_multi_digit_image(
    image_data: str, max_digits: int = 6
) -> List[SegmentedDigit]:
    """
    Segment up to `max_digits` handwritten digits from a canvas image left-to-right
    and preprocess each into MNIST 28x28 normalized format.
    """
    pil_image = decode_base64_image(image_data)
    gray_arr = _to_mnist_grayscale(pil_image)

    foreground_mask = gray_arr > 20
    if not np.any(foreground_mask) or int(np.count_nonzero(foreground_mask)) < 8:
        raise EmptyCanvasError("The canvas is empty. Please draw a number (up to 6 digits) first.")

    labeled, _ = ndimage.label(foreground_mask, structure=np.ones((3, 3), dtype=int))
    slices = ndimage.find_objects(labeled)

    components: List[dict] = []
    for label_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        y_slice, x_slice = slc
        area = int(np.count_nonzero(labeled[y_slice, x_slice] == label_id))
        if area < 8:
            continue
        x_min, x_max = int(x_slice.start), int(x_slice.stop)
        y_min, y_max = int(y_slice.start), int(y_slice.stop)
        components.append(
            {
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
                "width": x_max - x_min,
                "area": area,
                "labels": {label_id},
            }
        )

    if not components:
        raise EmptyCanvasError("The canvas is empty. Please draw a number (up to 6 digits) first.")

    digit_groups = _merge_overlapping_components(components)

    segmented: List[SegmentedDigit] = []
    for group in digit_groups:
        y_min, y_max = group["y_min"], group["y_max"]
        x_min, x_max = group["x_min"], group["x_max"]

        sub_labels = labeled[y_min:y_max, x_min:x_max]
        group_mask = np.isin(sub_labels, list(group["labels"]))
        isolated_crop = np.where(group_mask, gray_arr[y_min:y_max, x_min:x_max], 0).astype(np.uint8)

        split_crops = _split_wide_touching_digit(isolated_crop)
        for sub_crop in split_crops:
            tight = _tight_crop(sub_crop)
            flattened, normalized_2d = _normalize_digit_crop(tight)
            segmented.append(
                SegmentedDigit(
                    flattened=flattened,
                    normalized_2d=normalized_2d,
                    bbox=(x_min, y_min, x_max, y_max),
                )
            )

    if len(segmented) > max_digits:
        raise TooManyDigitsError(
            f"Detected {len(segmented)} digits. Please draw at most {max_digits} digits at a time."
        )

    return segmented


def preprocess_canvas_image(image_data: str) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess a single-digit canvas drawing into an MNIST-compatible 28x28 normalized image."""
    pil_image = decode_base64_image(image_data)
    gray_arr = _to_mnist_grayscale(pil_image)

    foreground_mask = gray_arr > 20
    if not np.any(foreground_mask) or int(np.count_nonzero(foreground_mask)) < 8:
        raise EmptyCanvasError("The canvas is empty. Please draw a digit (0-9) before predicting.")

    ys, xs = np.where(foreground_mask)
    crop = gray_arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return _normalize_digit_crop(crop)


def array_to_base64_png(normalized_2d: np.ndarray) -> str:
    """Convert a [0, 1] 28x28 numpy array into a base64 PNG data URL for UI inspection."""
    uint8_img = np.clip(normalized_2d * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(uint8_img, mode="L")
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
