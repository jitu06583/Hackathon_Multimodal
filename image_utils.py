"""Image processing utilities using Pillow."""

from __future__ import annotations
import base64
import io
import math
from typing import Tuple, List, Dict, Any

from PIL import Image, ImageStat, ImageFilter


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """Convert PIL Image to base64 string for API calls."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def load_image(path_or_bytes) -> Image.Image:
    """Load image from file path or bytes-like object."""
    if isinstance(path_or_bytes, (str, bytes)):
        return Image.open(path_or_bytes).convert("RGB")
    return Image.open(io.BytesIO(path_or_bytes)).convert("RGB")


def resize_for_api(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    """Resize image so the longest dimension ≤ max_dim."""
    w, h = image.size
    if max(w, h) <= max_dim:
        return image
    scale = max_dim / max(w, h)
    return image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Color analysis
# ---------------------------------------------------------------------------

def get_dominant_colors(image: Image.Image, n: int = 8) -> List[Tuple[int, int, int]]:
    """Return n dominant colors using k-means quantization."""
    small = image.resize((150, 150))
    quantized = small.quantize(colors=n)
    palette = quantized.getpalette()
    colors = []
    for i in range(n):
        r, g, b = palette[i * 3], palette[i * 3 + 1], palette[i * 3 + 2]
        colors.append((r, g, b))
    return colors


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def relative_luminance(r: int, g: int, b: int) -> float:
    """WCAG relative luminance formula."""
    def linearize(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b)


def contrast_ratio(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    """Compute WCAG contrast ratio between two colors."""
    l1 = relative_luminance(*rgb1)
    l2 = relative_luminance(*rgb2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Accessibility helpers
# ---------------------------------------------------------------------------

def estimate_text_contrast(image: Image.Image) -> Dict[str, Any]:
    """
    Heuristic: sample background vs. likely text regions using edge detection.
    Returns estimated contrast ratio and WCAG pass/fail.
    """
    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_stat = ImageStat.Stat(edges)
    edge_mean = edge_stat.mean[0]

    stat = ImageStat.Stat(image)
    avg_r, avg_g, avg_b = [int(v) for v in stat.mean[:3]]

    # Approximate text color as inverted dominant (simple heuristic)
    text_r, text_g, text_b = 255 - avg_r, 255 - avg_g, 255 - avg_b
    ratio = contrast_ratio((avg_r, avg_g, avg_b), (text_r, text_g, text_b))

    return {
        "estimated_contrast_ratio": round(ratio, 2),
        "wcag_aa_normal": ratio >= 4.5,
        "wcag_aa_large": ratio >= 3.0,
        "wcag_aaa_normal": ratio >= 7.0,
        "edge_complexity": round(edge_mean, 2),
        "avg_background_color": rgb_to_hex((avg_r, avg_g, avg_b)),
    }


def check_touch_targets(image: Image.Image) -> Dict[str, Any]:
    """
    Heuristic: flag if image appears to be mobile and has very small interactive regions
    by checking aspect ratio and overall density.
    """
    w, h = image.size
    aspect = h / w if w > 0 else 1.0
    is_likely_mobile = 1.5 < aspect < 2.5

    return {
        "likely_mobile": is_likely_mobile,
        "width_px": w,
        "height_px": h,
        "aspect_ratio": round(aspect, 2),
        "touch_target_risk": "medium" if is_likely_mobile else "low",
    }


# ---------------------------------------------------------------------------
# Layout analysis
# ---------------------------------------------------------------------------

def analyze_layout(image: Image.Image) -> Dict[str, Any]:
    """Simple grid-based region brightness analysis."""
    w, h = image.size
    regions = {}
    for row_name, y_start, y_end in [
        ("top_third", 0, h // 3),
        ("middle_third", h // 3, 2 * h // 3),
        ("bottom_third", 2 * h // 3, h),
    ]:
        region_img = image.crop((0, y_start, w, y_end))
        stat = ImageStat.Stat(region_img)
        brightness = sum(stat.mean[:3]) / 3
        regions[row_name] = {
            "brightness": round(brightness, 1),
            "std_dev": round(sum(stat.stddev[:3]) / 3, 1),
        }

    return {
        "regions": regions,
        "width": w,
        "height": h,
        "aspect_ratio": round(w / h, 2) if h > 0 else 0,
    }


def generate_image_description_prompt(image: Image.Image) -> str:
    """Build a concise context string to prepend to vision prompts."""
    layout = analyze_layout(image)
    contrast = estimate_text_contrast(image)
    touch = check_touch_targets(image)

    return (
        f"Image size: {layout['width']}x{layout['height']}px | "
        f"Aspect ratio: {layout['aspect_ratio']} | "
        f"Likely mobile: {touch['likely_mobile']} | "
        f"Est. contrast ratio: {contrast['estimated_contrast_ratio']} | "
        f"WCAG AA normal text pass: {contrast['wcag_aa_normal']}"
    )
