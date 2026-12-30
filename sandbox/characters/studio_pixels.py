# SPDX-License-Identifier: Apache-2.0
"""Read-only pixel checks for the studio walk replay. Requires Pillow."""
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


def inspect_frame(path: Path) -> dict:
    """Measure deviations from opaque #00ff00, including the studio.rs border.

    Bounds and margins use left, top, right, bottom order. Bounds exclude the
    right and bottom endpoints. Without depth, every off-key pixel counts as
    foreground, including any stray pixels in the background.
    """
    with Image.open(path, formats=["PNG"]) as frame:
        if frame.size != (512, 512) or frame.mode != "RGBA" or frame.is_animated:
            raise ValueError("Expected one 512 by 512 RGBA studio PNG")

        w, h = frame.size
        key = Image.new("RGBA", frame.size, (0, 255, 0, 255))
        red, green, blue, alpha = ImageChops.difference(frame, key).split()
        mask = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
        key_px = mask.histogram()[0]
        nonopaque = w * h - alpha.histogram()[0]
        interior_key = mask.crop((2, 2, w - 2, h - 2)).histogram()[0]
        border_non_key = w * h - (w - 4) * (h - 4) - (key_px - interior_key)

        bbox = mask.getbbox()
        margins = mean = low = high = None
        if bbox:
            left, top, right, bottom = bbox
            margins = [left, top, w - right, h - bottom]
            stats = ImageStat.Stat(frame, mask)
            mean = stats.mean[:3]
            low = [a for a, _ in stats.extrema[:3]]
            high = [b for _, b in stats.extrema[:3]]

        return {
            "ok": bool(bbox) and border_non_key == 0 and nonopaque == 0,
            "bbox_px": list(bbox) if bbox else None,
            "margins_px": margins,
            "foreground_px": w * h - key_px,
            "key_px": key_px,
            "border_keyed": border_non_key == 0,
            "border_non_key_px": border_non_key,
            "opaque": nonopaque == 0,
            "nonopaque_px": nonopaque,
            "actor_rgb_mean": mean,
            "actor_rgb_min": low,
            "actor_rgb_max": high,
        }
