# SPDX-License-Identifier: Apache-2.0
"""Check the actual green-screen boundary separately from the 55-joint loop."""

import math


def inspect(folder, q, ticks, frames):
    """Only compare two complete, coincident samples on the native grid."""
    if q.get("floor") or not q.get("tracked") or not q.get("align_cycle"):
        return None
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return {"complete": False, "pass": False, "issues": ["PNG loop check requires Pillow"]}

    try:
        n, side = int(ticks), q["size"]
        if (ticks != n or not 1 <= n < len(frames) or q["fps"] != 60
                or frames[n]["tick"] - frames[0]["tick"] != n
                or any(frames[i].get("camera_status") != "verified" for i in (0, n))
                or side not in (512, 960, 1536)):
            raise ValueError("Invalid endpoint pair")
        rgba = (0, 255, 0, 255)
        green = Image.new("RGBA", (side, side), rgba)

        def frame(index):
            with Image.open(folder/f"frame-{index:04}.png", formats=["PNG"]) as png:
                if png.mode != "RGBA" or png.size != green.size or png.is_animated:
                    raise ValueError("Unexpected PNG")
                if png.getchannel(3).getextrema() != (255, 255):
                    raise ValueError("Invalid alpha")
                r, g, b, _ = ImageChops.difference(png, green).split()
                mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point([0]+[255]*255)
                bounds = mask.getbbox()
                if (not bounds or min(bounds[:2]) == 0 or max(bounds[2:]) == side):
                    raise ValueError("Empty or clipped foreground")
                return png.convert("RGB"), mask

        start, a = frame(0)
        end, b = frame(n)
        changed = ImageChops.difference(a, b).histogram()[255]
        foreground = a.histogram()[255]
        # 99th percentile over foreground colour channels, including edges.
        diff = ImageChops.difference(start, end).histogram(mask=a)
        total = 0
        threshold = math.ceil(.99*foreground*3)
        for p99 in range(256):
            total += sum(diff[p99::256])
            if total >= threshold:
                break
        issues = []
        if changed:
            issues.append(f"Green silhouette changed at {changed} pixels")
        if p99 > 1:
            issues.append(f"Foreground colour change at p99 is {p99} levels")
        return {"complete": True, "pass": not issues, "issues": issues, "ticks": n,
                "changed_pixels": changed, "foreground_pixels": foreground, "p99_rgb": p99}
    except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError, Image.DecompressionBombError):
        return {"complete": False, "pass": False, "issues": ["Incomplete PNG loop evidence"]}


def face_boundary(samples, shots, ticks):
    """Verify the rendered expression, both eyelids and gaze on an exact cut."""
    import re

    def finite(v):
        return type(v) in (int, float) and math.isfinite(v)

    def vector(x, n):
        return isinstance(x, list) and len(x) == n and all(map(finite, x))

    try:
        n = int(ticks)
        if not (n == ticks and 2 <= n <= 119 and len(samples) == len(shots) == n+1):
            raise ValueError("Missing duplicate endpoint")
        fade = max(1, min(12, n//3))
        start = samples[0]["tick"]
        offset = samples[0]["motion"]["performance"]["start_tick"]
        values = []
        for i, (frame, shot) in enumerate(zip(samples, shots, strict=True)):
            stage = frame["motion"]
            clock = stage["performance"]
            tail = stage.get("face_tail")
            face = frame["facial_controls"]
            controls = frame["draws"][0]["pose_upload"]
            if (shot["take"].get("cycle_start") != start or shot["take"]["cycle_ticks"] != n
                    or frame["tick"] != start+i or shot["tick"] != start+i
                    or clock["start_tick"] != offset or clock["sample_tick"] != offset+60+start+i
                    or frame["replayed_palette"] is not False):
                raise ValueError("Missing or inconsistent expression timing")
            if i > n-fade:
                u = 1.-(n-i)/fade
                weight = u**3*(10.+u*(6.*u-15.))
                if (face["input"] != "aligned live" or not finite(tail["weight"])
                        or abs(tail["weight"]-weight) > 2.e-6
                        or tail["earlier_tick"] != clock["sample_tick"]-n):
                    raise ValueError("Invalid expression fade")
            elif tail is not None or face["input"] != "live":
                raise ValueError("Unexpected expression fade")
            m, target = face["active_morphs"], face["eye_target"]
            skin = face["physiology"]
            blink = controls["blink_lr"]
            digest = controls["morph_sha256"]
            if (not isinstance(m, dict) or not all(map(finite, m.values()))
                    or not vector(target, 4) or not vector(skin, 4) or not vector(blink, 2)
                    or not re.fullmatch(r"[a-f0-9]{64}", digest)):
                raise ValueError("Incomplete facial controls")
            if (abs(max(blink)-target[3]) > 1.e-6
                    or abs(m.get("AK_09_EyeBlinkLeft", 0.)-blink[0]) > 1.e-6
                    or abs(m.get("AK_10_EyeBlinkRight", 0.)-blink[1]) > 1.e-6):
                return {"complete": True, "pass": False, "issues": [f"Blink mismatch at tick {start+i}"]}
            values.append((m, target, skin, blink, digest))
        issues = []
        for a, b, label in zip(values[0], values[-1],
                               ("Expression", "Gaze", "Physiology", "Blink", "Rendered morphs")):
            if a != b:
                issues.append(label + " differs at the loop boundary")
        return {"complete": True, "pass": not issues, "issues": issues, "ticks": n, "fade": fade}
    except (ValueError, KeyError, AttributeError, ArithmeticError, TypeError, IndexError):
        return {"complete": False, "pass": False, "issues": ["Facial loop evidence incomplete"]}
