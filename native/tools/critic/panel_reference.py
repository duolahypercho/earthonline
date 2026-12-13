"""Numerically integrate the finite emitter in eo-render/tests/metal_panel.rs.

Compare the panel-induced red radiance in the full-resolution center patches.
This is a single-scattering reference, without multiple scattering or a lens.
Run with the path to the surface-patches.csv exported by EO_METAL_CAPTURE_DIR.
"""

import argparse
import csv
import math
from pathlib import Path


def integrate(row, roughness, f0, steps, center=3.0):
    """Midpoint quadrature of BRDF × cosine × emitted radiance × solid angle."""
    focal = 120 / math.tan(math.pi / 6)
    center_y = (2 * row + 1) * 12
    delta = 1.3 / steps
    a2 = roughness ** 4
    energy = 0.0
    for iy in range(center_y - 3, center_y + 3):
        for ix in range(238, 242):
            px = (ix + 0.5 - 192) * 5 / focal
            py = (120 - iy - 0.5) * 5 / focal
            inv_view = 1 / math.sqrt(px * px + py * py + 25)
            vx, vy, nv = -px * inv_view, -py * inv_view, 5 * inv_view
            gv = 2 * nv / (nv + math.sqrt(nv * nv * (1 - a2) + a2))
            for x in range(steps):
                dx = center - 0.65 + (x + 0.5) * delta - px
                r2 = dx * dx + 64
                for y in range(20 * steps):
                    dy = -13 + (y + 0.5) * delta - py
                    inv = 1 / math.sqrt(r2 + dy * dy)
                    nl = 8 * inv
                    gl = 2 * nl / (nl + math.sqrt(nl * nl * (1 - a2) + a2))
                    vl = (vx * dx + vy * dy + nv * 8) * inv
                    nh2 = (nl + nv) ** 2 / (2 + 2 * vl)
                    fresnel = f0 + (1 - f0) * (1 - math.sqrt(0.5 + 0.5 * vl)) ** 5
                    distribution = a2 / (math.pi * (1 + nh2 * (a2 - 1)) ** 2)
                    solid_angle = 8 * inv ** 3 * delta ** 2
                    energy += 4 * fresnel * gl * gv * distribution * solid_angle / (4 * nv)
    return energy / 24


def incident(row, center=3.0, *, full=False):
    """Integrate 4 cos(theta) dOmega over the rectangle at the GI pixel centers."""
    focal = 120 / math.tan(math.pi / 6)

    def corner(x, y):
        a, b = math.hypot(8, x), math.hypot(8, y)
        return 2 * (x / a * math.atan(y / a) + y / b * math.atan(x / b))

    total = 0.0
    stride = 1 if full else 2
    cy = (2 * row + 1) * 12 // stride
    cx = 240 // stride
    for iy in range(cy - 3, cy + 3):
        for ix in range(cx - 2, cx + 2):
            px = (stride * ix + 0.5 - 192) * 5 / focal
            py = (120 - stride * iy - 0.5) * 5 / focal
            left, right = center - 0.65 - px, center + 0.65 - px
            top, bottom = 13 - py, -13 - py
            total += corner(right, top) + corner(left, bottom)
            total -= corner(left, top) + corner(right, bottom)
    return total / 24


def broad_return(row, roughness, f0):
    """Keep the original split-sum fit as a historical control.

    Use the initial directional albedo fit from lk_dfg at full-resolution
    pixel centers. This estimate explains part of the GGX residual and
    is kept separate from the independent single-scatter check.
    """
    total = 0.0
    focal = 120 / math.tan(math.pi / 6)
    center_y = (2 * row + 1) * 12
    for iy in range(center_y - 3, center_y + 3):
        for ix in range(238, 242):
            sx = (ix + 0.5 - 192) / focal
            sy = (120 - iy - 0.5) / focal
            nv = 1 / math.sqrt(1 + sx * sx + sy * sy)
            edge = 1 - roughness
            q = min(edge * edge, 2 ** (-9.28 * nv)) * edge + 0.0425 - 0.0275 * roughness
            single = f0 * (1.04 - 0.572 * roughness - 1.04 * q) + 1.04 * q - 0.04 + 0.022 * roughness
            returned = 0.55 * roughness * (f0 + (1 - f0) / 21)
            total += min(1 - single, single * returned / (1 - returned))
    return total / 24 / math.pi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Check the finite-panel fixture against its numerical targets.")
    parser.add_argument("--components", action="store_true",
                        help="Also check full-resolution GI and the isolated directional return.")
    opts = parser.parse_args()
    with opts.patches.open() as csv_file:
        data = list(csv.DictReader(csv_file))
    rows = [r for r in data if r["state"] == "right"]
    if len(rows) != 10 or len({r["strip"] for r in rows}) != 10:
        raise ValueError("Expected ten distinct horizontal strips")
    failures = []
    header = ("strip,roughness,reference_red,grid_difference,observed_delta,ratio,"
              "reference_irradiance,irradiance_ratio,reference_contrast,observed_contrast,broad_model_red,combined_ratio")
    if opts.components:
        header += (",full_gi_ratio,return_red,directional_red,directional_ratio,"
                   "left_reference,left_directional,left_broad,left_directional_ratio")
    print(header)
    for i, r in enumerate(rows):
        name = r["strip"]
        if name in {"paint", "wall", "polished"}:
            continue
        roughness = float(r["roughness"])
        copper = name == "copper"
        fine = 64 if copper else 16
        f0 = 0.955 if copper else 0.80
        a, b = [integrate(i, roughness, f0, n) for n in (fine // 2, fine)]
        if abs(a - b) >= 0.001:
            raise ArithmeticError(f"{name} quadrature did not converge")
        obs = float(r["delta_hdr"])
        irr = incident(i)
        e = float(r["delta_gi"]) / irr
        states = {s["state"]: float(s["delta_hdr"]) for s in data if s["strip"] == name}
        extra = irr * broad_return(i, roughness, f0)
        opposite = integrate(i, roughness, f0, 16, center=-3.0)
        contrast = obs / states["left"] if states["left"] > 0 else math.inf
        line = (f"{name},{roughness},{b:.7f},{abs(a - b):.7f},{obs:.7f},{obs / b:.5f},"
                f"{irr:.7f},{e:.5f},{b / opposite:.4f},{contrast:.4f},{extra:.7f},{obs / (b + extra):.5f}")
        if opts.components:
            # Only fully metallic strips reach this branch. The independent
            # debug render uses the production full-resolution upsampler.
            full = float(r["delta_full_gi"]) / incident(i, full=True)
            broad = float(r["delta_return"])
            single = float(r["delta_directional"])
            left, = [s for s in data if s["strip"] == name and s["state"] == "left"]
            left_single = float(left["delta_directional"])
            left_broad = float(left["delta_return"])
            # Keep the low-signal wing separate. It can be below the
            # precision of the stored HDR patch for polished finishes.
            line += (f",{full:.5f},{broad:.7f},{single:.7f},{single / b:.5f}"
                     f",{opposite:.7f},{left_single:.7f},{left_broad:.7f},{left_single / opposite:.5f}")
            if not 0.8 <= full <= 1.2:
                failures.append(f"{name} full-resolution GI {full:.1%} of area integral")
            if not 0.8 <= single / b <= 1.2:
                failures.append(f"{name} directional {single / b:.1%} of single scattering")
            if not abs(obs - broad - single) < 1e-5 or broad < -1e-5:
                failures.append(f"{name} invalid component split")
        print(line)
        # Development limits for this noisy 24-frame estimator. The GGX
        # reference excludes multiple scattering, so label the difference.
        if not 0.8 <= e <= 1.2:
            failures.append(f"{name} irradiance {e:.1%} of area integral")
        if not 0.8 <= obs / b <= 1.2:
            failures.append(f"{name} HDR {obs / b:.1%} of single scattering")
        for state in ("hidden", "off"):
            if not abs(states[state]) <= 0.01 * b:
                failures.append(f"{name} {state} residual {states[state]:.5g}")
    if opts.check and failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
