"""Independent Smith GGX walk for the rough strip in metal_panel.rs.

Run python3 -B tools/critic/panel_multiscatter.py [surface-patches.csv]
from native/. Estimates linear panel-induced radiance at the same 24 pixels.
Only the first-order cross-check calls panel_reference.integrate.

An opaque isotropic microsurface has independent height and slope statistics.
The view and the light share the collision height. The facets are mirrors with
Schlick reflectance per bounce. The macroscopic footprint does not move while
bouncing. The rest of the enclosure is black. No lens, temporal filter, screen
sampling, diffuse lobes or fitted energy compensation are included.
"""

import argparse
import csv
import math
import random
import statistics
from pathlib import Path

ROUGHNESS = 0.90
ALPHA = ROUGHNESS ** 2
A2 = ALPHA * ALPHA
F0 = 0.80
RADIANCE = 4.0
WIDTH, HEIGHT = 1.30, 26.0
DISTANCE = 8.0
CENTERS = {"left": -3.0, "right": 3.0}


def fresnel(cosine, f0):
    return f0 + (1.0 - f0) * (1.0 - min(1.0, max(0.0, cosine))) ** 5


def samples():
    # Eye at (0, 10, 0), rough receiver at z=-5. Use eye-relative y.
    pitch = 5.0 * math.tan(math.radians(30)) / 120
    for y in range(9, 15):
        for x in range(238, 242):
            px, py = (x - 191.5) * pitch, (119.5 - y) * pitch
            r = math.hypot(px, py, 5)
            yield px, py, (-px / r, -py / r, 5 / r)


def reflect(v, stretch, u, w):
    """Sample a visible normal even when v points below the horizon.

    In stretched space, GGX is uniform per unit projected area. A uniform
    reflected vector on the spherical cap z >= -v'.z maps to the half-vector
    with Jacobian 4 (v' dot m'). Unstretch m' to recover the GGX normal.
    """
    x, y, z = v
    mz = (1.0 + z / stretch) * u
    cap_z = mz - z / stretch
    radial = math.sqrt(max(0.0, 1.0 - cap_z * cap_z))
    phi = math.tau * w
    mx = ALPHA * (ALPHA * x / stretch + radial * math.cos(phi))
    my = ALPHA * (ALPHA * y / stretch + radial * math.sin(phi))
    size = math.hypot(mx, my, mz)
    mx, my, mz = mx / size, my / size, mz / size
    vh = x * mx + y * my + z * mz
    if vh < -1e-10 or mz < 0:
        raise ArithmeticError("sampled an invisible facet")
    # At the next collision v points back towards this one.
    return (x - 2 * vh * mx, y - 2 * vh * my, z - 2 * vh * mz), vh


def connect(v, projected, tau, lx, ly, lz):
    """Outgoing density including escape, Schlick factor, separable density."""
    x, y, z = v
    if z + lz <= 0.0:
        return 0.0, 0.0, 0.0
    half_length = math.hypot(x + lx, y + ly, z + lz)
    nh = (z + lz) / half_length
    # Visible normals have density D(m) (v dot m) / projected. Mapping
    # to outgoing direction cancels (v dot m) and contributes a factor 1/4.
    density = A2 / (4 * math.pi * projected * (1 + (A2 - 1) * nh * nh) ** 2)
    masking = 0.5 * (math.sqrt(1 + A2 * (1 - lz * lz) / (lz * lz)) - 1)
    return (density * math.exp(-tau * masking),
            fresnel(half_length / 2, F0), density / (1 + masking))


def emitter(px, py, v, center, radiance, shutter=False):
    sx, sy = v[0] / v[2], v[1] / v[2]
    x, y = px + DISTANCE * sx, py + DISTANCE * sy
    if abs(x - center) > WIDTH / 2 or abs(y) > HEIGHT / 2:
        return 0.0
    # Black shutter at z=1.5 lies 6.5 m from the strip.
    if shutter and abs(px + 6.5 * sx) <= 10 and abs(py + 6.5 * sy) <= HEIGHT / 2:
        return 0.0
    return radiance


def batch(rng, count):
    # Two estimators of the same integral share paths, so compare paired errors.
    # Score light connections at every collision and record actual escapes.
    out = {k: 0.0 for k in ("white", "neutral", "escaped", "dark", "hidden", "order")}
    panels = {side: [0.0] * 4 for side in CENTERS}
    rand = rng.random
    for px, py, eye in samples():
        for _ in range(count):
            v, tau, weight = eye, 0.0, 1.0
            for order in range(257):
                # Optical depth is -log(height CDF), with zero at open sky.
                # A unit exponential flight changes depth by v.z / projected.
                # For an upward ray the depth decreases and may cross zero.
                z = v[2]
                stretch = math.sqrt(A2 + (1 - A2) * z * z)
                projected = (stretch + z) / 2
                if projected <= 0:
                    break
                tau += z * (-math.log1p(-rand())) / projected
                if tau <= 0:
                    break

                # Hemispherical connection in a unit furnace. The white
                # conductor carries unit weight at every interaction.
                lz = 1.0 - rand()
                radius = math.sqrt(1 - lz * lz)
                phi = math.tau * rand()
                pdf, f, _ = connect(v, projected, tau, radius * math.cos(phi),
                                    radius * math.sin(phi), lz)
                out["white"] += math.tau * pdf
                out["neutral"] += math.tau * pdf * f * weight

                dx, dy = (rand() - 0.5) * WIDTH - px, (rand() - 0.5) * HEIGHT - py
                for side, center in CENTERS.items():
                    x = dx + center
                    dist = math.hypot(x, dy, DISTANCE)
                    pdf, f, separate = connect(v, projected, tau, x / dist,
                                               dy / dist, DISTANCE / dist)
                    area_to_angle = WIDTH * HEIGHT * DISTANCE / dist ** 3
                    scale = weight * f * RADIANCE * area_to_angle
                    row = panels[side]
                    row[1 if order == 0 else 2] += scale * pdf
                    if order == 0:
                        row[0] += scale * separate

                v, cosine = reflect(v, stretch, 1.0 - rand(), rand())
                weight *= fresnel(cosine, F0)
            else:
                raise ArithmeticError("unresolved path at 256 bounces")
            if order < 1 or v[2] >= 0 or not 0 <= weight <= 1:
                raise ArithmeticError("invalid escape")
            out["order"] += order
            out["escaped"] += weight
            for side, center in CENTERS.items():
                panels[side][3] += weight * emitter(px, py, v, center, RADIANCE)
            out["hidden"] += weight * emitter(px, py, v, 3.0, RADIANCE, shutter=True)
            out["dark"] += weight * emitter(px, py, v, 3.0, 0.0)
    for side, (separate, first, later, escaped) in panels.items():
        out[side + "_separable"] = separate
        out[side + "_single"] = first
        out[side + "_multiple"] = later
        out[side + "_total"] = first + later
        out[side + "_escape"] = escaped
        out[side + "_difference"] = first + later - escaped
    out["furnace_difference"] = out["neutral"] - out["escaped"]
    return {k: x / (count * 24) for k, x in out.items()}


def read_measured(stream):
    """Require one complete red component split per measured rough patch."""
    reader = csv.DictReader(stream, strict=True)
    numeric = ("roughness", "delta_hdr", "delta_directional", "delta_return")
    columns = reader.fieldnames or []
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate CSV column")
    missing = {"state", "strip", *numeric}.difference(columns)
    if missing:
        raise ValueError("missing columns: " + ", ".join(sorted(missing)))

    measured = {}
    for row in reader:
        side = row["state"]
        if row["strip"] != "rough" or side not in CENTERS:
            continue
        if side in measured:
            raise ValueError(f"duplicate {side} rough patch")
        if None in row:
            raise ValueError(f"extra fields in {side} rough patch")
        try:
            values = [float(row[k]) for k in numeric]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"missing or invalid {side} rough measurement") from exc
        if not all(map(math.isfinite, values)):
            raise ValueError(f"non-finite {side} rough measurement")
        roughness, observed, directional, broad = values
        if abs(roughness - ROUGHNESS) > 1e-6:
            raise ValueError(f"wrong roughness in {side} patch")
        # Match panel_reference's strict component consistency check.
        if not abs(observed - broad - directional) < 1e-5 or broad < -1e-5:
            raise ValueError(f"inconsistent {side} rough component split")
        measured[side] = observed, directional, broad
    for side in CENTERS:
        if side not in measured:
            raise ValueError(f"missing {side} rough patch")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", nargs="?", type=Path,
                        help="Optional read-only comparison to measured linear HDR deltas.")
    parser.add_argument("--check", action="store_true",
                        help="Require measured total, directional and broad energy within 20% of the walk.")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--per-pixel", type=int, default=512,
                        help="Paths per pixel in each independent batch")
    args = parser.parse_args()
    if args.batches < 4 or args.per_pixel < 1:
        parser.error("Use at least four batches and one path per pixel.")
    if args.check and not args.patches:
        parser.error("--check requires a measured patches file")
    measured = {}
    if args.patches:
        try:
            with args.patches.open(newline="") as stream:
                measured = read_measured(stream)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(f"{args.patches}: {exc}")
    rows = [batch(random.Random(args.seed + i), args.per_pixel) for i in range(args.batches)]
    print(f"paths={args.per_pixel * 24 * args.batches} batches={args.batches} seed={args.seed}")
    failures = []

    def report(key, target=None):
        vals = [r[key] for r in rows]
        mean = statistics.fmean(vals)
        se = statistics.stdev(vals) / math.sqrt(len(rows))
        note = ""
        if target is not None:
            note = f" target={target:.7f}"
            # Statistical self-checks of the walk only. No renderer threshold.
            if abs(mean - target) > 5 * se + 1e-9:
                failures.append(f"{key} exceeds five standard errors")
        print(f"{key:21} {mean:.7f}  se={se:.7f}{note}")
        return mean

    report("order")
    report("white", 1.0)
    report("neutral")
    report("escaped")
    report("furnace_difference", 0.0)
    report("hidden", 0.0)
    report("dark", 0.0)
    # panel_reference uses G1(view)*G1(light). Its separable convention
    # is a control only. The walk uses the sampled height for every order.
    from panel_reference import integrate
    for side, center in CENTERS.items():
        expected = integrate(0, ROUGHNESS, F0, 24, center=center)
        report(side + "_separable", expected)
        first = report(side + "_single")
        multiple = report(side + "_multiple")
        total = report(side + "_total")
        escaped = report(side + "_escape")
        report(side + "_difference", 0.0)
        if not (0 < first < total < RADIANCE and multiple > 0 and escaped > 0):
            failures.append(f"{side} invalid or undersampled panel response")
        if side in measured and first > 0 and multiple > 0:
            observed, directional, broad = measured[side]
            print(f"{side} measured={observed:.7f} measured/total={observed / total:.4f}")
            print(f"  directional/first={directional / first:.4f} "
                  f"broad/multiple={broad / multiple:.4f}")
            # Keep the single-scatter control separate. A total alone can
            # hide a missing directional lobe replaced by diffuse light.
            if args.check:
                for name, ratio in (("total", observed / total),
                                    ("directional", directional / first),
                                    ("broad", broad / multiple)):
                    if not .8 <= ratio <= 1.2:
                        failures.append(f"{side} {name} {ratio:.1%} of independent walk")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
