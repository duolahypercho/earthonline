"""Author the three rail fleets in Blender, in metres about the railhead.

blender --background --factory-startup --python-exit-code 1 --python scripts/blender-subway/build_trains.py

The mesh coordinates below use the game's glTF convention (+Y up, +Z cab).
Blender works in (x, -z, y). An identity root and separate material slots for
the plug doors let the game use the same rigid car mesh at every stop.
"""

import hashlib
import json
import math
import runpy
import struct
from itertools import pairwise
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SCRIPT = Path(__file__).resolve()
CABIN_LIGHT = SCRIPT.with_name("cabin_light.py")
ROOT = SCRIPT.parents[2]
OUT = ROOT / "public/assets/trains"
SIDES = (-1, 1)

# Length over coupling faces, shell width, roof height, floor above rail, gauge.
# Caltrain uses the B end and C intermediate arrangements. The S200 height,
# fittings, cab profiles, seat layouts and door spacing are artistic estimates.
FLEET = {
    "bart": (21.336, 3.2004, 3.863975, 0.9906, 1.6764),
    "bart_coach": (21.336, 3.2004, 3.863975, 0.9906, 1.6764),
    "muni": (22.87, 2.65, 3.58, 0.8636, 1.435),
    "caltrain": (27.495, 2.997, 4.826, 0.55, 1.435),
    "caltrain_coach": (25.11, 2.997, 4.826, 0.55, 1.435),
}
SOURCES = {
    "BART cab and side glass": "https://www.bart.gov/sites/default/files/images/basic_page/WelcomeAboard_1000x550px.jpg",
    "BART D car approaching, amber cab strip": "https://commons.wikimedia.org/wiki/File:BART_16th_Street_Mission_platform_January_2026_2.jpg",
    "BART D car departing, red cab strip": "https://commons.wikimedia.org/wiki/File:Antioch_train_at_16th_Street_Mission_station,_October_2020.jpg",
    "BART destination panel": "https://www.bart.gov/sites/default/files/images/basic_page/SEPDS_illustration_nopixels.png",
    "Muni cab, stripe and door arrangement": "https://www.sfmta.com/blog/your-first-new-muni-train-san-francisco",
    "Caltrain Stadler factory livery and front": "https://www.caltrain.com/files/calmod/CalMod-6-car.png",
    "BART Gen 2 section, dimensions and gauge": "https://www.bart.gov/about/history/facts",
    "BART doors, displays and handholds": "https://www.bart.gov/sites/default/files/docs/FoF_Accessibility_web.pdf",
    "BART seating colours and center door wheelchair spaces": "https://www.bart.gov/about/projects/cars/accessibility",
    "BART center vestibule configuration": "https://www.bart.gov/sites/default/files/images/basic_page/Wheelchair-Bike_configuration_053119_0.jpg",
    "Rapid rail mobility space dimensions": "https://www.access-board.gov/ada/vehicles/subpart-c/",
    "LRV4 dimensions and entrance height": "https://www.mobility.siemens.com/us/en/portfolio/rolling-stock/light-rail-vehicles.html",
    "LRV4 seats and poles": "https://www.sfmta.com/blog/your-first-new-muni-train-san-francisco",
    "Caltrain KISS general arrangement, pp. 8-9": "https://www.caltrain.com/media/35388/download",
    "KISS cross section, Stadler CMD 2025 p. 90": "https://www.stadlerrail.com/api/docs/x/2648a2b96e/stadler_cmd_2025_en.pdf",
    "BART D car lower skirt, underframe and window breaks": "https://commons.wikimedia.org/wiki/File:Future_Fleet_Open_House_at_El_Cerrito_Del_Norte_Station_(cropped).jpg",
    "BART E car side finish and sill": "https://commons.wikimedia.org/wiki/File:BART_E_cars_at_19th_Street_Oakland_station,_March_2018.jpg",
    "BART D car interior, restraints and seat shells": "https://commons.wikimedia.org/wiki/File:Interior_of_BART_D_car,_March_2018.jpg",
    "BART aisle joint and floor finish": "https://commons.wikimedia.org/wiki/File:Empty_Antioch%E2%80%93SFO%E2%80%93Millbrae_line_BART_train.jpg",
    "BART priority seats and screen": "https://www.bart.gov/sites/default/files/images/basic_page/PassengerInformationScreens.jpg",
    "BART display bezel and map proportions": "https://commons.wikimedia.org/wiki/File:Map_screen_in_new_BART_car,_March_2018.JPG",
    "Muni S200 coupler, glass, door buttons and skirt": "https://commons.wikimedia.org/wiki/File:Muni_2013_at_Carl_and_Cole,_April_2018.JPG",
    "Muni S200 interior rails, straps and colours": "https://commons.wikimedia.org/wiki/File:Muni_Siemens_S200_Interior.jpg",
    "Caltrain KISS underframe and livery": "https://www.caltrain.com/electrictrains",
    "Caltrain KISS seats and luggage rack": "https://commons.wikimedia.org/wiki/File:Caltrain_EMU_interior_upper_deck.jpg",
    "Caltrain KISS lighting and centre fairing": "https://commons.wikimedia.org/wiki/File:Caltrain_159,_using_Stadler_KISS_EMU_321-322_(1).jpg",
    "Caltrain KISS daylight finish and front": "https://commons.wikimedia.org/wiki/File:Caltrain_KISS_leaving_Millbrae_station,_August_2024.jpg",
    "BART doorway profiles at 24th Street": "https://commons.wikimedia.org/wiki/File:New_trains_at_24th_Street_Mission_station,_February_2019.jpg",
    "Muni S200 door lights and sill at Van Ness": "https://commons.wikimedia.org/wiki/File:Muni_2022_at_Van_Ness_station,_June_2018.JPG",
}

# Swatches in sRGB, metallic, perceptual roughness, optional emission and alpha.
PALETTE = {
    "enamel": ("d9dcd5", 0., 0.41),
    "aluminum": ("c6cdcf", 0.88, 0.286),
    "stainless": ("acb1b5", 0.94, 0.234),
    "trim": ("535e66", 0.87, 0.36),
    "tread": ("70777c", 0.94, 0.26),
    "bogie": ("383d41", 0.64, 0.53),
    "rubber": ("36393b", 0., 0.72),
    "gasket": ("313337", 0., 0.64),
    "black": ("31343b", 0., 0.39),
    "red": ("ad3237", 0., 0.39),
    "brightred": ("b33131", 0., 0.39),
    "cyan": ("318cbb", 0., 0.39),
    "blue": ("3274a5", 0., 0.40),
    "glass": ("3e5860", 0., 0.091, 0, 0.32),
    "windshield": ("313a40", 0., 0.073, 0, 0.52),
    "headlamp": ("f2faff", 0.03, 0.15, 9),
    "cab_brow": ("ffad40", 0., 0.21, 2.2),
    "marker": ("ff2b13", 0.03, 0.21, 2.8),
    "display": ("ffad40", 0, 0.29, 2.2),
    "destination": ("131919", 0.02, 0.325),
    "passenger_display": ("142331", 0.01, 0.118),
    "door_notice": ("ebe9de", 0.0, 0.472),
    "cabin_safety": ("ebe9de", 0.0, 0.462),
    "cabin_priority": ("274569", 0.0, 0.411),
    "cabin_poster": ("e6e4d8", 0.0, 0.383),
    "light": ("fff5dd", 0, 0.38, 2.1),
    "ceiling": ("d3d1cb", 0., 0.43),
    "lining": ("d3d4c9", 0., 0.44),
    "floor": ("505458", 0., 0.68),
    "patina": ("a4a8a7", 0.14, 0.56),
    "satin": ("b9bec3", 0.94, 0.26),
    "panel": ("f5f7f8", 0.03, 0.61),
    "grip": ("ffbf1d", 0.06, 0.37),
    "priority": ("adc748", 0., 0.48),
    "seat": ("33698e", 0., 0.46),
    "fabric": ("313a49", 0., 0.71),
    "shell": ("ad3137", 0., 0.39),
}


def linear(rgb):
    def channel(i):
        x = int(rgb[i : i + 2], 16) / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    return [channel(i) for i in (0, 2, 4)]


# Shape primitives. All rings are counterclockwise seen from their face.
def rect(w, h, r=0, steps=2):
    if not r:
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    points = []
    for j, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for i in range(steps + 1):
            a = (j + i / steps) * math.pi / 2
            points.append((x * (w / 2 - r) + r * math.cos(a), y * (h / 2 - r) + r * math.sin(a)))
    return points


def bridge(a, b, mat, *, buried=None):
    assert len(a) == len(b)
    for i in range(len(a)):
        if i == buried:
            continue
        face((a[i - 1], a[i], b[i], b[i - 1]), mat)


def reveal(outside, pane, frame, mat):
    """Fill between the shell cutout and the rubber lip, leaving clear sightlines."""
    bridge(outside, pane, frame)
    face(pane, mat)


def face(points, mat):
    n = len(verts)
    verts.extend((x, -z, y) for x, y, z in points)
    faces.append(list(range(n, len(verts))))
    slots.append(materials.setdefault(mat, len(materials)))


def box(x, y, z, w, h, length, mat, radius=0, *, buried=None):
    edge = rect(w, h, radius, 1)
    a, b = [[(x + u, y + v, z + t * length / 2) for u, v in edge] for t in SIDES]
    face(a[::-1], mat)
    face(b, mat)
    bridge(a, b, mat, buried=buried)


def rod(a, b, r, mat, steps=6, *, near=False, far=False):
    t = (Vector(b) - Vector(a)).normalized()
    u = t.orthogonal().normalized() * r
    v = t.cross(u)
    rim = [u * math.cos(k * math.tau / steps) + v * math.sin(k * math.tau / steps) for k in range(steps)]
    p, q = [[Vector(pt) + d for d in rim] for pt in (a, b)]
    if near:
        face(p[::-1], mat)
    if far:
        face(q, mat)
    # Lighting a low-sided tube with the panel crease rule produces
    # stripes on every grab pole. Use its true radial normal, leaving
    # end caps and adjacent collars sharp. Same topology at every LOD.
    for i, axis in enumerate(rim):
        smooth_face((p[i - 1], p[i], q[i], q[i - 1]), (rim[i - 1], axis, axis, rim[i - 1]), mat)


def smooth_face(points, normals, mat):
    # Keep the intended tangent plane across the duplicate vertices of
    # a curved surface, including where the metal meets a collar.
    for i, normal in enumerate(normals, len(verts)):
        nx, ny, nz = normal.normalized()
        surface_normals[i] = nx, -nz, ny
    face(points, mat)


def handrail(points, axis, radius, steps=6):
    """Continuous bent tubing, with one shared section through each turn."""
    path = [Vector(p) for p in points]
    u = Vector(axis).normalized()
    rings = []
    for i, p in enumerate(path):
        tangent = (path[min(len(path) - 1, i + 1)] - path[max(0, i - 1)]).normalized()
        v = tangent.cross(u)
        rings.append([u * math.cos(j * math.tau / steps) + v * math.sin(j * math.tau / steps) for j in range(steps)])
    for i in range(1, len(path)):
        for k in range(steps):
            a, b, c, d = rings[i - 1][k - 1], rings[i - 1][k], rings[i][k], rings[i][k - 1]
            p, q = path[i - 1], path[i]
            smooth_face((p + radius * a, p + radius * b, q + radius * c, q + radius * d),
                         (a, b, c, d), "stainless")


def patch(frame, u, v, d, w, h, mat, r=0):
    face([frame(u + x, v + y, d) for x, y in rect(w, h, r)], mat)


def glazing(frame, u, v, w, h, surround, depth, leaf=""):
    """A real opening with a gasket, inset glazing, return and interior liner."""

    steps = 2 if leaf or fleet == "bart" else 1
    if fleet == "bart" and not leaf and abs(frame(0, 0, 0)[2]) < 2.0:
        steps = 3

    def ring(x, y, r, d):
        return [frame(u + i, v + j, d) for i, j in rect(x, y, r, steps)]

    def bezel(inner, d, mat, facing):
        # Square sheet-metal cutout turning into the radiused rubber
        # seal. Each corner is a fan with one shared outer vertex.
        corner = [frame(u + i * w / 2, v + j * h / 2, d) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        n = len(inner) // 4
        for i, point in enumerate(corner):
            face([corner[i - 1], point, inner[i * n], inner[i * n - 1]][::facing], leaf + mat)
            for j in range(i * n + 1, (i + 1) * n):
                face([point, inner[j], inner[j - 1]][::facing], leaf + mat)

    if fleet == "bart":
        # The painted return flares toward a thin rolled stainless bead.
        # Only the outer compression seal is black on the fixed panes.
        b = ring(w - 0.040, h - 0.040, 0.126, 0.007)
        c = ring(w - 0.086, h - 0.086, 0.103, -0.009)
        e = ring(w - 0.044, h - 0.044, 0.124, -depth - 0.006)
    else:
        b = ring(w - 0.047, h - 0.047, 0.092, 0.007)
        c = ring(w - 0.108, h - 0.108, 0.066, -0.009)
        e = ring(w - 0.101, h - 0.101, 0.069, -depth + 0.012)
    bezel(b, 0, surround, 1)
    bridge(b, c, leaf + "gasket")
    bridge(c, e, leaf + ("lining" if fleet == "bart" else "rubber" if leaf else "trim"))
    bezel(e, -depth, "satin" if fleet == "bart" else "lining", -1)
    face(c, leaf + "glass")


# Original dot-matrix glyphs. Each uninterrupted row is a single light strip.
FONT = {
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (30, 1, 1, 14, 1, 1, 30),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (15, 16, 16, 16, 16, 16, 15),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "I": (31, 4, 4, 4, 4, 4, 31),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "T": (31, 4, 4, 4, 4, 4, 4),
}


def sign(frame, u, v, d, width, height):
    # One opaque quad per board. The vehicle cook assigns its UVs for the
    # running service, independently from the permanently painted car ID.
    patch(frame, u, v, d, width + 0.034, height + 0.024, "gasket", 0.012)
    patch(frame, u, v, d + 0.005, width, height, "destination")


def painted(frame, text, x, y, d, scale, mat):
    # Coalesce touching runs into rectangles, including repeated vertical
    # strokes. Keep the cell coverage and the original letter spacing.
    for i, char in enumerate(text):
        groups = {}
        for row, mask in enumerate(FONT[char]):
            start = 0
            for run in f"{mask:05b}".split("0"):
                if run:
                    blocks = groups.setdefault((start, len(run)), [])
                    if blocks and blocks[-1][1] == row:
                        blocks[-1][1] += 1
                    else:
                        blocks.append([row, row + 1])
                start += len(run) + 1
        for (start, span), blocks in groups.items():
            u = (i * 6 + start + span * 0.5 + 0.5 - len(text) * 3) * scale
            for begin, end in blocks:
                v = (3.5 - (begin + end) * 0.5) * scale
                patch(frame, x + u, y + v, d, span * scale, (end - begin) * scale, mat)


def bart_mark(view, x, y, d, scale):
    # Paired black and blue letterforms beneath the small fleet initials.
    for t in SIDES:
        u = x + t * scale * 0.062
        mat = "black" if t < 0 else "blue"
        z = d + 0.001 * t
        patch(view, u, y, z, 0.154 * scale, 0.154 * scale, mat, 0.076 * scale)
        h = 0.197 if t < 0 else 0.151
        patch(
            view,
            u + t * 0.058 * scale,
            y + (h - 0.151) * scale / 2,
            z + 0.001,
            0.041 * scale,
            h * scale,
            mat,
        )
        patch(view, u, y, z + 0.002, 0.071 * scale, 0.071 * scale, "enamel", 0.035 * scale)
    painted(view, "BART", x + scale * 0.027, y + scale * 0.115, d, 0.006 * scale, "black")


def truck(z, gauge, wheel, base):
    box(0, 0.55, z, 1.23, 0.35, base + 0.35, "bogie", 0.09)
    for t in SIDES:
        axle = z + t * base / 2
        rod((-1, wheel, axle), (1, wheel, axle), 0.094, "bogie")
        for s in SIDES:

            def disc(a, b, radius, mat, n, *, exposed=True, s=s, axle=axle):
                x = s * (gauge / 2 + 0.035)
                rod(
                    (x + s * a, wheel, axle),
                    (x + s * b, wheel, axle),
                    radius,
                    mat,
                    n,
                    near=a < 0,
                    far=exposed,
                )

            disc(-0.075, 0.066, wheel, "tread", 16)
            # Paint the wheel web and hub directly over the outer disc.
            # The axle journals retain their full relief and clearances.
            web = flank(s, axle, gauge / 2 + 0.035)
            for offset, r, material in [(0.067, wheel - 0.055, "bogie"), (0.068, wheel * 0.55, "trim")]:
                patch(web, 0, wheel, offset, 2 * r, 2 * r, material, r * 0.978)
            disc(0.066, 0.295, 0.105, "bogie", 8, exposed=False)
            x = s * (gauge / 2 + 0.27)
            box(x, wheel, axle, 0.17, 0.265, 0.34, "trim", 0.04)
            disc(0.30, 0.35, 0.082, "stainless", 8)
            rod(
                (x, wheel + 0.066, axle - 0.12 * t),
                (x, 0.62, axle - 0.44 * t),
                0.051,
                "trim",
            )
    for s in SIDES:
        x = s * (gauge / 2 + 0.26)
        box(x, 0.54, z, 0.15, 0.164, base + 0.49, "bogie", 0.03)
        for k in range(3):
            rod((x, 0.25 + k * 0.092, z), (x, 0.33 + k * 0.092, z), 0.164, "rubber", 8)


def coupler(s):
    # Fixed Scharfenberg-style head, asymmetric socket and catch. Keep all
    # details inside the over-coupler length used by the train simulator.
    def f(x, y, d):
        return (s * x, y, s * (half + d))

    box(*f(0, 0.653, -0.426), 0.206, 0.163, 0.735, "bogie")
    box(*f(0, 0.653, -0.095), 0.447, 0.282, 0.153, "bogie", 0.047)
    box(*f(0, 0.653, -0.016), 0.412, 0.241, 0.017, "trim", 0.025)
    patch(f, 0.099, 0.653, -0.006, 0.197, 0.202, "gasket", 0.093)
    patch(f, 0.099, 0.653, -0.005, 0.166, 0.171, "bogie", 0.081)
    patch(f, 0.099, 0.653, -0.004, 0.141, 0.146, "black", 0.069)
    patch(f, -0.094, 0.653, -0.006, 0.172, 0.177, "rubber", 0.081)
    patch(f, -0.094, 0.653, -0.005, 0.136, 0.141, "aluminum", 0.062)
    patch(f, -0.094, 0.653, -0.004, 0.113, 0.118, "trim", 0.052)
    box(*f(0, 0.489, -0.093), 0.344, 0.072, 0.182, "rubber", 0.011)
    for t in SIDES:
        rod(f(0.228 * t, 0.656, -0.134), f(0.281 * t, 0.489, -0.221), 0.031, "trim", 5)
        rod(f(0.281 * t, 0.489, -0.221), f(0.254 * t, 0.579, -0.621), 0.027, "rubber", 5)
        for v in (0.554, 0.752):
            patch(f, t * 0.172, v, -0.003, 0.022, 0.023, "stainless")
        for i in range(4):
            patch(f, t * (0.032 + 0.034 * i), 0.491, 0, 0.018, 0.014, "trim")
    if fleet == "bart":
        patch(f, 0, 0.478, -0.001, 0.301, 0.061, "grip", 0.011)
    elif fleet == "muni":
        for t in SIDES:
            box(*f(t * 0.269, 0.656, -0.122), 0.097, 0.322, 0.169, "gasket", 0.019)
            patch(f, t * 0.269, 0.656, -0.035, 0.058, 0.289, "trim")


def bart_cab(s, start):
    """D car. The window breaks and light pockets follow BART’s front view
    of the second-generation fleet. Contours and trim dimensions are inferred.
    """

    def nose(y):
        return half - 0.226 - 0.139 * max(0.0, y - 1.728) - 0.395 * max(0.0, 0.756 - y)

    def front(x, y, d):
        return (s * x, y, s * (nose(y) + d))

    def section(y, inset):
        side = hw - inset
        radius = 0.184
        curve = [
            (
                side - radius + radius * math.cos(i * math.pi / 12),
                nose(y) - radius + radius * math.sin(i * math.pi / 12),
            )
            for i in range(7)
        ]
        line = [(side, s * start)] + curve
        return [(s * t * x, y, s * z) for t in SIDES for x, z in (line if t < 0 else line[::-1])]

    # Broad belt through the lamp pods, then the narrowing brow over the
    # centre gangway door. The outer two glass panes rake with the shell.
    profiles = [
        (0.334, 0.209, "rubber"),
        (0.403, 0.134, "trim"),
        (0.55, 0.071, "enamel"),
        (0.756, 0.03, "enamel"),
        (1.091, 0.015, "enamel"),
        (1.728, 0.0, "enamel"),
        (2.304, 0.015, "enamel"),
        (3.529, 0.116, "enamel"),
        (3.644, 0.138, "enamel"),
        (3.717, 0.197, "enamel"),
        (3.752, 0.286, "enamel"),
        (3.797, 0.479, "enamel"),
        (3.831, 0.685, "enamel"),
        (roof, 0.925, "enamel"),
    ]
    rings = [section(y, inset) for y, inset, _ in profiles]
    for a, b, (top, _, mat) in zip(rings, rings[1:], profiles[1:]):
        if top != 3.529:
            # The partition closes the back of these two shell bands.
            # A full-width rear face would obscure the operator door.
            bridge(a, b, mat, buried=0 if top == 2.304 else None)
            continue
        # Cut the three front lights and both corner lights through the
        # shell. Leave the scuttle and pillars under the windscreen trim.
        mid = len(a) // 2
        for i in range(len(a)):
            if i not in (0, 1, mid, len(a) - 1):
                face((a[i - 1], a[i], b[i], b[i - 1]), mat)
        for t in SIDES:
            outer = mid + 6 if t == 1 else 1
            face(
                [
                    front(0.464 * t, 2.304, 0),
                    front(0.481 * t, 2.304, 0),
                    front(0.481 * t, 3.529, 0),
                    front(0.464 * t, 3.529, 0),
                ][::t],
                mat,
            )
            face(
                [
                    (s * t * (hw - 0.015), 2.304, start + s * 0.762),
                    a[outer],
                    b[outer],
                    (s * t * (hw - 0.116), 3.529, start + s * 0.589),
                ][::-t],
                mat,
            )
        for t in SIDES:
            face(
                [
                    front(1.17 * t, 2.304, 0),
                    a[mid if t > 0 else mid - 1],
                    b[mid if t > 0 else mid - 1],
                    front(1.17 * t, 3.529, 0),
                ][::t],
                mat,
            )
            patch(front, 0.8255 * t, 2.335, 0, 0.689, 0.062, mat)
            patch(front, 0.8255 * t, 3.469, 0, 0.689, 0.12, mat)
    face(rings[0][::-1], "trim")
    face(rings[-1], "aluminum")

    # Centre door, flexible seal and narrow pane. The low panel carries a
    # painted fleet name independent of the destination display.
    patch(front, 0.0, 1.371, 0.008, 0.895, 0.715, "rubber", 0.028)
    patch(front, 0.0, 1.371, 0.015, 0.837, 0.689, "enamel", 0.019)
    patch(front, 0.0, 1.962, 0.010, 0.898, 0.48, "gasket")
    patch(front, 0.0, 1.958, 0.018, 0.835, 0.474, "enamel")

    def center(w, h, y, d):
        return [front(x, y + v, d) for x, v in rect(w, h)]

    outer = center(0.929, 1.441, 2.917, 0.010)
    lip = center(0.826, 1.422, 2.917, 0.018)
    trim = center(0.43, 1.048, 2.809, 0.023)
    seal = center(0.403, 1.022, 2.809, 0.031)
    bridge(outer, lip, "gasket")
    bridge(lip, trim, "black")
    bridge(trim, seal, "trim")
    reveal(seal, center(0.372, 0.983, 2.809, 0.018), "gasket", "windshield")
    patch(front, -0.353, 2.478, 0.029, 0.049, 0.115, "trim", 0.009)
    patch(front, -0.353, 2.491, 0.032, 0.026, 0.068, "black")
    bart_mark(front, 0, 1.902, 0.026, 1.37)
    patch(front, 0.0, 3.731, 0.014, 0.803, 0.112, "trim", 0.012)
    patch(front, 0.0, 3.731, 0.022, 0.773, 0.091, "gasket", 0.01)
    # One lens. The rail shader resolves the 18 x 14 mm dies on these
    # pitches and changes the colour with the direction of the consist.
    patch(front, 0.0, 3.731, 0.026, 29 * 0.025, 2 * 0.034, "cab_brow")

    for t in SIDES:
        # Side windscreens sit within the recessed black surround. The
        # daylight underneath follows the lower edge of the angled glass.
        outline = [
            (0.424, 2.185),
            (0.839, 2.192),
            (1.067, 2.232),
            (1.325, 2.329),
            (1.225, 3.473),
            (1.197, 3.531),
            (0.952, 3.579),
            (0.435, 3.625),
        ]

        def inset(shape, x0, y0, scale, d, mat, t=t):
            face(
                [front(t * (x0 + (x - x0) * scale), y0 + (y - y0) * scale, d) for x, y in shape][::t],
                mat,
            )

        inner = [
            (0.489, 2.372),
            (0.829, 2.373),
            (1.02, 2.391),
            (1.162, 2.438),
            (1.134, 3.321),
            (1.117, 3.376),
            (0.91, 3.401),
            (0.489, 3.402),
        ]
        rim = [front(t * x, y, 0.014) for x, y in outline][::t]
        aperture = [front(t * x, y, 0.019) for x, y in inner][::t]
        bridge(rim, aperture, "black")
        face(aperture, "windshield")
        box(t * 0.819, 2.354, start + 0.582, 0.704, 0.096, 0.631, "trim", 0.031)
        box(t * 0.819, 2.436, start + 0.572, 0.508, 0.092, 0.121, "bogie", 0.033)
        if t < 0:
            box(-0.808, 2.58, start + 0.118, 0.484, 0.712, 0.117, "fabric", 0.051)
        else:
            rod(
                (0.971, 2.396, start + 0.162),
                (1.134, 3.386, start + 0.162),
                0.028,
                "grip",
            )
        # A leaf-shaped stainless surround, dark upper lens and the
        # illuminated lower reflector, both inset behind a rubber lip.
        pod = [
            (0.974, 1.775),
            (1.202, 1.851),
            (1.255, 1.893),
            (1.292, 2.027),
            (1.312, 2.247),
            (1.293, 2.265),
            (1.122, 2.185),
            (1.065, 2.082),
            (0.958, 1.809),
        ]
        for f, d, mat in (
            (1.0, 0.007, "trim"),
            (0.96, 0.013, "gasket"),
            (0.868, 0.02, "stainless"),
        ):
            inset(pod, 1.153, 2.012, f, d, mat)
        for x, y, lit in ((1.126, 1.929, True), (1.192, 2.103, False)):
            for diam, d, mat in (
                (0.158, 0.024, "trim"),
                (0.142, 0.03, "gasket"),
                (0.121, 0.035, "stainless"),
                (0.105, 0.04, "headlamp" if lit else "rubber"),
            ):
                patch(front, t * x, y, d, diam, diam, mat, diam * 0.49)
            if not lit:
                for k in range(6):
                    a = k * math.pi / 3
                    patch(
                        front,
                        t * x + 0.033 * math.cos(a),
                        y + 0.033 * math.sin(a),
                        0.043,
                        0.017,
                        0.017,
                        "aluminum",
                        0.008,
                    )
        # Two narrow recessed handholds on each corner post, one above
        # the belt and one below it. The lower frame steps in at the skirt.
        for x, y, h, lean in (
            (1.314, 2.739, 0.562, -0.083),
            (1.328, 1.946, 0.338, 0.055),
        ):

            def handle(u, v, d, t=t, x=x, y=y, lean=lean):
                return front(x * t + u + t * lean * (v - y), v, d)

            patch(handle, 0.0, y, 0.012, 0.064, h, "lining", 0.011)
            patch(handle, 0.0, y, 0.014, 0.034, h - 0.067, "trim", 0.008)
            rod(
                handle(0.0, y - h * 0.31, 0.03),
                handle(0.0, y + h * 0.31, 0.03),
                0.012,
                "enamel",
            )

        # Blue transition panel at the cab side. The edge follows the same
        # width changes as the face to keep the glass and painted finish flush.
        def side(u, y, d, t=t):
            a, b = next((a, b) for a, b in pairwise(profiles) if a[0] <= y <= b[0])
            x = hw - a[1] - (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0])
            return (s * t * (x + d), y, start - s * t * u)

        side_shape = [(0.848, 1.013), (0.846, 1.091), (0.837, 1.728), (0.762, 2.304)]
        for l, r in pairwise(side_shape):
            face(
                [side(-t * z, y, 0.004) for z, y in [(0.0, l[1]), l, r, (0.0, r[1])]][::(-t)],
                "blue",
            )
        for y, h, mat in (
            (1.300, 0.139, "cyan"),
            (1.136, 0.059, "cyan"),
            (1.051, 0.031, "cyan"),
        ):
            patch(side, -t * 0.412, y, 0.016, 0.818, h, mat)

        def quarter(points, d, t=t, side=side):
            return [side(-t * z, y, d) for z, y in points][::-t]

        a = quarter([(0, 2.304), (0.762, 2.304), (0.589, 3.529), (0, 3.529)], 0.004)
        b = quarter([(0.039, 2.311), (0.724, 2.311), (0.559, 3.365), (0.039, 3.365)], 0.012)
        c = quarter([(0.077, 2.357), (0.675, 2.357), (0.517, 3.321), (0.077, 3.321)], 0.008)
        bridge(a, b, "blue")
        reveal(b, c, "gasket", "windshield")
        patch(side, -t * 0.145, 3.453, 0.019, 0.211, 0.044, "display", 0.013)
        patch(side, -t * 0.341, 1.73, 0.025, 0.252, 0.066, "aluminum", 0.023)

    # The operator sits on the left as seen from the platform. The right
    # window carries a coloured line tile and a separate amber sign.
    sign(front, 0.878, 3.32, 0.052, 0.516, 0.084)
    patch(front, 0.542, 3.32, 0.05, 0.157, 0.172, "gasket", 0.01)
    patch(front, 0.542, 3.32, 0.056, 0.113, 0.112, "cyan")
    patch(front, -0.589, 3.536, 0.023, 0.133, 0.133, "gasket", 0.066)
    patch(front, -0.589, 3.536, 0.027, 0.084, 0.084, "trim", 0.041)
    patch(front, -0.589, 3.536, 0.031, 0.058, 0.058, "black", 0.028)
    rod(front(-0.893, 3.449, 0.055), front(-1.187, 2.991, 0.062), 0.014, "gasket")
    rod(front(-1.198, 3.126, 0.064), front(-1.246, 2.505, 0.069), 0.017, "rubber")
    patch(front, -0.878, 3.469, 0.057, 0.097, 0.038, "trim", 0.012)
    patch(front, -0.661, 2.028, 0.008, 0.181, 0.188, "trim", 0.013)
    patch(front, -0.661, 2.028, 0.011, 0.166, 0.171, "enamel", 0.01)
    patch(front, -0.661, 2.07, 0.013, 0.017, 0.017, "trim", 0.008)
    patch(front, 0.0, 0.668, 0.103, 1.401, 0.583, "rubber", 0.036)
    for j in range(4):
        box(
            0.0,
            0.852 + 0.039 * j,
            s * (half - 0.12),
            1.587,
            0.027,
            0.104,
            "trim",
            0.009,
        )
    for t in SIDES:
        face(
            [
                front(t * x, y, 0.026)
                for x, y in [
                    (0.851, 0.543),
                    (1.217, 0.56),
                    (1.292, 0.778),
                    (0.792, 0.752),
                ]
            ][::t],
            "rubber",
        )
        for size, depth, mat in [(0.131, 0.031, "trim"), (0.104, 0.036, "red")]:
            patch(front, t * 1.073, 0.663, depth, size, size, mat, size * 0.49)
        patch(front, 0.862 * t, 0.933, 0.006, 0.753, 0.009, "lining")
        for k in range(3):
            patch(
                front,
                (0.58 + 0.277 * k) * t,
                0.963,
                0.012,
                0.019,
                0.019,
                "aluminum",
                0.009,
            )
    bart_partition(s, start, cab=True)


def muni_cab(s, start):
    # SFMTA car 2001, exterior/arrival photographs (SOURCES). Dimensions
    # within the Siemens loading gauge are inferred from the photographs.
    # The glass is an opening. A wraparound desk and the centreline seat
    # are visible through both the front and the trapezoidal corner lights.
    stripe = floor + 0.35
    belt = floor + 0.57
    sill, lintel = 1.694, 2.927

    def nose(y):
        return half - 0.225 - 0.197 * max(0, y - 1.537) - 0.49 * max(0, 1.175 - y)

    def front(x, y, d):
        return s * x, y, s * (nose(y) + d)

    def rim(y):
        return 0.731 + 0.057 * max(0, y - 1.54) - 0.47 * max(0.0, y - 3.188)

    def across(t, y):
        # From the windscreen edge out over the red A-pillar then
        # around the white cheek to the joint with the saloon.
        corner = max(0, y - 3.218)
        a = rim(y) - 2.42 * corner**3
        x = hw - 3.8 * corner**3
        if y < 0.819:
            x -= (0.819 - y) * 0.362
        z = nose(y)
        return [
            (s * t * u, y, s * v)
            for u, v in [
                (a, z),
                (a + 0.063, z - 0.026),
                (a + 0.093, z - 0.077),
                (x - 0.118, z - 0.374),
                (x, z - 0.611),
                (x, s * start),
            ]
        ]

    levels = [
        0.372,
        0.819,
        1.175,
        stripe,
        belt,
        1.537,
        sill,
        lintel,
        3.213,
        3.311,
        3.394,
        3.428,
        3.529,
        roof,
    ]
    for low, high in pairwise(levels):
        left, right = [across(t, low)[0] for t in SIDES]
        upper_left, upper_right = [across(t, high)[0] for t in SIDES]
        center = "rubber" if low < 1.175 else "black"
        if low == sill:
            center = "windshield"
        if low >= 3.428:
            center = "brightred" if low < 3.529 else "enamel"
        face((left, right, upper_right, upper_left), center)
        for t in SIDES:
            a, b = across(t, low), across(t, high)
            for i in range(5):
                mat = "enamel"
                if low < stripe:
                    mat = "aluminum" if i >= 3 or low > 0.4 else "bogie"
                elif low < belt or (i < 4 and low < sill) or (i < 2 and low < 3.529):
                    mat = "brightred"
                elif low == sill:
                    mat = "windshield"
                face([a[i], a[i + 1], b[i + 1], b[i]][::t], mat)
    for y, sign_y in [(levels[0], -1), (roof, 1)]:
        face((across(-1, y)[::-1] + across(1, y))[::sign_y], "aluminum")

    painted(front, "2001A" if s > 0 else "2001B", 0, 3.256, 0.013, 0.014, "panel")

    # The red continuous ribbon follows the nose rather than glowing like
    # the LED sign above it. Place the same mark alongside the cab door.
    def ribbon(frame, x, y, d):
        for j in range(5):
            x0 = x - 0.225 + j * 0.09
            for a, b in pairwise(
                [
                    (x0, y - 0.06),
                    (x0, y + 0.062),
                    (x0 + 0.01, y + 0.074),
                    (x0 + 0.023, y + 0.071),
                    (x0 + 0.064, y - 0.071),
                    (x0 + 0.08, y - 0.074),
                    (x0 + 0.09, y - 0.062),
                ]
            ):
                face(
                    [
                        frame(a[0] - 0.008, a[1], d),
                        frame(a[0] + 0.008, a[1], d),
                        frame(b[0] + 0.008, b[1], d),
                        frame(b[0] - 0.008, b[1], d),
                    ][:: 1 if b[1] > a[1] else -1],
                    "brightred",
                )
        patch(frame, x + 0.225, y, d, 0.016, 0.124, "brightred")

    ribbon(front, 0, 1.349, 0.013)
    patch(front, 0, 3.056, 0.004, 1.472, 0.259, "trim", 0.037)
    patch(front, 0, 3.056, 0.007, 1.45, 0.244, "gasket", 0.03)
    sign(front, 0, 3.056, 0.011, 1.226, 0.178)
    patch(front, 0, 1.614, 0.011, 0.574, 0.179, "gasket", 0.041)
    patch(front, 0, 1.601, 0.014, 0.535, 0.135, "trim", 0.042)
    for dx in [-0.017, 0.017]:
        rod(front(dx, 1.616, 0.039), front(0.526 + dx, 2.22, 0.039), 0.012, "rubber", 4)
    rod(front(0.536, 1.812, 0.053), front(0.565, 2.799, 0.053), 0.017, "gasket", 4)
    for t in SIDES:
        patch(front, t * 0.68, 3.056, 0.014, 0.055, 0.12, "marker")
        # Two horizontal LED clusters beneath the black mask.
        patch(front, t * 0.486, 1.377, 0.008, 0.403, 0.168, "trim", 0.027)
        patch(front, t * 0.486, 1.377, 0.012, 0.39, 0.154, "gasket", 0.023)
        for j in SIDES:
            x = t * (0.486 + j * 0.081)
            patch(front, x, 1.381, 0.015, 0.146, 0.099, "stainless", 0.017)
            patch(front, x, 1.381, 0.017, 0.084, 0.084, "headlamp", 0.04)
        for x in (0.366, 0.447, 0.528, 0.609):
            patch(front, t * x, 1.309, 0.018, 0.043, 0.016, "marker")
        bottom, upper = across(t, sill), across(t, lintel)
        for i in (2, 4):
            rod(bottom[i], upper[i], 0.026, "black", 5)
        for i in range(2, 5):
            rod(bottom[i], bottom[i + 1], 0.019, "gasket", 4)
            rod(upper[i], upper[i + 1], 0.022, "gasket", 4)

        def side(u, y, d, t=t):
            return s * t * (hw + d), y, start - t * s * u

        reach = nose(sill) - s * start - 0.611
        ribbon(side, t * 1.37, floor + 0.691, 0.007)
        patch(side, -t * 0.414, 2.439, 0.013, 0.057, 0.846, "black")
        patch(side, -t * 0.229, 1.823, 0.013, 0.452, 0.065, "black")
        patch(side, -t * 0.229, 2.839, 0.013, 0.452, 0.153, "black")
        patch(side, -t * 0.063, 2.317, 0.007, 0.126, lintel - sill, "black")
        patch(side, -t * 0.489, 2.307, 0.007, 0.029, lintel - sill, "trim")
        for j in range(3):
            y = 1.651 - 0.135 * j
            patch(side, -t * 0.249, y, 0.009, 0.131, 0.079, "gasket", 0.012)
            patch(
                side,
                -t * 0.249,
                y,
                0.012,
                0.105,
                0.047,
                "marker" if j == 2 else "trim",
                0.009,
            )
        face(
            [
                side(-t * u, y, 0.004)
                for u, y in [
                    (reach - 0.51, belt),
                    (reach + 0.008, belt),
                    (reach + 0.008, sill),
                ]
            ][::-t],
            "brightred",
        )
    # Black elastomer anti-climber, exposed coupling surround and desk.
    box(0, 1.095, s * (nose(1.095) + 0.008), 1.49, 0.162, 0.119, "gasket", 0.036)
    for i in range(3):
        patch(front, 0, 1.047 + i * 0.049, 0.101, 1.421, 0.014, "trim")
    box(0, floor + 0.354, s * (half - 0.753), 1.234, 0.854, 0.417, "bogie", 0.038)
    box(0, sill - 0.073, s * (half - 0.714), 1.734, 0.143, 0.582, "trim", 0.06)
    for t in SIDES:
        box(
            t * 0.706,
            sill - 0.063,
            s * (half - 1.084),
            0.32,
            0.14,
            0.432,
            "trim",
            0.033,
        )
    box(0, floor + 0.545, start + s * 0.589, 0.491, 0.119, 0.486, "fabric", 0.04)
    box(0, floor + 0.933, start + s * 0.334, 0.493, 0.795, 0.135, "fabric", 0.06)
    box(0, floor + 1.102, start, width - 0.015, 2.36, 0.048, "lining")
    box(0, 2.32, start + s * 0.041, width - 0.035, 1.354, 0.031, "bogie")
    box(0, 2.338, start + s * 0.064, 0.702, 1.123, 0.021, "black", 0.05)
    box(0, 2.298, start + s * 0.36, 0.374, 0.248, 0.131, "fabric", 0.043)
    box(0, 1.806, s * (half - 0.878), 0.847, 0.169, 0.247, "black", 0.046)
    box(0.527, 1.905, s * (half - 0.638), 0.229, 0.193, 0.064, "rubber", 0.022)
    box(0.527, 1.905, s * (half - 0.602), 0.179, 0.122, 0.012, "trim", 0.011)
    box(0, floor + 1.022, start - s * 0.032, 0.798, 2.084, 0.029, "trim")
    box(0, floor + 1.432, start - s * 0.049, 0.636, 0.916, 0.017, "black", 0.079)
    box(-0.294, floor + 0.841, start - s * 0.071, 0.125, 0.032, 0.04, "aluminum")


def caltrain_cab(s, start):
    """KISS nose, using the Caltrain test-bay photo and the B-car elevation.

    The swept shoulders and painted V are part of the shell. Section heights,
    corner radii and equipment relief are inferred from the factory view.
    """

    def prow(y):
        return (
            half
            - 0.47
            - 0.32 * max(0.0, 1.16 - y)
            - 0.16 * max(0.0, y - 1.16)
            - 0.42 * max(0.0, y - 1.92)
            - 0.27 * max(0.0, y - 4.11)
            - 0.54 * max(0.0, y - 4.55)
        )

    def front(x, y, d):
        return (s * x, y, s * (prow(y) - 0.064 * x * x + d))

    # Each belt is drawn out to the two white pillars. The middle of
    # the windscreen dips below the outer corners, as does the red trim.
    def section(y, rise, span, inset):
        a = hw - inset
        j = y + rise
        corner = prow(j) - 0.064 * span * span

        def cheek(t):
            rim = [(s * t * a, j, start)]
            for i in range(5):
                theta = i * math.pi / 10
                x = span + (a - span) * math.cos(theta)
                z = corner - 0.38 * (1 - math.sin(theta))
                rim.append((s * t * x, j, s * z))
            return rim

        panel = [
            front(span * t, y + rise * abs(t), 0.0) for t in (-1.0, -0.92, -0.65, -0.32, 0.0, 0.32, 0.65, 0.92, 1.0)
        ]
        return cheek(-1) + panel + cheek(1)[::-1]

    belts = [
        # height, rise, cab half-span, side inset, front, shoulder
        (0.302, 0.0, 1.075, 0.143, "trim", "trim"),
        (0.354, 0.0, 1.124, 0.087, "rubber", "rubber"),
        (0.469, 0.0, 1.186, 0.027, "enamel", "enamel"),
        (1.09, 0.0, 1.209, 0.0, "enamel", "enamel"),
        (1.16, 0.0, 1.209, 0.0, "enamel", "enamel"),
        (1.265, 0.034, 1.209, 0.0, "brightred", "brightred"),
        (1.515, 0.325, 1.209, 0.0, "brightred", "brightred"),
        (1.92, 0.264, 1.209, 0.0, "enamel", "brightred"),
        (2.015, 0.254, 1.205, 0.0, "gasket", "brightred"),
        (3.80, 0.036, 1.135, 0.0, "windshield", "brightred"),
        (4.09, 0.0, 1.118, 0.0, "black", "brightred"),
        (4.30, 0.0, 1.101, 0.0, "black", "brightred"),
        (4.55, 0.0, 1.053, 0.017, "black", "brightred"),
        (4.698, 0.0, 1.019, 0.067, "trim", "brightred"),
        (4.788, 0.0, 0.967, 0.167, "trim", "brightred"),
        (roof, 0.0, 0.912, 0.269, "aluminum", "brightred"),
    ]
    rings = [section(*entry[:4]) for entry in belts]
    quarter_openings = {}
    for bottom, top, (_, _, _, _, paint, shoulder) in zip(rings, rings[1:], belts[1:]):
        for i in range(len(bottom) - 1):
            mat = paint if 6 <= i < 14 else shoulder
            if i in (6, 13) and paint in (
                "windshield",
                "gasket",
                "black",
                "trim",
                "aluminum",
            ):
                mat = "enamel"
            quad = [bottom[i], bottom[i + 1], top[i + 1], top[i]]
            if paint == "windshield" and i in (0, len(bottom) - 2):
                quarter_openings[-1 if i == 0 else 1] = quad
                continue
            face(quad, mat)
    face(rings[0][::-1], "trim")
    face(rings[-1], "aluminum")

    # Recessed display behind the upper visor and low parked wipers.
    sign(front, 0.0, 3.962, 0.022, 1.35, 0.189)
    # A recessed desk and monitor bank are visible through the sloped glass.
    box(0, 2.12, s * (half - 1.508), 2.276, 0.329, 1.26, "bogie", 0.083)
    box(0, 2.312, s * (half - 1.401), 1.492, 0.196, 0.248, "black", 0.061)
    box(-0.46, 2.395, s * (half - 2.676), 0.572, 1.256, 0.156, "fabric", 0.065)
    box(-0.46, 3.164, s * (half - 2.656), 0.387, 0.277, 0.184, "fabric", 0.058)
    box(0, 3.115, start + s * 0.034, width - 0.062, 2.116, 0.028, "bogie")
    patch(front, 0, 4.38, 0.031, 0.237, 0.173, "gasket", 0.067)
    for t in SIDES:
        patch(front, t * 0.051, 4.382, 0.035, 0.089, 0.091, "trim", 0.044)
        patch(front, t * 0.051, 4.382, 0.041, 0.065, 0.067, "aluminum", 0.031)

    def insignia(frame, x, y, d):
        patch(frame, x + 0.139, y, d, 0.314, 0.314, "brightred", 0.156)
        painted(frame, "CAL", x - 0.139, y, d + 0.009, 0.015, "black")
        painted(frame, "TRAIN", x + 0.175, y, d + 0.009, 0.015, "panel")

    insignia(front, 0, 1.761, 0.013)
    painted(front, "321", 0.224, 1.423, 0.018, 0.011, "black")
    for t in SIDES:
        rod(front(0.72 * t, 2.147, 0.042), front(0.24 * t, 2.24, 0.04), 0.018, "rubber")
        rod(
            front(0.928 * t, 2.304, 0.054),
            front(0.07 * t, 2.205, 0.051),
            0.014,
            "gasket",
        )
        patch(front, 0.76 * t, 2.188, 0.056, 0.105, 0.061, "trim", 0.018)

        # The dark, tapering pods have a separate lens, retaining ring and
        # inner rebate for each projector. Keep the emitting diameters equal.
        bezel = [
            (0.441, 1.299),
            (1.116, 1.29),
            (1.161, 1.352),
            (1.169, 1.751),
            (1.119, 1.763),
            (0.524, 1.562),
            (0.461, 1.512),
        ]
        for f, d, mat in (
            (1.0, 0.018, "trim"),
            (0.955, 0.029, "gasket"),
            (0.835, 0.036, "black"),
        ):
            face(
                [front(t * (0.8 + (x - 0.8) * f), 1.49 + (y - 1.49) * f, d) for x, y in bezel][::t],
                mat,
            )
        for x in (0.66, 0.923):
            for size, d, mat in (
                (0.185, 0.043, "trim"),
                (0.161, 0.047, "stainless"),
                (0.139, 0.051, "gasket"),
                (0.108, 0.057, "headlamp"),
            ):
                patch(front, x * t, 1.444, d, size, size, mat, size * 0.494)
        patch(front, 1.061 * t, 1.611, 0.047, 0.092, 0.056, "marker", 0.026)

        # Angled cab quarter glass, sliding partition and diagonal paint break.
        def side(u, v, d, t=t):
            return (s * t * (hw + d), v, start - s * t * u)

        def mural(points, depth, mat, t=t, side=side):
            face([side(-t * z, y, depth) for z, y in points][::(-t)], mat)

        mural(
            [(0.0, 1.12), (1.76, 1.13), (1.191, 1.631), (0.65, 2.269), (0.0, 2.269)],
            0.005,
            "enamel",
        )
        painted(side, "321", -t * 1.571, 1.903, 0.02, 0.029, "panel")
        insignia(side, t * 4.244, 3.768, 0.008)

        # Cut the opening out to the shoulder. A single clear pane here
        # means the cab can be seen through both sides and the front.
        def quarter(z0, z1, z2, y0, y1, d, side=side, t=t):
            p = [side(-t * z, y, d) for z, y in [(z0, y0), (z1, y0), (z2, y1), (z0, y1)]]
            return [p[1], p[0], p[3], p[2]] if t > 0 else p

        frame = quarter(0.61, 2.38, 1.756, 2.294, 3.455, 0.005)
        seal = quarter(0.647, 2.309, 1.721, 2.332, 3.415, 0.013)
        outer = quarter_openings[t]
        for j in range(4):
            face(
                [outer[j - 1], outer[j], frame[j], frame[j - 1]],
                "enamel" if j == (2 if t == 1 else 0) else "brightred",
            )
        bridge(frame, seal, "black")
        reveal(
            seal,
            quarter(0.691, 2.242, 1.684, 2.373, 3.372, 0.002),
            "gasket",
            "windshield",
        )
        patch(side, -t * 1.397, 2.87, 0.015, 0.039, 1.102, "gasket")
        patch(side, -t * 1.403, 2.87, 0.019, 0.007, 1.1, "trim")
        patch(side, -t * 1.564, 1.72, 0.01, 0.51, 0.29, "red", 0.062)
        patch(side, -t * 1.547, 1.74, 0.014, 0.093, 0.041, "rubber", 0.015)
        for i in range(4):
            patch(side, -t * (0.154 + i * 0.622), 0.96, 0.01, 0.03, 0.03, "trim", 0.014)

        # The collision absorbers are separate black ribbed blocks flanking
        # the coupler. Inboard hoses tuck back under the lower fairing.
        box(t * 0.879, 0.776, s * (half - 0.56), 0.329, 0.49, 0.267, "rubber", 0.047)
        for j in range(6):
            box(
                t * 0.879,
                0.586 + 0.076 * j,
                s * (half - 0.418),
                0.321,
                0.041,
                0.04,
                "bogie",
                0.012,
            )
        for j in range(4):
            patch(front, t * (0.664 + 0.131 * j), 1.062, 0.01, 0.022, 0.022, "trim", 0.01)
        rod(
            (t * 0.315, 0.737, s * (half - 0.665)),
            (t * 0.255, 0.574, s * (half - 0.194)),
            0.049,
            "rubber",
        )
        rod(
            (t * 0.277, 0.569, s * (half - 0.234)),
            (t * 0.107, 0.547, s * (half - 0.103)),
            0.024,
            "trim",
        )
    patch(front, 0.0, 0.754, 0.066, 1.268, 0.684, "gasket", 0.12)
    box(0.0, 0.863, s * (half - 0.254), 0.563, 0.161, 0.345, "bogie", 0.039)
    box(0.0, 0.847, s * (half - 0.073), 0.514, 0.098, 0.02, "gasket", 0.021)
    box(0.0, 0.841, s * (half - 0.059), 0.348, 0.02, 0.01, "stainless")
    box(0, 0.292, s * (half - 0.785), 2.612, 0.106, 0.138, "red", 0.033)
    for t in SIDES:
        rod(
            (t * 0.492, 0.664, s * (half - 0.663)),
            (t * 0.421, 0.662, s * (half - 0.361)),
            0.105,
            "rubber",
            8,
        )
        for j in range(5):
            z = half - 0.392 - j * 0.037
            rod(
                (t * 0.435, 0.665, s * (z - 0.014)),
                (t * 0.435, 0.665, s * z),
                0.131,
                "shell",
                8,
            )
        patch(front, t * 0.852, 0.43, 0.013, 0.442, 0.015, "rubber")
    box(0.0, 2.51, start, width - 0.025, 4.405, 0.047, "lining")
    box(0.0, 1.58, start - s * 0.032, 0.821, 2.07, 0.03, "trim")
    box(0.0, 1.975, start - s * 0.051, 0.644, 0.814, 0.017, "black", 0.078)
    box(-0.313, 1.43, start - s * 0.071, 0.117, 0.028, 0.04, "aluminum")


def kiss_wall(side, z):
    """Flush service cabinet and an original framed Bay landscape print."""
    wall = flank(-side, z, -hw + 0.088)

    # The stainless reveal slopes down to the hatch. Pull, quarter-turn
    # catches and the return lip stay within the wall's collision skin.
    x, y = -0.591, 3.543
    patch(wall, x, y, 0.002, 0.562, 1.477, "gasket")
    outer = [wall(x + u, y + v, 0.009) for u, v in rect(0.546, 1.461)]
    inner = [wall(x + u, y + v, 0.004) for u, v in rect(0.513, 1.428)]
    bridge(outer, inner, "satin")
    face(inner, "lining")
    for h in (3.016, 4.07):
        patch(wall, x + 0.206, h, 0.006, 0.034, 0.034, "trim")
        patch(wall, x + 0.206, h, 0.008, 0.019, 0.004, "aluminum")
    patch(wall, x + 0.165, 3.691, 0.006, 0.085, 0.247, "rubber")
    patch(wall, x + 0.19, 3.691, 0.012, 0.024, 0.255, "stainless")
    for h in (2.973, 3.011, 3.049):
        patch(wall, x - 0.04, h, 0.006, 0.282, 0.013, "trim")
    for h in (3.116, 3.988):
        patch(wall, x - 0.263, h, 0.011, 0.022, 0.134, "stainless")
    patch(wall, 0, 2.741, 0.005, 1.93, 0.078, "satin")

    # Two original relief prints of the Bay, mounted well clear of
    # the glazed high-level doors. Neither uses a moving door tag.
    def art(u, v, d):
        return wall(0.341 + u, 3.908 + v, d)

    patch(art, 0, 0, 0.003, 1.067, 0.727, "trim")
    patch(art, 0, 0, 0.005, 1.049, 0.709, "aluminum")
    patch(art, 0, 0, 0.006, 1.018, 0.678, "panel")
    patch(art, 0, 0, 0.007, 0.946, 0.606, "cyan" if side > 0 else "grip")
    patch(art, 0, -0.207, 0.008, 0.946, 0.192, "blue")
    patch(art, side * 0.309, 0.155, 0.008, 0.179, 0.179, "grip" if side > 0 else "panel", 0.089)
    if side < 0:
        # Downtown sunset, with the tapered pyramid and rounded tower.
        for u, w, h in [(-0.39, 0.16, 0.109), (-0.22, 0.15, 0.178),
                        (0.036, 0.123, 0.223), (0.38, 0.174, 0.142)]:
            patch(art, u, -0.111 + h / 2, 0.009, w, h, "cyan")
        face([art(u, v, 0.010) for u, v in
              [(-0.187, -0.11), (-0.049, -0.11), (-0.118, 0.257)]], "panel")
        tower = [(0.121, -0.109), (0.281, -0.109), (0.259, 0.172),
                 (0.238, 0.212), (0.164, 0.212), (0.143, 0.172)]
        face([art(u, v, 0.010) for u, v in tower], "blue")
        for u, w, h in [(-0.295, 0.091, 0.173), (0.116, 0.135, 0.108),
                        (0.326, 0.094, 0.168)]:
            patch(art, u, -0.131 + h / 2, 0.011, w, h, "trim")
        patch(art, 0, -0.118, 0.012, 0.946, 0.036, "trim")
        for u, w, h in [(-0.326, 0.227, -0.166), (-0.274, 0.137, -0.195),
                        (-0.301, 0.108, -0.224)]:
            patch(art, u, h, 0.010, w, 0.012, "grip")
        return
    shore = [(-0.473, -0.132), (-0.12, -0.132), (-0.229, -0.054),
             (-0.285, -0.061), (-0.405, 0.052), (-0.473, 0.033)]
    face([art(side * u, v, 0.009) for u, v in shore][::side], "trim")
    patch(art, 0, -0.057, 0.010, 0.946, 0.026, "red")
    for u in (-0.217, 0.217):
        patch(art, u, 0.012, 0.011, 0.038, 0.398, "red")
        patch(art, u, -0.187, 0.012, 0.074, 0.036, "lining")
    cable = [(-0.472, -0.054), (-0.217, 0.181), (-0.11, 0.059), (0, 0.021),
             (0.11, 0.059), (0.217, 0.181), (0.472, -0.054)]
    for (u, v), (j, k) in pairwise(cable):
        face([art(u, v, 0.012), art(j, k, 0.012),
              art(j, k + 0.014, 0.012), art(u, v + 0.014, 0.012)], "red")
        h = (v + k) / 2 + 0.057
        patch(art, (u + j) / 2, h / 2 - 0.057, 0.011, 0.006, h, "red")


def kiss_gangway(s, start):
    """Upper-level passage, tread plate and flexible bellows to the coupling plane."""
    span = half - abs(start)
    middle = start + s * span / 2
    # A closed equipment bay below the interdeck slab. Leave a 1.12 m
    # aperture in the end frame above, with bright, radiused jambs.
    box(0, 1.562, start, width, 2.056, 0.08, "aluminum")
    box(0, 4.758, start, width, 0.136, 0.08, "aluminum")
    box(0, 1.64, middle, 1.356, 1.90, span - 0.024, "rubber")
    box(0, 2.645, middle, 1.355, 0.110, span, "tread")
    box(0, 4.701, middle, 1.355, 0.091, span, "rubber")
    for t in SIDES:
        kiss_wall(t, start - s * 1.12)
        box(t * (hw + 0.59) / 2, 3.64, start, hw - 0.59, 2.10, 0.08, "lining")
        box(t * 0.594, 3.67, start, 0.068, 2.042, 0.133, "satin", 0.016)
        box(t * 0.665, 3.67, middle, 0.115, 1.979, span, "rubber")
        rod((t * 0.559, 3.46, start - s * 0.049),
            (t * 0.559, 3.46, s * half), 0.018, "stainless")
    for i in range(4):
        z = start + s * (i + 0.5) * span / 4
        for t in SIDES:
            box(t * 0.66, 3.66, z, 0.168, 2.111, 0.043, "gasket")
        box(0, 4.68, z, 1.309, 0.091, 0.043, "gasket")
        patch(lambda u, v, d, z=z: (u, 2.70 + d, z - v), 0, 0, 0.004, 1.113, 0.014, "trim")


def bart_partition(s, start, cab):
    """Glazed operator door or coach end, with a continuous optical path."""
    def f(u, v, d):
        return -s * u, floor + v, start - s * d

    def square(half_w, bottom, top, d):
        return [f(x, y, d) for x, y in ((half_w, top), (-half_w, top),
                                         (-half_w, bottom), (half_w, bottom))]

    def surround(outer, inner, surface, sign=1):
        n = len(inner) // 4
        for i, point in enumerate(outer):
            face([outer[i - 1], point, inner[i * n], inner[i * n - 1]][::sign], surface)
            for j in range(i * n + 1, (i + 1) * n):
                face([point, inner[j], inner[j - 1]][::sign], surface)

    # Fit the wall to the tapered sides. The driver's desk screens the
    # lower view. Between passenger cars the pane reaches nearly to the floor.
    cap = 3.529 - floor if cab else 2.357
    outer = [f(x, y, 0.014) for x, y in [
        (hw - 0.117, cap), (-hw + 0.117, cap), (-hw + 0.008, -0.018), (hw - 0.008, -0.018),
    ]]
    jamb = square(0.424, 0.005, 2.050, 0.014)
    lip = square(0.403, 0.005, 2.029, 0.041)
    panel = square(0.387, 0.005, 2.014, 0.030)
    bridge(outer, jamb, "lining")
    bridge(jamb, lip, "satin")
    bridge(lip, panel, "rubber")

    bottom = 1.012 if cab else 0.291
    height = 1.853 - bottom
    middle = bottom + height / 2
    def ring(d, surround):
        return [f(x, middle + y, d) for x, y in rect(
            0.556 + 2 * surround, height + 2 * surround, 0.085 + surround)]
    bezel, gasket, pane = ring(0.030, 0.030), ring(0.048, 0.013), ring(0.026, 0)
    surround(panel, bezel, "aluminum")
    bridge(bezel, gasket, "satin")
    reveal(gasket, pane, "gasket", "glass")
    recess = ring(-0.032, 0)
    bridge(pane, recess, "trim")
    # A second skin closes the partition from the operator or bellows side.
    back = [(x, y, start + s * 0.032) for x, y, _ in outer]
    surround(back, recess, "trim" if cab else "aluminum", -1)
    bridge(back, outer, "lining")
    for t in SIDES:
        patch(f, t * 0.353, 1.021, 0.034, 0.063, 0.137, "trim")
        patch(f, t * 0.353, 1.021, 0.037, 0.035, 0.078, "satin")
        patch(f, t * 0.353, 1.138, 0.033, 0.050, 0.046, "red")
    patch(f, 0, 0.116, 0.032, 0.764, 0.182, "satin")
    if cab:
        return

    # End folds wrap around a hollow liner. Stop at the coupling face
    # so the mating coach can turn independently on a curve.
    def collar(at, width, height, radius):
        return [f(x, 1.041 + y, -at) for x, y in rect(width, height, radius, 1)]

    span = half - abs(start)
    folds = []
    for k in range(9):
        d = 0.031 + (span - 0.033) * k / 8
        folds.append(collar(d, 1.459, 2.290, 0.138) if k % 2 else collar(d, 1.308, 2.194, 0.115))
    for a, b in pairwise(folds):
        bridge(b, a, "gasket")
    inner = collar(span - 0.002, 1.022, 1.997, 0.087)
    bridge(inner, folds[-1], "rubber")
    bridge(collar(0.032, 1.022, 1.997, 0.087), inner, "rubber")


def pantograph(z):
    base = roof + 0.03
    rise = 0.66 if fleet == "muni" else 0.714
    box(0, base, z, 1.316, 0.064, 1.765, "trim")
    for s in SIDES:
        a = (0.361 * s, base + 0.101, z + 0.405)
        b = (0.286 * s, base + rise * 0.58, z - 1.04)
        c = (0.521 * s, base + rise, z + 0.204)
        rod(a, b, 0.047, "bogie")
        rod(b, c, 0.03, "trim")
        rod((a[0], a[1], a[2] - 0.35), (b[0], b[1] + 0.072, b[2]), 0.024, "trim")
        for j in SIDES:
            x = 0.385 * s
            rod(
                (x, base, z + j * 0.405),
                (x, base + 0.107, z + j * 0.405),
                0.089,
                "rubber",
            )
    for j in SIDES:
        box(0, base + rise, z + 0.204 + j * 0.093, 1.57, 0.038, 0.041, "tread")


def flank(s, z, x):
    # local u runs to the viewer's right, looking through an outside window
    return lambda u, y, d: (s * (x + d), y, z - s * u)


def kickplate(view, name, middle):
    """Brushed stainless steel with countersunk fixings, rubbed by shoes and luggage."""
    patch(view, 0, floor + 0.104, 0.003, 0.63, 0.142, name + "stainless")
    for u in (-0.289, 0.289):
        for v in (0.055, 0.154):
            patch(view, u, floor + v, 0.004, 0.014, 0.014, name + "trim")
            patch(view, u, floor + v, 0.0048, 0.009, 0.006, name + "aluminum")
    # Thin, directional burnish marks. Vary each leaf without a random seed.
    for i in range(6):
        seed = middle * 79.421 + i * 43.871
        u = 0.217 * math.sin(seed)
        v = floor + 0.099 + 0.043 * math.cos(seed * 37.593)
        du = 0.025 + 0.044 * (1 + math.cos(seed * 48.35)) / 2
        dv = 0.009 * math.sin(seed * 9.031)
        face(
            [
                view(u - du, v - dv, 0.0051),
                view(u + du, v + dv, 0.0051),
                view(u, v + 0.004, 0.0051),
            ],
            name + ("aluminum" if i % 2 else "trim"),
        )


def threshold(s, z, width):
    box(s * (hw - 0.102), floor + 0.007, z, 0.257, 0.015, width, "stainless")

    def plate(u, v, d):
        return (s * (hw + u), floor + 0.0145 + d, z - s * v)

    patch(plate, -0.192, 0, 0.001, 0.036, width - 0.01, "grip")
    for u in (-0.134, -0.111, -0.088, -0.065, -0.042):
        patch(plate, u, 0, 0.001, 0.008, width - 0.025, "trim")
    for t in SIDES:
        for u in (-0.153, -0.011):
            patch(plate, u, t * (width / 2 - 0.038), 0.001, 0.015, 0.015, "bogie")


def interdeck():
    """Cut the two stair apertures out of the shared ceiling/floor slab."""

    def slab(x, z, w, l):
        box(x, 2.641, z, w, 0.118, l, "floor")
        patch(lambda u, v, d: (x + u, 2.582 - d, z + v), 0, 0, 0.001, w, l, "ceiling")

    slab(0, 0, width - 0.204, 14.66)
    for s, end in ((-1, half - 0.373), (1, half - (0.373 if coach else 3.842))):
        slab(0, s * (9.36 + end) / 2, width - 0.204, end - 9.36)
        slab(-0.583, s * 8.345, 1.8, 2.03)
        slab(1.302, s * 8.345, 0.179, 2.03)
        for n in range(10):
            box(
                0.765,
                floor + 0.11 + n * 0.215,
                s * (7.43 + n * 0.203),
                0.89,
                0.213,
                0.203,
                "tread",
            )
            # Fold a contrasting lip over each riser so the tread is
            # visible on approach and from the top of the staircase.
            edge = s * (7.326 + n * 0.203)
            cap = floor + 0.219 + n * 0.215
            strip = [
                [(x, h, z) for x in (0.349, 1.181)]
                for h, z in ((cap - 0.026, edge), (cap, edge), (cap, edge + s * 0.037))
            ]
            for a, b in pairwise(strip):
                face([*a, *reversed(b)][::-s], "grip" if n in (0, 9) else "satin")
        # Guard the open edge of the upper aisle. The sloping rails
        # continue down to newels anchored beside the first riser.
        for h in (3.16, 3.608):
            rod((0.322, h, s * 7.315), (0.322, h, s * 9.369), 0.022, "stainless")
        for x in (0.322, 1.207):
            rod((x, floor, s * 7.315), (x, 1.473, s * 7.315), 0.022, "stainless")
            rod((x, 1.473, s * 7.315), (x, 3.608, s * 9.369), 0.022, "stainless")
            rod((x, 2.70, s * 9.369), (x, 3.608, s * 9.369), 0.022, "stainless")
            rod((x, 2.70, s * 7.315), (x, 3.608, s * 7.315), 0.022, "stainless")
        rod((0.322, 3.608, s * 7.315), (1.207, 3.608, s * 7.315), 0.022, "stainless")
        box(-0.643, floor + 0.73, s * 8.56, 1.449, 1.46, 2.229, "lining")


def single_entry(z):
    return fleet == "muni" and abs(z) > 7


def bart_jamb(s, z, t, extent):
    # Continuous folded section. The returns are buried in the adjacent
    # lining and the exposed rubber seal rolls into a pale reveal.
    section = [
        (0.034, -0.003, "rubber"), (0.0, -0.003, "rubber"),
        (0.0, 0.077, "rubber"), (0.008, 0.111, "trim"),
        (0.029, 0.129, "lining"), (0.074, 0.086, "lining"),
    ]

    def line(u, d):
        return [(s * (hw - d), floor + h, z + t * (extent + u)) for h in (0, 2.024)]

    for (u, d, _), (v, e, mat) in pairwise(section):
        face([*line(u, d), *line(v, e)[::-1]][::-s * t], mat)


def door(s, z):
    cal = fleet == "caltrain"
    single = single_entry(z)
    extent = 0.34 if single else 0.68
    skin = "satin" if fleet == "bart" else "enamel"
    # Daylight varies considerably. The S200 end doors have a narrow
    # vertical light; D/E cars have paired oval-cornered panes set higher.
    w, low, high = {
        "muni": (0.385 if single else 0.512, 0.584, 1.842),
        "bart": (0.499, 0.798, 1.914),
        "caltrain": (0.458, 0.684, 1.842),
    }[fleet]
    h = 2.007
    for t in (-1 if z > 0 else 1,) if single else SIDES:
        name = "door_pos_" if t > 0 else "door_neg_"
        middle = z if single else z + t * 0.34
        x = hw + 0.011
        view = flank(s, middle, x)

        # One folded shell around a real aperture. The exposed rim rolls
        # into a rubber compression seal along the meeting edge. Preserve
        # clearance under the sill and behind the leaf after its 64 mm plug.
        def ring(width, bottom, top, d, view=view):
            return [view(u, floor + (bottom + top) / 2 + v, d) for u, v in rect(width, top - bottom)]

        lip = ring(0.653, 0.024, h, -0.008)
        front = ring(0.636, 0.032, h - 0.008, 0.0)
        rear = ring(0.653, 0.024, h, -0.048)
        bridge(rear, lip, name + "trim")
        bridge(lip, front, name + "aluminum")
        bridge(front, ring(w, low, high, 0.0), name + skin)
        bridge(rear[::-1], ring(w, low, high, -0.048)[::-1], name + "lining")
        glazing(view, 0, floor + (low + high) / 2, w, high - low, skin, 0.048, name)
        meeting = s * t
        # Both compression strips end exactly on the meeting plane.
        # Offsetting each strip from its leaf left a slit of daylight.
        seal_width = 0.019 if single else 0.020
        seal_center = middle - t * 0.33 if single else z + t * seal_width / 2
        box(
            s * (x - 0.022),
            floor + 1.017,
            seal_center,
            0.056,
            1.992,
            seal_width,
            name + "rubber",
        )
        patch(
            view,
            meeting * 0.315,
            floor + 1.017,
            0.002,
            0.007,
            1.972,
            name + "stainless",
        )
        patch(view, -meeting * 0.307, floor + 1.014, 0.001, 0.012, 1.943, name + "trim")
        kickplate(view, name, middle)
        if fleet == "bart":
            patch(view, 0, floor + 0.595, 0.003, 0.651, 0.021, name + "trim")
            patch(view, 0, floor + 0.555, 0.003, 0.651, 0.019, name + "aluminum")
        elif fleet == "muni":
            patch(view, 0, floor + 0.46, 0.003, 0.62, 0.22, name + "brightred")
            patch(view, 0, floor + 0.261, 0.003, 0.62, 0.174, name + "aluminum")
            # The exterior skirt moves with the leaf, covering all three
            # step noses when closed. Leave the threshold clear above them.
            box(s * (hw + 0.028), floor - 0.268, middle, 0.027, 0.536, 0.662, name + "aluminum")
            patch(view, 0, floor - 0.501, 0.032, 0.662, 0.059, name + "rubber")
            patch(view, meeting * 0.318, floor - 0.234, 0.032, 0.016, 0.469, name + "trim")
            patch(view, 0, floor - 0.113, 0.032, 0.413, 0.012, name + "stainless")
            if single:
                patch(view, 0, floor + 0.982, -0.008, 0.268, 0.094, name + "panel")
                patch(view, 0, floor + 1.014, -0.007, 0.259, 0.026, name + "red")
                patch(view, 0, floor + 0.968, -0.007, 0.197, 0.013, name + "trim")
        if fleet == "muni" or (cal and meeting > 0):
            # Black bezel with a contrasting illuminated ring and inset
            # plunger. The arrows face away from the centre seam.
            u = meeting * 0.221
            v = floor + (0.461 if not cal else 0.559)
            for size, d, m in [
                (0.123, 0.005, "rubber"),
                (0.094, 0.011, "grip"),
                (0.072, 0.014, "black"),
            ]:
                face(
                    [view(u + i, v + j, d) for i, j in rect(size, size, size * 0.49, 1)],
                    name + m,
                )
            for q in SIDES:
                face(
                    [view(u + q * du, v + dv, 0.016) for du, dv in [(0.004, -0.012), (0.025, 0.0), (0.004, 0.012)]][
                        ::q
                    ],
                    name + "panel",
                )
        inside = flank(-s, middle, -x + 0.048)
        # Wrap the acoustic seal around the inside of the meeting edge.
        patch(inside, -meeting * 0.311, floor + 1.016, 0.002, 0.024, 1.96, name + "gasket")
        patch(inside, meeting * 0.303, floor + 1.015, 0.002, 0.011, 1.954, name + "satin")
        patch(inside, 0, floor + 0.107, 0.001, 0.631, 0.154, name + "stainless")
        # One printable face in a narrow shadow line below the window.
        # Both share the door leaf tag so the notice follows the plug motion.
        patch(inside, 0, floor + low - 0.112, 0.001, 0.342, 0.104, name + "rubber")
        patch(inside, 0, floor + low - 0.112, 0.002, 0.334, 0.096, name + "door_notice")
        # Shadow gap and lower drive shoe engage the sill groove.
        box(s * (x - 0.025), floor + 0.026, middle, 0.038, 0.016, 0.601, name + "gasket")
        patch(view, 0, floor + 1.948, 0.001, 0.479, 0.019, name + "trim")
    for t in SIDES:
        if fleet == "bart":
            bart_jamb(s, z, t, extent)
        else:
            box(
                s * (hw - 0.037),
                floor + 1.012,
                z + t * (extent + 0.017),
                0.081,
                2.024,
                0.034,
                "rubber",
            )
            box(
                s * (hw - 0.103),
                floor + 1.012,
                z + t * (extent + 0.021),
                0.055,
                2.024,
                0.039,
                "trim",
            )
        jamb = flank(s, z + t * (extent + 0.017), hw)
        patch(jamb, 0, floor + 1.012, 0.005, 0.011, 2.012, "stainless")
        patch(jamb, 0, floor + 1.951, 0.006, 0.011, 0.087, "marker")
    threshold(s, z, 2 * extent)
    box(s * (hw - 0.044), floor + 2.035, z, 0.101, 0.042, 2 * extent, "gasket")
    header = flank(s, z, hw)
    patch(header, 0, floor + 2.041, 0.009, 2 * extent + 0.049, 0.012, "stainless")
    for t in SIDES:
        patch(header, t * extent * 0.74, floor + 2.023, 0.008, 0.102, 0.011, "trim")
    if fleet == "muni":
        for i in range(3):
            box(
                s * (hw - 0.307 + 0.119 * i),
                floor - 0.169 * (i + 1),
                z,
                0.158,
                0.05,
                2 * extent - 0.03,
                "tread",
            )
            patch(
                header,
                0,
                floor - 0.169 * (i + 1),
                -0.226 + 0.119 * i,
                2 * extent - 0.042,
                0.021,
                "grip",
            )


def window_bay(s, start, end, y, tall):
    length = end - start
    z = (start + end) / 2
    view = flank(s, z, hw)
    paint = "satin" if fleet == "bart" else "enamel"

    def panel(p, w, h0, h1, material):
        # Wall panels butt into the adjacent liners, glazing, floor and
        # roof. Only the outer and inner skins have exposed faces.
        mid = y + (h0 + h1) / 2
        patch(flank(s, p, hw), 0, mid, 0, w, h1 - h0, material)
        patch(flank(-s, p, -hw + 0.088), 0, mid, 0, w, h1 - h0, "lining")

    def slab(height0, height1, material):
        if height1 > height0:
            panel(z, length, height0, height1, material)

    low, high = (0.696, 1.628) if fleet == "caltrain" else (0.826, 1.928)
    # Satin sill extrusion and gasket return sit inside the glazing rebate.
    if length >= 1.1 and fleet != "caltrain":
        window = flank(-s, z, -hw + 0.088)
        patch(window, 0, y + low - 0.023, 0.009, length, 0.041, "satin")
        patch(window, 0, y + low - 0.049, 0.005, length, 0.009, "trim")
        patch(window, 0, y + high + 0.012, 0.004, length, 0.022, "trim")
    if fleet == "caltrain":
        # Stop the infill along the seam between decks at each raised
        # entrance. The crew window and the raised lights cross this seam.
        a, b = (high, tall) if y == floor else (-0.034, low)
        cursor = start
        for centre, span in raised_entries():
            if start < centre < end:
                left = centre - span / 2
                panel((cursor + left) / 2, left - cursor, a, b, paint)
                cursor = centre + span / 2
        panel((cursor + end) / 2, end - cursor, a, b, paint)
        if y == floor:
            slab(0, low, paint)
        else:
            slab(high, tall, paint)
    else:
        slab(0, low, paint)
        slab(high, tall, paint)
    if fleet == "muni":
        patch(view, 0, y + 0.46, 0.003, length, 0.22, "brightred")
        patch(view, 0, y + 0.175, 0.003, length, 0.35, "aluminum")
        if length < 1.0:
            slab(low, high, "enamel")
            return
    elif fleet == "bart":
        patch(view, 0, y + 0.595, 0.003, length, 0.021, "trim")
        patch(view, 0, y + 0.555, 0.003, length, 0.019, "aluminum")
        if abs(z) > 7.8:
            # Crew access end panel and fleet tile on the silver side.
            u = -0.5 if (s > 0) == (z > 0) else 0.5
            x = u * (length - 0.39)
            for a, b in [(0, low), (high, tall)]:
                patch(view, x, y + (a + b) / 2, 0.008, 0.39, b - a, "blue")
            patch(view, x, y + tall - 0.164, 0.008, 0.361, 0.261, "enamel", 0.033)
            bart_mark(view, x, y + tall - 0.202, 0.013, 0.952)
            patch(view, x, y + 0.405, 0.009, 0.255, 0.147, "gasket", 0.058)
            patch(view, x, y + 0.405, 0.011, 0.211, 0.096, "red", 0.046)
            panel(z - s * x, 0.39, low, high, "blue")
            if z > 0:
                end -= 0.39
            else:
                start += 0.39
            length, z = end - start, (start + end) / 2
            view = flank(s, z, hw)
    elif y > floor:
        patch(view, 0, y + (high + tall) * 0.5, 0.003, length, tall - high, "red")
    elif fleet == "caltrain" and abs(z) <= 6:
        # Lower-deck KISS window band, narrow red waist and dark skirt.
        patch(view, 0, y + 0.234, 0.002, length, 0.468, "trim")
        patch(view, 0, y + 0.541, 0.002, length, 0.146, "red")
    elif abs(z) > 6:
        # Raised vestibule panels over each bogie, clear of the low saloon.
        slab(low, high, "enamel")
        for t in SIDES:
            patch(view, t * length * 0.39, y + 0.79, 0.004, 0.009, 1.52, "trim")
            patch(view, t * length * 0.35, y + 1.41, 0.005, 0.078, 0.04, "stainless")
        return
    count = max(1, round(length / 1.754))
    if fleet == "caltrain":
        # Caltrain general arrangement, sheet 130276, cars B and C.
        count = 7 if y > floor else 5
        if y > floor:
            center = -1.02
            a, b = center - 5.96, center + 5.96
            for l, r in [(start, a), (b, end)]:
                panel((l + r) / 2, r - l, low, high, "enamel")
            start, end = a, b
            length, z = b - a, center
            view = flank(s, z, hw)
    surround = paint if fleet == "bart" else "black"
    for n in range(count):
        step = length / count
        middle = start + step * (0.5 + n)
        if fleet == "caltrain" and y == floor and coach and n < 2:
            panel(middle, step, low, high, "enamel")
            continue
        # At the center entrance a wider jamb holds both notices. Keep
        # the adjacent pane clear above the nearest longitudinal seats.
        bench = fleet == "bart" and length > 5 and s * z < 0
        jamb = bench and n == (0 if s < 0 else count - 1)
        for t in SIDES:
            edge = 0.370 if jamb and t == s else 0.120
            p = middle + t * (step - edge) * 0.5
            panel(p, edge, low, high, surround)
            if edge > 0.120:
                priority_placard(flank(-s, p - s * 0.019, -hw + 0.088), y)
        glazing(
            flank(s, middle - (s * 0.125 if jamb else 0), hw),
            0,
            y + (low + high) / 2,
            step - (0.490 if jamb else 0.240),
            high - low,
            surround,
            0.088,
        )
        if n > 0:
            if fleet == "bart":
                # Narrow vinyl decals sit on the inside of each mullion.
                label = flank(-s, middle - step / 2, -hw + 0.088)
                if not bench or n != (1 if s < 0 else count - 1):
                    patch(label, 0, y + 1.551, 0.002, 0.128, 0.640, "cabin_safety")
                patch(label, 0, y + 1.103, 0.002, 0.207, 0.115, "cabin_priority")
            seam = flank(s, middle - step / 2, hw)
            patch(seam, 0, y + low / 2, 0.005, 0.008, low, "trim")
            for t in SIDES:
                # Retaining clips and streaks of runoff below the window gasket.
                patch(seam, t * 0.053, y + low - 0.071, 0.005, 0.027, 0.023, "stainless")
                face(
                    [
                        seam(t * 0.053, y + low - 0.239, 0.004),
                        seam(t * 0.062, y + low - 0.083, 0.004),
                        seam(t * 0.041, y + low - 0.083, 0.004),
                    ],
                    "patina",
                )
    if fleet != "bart":
        for h in [low - 0.025, high + 0.025]:
            patch(view, 0, y + h, 0.003, length, 0.05, "black")


def chair(frame, profile, mat, backing, stripe=None):
    """Moulded pan, lumbar curve and shoulders in one continuous skin.

    Each row gives height, depth and half width in the seat's frame. Taper
    at the shoulders and leading roll softens the silhouette from the aisle.
    """
    sides = [[frame(side * w, h, d) for h, d, w in profile] for side in SIDES]
    left, right = sides
    for i in range(len(left)):
        surface = mat if 0 < i < len(left) - 3 else backing
        if i == stripe:
            surface = "red"
        # Relax the crease threshold only on the rolled front lip and
        # shoulder. The junction of the pan and back stays a hard crease.
        if i in (1, 2, 3, len(left) - 5, len(left) - 4, len(left) - 3):
            rolled.update(range(len(verts), len(verts) + 4))
        face((left[i - 1], right[i - 1], right[i], left[i]), surface)
    face(left, backing)
    face(right[::-1], backing)


def grab(frame, path, width, thickness):
    """Bent grab on the shell. The opening is clear right through the handle."""
    a, b = [[frame(u, h, d + t * thickness) for u, h, d in path] for t in SIDES]
    # Each section is a folded channel seated inside the shoulder of the shell.
    c, e = [[frame(u, h - width, d + t * thickness) for u, h, d in path] for t in SIDES]
    for i in range(1, len(a)):
        face((a[i - 1], b[i - 1], b[i], a[i]), "satin")
        face((e[i - 1], c[i - 1], c[i], e[i]), "trim")
        face((b[i - 1], e[i - 1], e[i], b[i]), "aluminum")
        face((a[i - 1], a[i], c[i], c[i - 1]), "satin")


def rolled_face(points, finish="lining"):
    rolled.update(range(len(verts), len(verts) + len(points)))
    face(points, finish)


def bart_seat(frame, mat, *, crosswise, joined=(False, False), priority_back=False):
    """Vinyl over a thin shell. Use a separate rolled edge to catch the strip lights."""
    # Path from below the front lip, through the seat pan and lumbar pad,
    # over the shoulder. The seat pan is 446 mm above the floor at the back.
    # Each station gives height, depth, half width and the matching side
    # of the exposed shell. Keeping both parts on one edge avoids cracks.
    profile = [
        (0.393,  0.198, 0.207, 0.389,  0.196, 0.219),
        (0.413,  0.227, 0.214, 0.407,  0.222, 0.226),
        (0.455,  0.226, 0.216, 0.448,  0.221, 0.229),
        (0.469,  0.193, 0.216, 0.462,  0.193, 0.231),
        (0.446, -0.124, 0.216, 0.444, -0.127, 0.231),
        (0.472, -0.164, 0.216, 0.468, -0.169, 0.231),
        (0.700, -0.179, 0.216, 0.699, -0.185, 0.231),
        (0.940, -0.223, 0.213, 0.947, -0.232, 0.228),
        (0.976, -0.229, 0.199, 0.982, -0.247, 0.213),
        (0.990, -0.252, 0.174, 1.003, -0.278, 0.177),
    ]

    if crosswise:
        profile.insert(-1, (0.989, -0.242, 0.182, 0.996, -0.260, 0.196))

    def at(u, h, d):
        # Wall seats sit below the window reveal. Their shorter, more upright
        # backs leave room for the body to taper over the sill.
        if not crosswise:
            lift = max(0.0, h - 0.47)
            h -= lift * 0.077
            d += 0.286 - 0.020 * lift
        return frame(u, h, d)

    seam = 0.239 if crosswise else 0.234
    inner, outer = [], []
    for side, shared in zip(SIDES, joined):
        # The sleeve wraps around the nose and terminates at the crest.
        # At either end it shares the edge of the carrier shell directly.
        # Only an exposed end has a cutaway shoulder. At a joint the two
        # shells meet along the entire roll. Sink a narrow 5 mm welt just
        # inside the vinyl instead of exposing the deep shell return.
        carrier, cover = [], []
        for i, (h, d, w, ch, cd, cw) in enumerate(profile):
            if shared:
                w, cw = seam - 0.0025, seam
                if 1 < i < len(profile) - 1:
                    t = 0.0015 / max(0.0015, math.hypot(ch - h, cd - d))
                    ch, cd = h + t * (ch - h), d + t * (cd - d)
            carrier.append(at(side * cw, ch, cd))
            cover.append(at(side * w, h, d))
        outer.append(carrier)
        inner.append([*carrier[:2], *cover[2:-1], carrier[-1]])
    # Give the padded vinyl a gentle lateral crown. Average the tangent
    # on either side of the roll independently of the harder edge band.
    l, r = inner
    mid = [(Vector(a) + Vector(b)) * 0.5 for a, b in zip(l, r)]
    across = (Vector(r[0]) - Vector(l[0])).normalized()
    runs = [(b - a).normalized() for a, b in pairwise(mid)]
    normals = []
    for i in range(len(mid)):
        tangent = (runs[max(0, i - 1)] + runs[min(i, len(runs) - 1)]).normalized()
        n = across.cross(tangent)
        # Both edges of the wide pan need the same shallow crown.
        # A changing lateral slope bends the strip reflection at the
        # diagonal between triangles. Retain the tighter lip and bolster.
        if i in (3, 4):
            crown = 0.08
        else:
            crown = 0.13 if i in (5, 6, 7) else 0.23
        normals.append((n - crown * across, n + crown * across))
    for i in range(1, len(profile)):
        finish = "priority" if priority_back and i >= 7 else mat
        smooth_face((l[i - 1], r[i - 1], r[i], l[i]), (*normals[i - 1], *normals[i][::-1]), finish)
        if i > 1:
            for side, a, b in zip(SIDES, inner, outer):
                skin = finish if i <= 3 else "lining"
                border = [a[i - 1], b[i - 1], b[i], a[i]]
                if i == 2:
                    border.pop(0)
                elif i == len(profile) - 1:
                    border.pop()
                face(border[::side], skin)
    for side, edge, shared in zip(SIDES, outer, joined):
        edge.extend([at(side * (seam if shared else w), h, d) for h, d, w in [
            (0.976, -0.316, 0.206), (0.938, -0.329, 0.225),
            (0.428, -0.244, 0.23), (0.383, -0.118, 0.23),
        ]])
        if not shared:
            rolled_face(edge[::-side])
    l, r = outer
    if crosswise:
        # A shallow pressed panel turns into the shoulders and the
        # underslung rail. Keep a small relief along both side edges.
        def inset(i, w, h, d):
            panel = [at(s * (seam - 0.013 if join else w), h, d) for s, join in zip(SIDES, joined)]
            return [l[i], *panel, r[i]]

        a = inset(-3, 0.210, 0.930, -0.341)
        b = inset(-2, 0.214, 0.436, -0.257)
        rolled_face((l[-5], r[-5], r[-4], l[-4]))
        rolled_face([l[-4], r[-4], *a[::-1]], mat)
        for i in (1, 3):
            rolled_face((a[i - 1], a[i], b[i], b[i - 1]))
        # Form a 5 mm depression in the back panel. The upper edge turns
        # away from the bank lamps while the lower edge catches them.
        # A shallow lateral crown follows the rounded side mouldings.
        front = Vector(frame(0, 0, 1)) - Vector(frame(0, 0, 0))
        up = Vector((0, 1, 0))
        lip, rim, press = [], [], []
        for sign, level in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
            h = 0.836 + level * 0.006
            d = -0.257 - (h - 0.436) * 0.170
            lip.append(at(sign * (0.092 - level * 0.002), h, d + 0.005))
            rim.append(-front + up * (-0.170 + level * 0.088) + across * (0.145 * sign))
            # Keep the panel curvature continuous across the corner fans.
            slope = -0.170 + (h - 0.683) * 0.356 - level * 0.029
            press.append(-front + up * slope + across * (0.063 * sign))
        corners = (a[1], a[2], b[2], b[1])
        for i in range(4):
            smooth_face(
                (corners[i - 1], corners[i], lip[i], lip[i - 1]),
                (rim[i - 1], rim[i], press[i], press[i - 1]),
                mat,
            )
        face(lip, "fabric")
        rolled_face([*b, r[-1], l[-1]])
        rolled_face((l[-1], r[-1], r[0], l[0]))
    else:
        # The rolled shoulders meet the single folded carrier below.
        for i in range(len(profile), len(l) - 2):
            rolled_face((l[i - 1], r[i - 1], r[i], l[i]))
        return [(edge[-3], edge[-2], edge[-1], edge[0]) for edge in outer]


def bart_grab(frame):
    """Taper the feet of a rolled aluminium handle into the shell."""
    # Outside and inside arcs, across the back. The broad middle of each
    # run shares a tangent with the rounded elbows beside it.
    arc = [
        (0.199, 0.966, 0.165, 0.978),
        (0.186, 1.063, 0.157, 1.040),
        (0.153, 1.088, 0.138, 1.061),
    ]
    rings = []
    origin = Vector(frame(0, 0, 0))
    front = Vector(frame(0, 0, 1)) - origin
    for s in SIDES:
        for x, y, u, v in arc[::-s]:
            section = [
                (x, y, -0.292),
                ((x + u) / 2, (y + v) / 2, -0.273),
                (u, v, -0.292),
                ((x + u) / 2, (y + v) / 2, -0.311),
            ]
            rim = [frame(s * w, h, d) for w, h, d in section]
            upper = (Vector(frame(s * (x - u), y - v, 0)) - origin).normalized()
            rings.append((rim, (upper, front, -upper, -front)))
    for (a, na), (b, nb) in pairwise(rings):
        for i in range(len(a)):
            smooth_face((a[i - 1], a[i], b[i], b[i - 1]), (na[i - 1], na[i], nb[i], nb[i - 1]), "satin")


def transverse(x, y, z, facing, mat, *, paired=0):
    def frame(u, v, d):
        return x + facing * u, y + v, z + facing * d

    if fleet == "caltrain":
        # KISS fabric shells. The thin red piping follows the tapered headrest.
        profile = [
            (0.373, 0.203, 0.195),
            (0.411, 0.234, 0.214),
            (0.466, 0.210, 0.221),
            (0.447, -0.127, 0.223),
            (0.490, -0.172, 0.223),
            (0.699, -0.179, 0.224),
            (1.037, -0.258, 0.219),
            (1.046, -0.26, 0.218),
            (1.216, -0.285, 0.167),
            (1.246, -0.312, 0.138),
            (1.239, -0.359, 0.148),
            (1.037, -0.352, 0.222),
            (0.409, -0.257, 0.223),
            (0.372, -0.137, 0.220),
        ]
        chair(frame, profile, mat, "floor", 7)
        if abs(x) < 0.8:
            # The aisle-side handhold is set against the sloping shoulder.
            hand = math.copysign(1.0, -x * facing)
            for side in SIDES:
                for u, v, w, h in [(0.196, 1.195, 0.079, 0.019), (0.231, 1.117, 0.018, 0.143)]:
                    face([frame(hand * u + i, v + j, -0.313 + side * 0.014) for i, j in rect(w, h)][::side], "trim")
    elif fleet == "bart":
        bart_seat(frame, mat, crosswise=True, joined=(paired == -1, paired == 1))
        bart_grab(frame)
    else:
        # LRV4 shells have a rolled leading edge and a separate
        # metal grab visible above the upholstery, clear of the next row.
        profile = [
            (0.387, 0.202, 0.186),
            (0.405, 0.231, 0.206),
            (0.452, 0.233, 0.22),
            (0.47, 0.195, 0.222),
            (0.447, -0.118, 0.222),
            (0.471, -0.166, 0.222),
            (0.609, -0.179, 0.222),
            (0.757, -0.212, 0.219),
            (0.938, -0.224, 0.213),
            (0.995, -0.25, 0.18),
            (1.003, -0.31, 0.174),
            (0.92, -0.33, 0.219),
            (0.437, -0.247, 0.221),
            (0.389, -0.129, 0.22),
        ]
        chair(frame, profile, mat, "lining")
        grab(
            frame,
            [(-0.179, 0.991, -0.278), (-0.149, 1.063, -0.291), (0.149, 1.063, -0.291), (0.179, 0.991, -0.278)],
            0.026,
            0.015,
        )


def cantilever(s, x, y, z):
    """The shell cradle tapers back to the lower wall beneath each pair."""
    if fleet == "bart":
        # A wall bracket with a clear void underneath, as seen from the
        # platform. The transverse pan rests on a powder-coated channel.
        tip, root = abs(x) - 0.39, hw - 0.078
        box(s * (tip + root) * 0.5, y + 0.361, z, root - tip, 0.066, 0.212,
            "lining", buried=2 if s > 0 else 0)
        rod((s * (tip + 0.145), y + 0.342, z), (s * root, y + 0.075, z), 0.039, "satin", 4)
        return
    profile = [(abs(x) - 0.39, 0.302), (hw - 0.084, 0.036), (hw - 0.084, 0.397), (abs(x) - 0.39, 0.397)]
    a, b = [[(s * u, y + v, z + t * 0.117) for u, v in profile][::s] for t in SIDES]
    face(a[::-1], "trim")
    # The KISS cradle terminates behind the inner wall lining.
    bridge(a, b, "trim", buried=2 if fleet == "caltrain" else None)
    face(b, "trim")


def seats(s, lo, hi, y):
    length = hi - lo
    if length < 1.1:
        return
    if fleet == "bart" and length > 5 and (s > 0) == (hi > 0):
        # Leave one pair out at the rear of the center vestibule for
        # the first mobility bay. On the other side of the doorway the
        # facing seats get 300 mm more pitch to clear opposing knees.
        for i in range(5 if s > 0 else 4):
            mat = "priority" if (i < 2 if s > 0 else i == 3) else "seat"
            z = (lo + hi) / 2 + (i - 2) * 0.926
            facing = 1
            if s > 0 and i > 0:
                z += 0.300
                facing = -1
            cantilever(s, hw - 0.578, y, z)
            for j in SIDES:
                x = s * (hw - 0.578) + j * 0.239
                transverse(x, y, z, facing, mat, paired=-j * facing)
        return
    if fleet == "caltrain":
        n = int(length / 0.962)
        for i in range(n):
            z = lo + length * (i + 0.5) / n
            facing = 1 if z < 0 else -1
            x = s * (hw - 0.618)
            cantilever(s, x, y, z)
            for j in SIDES:
                cx = x + j * 0.241
                transverse(cx, y, z, facing, "fabric")
        return

    # Longitudinal banks use the same shell datum as the seated motion.
    # Leave the bellows and rotating floor clear through the articulation.
    if fleet == "muni" and lo < 0 < hi:
        facing = s
        x = s * (hw - 0.558)
        cantilever(s, x, y, s * 0.987)
        for j in SIDES:
            transverse(x + j * 0.228, y, s * 0.987, facing, "seat")
        return
    x0 = hw - (0.161 if fleet == "bart" else 0.154)
    n = int((length - 0.273) / 0.472)
    if fleet == "bart":
        if length > 5 and hi < 0:
            # Opposite the missing transverse pair, stop the seat carrier
            # and its underslung rail short of the second mobility bay.
            hi -= 3 * 0.468
            n -= 3
        # The longitudinal plinth turns in to the side wall above floor
        # level, leaving the kick space and the floor underneath visible.
        plinth = [(x0 - 0.326, 0.326), (x0 - 0.182, 0.312),
                  (hw - 0.078, 0.141), (hw - 0.078, 0.390), (x0 - 0.326, 0.390)]
        a, b = [[(s * x, y + h, z) for x, h in plinth][::s] for z in (lo + 0.151, hi - 0.151)]
        face(a[::-1], "lining")
        face(b, "lining")
        bridge(a, b, "lining", buried=3 if s > 0 else 2)
    else:
        box(s * (x0 - 0.146), y + 0.281, (lo + hi) / 2, 0.368, 0.213, length - 0.282, "trim", 0.034)
        box(s * (x0 - 0.057), y + 0.182, (lo + hi) / 2, 0.238, 0.376, length - 0.335, "floor")
    box(s * (x0 - 0.488), y + 0.385, (lo + hi) / 2, 0.035, 0.033, n * 0.468 - 0.016, "satin")
    profile = [
        (0.399, 0.471, 0.201),
        (0.418, 0.518, 0.219),
        (0.454, 0.522, 0.224),
        (0.472, 0.487, 0.224),
        (0.432, 0.177, 0.224),
        (0.463, 0.106, 0.224),
        (0.666, 0.065, 0.224),
        (0.843, 0.043, 0.222),
        (0.933, 0.029, 0.214),
        (0.966, -0.003, 0.188),
        (0.948, -0.029, 0.207),
        (0.419, 0.044, 0.224),
        (0.37, 0.163, 0.224),
    ]
    carriers = []
    for i in range(n):
        if fleet == "bart":
            mat = "priority" if i < 2 and s > 0 else "seat"
        else:
            mat = "seat" if i < 2 and s > 0 else "shell"
        z = (lo + hi) / 2 + (i + 0.5 - n / 2) * 0.468

        def frame(u, v, d, z=z):
            return s * (x0 - d), y + v, z + s * u

        if fleet == "bart":
            joined = tuple(0 <= i + s * side < n for side in SIDES)
            # A lime back inset marks the bench below the center doorway
            # priority placard. The blue pan runs through to the end.
            priority_back = length > 5 and lo > 0 and i == 0
            carriers.append(bart_seat(frame, mat, crosswise=False, joined=joined, priority_back=priority_back))
        else:
            chair(frame, profile, mat, "lining")
    if carriers:
        bank = carriers[::s]
        left, right = bank[0][0], bank[-1][1]
        for a, b in pairwise(zip(left, right)):
            rolled_face((*a, *b[::-1]))


def priority_placard(f, y):
    """The center-door pillar carries the priority label beside clear glass."""
    patch(f, 0, y + 1.114, 0.002, 0.268, 0.156, "blue", 0.011)
    patch(f, 0, y + 1.114, 0.004, 0.252, 0.140, "cabin_priority")
    patch(f, 0, y + 1.551, 0.002, 0.128, 0.640, "cabin_safety")


def passenger_display(s, y):
    # Install the rigid monitor after shaping the body. The shell bends
    # at the window sill and shoulder would otherwise cut through the
    # thin layers of the screen and bury the printed priority labels.
    first = len(verts)
    pos = -s * (7.202 - 1.405)
    f = flank(-s, pos, -hw + 0.2)

    def surround(v, d, width, height, radius):
        return [f(u, y + v + t, d) for u, t in rect(width, height, radius)]

    # The rounded service cover stands proud of the window mullion.
    # A narrow step around the black bezel separates it from the casing.
    back = surround(1.684, -0.088, 1.197, 0.877, 0.054)
    rim = surround(1.684, -0.026, 1.197, 0.877, 0.054)
    cover = surround(1.684, -0.0015, 1.154, 0.833, 0.044)
    face(back[::-1], "lining")
    bridge(back, rim, "lining")
    bridge(rim, cover, "lining")
    face(cover, "lining")
    frame = surround(1.684, -0.0015, 1.076, 0.648, 0.045)
    bezel = surround(1.684, 0.004, 1.060, 0.632, 0.037)
    bridge(frame, bezel, "rubber")
    face(bezel, "black")
    patch(f, 0, y + 1.684, 0.007, 0.965, 0.543, "passenger_display")
    for t in SIDES:
        # Stainless quarter-turn catches on the service panel.
        u = t * 0.447
        patch(f, u, y + 2.062, 0.001, 0.02, 0.02, "trim")
        patch(f, u, y + 2.062, 0.003, 0.012, 0.002, "black")
    for i in range(first, len(verts)):
        x, z, h = verts[i]
        verts[i] = (x - s * 0.052 * (h - y - 1.487), z, h)


def cabin_poster(s):
    # Mount the advert alongside the middle door above the seat shell.
    f = flank(-s, s * 1.262, -hw + 0.174)
    start = len(verts)
    cover, back = [[f(u, floor + 1.549 + v, d) for u, v in rect(0.872, 1.054, 0.034, 1)]
                   for d in (-0.007, -0.054)]
    face(cover, "lining")
    bridge(back, cover, "lining")
    face(back[::-1], "lining")
    patch(f, 0, floor + 1.582, 0, 0.648, 0.951, "satin")
    patch(f, 0, floor + 1.582, 0.002, 0.628, 0.931, "trim")
    patch(f, 0, floor + 1.582, 0.004, 0.612, 0.918, "cabin_poster")
    for i in range(start, len(verts)):
        x, z, h = verts[i]
        verts[i] = (x - s * 0.062 * (h - floor - 1.471), z, h)


def bart_cove(s, lo, hi, top, led):
    """Roll the headliner into the light trough and the window valance."""
    # Cross section from the aisle to the wall, in metres below the crown.
    # The narrow uplight is angled. Only the main diffuser points straight
    # down and contributes a lamp bank to the visibility bake.
    trim = [
        (-0.245, 0.000, "ceiling"), (-0.224, 0.004, "ceiling"),
        (-0.202, 0.024, "satin"), (-0.187, 0.033, "light"),
        (-0.175, 0.037, "lining"), (-0.142, 0.085, "trim"),
        (-0.129, 0.095, "satin"), (-0.112, 0.102, "ceiling"),
        (-0.109, 0.098, "aluminum"), (-0.105, 0.093, "gasket"),
        (-0.100, 0.097, "light"), (-0.095, 0.0995, "light"),
        (-0.095, 0.098, "lining"), (0.095, 0.098, "lining"),
        (0.095, 0.0995, "lining"), (0.100, 0.097, "light"),
        (0.105, 0.093, "light"), (0.109, 0.098, "gasket"),
        (0.111, 0.102, "aluminum"), (0.127, 0.093, "ceiling"),
        (0.131, 0.089, "trim"), (0.241, 0.087, "ceiling"),
        (0.285, 0.098, "ceiling"), (0.374, 0.144, "ceiling"),
        (0.408, 0.160, "lining"), (0.427, 0.187, "satin"),
        (0.528, 0.208, "lining"),
    ]
    for (a, h, _), (b, k, mat) in pairwise(trim):
        left = [(led + s * a, top - h, z) for z in (hi, lo)]
        right = [(led + s * b, top - k, z) for z in (lo, hi)]
        face([*left, *right][::s], mat)
    # Five blades return the air along the inner slope of the light well.
    for i in range(5):
        x, h = led + s * (-0.175 + 0.0066 * i), top - 0.039 - 0.0096 * i
        face([(x + s * u, h - d, z) for u, d, z in [
            (0, 0, hi), (0, 0, lo), (0.004, 0.006, lo), (0.004, 0.006, hi),
        ]][::s], "satin")


def drop_loop(x, height, z):
    """A flexible, double-sided belt twisted around a rail collar."""
    # Let the straight lengths meet the return tangentially, keeping
    # the original hand and head clearance at the lowest point.
    radius, drop = 0.041, 0.254
    neck, clamp = 0.006, 0.049
    center = drop - radius
    rise = center - clamp
    start = math.atan2(neck, rise) - math.asin(radius / math.hypot(neck, rise))
    arc = [(0.004, 0.014), (neck, clamp)]
    for i in range(4):
        a = start + (math.pi / 2 - start) * i / 4
        arc.append((radius * math.cos(a), center + radius * math.sin(a)))
    path = [(-u, d) for u, d in arc] + [(0, drop)] + arc[::-1]
    pairs = []
    twist = 0.54 - 0.33 * math.exp(-z * z / 8) + 0.078 * math.sin(z * 4.7 + x * 3.85)
    for u, d in path:
        yaw = math.copysign(twist + d * 0.15, x * z)
        a, b = math.cos(yaw), math.sin(yaw)
        pairs.append([(x + u * a - t * 0.012 * b, height - d, z + u * b + t * 0.012 * a) for t in SIDES])
    # A slight transverse roll keeps a soft edge on the 24 mm webbing.
    centers = [Vector(a).lerp(Vector(b), 0.5) for a, b in pairs]
    runs = [(b - a).normalized() for a, b in pairwise(centers)]
    normals = []
    for i, (a, b) in enumerate(pairs):
        tangent = runs[max(i - 1, 0)] + runs[min(i, len(runs) - 1)]
        across = (Vector(b) - Vector(a)).normalized()
        n = across.cross(tangent).normalized()
        normals.append((n - 0.13 * across, n + 0.13 * across))
    for i, (a, b) in enumerate(pairwise(pairs)):
        smooth_face([*a, *b[::-1]], (*normals[i], *normals[i + 1][::-1]), "rubber")
    rod((x, height, z - 0.019), (x, height, z + 0.019), 0.027, "trim", 6)
    face([*pairs[1], *pairs[-2][::-1]], "rubber")


def cabin_camera(z, top):
    """Flush ceiling camera with a hemispherical, dark lens."""
    last = None
    for radius, drop, mat in [(0.068, 0, "lining"), (0.068, 0.021, "lining"),
                              (0.048, 0.040, "lining"), (0.035, 0.040, "trim"),
                              (0.019, 0.063, "black")]:
        rim = [(radius * math.cos(i * math.pi / 4), top - drop, z + radius * math.sin(i * math.pi / 4)) for i in range(8)]
        if last:
            bridge(last, rim, mat)
        last = rim
    face(last, "black")


def saloon(s, lo, hi, y, height, stops):
    cal = fleet == "caltrain"

    def cut(z):
        return 0.374 if single_entry(z) else 0.714

    spans = list(zip([lo] + [z + cut(z) for z in stops], [z - cut(z) for z in stops] + [hi]))
    for a, b in spans:
        window_bay(s, a, b, y, height)
        # The lower starboard landing runs from the forward door to the
        # foot of the stair. Two transverse pairs here blocked the flight.
        if cal and y == floor and s > 0 and a > stops[-1]:
            continue
        if fleet != "bart":
            seats(s, max(a, -7.52) if cal else a, min(b, 7.52) if cal else b, y)
    for z in stops:
        door(s, z)
        cap = y + 2.056
        box(
            s * (hw - 0.046),
            (cap + y + height) / 2,
            z,
            0.092,
            y + height - cap,
            2 * cut(z),
            "satin" if fleet == "bart" else "enamel",
        )
        if height > 2.248 and (fleet == "bart" or abs(z) < 3):
            sign(flank(s, z, hw), 0, cap + 0.112, 0.006, 1.098, 0.162)
        box(
            s * (hw - 0.167),
            y + 2.091,
            z,
            0.219,
            0.153,
            2 * cut(z) - 0.046,
            "lining",
            0.018,
        )
        for t in SIDES:
            # Poles curve in toward the overhead rails above head height.
            x = (hw - 0.673) * s
            joint = x * 0.824
            bend = y + 1.788
            if cal and s > 0 and z < 0 and t < 0:
                # Leave a shoulder-width approach between this stanchion
                # and the newel at the foot of the rear staircase.
                x = 1.10
                bend = y + 1.84
            p = z + t * (cut(z) + 0.119)
            mat = "grip" if fleet == "muni" else "stainless"
            if fleet == "muni" and t == s:
                # Fare reader and a green confirmation lamp at each entrance.
                box(x, y + 1.156, p, 0.162, 0.252, 0.116, "rubber", 0.024)
                reader = flank(-s, p, -abs(x) + 0.084)
                patch(reader, 0, y + 1.219, 0.002, 0.086, 0.066, "cyan")
                patch(reader, 0, y + 1.113, 0.002, 0.081, 0.081, "trim", 0.039)
                patch(reader, 0, y + 1.113, 0.004, 0.057, 0.057, "priority", 0.027)
            if fleet == "bart":
                handrail([(x, y, p), (x, bend - 0.038, p), (x - s * 0.018, bend + 0.013, p),
                          (joint, y + 1.91, p)], (0, 0, 1), 0.022)
                rod((x, y, p), (x, y + 0.048, p), 0.042, "satin", 6, far=True)
            else:
                rod((x, y, p), (x, bend, p), 0.022, mat)
                rod((x, bend, p), (joint, y + 1.91, p), 0.022, mat)
                for top in (y, bend - 0.027):
                    rod((x, top, p), (x, top + 0.05, p), 0.042, "trim", 5, far=True)
            rod((joint, y + 1.914, p - 0.037), (joint, y + 1.914, p + 0.037), 0.034, "satin", 5)
            # A return links the stanchion to the end of the seating bay.
            rod((x, y + 0.626, p), (s * (hw - 0.086), y + 0.626, p), 0.026, "grip" if fleet == "muni" else "stainless")
    # Emergency information panel with a first aid pictogram.
    if not cal:
        a, b = max(spans, key=lambda span: span[1] - span[0])
        f = flank(-s, (a + b) / 2, -hw + 0.092)
        patch(f, 0, y + 2.055, 0.002, 0.417, 0.224, "trim", 0.022)
        patch(f, 0, y + 2.055, 0.006, 0.403, 0.211, "panel")
        patch(f, -0.119, y + 2.055, 0.009, 0.118, 0.194, "red")
        for i in range(5):
            patch(
                f,
                0.071,
                y + 1.982 + i * 0.035,
                0.009,
                0.203 if i else 0.097,
                0.011,
                "trim",
            )
        patch(f, -0.119, y + 2.055, 0.011, 0.091, 0.023, "panel")
        patch(f, -0.119, y + 2.055, 0.012, 0.022, 0.106, "panel")

    # Diffusers, luggage rails, ceiling joints and drop handles.
    z = (lo + hi) / 2
    l = hi - lo
    if cal and y == floor:
        # End the light bars and grab rails clear of both stairwells.
        lo, hi, l, z = -7.30, 7.30, 14.60, 0
    x = s * (hw - 0.673) * 0.824
    if stops:
        rod((x, y + 1.914, lo), (x, y + 1.914, hi), 0.021, "stainless")
    led = x * 1.282
    if fleet == "bart":
        bart_cove(s, lo, hi, y + height, led)
        cabin_camera(s * 3.52, y + height)
        for a, b in spans:
            count = 5 if b - a > 5 else 1
            for j in range(count):
                p = a + (b - a) * (j + 0.5) / count
                if abs((p - lo) * 8 / l % 1 - 0.5) < 0.036:
                    p += 0.14
                # Park the last loop beside the screen to keep the upper
                # route text clear at normal viewing height.
                if abs(p + s * (7.202 - 1.405)) < 0.36:
                    p = -s * 6.284
                drop_loop(x, y + 1.914, p)
    else:
        box(led, y + height - 0.046, z, 0.261, 0.088, l, "lining", 0.039)
        box(s * (hw - 0.19), y + height - 0.065, z, 0.266, 0.127, l, "ceiling", 0.049)
    # Two narrow slot returns in the ceiling plenum. In the KISS lower
    # saloon the underside of the interdeck slab sits 84 mm below the cap.
    recess = 0.084 if cal and y == floor else 0.0

    def ceiling(u, v, d):
        return u, y + height - d, z + v

    if fleet != "bart":
        for i in range(3):
            patch(ceiling, x * 0.776 + s * i * 0.023, 0, recess + 0.004, 0.011, l - 0.08, "trim")
        for offset in SIDES:
            patch(ceiling, led + offset * 0.094, 0, 0.096, 0.012, l - 0.029, "satin")

    # Kick moulding and a protected cable duct at the floor edge.
    def floor_panel(u, v, d):
        return u, y + d, z - v

    patch(floor_panel, x * 0.671, 0, 0.001, 0.005, l - 0.179, "rubber")
    for i in range(8):
        p = lo + l * (i + 0.5) / 8

        # Flush-mounted diffuser and centreline seam under the ceiling.
        def below(u, v, d, p=p):
            return u, y + height - d, p + v

        if fleet == "bart":
            patch(below, led, 0, 0.0995, 0.190, l / 8 - 0.017, "light")
            patch(below, x * 0.5, 0, 0.003, abs(x), 0.008, "satin")
        else:
            patch(below, led, 0, 0.0995, 0.172, l / 8 - 0.055, "light")
            patch(below, x * 0.5, 0, recess + 0.007, abs(x), 0.012, "trim")
        if stops:
            rod((x, y + 1.915, p), (x, y + height, p), 0.016, "satin", 5)
            rod((x, y + height - 0.029, p), (x, y + height, p), 0.047, "trim", 5, near=True)
    if fleet == "muni":
        # Pale drop loops hang across the rail, clear of the bellows,
        # ceiling hangers and door posts. Offset their two lower corners
        # along the car so they also present a grip from the platform.
        for i in range(16):
            p = lo + l * (i + 0.5) / 16
            p = math.copysign(max(0.76, abs(p)), p)
            if any(abs(p - a) < 0.6 for a in stops):
                continue
            a, b = [(x + t * 0.065, y + 1.687, p + t * 0.036) for t in SIDES]
            for tip in (a, b):
                rod((x, y + 1.898, p), tip, 0.013, "lining", 4)
            rod(a, b, 0.018, "lining", 4)
            rod((x, y + 1.867, p), (x, y + 1.906, p), 0.019, "rubber", 3)
    if cal and y > floor:
        # Keep the low edge of the rack over the seats. Extending it
        # over the landings left just 1.745 m headroom by the hatches.
        box(s * 1.016, y + 1.785, 0, 0.045, 0.079, 14.6, "stainless")
        box(s * 1.371, y + 1.785, 0, 0.045, 0.079, 14.6, "trim")
        # Fold each cross-rib below the retaining rail. Both flanks
        # catch the strip lamps when viewed along the aisle.
        for i in range(44):
            p = -7.30 + 14.60 * (i + 0.5) / 44
            edges = [
                [(s * 1.19 + u, y + h, p + v) for u in (-0.167, 0.167)]
                for v, h in ((-0.068, 1.774), (0, 1.735), (0.068, 1.774))
            ]
            for a, b in pairwise(edges):
                face([*a, *reversed(b)], "satin")
    return spans


def articulation():
    """S200 accordion between the two halves, viewed through the aisle."""
    for i in range(-4, 5):
        z = i * 0.104
        for s in SIDES:
            box(s * 1.11, floor + 1.013, z, 0.205, 2.028, 0.056, "rubber", 0.059)
            patch(flank(-s, z, -1.0075), 0, floor + 1.045, 0.002, 0.011, 1.896, "trim")
        box(0, floor + 2.031, z, 2.104, 0.094, 0.056, "gasket")
    for p in SIDES:
        z = p * 0.499
        for s in SIDES:
            box(s * 1.079, floor + 1.042, z, 0.179, 2.084, 0.115, "lining", 0.053)
            rod((s * 0.982, floor + 0.266, z), (s * 0.982, floor + 1.811, z), 0.026, "stainless")
        box(0, floor + 2.022, z, 2.106, 0.117, 0.093, "lining", 0.031)
        patch(lambda u, v, d, p=p: (u, floor + d, p * 0.512 - v), 0, 0, 0.005, 1.983, 0.035, "satin")
    patch(lambda u, v, d: (u, floor + d, -v), 0, 0, 0.003, 2.027, 1.017, "rubber")


def bulkhead(s, z):
    """Information rail, priority placards and striker plates on the end wall."""

    def end(u, v, d):
        return -s * u, floor + v, z - s * d

    for j in SIDES:
        u = j * (0.876 if fleet == "bart" else 0.823)
        if fleet == "bart":
            patch(end, j * 0.928, 1.554, 0.022, 0.888, 1.424, "priority", 0.048)
            patch(end, u, 1.482, 0.045, 0.536, 0.780, "satin")
        else:
            patch(end, u, 1.557, 0.045, 0.616, 0.976, "satin")
            patch(end, u, 1.557, 0.049, 0.579, 0.938, "lining")
        if fleet == "bart":
            patch(end, u, 1.482, 0.053, 0.492, 0.738, "cabin_poster")
            patch(end, u, 1.040, 0.053, 0.496, 0.004, "satin")
        elif j > 0:
            patch(end, u, 1.586, 0.053, 0.459, 0.731, "panel")
            patch(end, u, 1.857, 0.056, 0.46, 0.153, "shell")
            for row in range(6):
                patch(end, u, 1.724 - row * 0.042, 0.059, 0.387 if row % 3 else 0.281, 0.011, "trim")
            patch(end, u, 1.326, 0.059, 0.399, 0.06, "blue")
        else:
            # A dark priority-seating pictogram and a broad blue band.
            patch(end, u, 1.586, 0.053, 0.459, 0.731, "panel")
            patch(end, u, 1.81, 0.057, 0.46, 0.232, "blue")
            for t in SIDES:
                a = u + t * 0.105
                patch(end, a, 1.574, 0.059, 0.093, 0.093, "trim", 0.046)
                patch(end, a, 1.425, 0.059, 0.068, 0.17, "trim")
                patch(end, a + 0.032, 1.339, 0.059, 0.132, 0.044, "trim")
        rod(end(j * 0.443, 0.962, 0.079), end(j * 0.443, 1.883, 0.079), 0.025, "stainless")
        for h in (0.97, 1.874):
            rod(end(j * 0.443, h, 0.017), end(j * 0.443, h, 0.079), 0.033, "satin", 5)
    if fleet == "bart":
        patch(end, 0, 2.164, 0.024, 1.041, 0.204, "priority")
        patch(end, 0, 2.156, 0.029, 0.716, 0.154, "rubber", 0.016)
        painted(end, "BART", 0, 2.156, 0.032, 0.014, "display")
    else:
        patch(end, 0, 2.136, 0.065, 0.545, 0.082, "rubber")
        patch(end, 0, 2.136, 0.067, 0.426, 0.024, "display")


def kiss_landing(s, z):
    """Passenger monitor above the double-deck stair landing."""

    def end(x, h, d):
        return -s * x, 2.7 + h, z - s * d

    # Flush housing leaves a shoulder-width turn on the shorter cab landing.
    box(*end(0, 1.567, 0.0395), 1.112, 0.621, 0.066, "trim", 0.039)
    patch(end, 0, 1.567, 0.077, 1.038, 0.561, "black")
    patch(end, 0, 1.784, 0.080, 0.99, 0.088, "blue")
    patch(end, 0.263, 1.527, 0.080, 0.427, 0.366, "panel")
    patch(end, 0.263, 1.574, 0.083, 0.391, 0.053, "shell")
    for i in range(4):
        patch(end, -0.237, 1.652 - 0.079 * i, 0.082, 0.319 if i % 2 else 0.418, 0.023, "satin")
    for t in SIDES:
        patch(end, t * 0.849, 0.861, 0.046, 0.018, 1.698, "trim")
        patch(end, t * 0.701, 1.477, 0.052, 0.182, 0.189, "gasket")
        patch(end, t * 0.701, 1.477, 0.055, 0.119, 0.062, "priority")
    patch(end, 0, 0.211, 0.049, 1.647, 0.269, "satin")
    for i in range(6):
        patch(end, 0, 0.123 + 0.034 * i, 0.052, 1.495, 0.016, "trim")


def tripod(z):
    # A turned foot and crown receive three continuous bent tubes. A strip
    # of each upright remains accessible to the standing passenger's hand.
    def stem(path):
        direction = -1 if path[0][0] < path[-1][0] else 1
        last = None
        for h, radius, mat in path:
            ring = [(radius * math.cos(i * math.pi / 4), floor + h, z + radius * math.sin(i * math.pi / 4))
                    for i in range(8)][::direction]
            if last:
                bridge(last, ring, mat)
            last = ring
        face(last, "stainless")

    stem([(0, 0.091, None), (0.042, 0.091, "satin"), (0.120, 0.032, "aluminum"),
          (0.656, 0.032, "stainless")])
    stem([(2.358, 0.087, None), (2.285, 0.065, "lining"), (2.212, 0.032, "lining"),
          (1.870, 0.032, "stainless")])
    for i in range(3):
        a = i * math.tau / 3
        c, t = math.cos(a), math.sin(a)
        path = [(0.0, 0.638), (0.138, 0.762), (0.157, 0.806),
                (0.157, 1.714), (0.138, 1.758), (0.0, 1.891)]
        handrail([(c * r, floor + h, z + t * r) for r, h in path], (t, 0, -c), 0.019)
        x, p = 0.157 * c, z + 0.157 * t
        rod((x, floor + 1.369, p), (x, floor + 1.558, p), 0.021, "grip")


def raised_entries():
    yield -9.19, 1.64
    yield 7.14, 1.64
    if not coach:
        yield 8.94, 0.788


def mezzanine(s):
    """Fixed glazed high-level doors and cab access on the B/C cars."""
    for z, span in raised_entries():
        crew = span < 1.0
        f = flank(s, z, hw)
        count = 1 if crew else 2
        w = span / count
        for i in range(count):
            u = (i + 0.5 - count / 2) * w
            v, dw, dh = (2.77, 0.589, 0.743) if crew else (2.712, 0.535, 1.012)

            def rim(x, y, a, b, d, f=f):
                return [f(x + du, y + dv, d) for du, dv in rect(a, b)]

            for side, d, mat in ((1, 0, "enamel"), (-1, -0.088, "lining")):
                outer = rim(u, 2.787, w, 1.218, d)
                inner = rim(u, v, dw, dh, d)
                bridge(outer[::side], inner[::side], mat)
            glazing(f, u, v, dw, dh, "enamel", 0.088)
        y0, y1 = (1.488, 3.487) if crew else (1.236, 3.351)
        for t in SIDES:
            patch(f, t * span / 2, (y0 + y1) / 2, 0.004, 0.014, y1 - y0, "trim")
        patch(f, 0, y1, 0.006, span, 0.017, "trim")
        patch(f, 0, y0, 0.006, span, 0.047, "stainless")
        patch(f, 0, y0 - 0.032, 0.005, span, 0.02, "trim")
        if crew:
            patch(f, 0.31, 2.248, 0.009, 0.055, 0.174, "stainless", 0.019)
        else:
            patch(f, 0, (y0 + y1) / 2, 0.006, 0.026, y1 - y0, "gasket")
            for t in SIDES:
                for height in (1.53, 3.12):
                    patch(f, t * 0.783, height, 0.009, 0.022, 0.064, "trim")


def crease_bart_panels(level):
    """Bend the lower wall at the sill. Keep each pane optically flat.

    Carry the same break through the liner, stiles and plug-door seams so
    their highlights follow the bodyside without cutting through the glass.
    """
    for i, ids in enumerate(faces.copy()):
        if not all(abs(verts[j][0]) > hw - 0.144 for j in ids):
            continue
        ys = [verts[j][2] for j in ids]
        if not min(ys) < level < max(ys):
            continue
        low, high = [], []
        for a, b in pairwise(ids[-1:] + ids):
            x, z, y = verts[a]
            u, v, w = verts[b]
            if (y - level) * (w - level) < 0:
                t = (level - y) / (w - y)
                low.append(len(verts))
                high.append(len(verts))
                verts.append((x + t * (u - x), z + t * (v - z), level))
            if w <= level:
                low.append(b)
            if w >= level:
                high.append(b)
        faces[i] = low
        faces.append(high)
        slots.append(slots[i])


def bart_floor(lo, hi, stops):
    """Sample the floor under the seat rails, along the aisle and through the doors."""
    # A single quad only probes the corners behind the wall linings. At
    # every boarding area, stop either side of the shoe channel and again
    # at the centre so the light reaches all the way across the threshold.
    rows = [lo]
    for i, p in enumerate(stops):
        if i:
            rows.append(0.5 * (stops[i - 1] + p))
        rows.extend((p - 0.973, p, p + 0.973))
    # Resolve the unobstructed floor in the pair of mobility spaces
    # and the contact shadow on each side of the facing seat group.
    rows.extend((-2.745, -2.255, -1.550, 1.749, 2.362, 2.975, 5.753, hi))
    rows.sort()
    edge = hw - 0.069
    columns = [-edge, -1.19, -0.865, -0.511, 0.0, 0.511, 0.865, 1.19, edge]
    for z0, z1 in pairwise(rows):
        for x0, x1 in pairwise(columns):
            face([(x0, floor, z0), (x0, floor, z1), (x1, floor, z1), (x1, floor, z0)], "floor")


def aisle_post(z):
    """Dedicated boarding stanchion, aligned with the walk and grip model."""
    x = -0.250
    rod((x, floor, z), (x, floor + 2.357, z), 0.022, "stainless", 8)
    rod((x, floor, z), (x, floor + 0.057, z), 0.061, "satin", 6, far=True)
    rod((x, floor + 2.317, z), (x, floor + 2.357, z), 0.053, "satin", 6, near=True)


def door_pull(s, t):
    """Recessed vertical pulls flank the middle doorway's notices."""
    p = t * (0.723 if s != t else 0.761)
    handrail([(s * x, floor + h, p) for x, h in [
        (1.502, 0.938), (1.378, 1.019), (1.338, 1.716), (1.464, 1.823),
    ]], (0, 0, 1), 0.016, 4)


def assemble():
    cal, muni = fleet == "caltrain", fleet == "muni"
    cab_length = 3.842 if cal else 2.103 if muni else 1.369
    lo = -half + (cab_length if muni else 0.373)
    hi = half - (0.373 if coach else cab_length)
    l, z = hi - lo, (lo + hi) / 2
    height = 2.116 if cal else 2.289 if muni else 2.357
    stops = [-6.16, 4.11] if cal else [-8.72, -2.256, 2.256, 8.72] if muni else [-7.202, 0, 7.202]
    levels = [(floor, height, stops)]
    if cal:
        levels.append((2.70, 2.016, []))
    banks = []
    for y, h, doors in levels:
        if y == floor:
            # Replace the top edge of the chamfered section with the
            # continuous, sampled floor sheet on the D/E cars.
            deck = fleet == "bart"
            box(0, y - 0.061, z, width - 0.04, 0.122, l, "floor", 0.049, buried=2 if deck else None)
            if deck:
                bart_floor(lo, hi, doors)
        if not cal or y > floor:
            box(0, y + h + 0.037, z, width - 0.163, 0.074, l, "ceiling")
        for s in SIDES:
            spans = saloon(s, lo, hi, y, h, doors)
            if fleet == "bart":
                banks.extend((s, a, b, y) for a, b in spans)
    top = sum(levels[-1][:2])
    if fleet == "bart":
        # Form the D/E tumblehome before fitting the cabs. A continuous
        # displacement keeps the gaskets, glazing and door animation aligned.
        sill = 1.728
        crease_bart_panels(sill)
        for i, (x, m, y) in enumerate(verts):
            depth = 0.101 * (y - sill) / (top - sill) if y > sill else 0.024 * (sill - y)
            weight = min(1.0, max(0, (abs(x) - 1.17) / 0.274))
            verts[i] = (x - math.copysign(weight * depth, x), m, y)
        # Mount the rigid seats after forming the flank. Bending the
        # shells with the wall distorts the lumbar profile and the seam.
        for bank in banks:
            seats(*bank)
        for s in SIDES:
            passenger_display(s, floor)
            cabin_poster(s)
            for t in SIDES:
                door_pull(s, t)
        aisle_post(1.000)
        for p in (-6.6, 6.6):
            tripod(p)
        eave = [
            (0.101, top),
            (0.116, 3.529),
            (0.138, 3.644),
            (0.197, 3.717),
            (0.286, 3.752),
            (0.479, 3.797),
            (0.685, 3.831),
            (0.925, roof),
        ]
    elif muni:
        eave = [
            (0, top),
            (0.003, 3.311),
            (0.024, 3.401),
            (0.083, 3.49),
            (0.174, 3.558),
            (0.278, roof),
        ]
    else:
        eave = [(0, top), (0.011, 4.761), (0.052, 4.805), (0.109, roof)]
    # The ceiling spans between the inner eaves. Keep the underside open
    # here to avoid a coincident dark skin under the diffuser strips.
    edges = [(t * (hw - u), y) for t in (1, -1) for u, y in (eave if t > 0 else eave[::-1])]
    front, back = [[(x, y, p) for x, y in edges] for p in (hi, lo)]
    for i in range(1, len(edges)):
        face(
            [back[i - 1], back[i], front[i], front[i - 1]],
            "red" if cal else "enamel" if muni else "aluminum",
        )
    face(front, "trim")
    face(back[::-1], "trim")
    # Keep the longitudinal spine between the wheel faces. On the KISS,
    # the low floor frame would otherwise hide the whole suspension.
    box(0, floor - 0.237, z, gauge - 0.216, 0.254, l, "bogie", 0.076)
    for s in SIDES:
        cab_end = muni or (s > 0 and not coach)
        p = hi if s > 0 else lo
        if cab_end:
            if cal:
                caltrain_cab(s, p)
            elif muni:
                muni_cab(s, p)
            else:
                bart_cab(s, p)
        elif cal:
            kiss_gangway(s, p)
        else:
            bart_partition(s, p, cab=False)
        if cab_end:
            coupler(s)
        else:
            box(0, 0.653, s * (half - 0.396), 0.242, 0.177, 0.792, "bogie")
        if not cal:
            bulkhead(s, p)
        elif cab_end:
            kiss_landing(s, p)
        span = 5.617 if muni else 6.68 if cal else 6.124
        for t in SIDES:
            box(
                t * (hw - 0.061),
                floor - 0.15,
                s * (span / 2),
                0.075,
                0.231,
                span,
                "aluminum",
                0.032,
            )
            view = flank(t, s * (span / 2), hw - 0.023)
            for i in range(1, 5):
                u = span * (i / 5 - 0.5)
                patch(view, u, floor - 0.15, 0.001, 0.011, 0.202, "rubber")
                patch(view, u + 0.112, floor - 0.111, 0.002, 0.072, 0.019, "trim")
        if not cal:
            for j in range(3):
                box(
                    0,
                    floor - 0.454,
                    s * (1.201 + j * 1.828),
                    width - 0.542,
                    0.445,
                    1.721,
                    "bogie",
                    0.081,
                )
        else:
            box(0, 0.334, s * span / 2, width - 0.198, 0.203, span, "bogie", 0.03)
    if cal:
        interdeck()
        for s in SIDES:
            mezzanine(s)
    if muni:
        articulation()
        truck(0, gauge, 0.303, 1.72)
        for j in range(-4, 5):
            for s in SIDES:
                box(
                    s * (hw - 0.011),
                    floor + 1.08,
                    j * 0.105,
                    0.132,
                    2.464,
                    0.065,
                    "rubber",
                )
            box(0, roof - 0.073, j * 0.105, width - 0.123, 0.18, 0.065, "rubber")
    for s in SIDES:
        # Keep the front wheel crown below the raised stair treads. At
        # the old offset it broke through the floor on the lower approach.
        axle = half - ((4.81 if s == 1 and not coach else 3.26) if cal else 2.941)
        truck(
            s * axle,
            gauge,
            0.419 if cal else 0.313 if muni else 0.365,
            2.22 if cal else 1.92,
        )
        # Roof service panels and fan grilles.
        p = s * 5.383
        box(0, roof + 0.022, p, 1.861, 0.052, 3.404, "trim", 0.019)
        for j in SIDES:
            q = p + j * 0.735

            def grille(u, v, d, q=q):
                return (u, roof + d, q - v)

            patch(grille, 0, 0, 0.052, 1.188, 1.188, "gasket", 0.593)
            for k in range(-5, 6):
                patch(
                    grille,
                    0,
                    k * 0.1,
                    0.054,
                    2 * math.sqrt(0.342 - (k * 0.1) ** 2),
                    0.033,
                    "aluminum",
                )
    if muni or cal:
        pantograph(-1.73)


def body_normals(mesh):
    # Each patch owns its vertices to keep the door leaves, clear glass and
    # opaque body independent. Share the tangent plane across shallow bends
    # of the formed panels, including where the livery changes material.
    # Deep creases and the separate fields of the lamp lenses stay sharp.
    # A window and its rubber gasket meet at the same coordinates. The
    # optical surface must never inherit the return angle of that gasket.
    glass = {v for k, v in materials.items() if k.endswith("glass") or k == "windshield"}

    def corner(i, material):
        return verts[i], material if material in glass else None

    neighbors = {}
    for poly in mesh.polygons:
        for i in poly.vertices:
            neighbors.setdefault(corner(i, poly.material_index), []).append(poly.normal)
    smooth = [(0.0, 0.0, 0.0)] * len(verts)
    for poly in mesh.polygons:
        for i in poly.vertices:
            if i in surface_normals:
                smooth[i] = surface_normals[i]
                continue
            limit = 0.30 if i in rolled else 0.77
            ns = [n for n in neighbors[corner(i, poly.material_index)] if n.dot(poly.normal) > limit]
            if len(ns) > 1:
                smooth[i] = tuple(sum(ns, Vector()).normalized())
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.normals_split_custom_set_from_vertices(smooth)


def metric_uv(mesh):
    """One repeat per metre, with unit rectangles on the interior prints."""
    layer = mesh.uv_layers.new(name="SurfaceMetres", do_init=False)
    names = list(materials)
    for face in mesh.polygons:
        if names[face.material_index].startswith("cabin_"):
            # Printed cards read from inside. The exporter inverts V.
            assert len(face.vertices) == 4
            for i, uv in zip(face.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
                layer.data[i].uv = uv
            continue
        # Signed dominant-plane charts keep seams aligned along a flank
        # and point V up the wall. Blender inverts V when writing glTF.
        axis = max(range(3), key=lambda k: abs(face.normal[k]))
        u, v = ((1, 2), (0, 2), (0, 1))[axis]
        hand = math.copysign(1, face.normal[axis]) * (-1 if axis == 1 else 1)
        for i in face.loop_indices:
            p = mesh.vertices[mesh.loops[i].vertex_index].co
            layer.data[i].uv = (hand * p[u], p[v])


def verify_stairs(mesh, solid):
    # Coordinates here are Blender's (lateral, -longitudinal, vertical).
    # Probe the lower approaches, the whole flight and the cross-aisle
    # turn at the head. Retain headroom under the overhead grab rails.
    def clear(x, z, y):
        hit = solid.ray_cast((x, -z, y + 0.01), (0, 0, 1), 1.80)
        assert hit[0] is None, ("blocked stair", mesh.name, x, z, y, hit)

    for s in SIDES:
        for x in (0.545, 0.765, 0.985):
            approach = 5.36 if s > 0 else 6.16
            for i in range(21):
                clear(x, s * (approach + (7.29 - approach) * i / 20), floor)
            for n in range(10):
                clear(x, s * (7.43 + n * 0.203), floor + (n + 1) * 0.215)
        for z in (9.42, 9.575, 9.77):
            for i in range(21):
                clear(i * 0.048, s * z, 2.70)
        if coach or s < 0:
            for i in range(21):
                x = 0.053 * (i - 10)
                for y in (2.73, 3.46, 4.00, 4.58):
                    hit = solid.ray_cast((x, -s * 9.42, y), (0, -s, 0), half - 9.42)
                    assert hit[0] is None, ("blocked gangway", mesh.name, x, y, hit)


def verify_bart_vestibule(mesh, solid, opaque):
    """Reserve two 30 × 48 inch floor areas and the standing handhold."""
    # Test the complete clearance box, including any rail or seat bracket
    # crossing it between the corners. Blender's second axis is -Z.
    for s in SIDES:
        x0, x1 = sorted((s * 0.596, s * 1.358))
        box_vertices = [
            (x, z, floor + h)
            for x in (x0, x1)
            for z in (0.930, 2.1492)
            for h in (0.019, 1.520)
        ]
        box_faces = [
            (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
            (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3),
        ]
        bounds = BVHTree.FromPolygons(box_vertices, box_faces)
        assert not bounds.overlap(solid), ("obstructed mobility bay", mesh.name, s)
        assert not any(x0 < x < x1 and 0.930 < z < 2.1492 and floor + 0.019 < y < floor + 1.520
                       for x, z, y in verts), ("fitting in mobility bay", mesh.name, s)
    # Look through each end door and on through the cab windscreen or
    # to the coupling face. Require a glazed pane rather than a bare hole.
    glazing = BVHTree.FromPolygons(verts, [p for p, m in zip(faces, slots) if m == materials["glass"]])
    for s in SIDES:
        cab = s > 0 and not coach
        span = 1.369 if cab else 0.373
        for x in (-0.121, 0.0, 0.121):
            for h in (1.425, 1.635):
                start = (x, -s * (half - span - 0.210), floor + h)
                direction = (0, -s, 0)
                assert glazing.ray_cast(start, direction, 0.25)[0] is not None, ("unglazed end", mesh.name, start)
                assert solid.ray_cast(start, direction, span + 0.22)[0] is None, ("blocked end", mesh.name, start)
    # Facing priority pair and the clear opening under each hand grip.
    for x in (0.7832, 1.2612):
        for h, finish in [(0.70, "priority"), (1.03, None), (1.074, "satin")]:
            hit = solid.ray_cast((x, -1.20, floor + h), (0, -1, 0), 0.42)[2]
            assert (opaque[hit] if hit is not None else None) == materials.get(finish), (
                "back panel or handhold", mesh.name, x, h)
    # Check that the near bench has a blue pan and contrasting priority back.
    for h, finish in [(0.61, "seat"), (0.86, "priority")]:
        hit = solid.ray_cast((-0.82, -1.261, floor + h), (-1, 0, 0), 0.65)[2]
        assert hit is not None and opaque[hit] == materials[finish], ("priority panel", mesh.name, h)
    # Probe both sides of the seam just below the shoulder roll. An open
    # notch here exposes the pale carrier even when the seat centre is sound.
    for offset, finish in [(-0.012, "priority"), (0.012, "seat")]:
        start = (-0.82, -(1.495 + offset), floor + 0.935)
        hit = solid.ray_cast(start, (-1, 0, 0), 0.65)[2]
        assert hit is not None and opaque[hit] == materials[finish], ("bench shoulder", mesh.name, offset)
        start = (1.0222 + offset, -1.88, floor + 0.980)
        hit = solid.ray_cast(start, (0, 1, 0), 0.62)[2]
        assert hit is not None and opaque[hit] == materials["priority"], ("paired shoulder", mesh.name, offset)


def verify_daylight(mesh):
    """Catch accidental opaque backing beneath glass, including cab cheeks."""
    glass = {i for name, i in materials.items() if name.endswith("glass") or name == "windshield"}
    printed = {i for name, i in materials.items() if name.endswith("door_notice")
               or name == "passenger_display" or name.startswith("cabin_")}
    upholstery = {i for name, i in materials.items() if name in {"seat", "priority", "fabric"}}
    opaque = [m for m in slots if m not in glass]
    solid = BVHTree.FromPolygons(verts, [p for p, m in zip(faces, slots) if m not in glass])
    if fleet == "caltrain":
        verify_stairs(mesh, solid)
    for p in mesh.polygons:
        if p.material_index in glass:
            # Probe into the glazing rebate, stopping before interior fittings.
            hit = solid.ray_cast(p.center, -p.normal, 0.042)
            assert hit[0] is None, ("blocked pane", mesh.name, p.index, p.center, hit)
        if p.material_index in printed:
            if p.material_index == materials.get("cabin_poster") and abs(p.normal.y) > 0.99:
                assert len(p.vertices) == 4 and p.normal.y * p.center.y < 0
            else:
                assert len(p.vertices) == 4 and p.normal.x * p.center.x < 0
            # No trim lip may project through a printed surface.
            samples = [mesh.vertices[i].co.lerp(p.center, 0.02) for i in p.vertices]
            for point in [p.center, *samples]:
                hit = solid.ray_cast(point + p.normal * 0.04, -p.normal, 0.045)[2]
                assert hit is not None and opaque[hit] == p.material_index, ("blocked print", mesh.name, point)
        if fleet == "bart" and p.material_index in upholstery and p.center.z < floor + 1.05:
            # Cast toward each seat pan, back pad and embossed slot. A
            # misplaced shell face can otherwise cut through the cover
            # despite a valid manifold and nondegenerate texture charts.
            if p.area > 0.05 or p.material_index == materials["fabric"]:
                hit = solid.ray_cast(p.center + p.normal * 0.045, -p.normal, 0.050)[2]
                assert hit is not None and opaque[hit] == p.material_index, ("covered seat", mesh.name, p.center)
    if fleet == "bart":
        verify_bart_vestibule(mesh, solid, opaque)
        # The standing grip solver reaches the stainless shaft at this
        # coordinate. Check both sides across the hand-height range.
        for h in (1.30, 1.47, 1.64):
            for s in SIDES:
                origin = (-0.25 + s * 0.12, -1.0, floor + h)
                point, _, hit, _ = solid.ray_cast(origin, (-s, 0, 0), 0.16)
                assert hit is not None and opaque[hit] == materials["stainless"], ("missing grip", mesh.name)
                assert abs(point.x - (-0.25 + s * 0.022)) < 0.003, ("offset grip", mesh.name, point)
        # From the aisle, the casing must not obscure the display or
        # priority placard as the body bends inward above the windows.
        targets = [(-0.25, 1.888, "passenger_display"), (0.281, 1.903, "passenger_display")]
        targets.extend((-0.386 + i * 0.079, 1.544 + i * 0.052, "passenger_display") for i in range(6))
        for s in SIDES:
            for u, v, mat in targets:
                start = (s * 1.28, s * (7.202 - 1.405 - u), floor + v)
                hit = solid.ray_cast(start, (s, 0, 0), 0.24)[2]
                assert hit is not None and opaque[hit] == materials[mat], ("blocked display", mesh.name, start)
                # The last strap, handrail and entrance upright must also
                # leave the screen legible from the middle of the aisle.
                eye = Vector((0, s * (7.202 - 1.405), floor + 1.58))
                target = Vector((s * (hw - 0.207 - 0.052 * (v - 1.487)), start[1], floor + v))
                hit = solid.ray_cast(eye, target - eye, 1.6)[2]
                assert hit is not None and opaque[hit] == materials[mat], ("obscured route", mesh.name, target)
            for h, mat in [(1.114, "cabin_priority"), (1.187, "blue"), (1.551, "cabin_safety")]:
                start = (s * 1.28, s * 0.918, floor + h)
                hit = solid.ray_cast(start, (s, 0, 0), 0.26)[2]
                assert hit is not None and opaque[hit] == materials[mat], ("blocked label", mesh.name, start)


def export(car):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new(car)
    mesh.from_pydata(verts, [], faces)
    model = bpy.data.objects.new(car, mesh)
    bpy.context.scene.collection.objects.link(model)
    for name in materials:
        finish = name.removeprefix("door_pos_").removeprefix("door_neg_")
        rgb, metallic, roughness, *effects = PALETTE[finish]
        if fleet == "caltrain" and finish == "seat":
            roughness = 0.73  # KISS woven fabric rather than D/E vinyl
        emission = effects[0] if effects else 0
        alpha = effects[1] if len(effects) > 1 else 1
        mat = bpy.data.materials.new(name)
        mat.use_backface_culling = alpha == 1 and name != "rubber"
        if bpy.app.version < (5, 0, 0):
            mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        linear_rgb = (*linear(rgb), 1.0)
        for prop, value in (
            ("Base Color", linear_rgb),
            ("Roughness", roughness),
            ("Metallic", metallic),
            ("Emission Color", linear_rgb),
            ("Emission Strength", emission),
            ("Alpha", alpha),
        ):
            shader.inputs[prop].default_value = value
        if alpha < 1:
            mat.surface_render_method = "BLENDED"
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", slots)
    mesh.calc_loop_triangles()
    assert all(t.area > 1e-11 for t in mesh.loop_triangles), "degenerate triangle"
    mesh.update()
    verify_daylight(mesh)
    metric_uv(mesh)
    runpy.run_path(str(CABIN_LIGHT))["bake"](mesh, materials)
    body_normals(mesh)
    path = OUT / f"{car}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        export_yup=True,
        export_animations=False,
        export_texcoords=True,
        export_normals=True,
        export_cameras=False,
        export_lights=False,
        export_extras=False,
        export_attributes=False,
    )
    # Validate the exported file, including the contract used by door animation.
    data = path.read_bytes()
    magic, version, size, length, tag = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, tag) == (b"glTF", 2, len(data), b"JSON")
    doc = json.loads(data[20 : 20 + length])
    assert len(doc["nodes"]) == 1 and set(doc["nodes"][0]) == {"name", "mesh"}
    assert not doc.get("images") and not doc.get("textures")
    exported = {m["name"]: m for m in doc["materials"]}
    assert exported.keys() == materials.keys()
    assert all(f"door_{sign}_glass" in exported for sign in ("pos", "neg"))
    for name, m in exported.items():
        if name.endswith("glass") or name == "windshield":
            assert m["alphaMode"] == "BLEND"
        if name in ("display", "light", "marker", "headlamp", "cab_brow"):
            assert max(m["emissiveFactor"]) > 0
    triangles = 0
    binary = memoryview(data)[28 + length:]

    def values(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        at = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        row = struct.Struct("<" + {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[a["componentType"]] * count)
        stride = view.get("byteStride", row.size)
        return [row.unpack_from(binary, at + stride * i) for i in range(a["count"])]

    boards = dict.fromkeys(("destination", "passenger_display", "door_pos_door_notice", "door_neg_door_notice"), 0)
    boards["cab_brow"] = 0
    if fleet == "bart":
        boards.update(cabin_safety=0, cabin_priority=0, cabin_poster=0)
    lower, upper = [math.inf] * 3, [-math.inf] * 3
    for p in doc["meshes"][0]["primitives"]:
        attrs = p["attributes"]
        normals = values(attrs["NORMAL"])
        assert all(abs(math.hypot(*n) - 1) < 1e-4 for n in normals)
        finish = doc["materials"][p["material"]]["name"]
        visibility = values(attrs["TEXCOORD_1"])
        assert all(0 <= u <= 1 and 0 <= v <= 1 for u, v in visibility)
        if fleet == "bart" and finish == "floor":
            probes = {}
            for point, normal, uv1 in zip(values(attrs["POSITION"]), normals, visibility):
                if abs(point[1] - floor) < 0.0001 and normal[1] > 0.9999:
                    assert probes.setdefault(point, uv1) == uv1, ("floor light seam", car, point)
        uv = values(attrs["TEXCOORD_0"])
        indices = values(p["indices"])
        assert len(indices) % 3 == 0
        for i in range(0, len(indices), 3):
            a, b, c = indices[i:i + 3]
            if fleet == "bart" and finish.endswith("glass"):
                # The side and plug-door panes are planar. A smoothed
                # gasket here gives every window the same curved glare.
                n0, n1, n2 = (Vector(normals[q[0]]) for q in (a, b, c))
                assert min(n0.dot(n1), n0.dot(n2)) > 0.99999, ("warped glass", car, finish)
            (x, y), (u, v), (j, k) = (uv[q[0]] for q in (a, b, c))
            det = (u - x) * (k - y) - (v - y) * (j - x)
            assert math.isfinite(det) and abs(det) > 1e-13, ("degenerate UV", car, p["material"], a, b, c)
        triangles += doc["accessors"][p["indices"]]["count"] // 3
        attr = doc["accessors"][p["attributes"]["POSITION"]]
        if finish == "cab_brow":
            assert attr["min"][2] > 0 and min(n[2] for n in normals) > 0.95
            for axis, size in enumerate((0.725, 0.068)):
                assert abs(attr["max"][axis] - attr["min"][axis] - size) < 1e-5
        if finish in boards:
            assert attr["count"] % 4 == 0
            boards[finish] += attr["count"] // 4
            assert doc["accessors"][p["indices"]]["count"] == attr["count"] * 3 // 2
        lower = list(map(min, lower, attr["min"]))
        upper = list(map(max, upper, attr["max"]))
    assert triangles < 20000, (car, triangles)
    assert boards["destination"] == {"bart": 7, "bart_coach": 6, "muni": 6, "caltrain": 1, "caltrain_coach": 0}[car]
    assert boards["cab_brow"] == int(car == "bart")
    assert boards["passenger_display"] == (2 if fleet == "bart" else 0)
    if fleet == "bart":
        assert (boards["cabin_safety"], boards["cabin_priority"], boards["cabin_poster"]) == (8, 10, 6)
    assert boards["door_pos_door_notice"] == boards["door_neg_door_notice"] == (4 if fleet == "caltrain" else 6)
    assert abs(lower[1]) < 0.001
    assert abs(upper[2] - half) < 0.001 and abs(lower[2] + half) < 0.001
    print(car, triangles, lower, upper)
    return {
        "url": "/assets/trains/" + path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "triangles": triangles,
        "min": [round(x, 6) for x in lower],
        "max": [round(x, 6) for x in upper],
        "floor": floor,
        "gauge": gauge,
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "licence": "Apache-2.0",
        "copyrightOwner": "Earth Online contributors",
        "source": "Original Blender meshes and materials. Reference dimensions and visual cues only. No third-party geometry, textures or fonts.",
        "references": SOURCES,
        "interpretation": "Representative BART D/E, Muni LRV4 and Caltrain KISS B/C cars. Livery, cab shapes, seats, door spacing, fittings and small details are approximations. The BART seating layout, two mobility spaces behind the center doors and player handhold are adapted for the game.",
        "coordinates": "metres, +Y up, +Z leading cab, origin at railhead midway between coupler faces",
        "uv": "TEXCOORD_0 metre-scale surface charts and normalized cabin prints, TEXCOORD_1 ambient and ceiling lamp visibility.",
        "doorSlide": "Door leaves tagged door_pos_ and door_neg_ travel 0.68 m along local +Z and -Z respectively.",
        "generator": str(SCRIPT.relative_to(ROOT)),
        "generatorSha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "cabinLight": str(CABIN_LIGHT.relative_to(ROOT)),
        "cabinLightSha256": hashlib.sha256(CABIN_LIGHT.read_bytes()).hexdigest(),
        "blender": bpy.app.version_string,
        "models": {},
    }
    for key, (length, width, roof, floor, gauge) in FLEET.items():
        half, hw = length / 2, width / 2
        fleet = key.split("_")[0]
        coach = key.endswith("_coach")
        verts, faces, slots, materials = [], [], [], {}
        surface_normals, rolled = {}, set()
        assemble()
        manifest["models"][key] = export(key)
    (OUT / "trains.provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
