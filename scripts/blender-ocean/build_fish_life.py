"""Build the reef and kelp-bed fish library (`public/assets/ocean/fish-life.glb`):
rockfishes, surfperches, greenlings, lingcod, cabezon and a harbor seal.

/Applications/Blender.app/Contents/MacOS/Blender -b --python-exit-code 1 \
    --python scripts/blender-ocean/build_fish_life.py [-- --preview out.png]

Every fish is procedural, original geometry: a lofted body of superelliptic
sections along a dorsal and a ventral profile, membrane fins on the midlines,
a caudal fin, paired pectoral and pelvic fins and eyes, at three levels of
detail (`<species>-lod0..2`). Lengths are one unit, snout at +x 0.5 and the
caudal fin's tip at -0.5, y up, z to the fish's left (the habitat's fish
layout, eo-render `ocean_life`). The game scales each fish to its length.

Vertex attributes (eo-render `ocean_life/fish.rs` reads them):
  COLOR_0     linear albedo (matte), countershaded, with the coarse markings
  TEXCOORD_0  (part, flex): part 0 body, 1 dorsal and anal fins, 2 caudal fin,
              3 pectoral fin, 4 pelvic fin, 5 eye, 6 cirrus; flex 0 at the fin's
              base to 1 at its edge (the eye: 0 centre to 1 rim)
  TEXCOORD_1  (x, y) of the part's root: a paired fin's base or the eye's centre

Proportions and colours follow field-guide descriptions of each species
(Miller and Lea 1972, Guide to the Coastal Marine Fishes of California, CDFG
Fish Bulletin 157; Love, Yoklavich and Thorsteinson 2002, The Rockfishes of the
Northeast Pacific). Profile control points are INFERRED from those
descriptions; albedos are INFERRED (matte, linear, about 0.03-0.35).
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Vector, noise

root = Path(__file__).resolve().parents[2]
out = root / "public/assets/ocean"
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preview = argv[argv.index("--preview") + 1] if "--preview" in argv else None

gltf = dict(asset=dict(version="2.0", generator="Earth Online fish-life builder"),
            scenes=[dict(nodes=[])], scene=0, nodes=[], meshes=[], bufferViews=[], accessors=[])
blob = bytearray()


def accessor(values, component, kind, fmt, target, bounds=False, normalized=False):
    while len(blob) % 4:
        blob.append(0)
    start = len(blob)
    for value in values:
        blob.extend(struct.pack("<" + fmt, *value))
    view = len(gltf["bufferViews"])
    gltf["bufferViews"].append(dict(buffer=0, byteOffset=start, byteLength=len(blob) - start, target=target))
    acc = dict(bufferView=view, componentType=component, count=len(values), type=kind)
    if bounds:
        acc.update(min=list(map(min, zip(*values))), max=list(map(max, zip(*values))))
    if normalized:
        acc["normalized"] = True
    gltf["accessors"].append(acc)
    return len(gltf["accessors"]) - 1


def lerp(a, b, t):
    return a + (b - a) * t


def mix3(a, b, t):
    return tuple(lerp(x, y, t) for x, y in zip(a, b))


def smooth(e0, e1, x):
    t = min(1., max(0., (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def curve(points, t):
    """Monotone (Fritsch-Carlson free) cubic through (t, value) points: Catmull-Rom, clamped ends."""
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for i in range(len(points) - 1):
        t0, v0 = points[i]
        t1, v1 = points[i + 1]
        if t <= t1:
            break
    p = points[max(i - 1, 0)][1]
    n = points[min(i + 2, len(points) - 1)][1]
    u = (t - t0) / (t1 - t0)
    m0 = (v1 - p) * 0.5
    m1 = (n - v0) * 0.5
    u2, u3 = u * u, u * u * u
    value = (2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * m1
    return max(min(v0, v1) - 0.25 * abs(v1 - v0), min(value, max(v0, v1) + 0.25 * abs(v1 - v0)))


class Mesh:
    def __init__(self):
        self.p, self.c, self.uv0, self.uv1, self.f = [], [], [], [], []

    def vert(self, pos, colour, part=0, flex=0., root_xy=(0., 0.)):
        self.p.append(tuple(pos))
        self.c.append(tuple(colour))
        self.uv0.append((float(part), float(flex)))
        self.uv1.append(tuple(root_xy))
        return len(self.p) - 1


# ---- species ------------------------------------------------------------------
# profile rows: (t from the snout, top, bottom, half-width) as shares of total length;
# the caudal fin starts where the profile ends.
SPECIES = {
    # Blue rockfish, Sebastes mystinus: to 53 cm (Love et al. 2002); oval, small
    # terminal mouth, blue-grey and mottled, two dark bands across the head.
    "blue-rockfish": dict(
        profile=[(0, .00, .00, .000), (.025, .040, .030, .026), (.07, .078, .062, .050), (.15, .118, .096, .070),
                 (.27, .145, .125, .078), (.40, .148, .126, .072), (.54, .126, .108, .058), (.67, .082, .070, .038),
                 (.77, .050, .046, .022), (.81, .048, .045, .015)],
        nose_y=-.008, mouth=.050,
        caudal=dict(shape="emarginate", half=.115, fork=.035),
        dorsal=[(.17, .53, .085, 13), (.545, .785, .080, 0)], anal=(.58, .755, .085),
        pectoral=dict(t=.235, y=-.020, length=.165, width=.105, sweep=.55),
        pelvic=dict(t=.27, length=.115), eye=dict(t=.088, y=.040, r=.036),
        back=(.030, .040, .056), flank=(.070, .085, .103), belly=(.20, .21, .215), fin=(.040, .048, .060),
        iris=(.10, .09, .07), marks="blue"),
    # Black rockfish, S. melanops: to 69 cm; large mouth to below the eye's
    # rear, black back, grey mottled sides, pale belly, truncate tail.
    "black-rockfish": dict(
        profile=[(0, .00, .00, .000), (.025, .042, .036, .028), (.07, .080, .068, .052), (.15, .115, .100, .070),
                 (.27, .138, .122, .076), (.40, .140, .122, .070), (.54, .120, .104, .056), (.67, .080, .068, .036),
                 (.77, .050, .046, .022), (.81, .048, .046, .015)],
        nose_y=-.004, mouth=.085,
        caudal=dict(shape="truncate", half=.118, fork=.008),
        dorsal=[(.17, .53, .082, 13), (.545, .785, .078, 0)], anal=(.58, .755, .082),
        pectoral=dict(t=.235, y=-.022, length=.165, width=.105, sweep=.55),
        pelvic=dict(t=.27, length=.115), eye=dict(t=.088, y=.042, r=.034),
        back=(.016, .018, .021), flank=(.050, .054, .058), belly=(.23, .23, .22), fin=(.022, .024, .027),
        iris=(.09, .08, .06), marks="black"),
    # Kelp rockfish, S. atrovirens: to 42.5 cm; deep, mottled olive-brown, rests on
    # kelp and rock, rounded tail.
    "kelp-rockfish": dict(
        profile=[(0, .00, .00, .000), (.025, .045, .036, .030), (.07, .090, .072, .056), (.15, .135, .112, .078),
                 (.27, .165, .140, .084), (.40, .165, .138, .076), (.54, .138, .115, .060), (.67, .088, .074, .038),
                 (.77, .055, .050, .022), (.81, .053, .050, .015)],
        nose_y=-.004, mouth=.065,
        caudal=dict(shape="rounded", half=.120, fork=-.015),
        dorsal=[(.16, .53, .105, 13), (.545, .785, .090, 0)], anal=(.58, .755, .092),
        pectoral=dict(t=.235, y=-.020, length=.175, width=.120, sweep=.55),
        pelvic=dict(t=.27, length=.120), eye=dict(t=.090, y=.048, r=.037),
        back=(.070, .052, .030), flank=(.115, .088, .055), belly=(.20, .165, .115), fin=(.085, .062, .036),
        iris=(.16, .12, .06), marks="kelp"),
    # Gopher rockfish, S. carnatus: to 39 cm; deep, olive-brown with pale pink-white
    # blotches; solitary on rock, commoner below 12-14 m (Bodkin 1986, after Larson 1980).
    "gopher-rockfish": dict(
        profile=[(0, .00, .00, .000), (.025, .046, .036, .031), (.07, .092, .074, .058), (.15, .138, .115, .080),
                 (.27, .168, .142, .086), (.40, .166, .138, .078), (.54, .138, .114, .060), (.67, .088, .074, .038),
                 (.77, .056, .050, .022), (.81, .054, .050, .015)],
        nose_y=-.004, mouth=.068,
        caudal=dict(shape="rounded", half=.118, fork=-.012),
        dorsal=[(.16, .53, .110, 13), (.545, .785, .092, 0)], anal=(.58, .755, .094),
        pectoral=dict(t=.235, y=-.022, length=.178, width=.122, sweep=.55),
        pelvic=dict(t=.27, length=.122), eye=dict(t=.090, y=.050, r=.037),
        back=(.060, .040, .026), flank=(.095, .065, .042), belly=(.26, .20, .17), fin=(.070, .048, .032),
        iris=(.14, .10, .07), marks="gopher"),
    # Black-and-yellow rockfish, S. chrysomelas: the gopher's sibling and shape,
    # to 39 cm; black to olive-brown with large yellow blotches, shallower than
    # the gopher (Larson 1980, after Bodkin 1986).
    "black-and-yellow-rockfish": dict(base="gopher-rockfish",
        back=(.020, .018, .012), flank=(.030, .026, .016), belly=(.24, .20, .08), fin=(.030, .026, .016),
        iris=(.14, .11, .05), marks="bny"),
    # Striped seaperch, Embiotoca lateralis: to 38 cm; deep oval, small mouth,
    # copper with blue horizontal stripes on the lower sides, forked tail.
    "striped-seaperch": dict(
        profile=[(0, .00, .00, .000), (.02, .033, .026, .020), (.06, .078, .062, .040), (.14, .140, .115, .058),
                 (.26, .172, .150, .064), (.38, .172, .148, .060), (.52, .140, .118, .048), (.65, .088, .075, .031),
                 (.74, .052, .047, .018), (.78, .049, .045, .012)],
        nose_y=.004, mouth=.035,
        caudal=dict(shape="forked", half=.135, fork=.090),
        dorsal=[(.22, .44, .060, 10), (.44, .76, .085, 0)], anal=(.48, .745, .075),
        pectoral=dict(t=.235, y=-.010, length=.150, width=.085, sweep=.65),
        pelvic=dict(t=.27, length=.095), eye=dict(t=.080, y=.042, r=.032),
        back=(.110, .058, .032), flank=(.220, .100, .046), belly=(.25, .16, .10), fin=(.15, .075, .040),
        iris=(.22, .08, .04), marks="striped"),
    # Pile perch, Rhacochilus vacca: to 44 cm; very deep, deeply forked tail,
    # silver-grey with a dark bar at mid-body, tall front of the soft dorsal.
    "pile-perch": dict(
        profile=[(0, .00, .00, .000), (.02, .034, .027, .020), (.06, .084, .068, .040), (.14, .155, .128, .058),
                 (.26, .192, .165, .062), (.38, .192, .162, .058), (.52, .155, .128, .046), (.65, .094, .078, .030),
                 (.74, .053, .048, .017), (.78, .050, .046, .011)],
        nose_y=.004, mouth=.035,
        caudal=dict(shape="forked", half=.150, fork=.130),
        dorsal=[(.22, .42, .050, 10), (.42, .76, .120, 0)], anal=(.48, .745, .080),
        pectoral=dict(t=.235, y=-.010, length=.155, width=.085, sweep=.65),
        pelvic=dict(t=.27, length=.095), eye=dict(t=.080, y=.044, r=.031),
        back=(.070, .076, .080), flank=(.200, .210, .210), belly=(.32, .32, .31), fin=(.080, .085, .090),
        iris=(.18, .17, .15), marks="pile"),
    # Kelp greenling, Hexagrammos decagrammus: to 61 cm; elongate, long notched
    # dorsal. Males grey-brown with blue spots ringed in rust on the front half,
    # females paler with red-gold spots all over (the shader draws the spots).
    "kelp-greenling-m": dict(
        profile=[(0, .00, .00, .000), (.025, .030, .026, .022), (.07, .060, .052, .042), (.15, .090, .078, .058),
                 (.28, .110, .095, .062), (.42, .110, .093, .056), (.56, .095, .080, .045), (.70, .066, .056, .030),
                 (.80, .042, .038, .018), (.84, .040, .037, .013)],
        nose_y=-.002, mouth=.040,
        caudal=dict(shape="truncate", half=.090, fork=.004),
        dorsal=[(.15, .50, .070, 21), (.50, .815, .075, 0)], anal=(.48, .80, .065),
        pectoral=dict(t=.215, y=-.015, length=.150, width=.095, sweep=.6),
        pelvic=dict(t=.245, length=.090), eye=dict(t=.075, y=.030, r=.026),
        back=(.060, .052, .040), flank=(.095, .082, .060), belly=(.17, .15, .11), fin=(.070, .060, .045),
        iris=(.17, .10, .05), marks="greenling-m"),
    "kelp-greenling-f": dict(base="kelp-greenling-m",
        back=(.100, .072, .046), flank=(.170, .125, .080), belly=(.24, .20, .14), fin=(.150, .090, .050),
        marks="greenling-f"),
    # Painted greenling, Oxylebius pictus: to 25 cm; a pointed snout, pale with
    # five to seven dark red-brown bars that run onto the fins.
    "painted-greenling": dict(base="kelp-greenling-m",
        profile=[(0, .00, .00, .000), (.035, .026, .022, .018), (.09, .062, .052, .040), (.17, .098, .084, .056),
                 (.30, .118, .100, .060), (.44, .116, .097, .054), (.58, .098, .082, .043), (.71, .066, .056, .028),
                 (.80, .042, .038, .016), (.84, .040, .037, .012)],
        back=(.150, .125, .095), flank=(.220, .185, .140), belly=(.30, .27, .21), fin=(.18, .15, .11),
        iris=(.20, .10, .05), marks="painted"),
    # Lingcod, Ophiodon elongatus: to 152 cm; elongate, big head and mouth with a
    # jutting lower jaw, long dorsal with a deep notch, mottled grey-brown with
    # darker blotches; rests on rock.
    "lingcod": dict(
        profile=[(0, .00, .00, .000), (.03, .036, .040, .034), (.09, .066, .070, .062), (.18, .086, .086, .074),
                 (.30, .095, .088, .068), (.45, .090, .080, .055), (.60, .075, .064, .040), (.74, .050, .044, .026),
                 (.83, .034, .032, .014), (.86, .033, .032, .010)],
        nose_y=-.010, mouth=.12,
        caudal=dict(shape="truncate", half=.075, fork=-.004),
        dorsal=[(.24, .50, .055, 24), (.50, .845, .060, 0)], anal=(.50, .835, .055),
        pectoral=dict(t=.29, y=-.030, length=.130, width=.090, sweep=.5),
        pelvic=dict(t=.27, length=.070), eye=dict(t=.085, y=.040, r=.022),
        back=(.060, .055, .040), flank=(.105, .095, .070), belly=(.22, .21, .18), fin=(.070, .062, .045),
        iris=(.15, .13, .06), marks="lingcod"),
    # Cabezon, Scorpaenichthys marmoratus: to 99 cm; broad scaleless head, fleshy
    # cirrus over each eye, huge fan pectorals, marbled red, brown and green.
    "cabezon": dict(
        profile=[(0, .00, .00, .000), (.03, .050, .040, .055), (.09, .095, .075, .105), (.18, .125, .100, .118),
                 (.30, .128, .100, .095), (.45, .112, .085, .066), (.60, .086, .066, .044), (.72, .056, .046, .026),
                 (.80, .040, .036, .015), (.83, .038, .035, .011)],
        nose_y=-.010, mouth=.075,
        caudal=dict(shape="rounded", half=.090, fork=-.018),
        dorsal=[(.22, .45, .070, 11), (.47, .79, .080, 0)], anal=(.52, .78, .070),
        pectoral=dict(t=.25, y=-.045, length=.200, width=.165, sweep=.35),
        pelvic=dict(t=.27, length=.080), eye=dict(t=.10, y=.062, r=.028), cirrus=True,
        back=(.090, .052, .036), flank=(.115, .068, .046), belly=(.20, .18, .13), fin=(.100, .060, .040),
        iris=(.18, .10, .05), marks="cabezon"),
    # Harbor seal, Phoca vitulina richardii: adults 1.5-1.8 m (NOAA Fisheries);
    # a round, spindle body, a short muzzle, small fore flippers held close and
    # the hind flippers swept side to side together; pale grey to silver with
    # dark spots, a paler belly.
    "harbor-seal": dict(
        profile=[(0, .00, .00, .000), (.02, .028, .026, .026), (.06, .052, .048, .048), (.10, .066, .060, .062),
                 (.14, .064, .060, .060), (.22, .088, .084, .084), (.35, .104, .100, .100), (.50, .100, .094, .094),
                 (.65, .080, .074, .074), (.78, .046, .042, .044), (.86, .020, .018, .020)],
        nose_y=-.004, mouth=.030, round=True, mammal=True,
        caudal=dict(shape="hind", half=.060, fork=.0),
        dorsal=[], anal=None,
        pectoral=dict(t=.22, y=-.045, length=.085, width=.040, sweep=.25),
        pelvic=None, eye=dict(t=.055, y=.026, r=.016),
        back=(.095, .095, .090), flank=(.150, .145, .135), belly=(.21, .20, .18), fin=(.080, .078, .072),
        iris=(.010, .010, .012), marks="seal"),
}
for name, s in list(SPECIES.items()):
    if "base" in s:
        merged = dict(SPECIES[s.pop("base")])
        merged.update(s)
        SPECIES[name] = merged


# ---- pigment ------------------------------------------------------------------

def body_colour(s, x, v, side, part=0):
    """Countershaded linear albedo at body position x (snout 0.5), height v (-1 belly..1 back)."""
    t = 0.5 - x
    up = smooth(-0.45, 0.65, v)
    belly = 1 - smooth(-0.95, -0.15, v)
    c = mix3(s["flank"], s["back"], up)
    c = mix3(c, s["belly"], belly)
    p = Vector((x * 9., v * 3.1, side * 0.7))
    mottle = noise.noise(p) * 0.5 + noise.noise(p * 2.3) * 0.25
    m = s["marks"]
    if m == "blue":
        # Mottled blue-grey; dark bands from the eye to the jaw and across the nape.
        c = tuple(ch * (1. + 0.30 * mottle * (0.4 + up)) for ch in c)
        band = smooth(.035, .015, abs(t - .060 - .03 * v)) * smooth(-.3, .2, v)
        band = max(band, smooth(.030, .012, abs(t - .150 + .02 * v)) * smooth(.15, .55, v))
        c = mix3(c, (.020, .026, .036), 0.75 * band)
    elif m == "black":
        c = tuple(ch * (1. + 0.38 * mottle * (1 - belly)) for ch in c)
    elif m in ("kelp", "gopher"):
        blot = smooth(0.05, 0.35, noise.noise(Vector((x * 7., v * 2.4, side * .5 + 3.))))
        if m == "kelp":
            c = mix3(c, (.045, .034, .020), 0.65 * blot * (1 - belly))
            c = tuple(ch * (1. + 0.25 * mottle) for ch in c)
        else:
            # Pale blotches below the dorsal fin and on the back (the gopher's mark).
            pale = smooth(0.15, 0.40, noise.noise(Vector((x * 5.5, v * 1.8, 7.)))) * smooth(-0.2, 0.4, v)
            c = mix3(c, (.29, .22, .19), 0.80 * pale)
            c = mix3(c, (.040, .028, .018), 0.45 * blot * (1 - pale) * (1 - belly))
    elif m == "striped":
        c = tuple(ch * (1. + 0.12 * mottle) for ch in c)
    elif m == "pile":
        bar = smooth(.050, .025, abs(t - .40 - .03 * v)) * smooth(-0.75, -0.2, v)
        c = mix3(c, (.035, .036, .040), 0.85 * bar)
        c = tuple(ch * (1. + 0.10 * mottle) for ch in c)
    elif m.startswith("greenling"):
        c = tuple(ch * (1. + 0.30 * mottle) for ch in c)
    elif m == "bny":
        # Large yellow blotches on the back and sides, below the dorsal fins.
        yellow = smooth(0.05, 0.30, noise.noise(Vector((x * 5.0, v * 1.7, 13.)))) * smooth(-0.6, 0.0, v)
        c = mix3(c, (.30, .22, .035), 0.85 * yellow)
        c = tuple(ch * (1. + 0.20 * mottle) for ch in c)
    elif m == "painted":
        # Dark red-brown bars across the body, slightly slanted.
        bar = 0.5 + 0.5 * math.cos(2 * math.pi * (t + 0.03 * v) / 0.13)
        c = mix3(c, (.075, .035, .025), 0.85 * smooth(0.35, 0.75, bar) * smooth(0.06, 0.16, t) * (1 - 0.6 * belly))
    elif m == "lingcod":
        blot = smooth(0.0, 0.32, noise.noise(Vector((x * 8., v * 2.6, side * .4 + 5.))))
        c = mix3(c, (.030, .026, .018), 0.70 * blot * (1 - belly))
        c = tuple(ch * (1. + 0.22 * mottle) for ch in c)
    elif m == "seal":
        c = tuple(ch * (1. + 0.12 * mottle) for ch in c)
    elif m == "cabezon":
        marble = noise.noise(Vector((x * 6., v * 2.2, 9.))) + 0.5 * noise.noise(Vector((x * 13., v * 4., 2.)))
        green = smooth(-0.2, 0.3, noise.noise(Vector((x * 2., v, 4.))))
        base = mix3(c, (.060, .075, .040), 0.55 * green)
        c = mix3(base, (.030, .020, .014), 0.60 * smooth(0.1, 0.5, marble) * (1 - belly))
        c = mix3(c, (.22, .17, .12), 0.40 * smooth(-0.55, -0.3, marble) * (1 - belly))
    # The opercle's edge a little darker, the mouth's cleft dark.
    gill = smooth(.012, .0, abs(t - (s["pectoral"]["t"] - .025) - .03 * v * v))
    c = tuple(ch * (1 - 0.25 * gill) for ch in c)
    lips = smooth(s["mouth"], s["mouth"] * .7, t) * smooth(.22, .05, abs(v + .12 + .5 * t / s["mouth"] * .3))
    return tuple(ch * (1 - 0.7 * lips) for ch in c)


def fin_colour(s, x, flex, part):
    c = s["fin"]
    if s["marks"] in ("blue", "black", "kelp", "gopher", "lingcod", "cabezon"):
        m = noise.noise(Vector((x * 14., flex * 3., part * 1.7)))
        c = tuple(ch * (1. + 0.35 * m) for ch in c)
    if s["marks"] == "striped" and part in (1, 2):
        c = mix3(c, (.05, .07, .12), 0.35 * flex)
    if s["marks"] == "painted":
        bar = 0.5 + 0.5 * math.cos(2 * math.pi * (0.5 - x) / 0.13)
        c = mix3(c, (.075, .035, .025), 0.7 * smooth(0.35, 0.75, bar))
    if s["marks"] == "bny":
        c = mix3(c, (.24, .17, .03), 0.4 * smooth(0.1, 0.4, noise.noise(Vector((x * 6., flex * 2., part)))))
    if s["marks"] == "pile" and part == 1:
        c = mix3(c, (.03, .03, .035), 0.5 * smooth(0.6, 0.2, flex))
    # Fin membranes are darker toward the margin and thinner.
    return tuple(ch * (1. - 0.25 * flex) for ch in c)


# ---- geometry -----------------------------------------------------------------

def section(s, t):
    prof = s["profile"]
    top = curve([(p[0], p[1]) for p in prof], t)
    bot = curve([(p[0], p[2]) for p in prof], t)
    w = curve([(p[0], p[3]) for p in prof], t)
    # The snout sits slightly off the axis; blend it back by the head's depth.
    yc = s["nose_y"] * (1 - smooth(0., .2, t))
    return top, bot, w, yc


def body_point(s, t, phi):
    """phi 0 at the dorsal midline, pi at the ventral, +pi/2 on the left (z+) side."""
    top, bot, w, yc = section(s, t)
    cy, sz = math.cos(phi), math.sin(phi)
    e = 2. / (2.0 if s.get("round") else 2.5)  # superellipse 2.5: flattened sides, a fish's section
    y = yc + (top if cy >= 0 else -bot) * abs(cy) ** e
    z = w * math.copysign(abs(sz) ** e, sz)
    # The mouth: a shallow cleft along the jaw line near the snout.
    if t < s["mouth"] * 1.1 and abs(cy) < 0.6:
        cleft = smooth(s["mouth"] * 1.1, s["mouth"] * 0.5, t) * smooth(0.6, 0.15, abs(cy + 0.15))
        y -= 0.006 * cleft
        z *= 1. - 0.06 * cleft
    return Vector((0.5 - t, y, z)), (y - yc) / max(top if cy >= 0 else bot, 1e-4)


def build_body(m, s, rings, around):
    t_end = s["profile"][-1][0]
    # Denser at the head (eye, mouth), even elsewhere.
    ts = []
    for i in range(rings):
        u = i / (rings - 1)
        ts.append(t_end * (u ** 1.35 if u < 1 else 1.))
    ts[0] = 0.004
    rows = []
    for t in ts:
        row = []
        for k in range(around):
            phi = 2 * math.pi * k / around
            p, v = body_point(s, t, phi)
            row.append(m.vert(p, body_colour(s, p.x, v, math.sin(phi)), 0, 0.))
        rows.append(row)
    tip = m.vert((0.5 + .002, s["nose_y"], 0.), body_colour(s, 0.5, 0., 0.))
    for k in range(around):
        a, b = rows[0][k], rows[0][(k + 1) % around]
        m.f.append((tip, b, a))
    for r in range(rings - 1):
        for k in range(around):
            a, b = rows[r][k], rows[r][(k + 1) % around]
            c, d = rows[r + 1][(k + 1) % around], rows[r + 1][k]
            m.f.append((a, b, c, d))
    top, bot, w, yc = section(s, t_end)
    end = m.vert((0.5 - t_end - .002, yc, 0.), body_colour(s, 0.5 - t_end, 0., 0.))
    for k in range(around):
        a, b = rows[-1][k], rows[-1][(k + 1) % around]
        m.f.append((a, b, end))
    return t_end


def sheet(m, s, part, base, tips, along, up, root_xy=(0., 0.)):
    """A membrane between a base curve and a tip curve, both functions of u in [0, 1]."""
    rows = []
    for i in range(along):
        u = i / (along - 1)
        b, e = Vector(base(u)), Vector(tips(u))
        row = []
        for j in range(up):
            f = j / (up - 1)
            p = b.lerp(e, f)
            row.append(m.vert(p, fin_colour(s, p.x, f, part), part, f, root_xy))
        rows.append(row)
    for i in range(along - 1):
        for j in range(up - 1):
            m.f.append((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))


def median_fins(m, s, along_d, along_a, up):
    for (t0, t1, h, spines) in s["dorsal"]:
        def base(u, t0=t0, t1=t1):
            t = lerp(t0, t1, u)
            top, bot, w, yc = section(s, t)
            return (0.5 - t, yc + top - .004, 0.)

        def tip(u, t0=t0, t1=t1, h=h, spines=spines):
            t = lerp(t0, t1, u)
            top, bot, w, yc = section(s, t)
            height = h * (math.sin(math.pi * min(1., u * 1.15 + .08)) ** .55)
            if spines:
                # Spiny rays: the membrane dips between spine tips.
                height *= 1. - 0.22 * (0.5 - 0.5 * math.cos(2 * math.pi * u * spines))
            return (0.5 - t - .35 * height, yc + top + height, 0.)
        n = max(along_d, (spines or 4) * 2 + 1) if along_d > 6 else along_d
        sheet(m, s, 1, base, tip, n, up)
    t0, t1, h = s["anal"]

    def abase(u):
        t = lerp(t0, t1, u)
        top, bot, w, yc = section(s, t)
        return (0.5 - t, yc - bot + .004, 0.)

    def atip(u):
        t = lerp(t0, t1, u)
        top, bot, w, yc = section(s, t)
        height = h * (math.sin(math.pi * min(1., u * 1.1 + .1)) ** .6)
        return (0.5 - t - .45 * height, yc - bot - height, 0.)
    sheet(m, s, 1, abase, atip, along_a, up)


def caudal(m, s, t_end, along, up):
    c = s["caudal"]
    top, bot, w, yc = section(s, t_end)
    x0 = 0.5 - t_end + .006
    length = x0 + 0.5

    def base(u):
        return (x0, yc + lerp(-bot, top, u) * 0.92, 0.)

    def tip(u):
        v = 2 * u - 1  # -1 lower lobe, 1 upper lobe
        # Trailing edge, measured forward from the tail's tip at x = -0.5:
        # forked or emarginate lobes, a truncate edge, or a rounded fan.
        f = abs(c["fork"])
        if c["shape"] == "forked":
            back = f * (1 - abs(v) ** 1.3)
        elif c["shape"] == "emarginate":
            back = f * (1 - v * v)
        elif c["shape"] == "truncate":
            back = f + 0.012 * v ** 4
        else:  # rounded
            back = (f + 0.03) * v * v
        return (-0.5 + back, yc + v * c["half"], 0.)
    sheet(m, s, 2, base, tip, along, up)
    return length


def paired(m, s, part, along, up):
    if part == 3:
        f = s["pectoral"]
        t, length, width, sweep = f["t"], f["length"], f["width"], f["sweep"]
        top, bot, w, yc = section(s, t)
        y0 = yc + f["y"]
    else:
        f = s["pelvic"]
        t, length, width, sweep = f["t"], f["length"], f["length"] * .45, .25
        top, bot, w, yc = section(s, t)
        y0 = yc - bot * 0.92
    for side in (1, -1):
        # The base runs up the flank; the fan opens backward and out from the body.
        _, _, wl, _ = section(s, t)
        z0 = side * (wl * (0.78 if part == 3 else 0.35))
        root_xy = (0.5 - t, y0)

        def base(u, z0=z0):
            if part == 3:
                return (0.5 - t, y0 + (u - 0.5) * width * 0.40, z0)
            return (0.5 - t + (u - 0.5) * .02, y0, z0)

        def tip(u, z0=z0, side=side):
            if part == 3:
                # A rounded fan: rays from below-back to above-back, the
                # middle ones longest, the edge an arc.
                angle = lerp(-1.0, 0.75, u)
                reach = length * (0.62 + 0.38 * math.cos((u - 0.42) * math.pi * 0.9))
                return (0.5 - t - reach * math.cos(angle) * 0.95, y0 + reach * math.sin(angle) * (width / length),
                        z0 + side * reach * sweep * .40)
            a = (u - 0.5)
            reach = length * (1 - 0.3 * (2 * a) ** 2)
            return (0.5 - t - reach * .9, y0 - reach * .35 + a * .02, z0 + side * (reach * .18 + a * .03))
        sheet(m, s, part, base, tip, along, up, root_xy)


def eyes(m, s, around, rings):
    e = s["eye"]
    t, y, r = e["t"], e["y"], e["r"]
    for side in (1, -1):
        # The eye's centre on the head's surface, the cornea bulging a little.
        best = None
        for k in range(64):
            phi = side * math.pi * k / 63
            p, _ = body_point(s, t, phi)
            if best is None or abs(p.y - y) < abs(best.y - y):
                best = p
        centre = best + Vector((0., 0., side * .004))
        normal = Vector((0.15, 0., side)).normalized()
        u_axis = Vector((1., 0., 0.))
        v_axis = normal.cross(u_axis).normalized()
        u_axis = v_axis.cross(normal).normalized()
        c0 = m.vert(centre + normal * r * .30, s["iris"], 5, 0., (centre.x, centre.y))
        prev = [c0] * around
        for j in range(1, rings + 1):
            f = j / rings
            row = []
            for k in range(around):
                a = 2 * math.pi * k / around * side
                bulge = math.sqrt(max(0., 1 - f * f)) * r * .30
                p = centre + (u_axis * math.cos(a) + v_axis * math.sin(a)) * r * f + normal * bulge
                row.append(m.vert(p, s["iris"], 5, f, (centre.x, centre.y)))
            for k in range(around):
                a, b = prev[k], prev[(k + 1) % around]
                c, d = row[(k + 1) % around], row[k]
                m.f.append((a, b, c) if j == 1 else (a, b, c, d))
            prev = row
        if s.get("cirrus"):
            # A fleshy, branched cirrus above the eye (cabezon).
            base_p = centre + Vector((0., r * 1.1, -side * .01))
            for b in range(3):
                ang = (b - 1) * .5
                d = Vector((-.3 + .2 * ang, 1., side * .3)).normalized() * (.05 + .012 * (1 - abs(b - 1)))
                w = Vector((.010, 0., 0.))
                i0 = m.vert(base_p - w, s["back"], 6, 0., (base_p.x, base_p.y))
                i1 = m.vert(base_p + w, s["back"], 6, 0., (base_p.x, base_p.y))
                i2 = m.vert(base_p + d + w * .3, s["fin"], 6, 1., (base_p.x, base_p.y))
                i3 = m.vert(base_p + d - w * .3, s["fin"], 6, 1., (base_p.x, base_p.y))
                m.f.append((i0, i1, i2, i3))


LODS = [
    # body rings, around, dorsal along, anal along, fin up, caudal along/up, paired along/up, eye around/rings
    dict(rings=46, around=22, dorsal=30, anal=12, up=3, caudal=(11, 5), paired=(9, 5), eye=(12, 3)),
    dict(rings=18, around=10, dorsal=8, anal=4, up=2, caudal=(5, 3), paired=(4, 2), eye=(6, 1)),
    dict(rings=8, around=6, dorsal=3, anal=2, up=2, caudal=(3, 2), paired=(2, 2), eye=None),
]


def hind_flippers(m, s, t_end, along, up):
    """A seal's hind flippers: two webbed fans held together, swept side to side."""
    top, bot, w, yc = section(s, t_end)
    x0 = 0.5 - t_end + .01
    for side in (1, -1):
        def base(u, side=side):
            return (x0, yc + (u - 0.5) * 0.03, side * .010)

        def tip(u, side=side):
            v = 2 * u - 1
            # Five digits: the web's edge scalloped between them.
            scallop = 0.012 * (0.5 - 0.5 * math.cos(2 * math.pi * u * 4))
            return (-0.5 + 0.02 * v * v + scallop, yc + v * s["caudal"]["half"], side * .022)
        sheet(m, s, 2, base, tip, along, up)


def build(s, lod):
    m = Mesh()
    t_end = build_body(m, s, lod["rings"], lod["around"])
    if s.get("mammal"):
        hind_flippers(m, s, t_end, *lod["caudal"])
        paired(m, s, 3, *lod["paired"])
        if lod["eye"]:
            eyes(m, s, *lod["eye"])
        return m
    median_fins(m, s, lod["dorsal"], lod["anal"], lod["up"])
    caudal(m, s, t_end, *lod["caudal"])
    paired(m, s, 3, *lod["paired"])
    if lod["eye"]:
        paired(m, s, 4, max(2, lod["paired"][0] - 2), max(2, lod["paired"][1] - 2))
        eyes(m, s, *lod["eye"])
    return m


def write_mesh(name, m):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in m.p], [], m.f)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.validate()
    mesh.calc_loop_triangles()
    normals = [tuple(v.normal) for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    assert len(mesh.vertices) == len(m.p), name
    pos = accessor(m.p, 5126, "VEC3", "3f", 34962, bounds=True)
    norm = accessor(normals, 5126, "VEC3", "3f", 34962)
    rgba = [tuple(round(255 * min(1., max(0., ch))) for ch in c) + (255,) for c in m.c]
    col = accessor(rgba, 5121, "VEC4", "4B", 34962, normalized=True)
    uv0 = accessor(m.uv0, 5126, "VEC2", "2f", 34962)
    uv1 = accessor(m.uv1, 5126, "VEC2", "2f", 34962)
    idx = accessor([(i,) for tri in tris for i in tri], 5123, "SCALAR", "H", 34963)
    gltf["meshes"].append(dict(name=name, primitives=[dict(
        attributes=dict(POSITION=pos, NORMAL=norm, COLOR_0=col, TEXCOORD_0=uv0, TEXCOORD_1=uv1), indices=idx, mode=4)]))
    gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]))
    gltf["nodes"].append(dict(mesh=len(gltf["meshes"]) - 1, name=name))
    print(f"{name}: {len(m.p)} vertices, {len(tris)} triangles")
    return mesh


objects = []
for name, s in SPECIES.items():
    for level, lod in enumerate(LODS):
        m = build(s, lod)
        mesh = write_mesh(f"{name}-lod{level}", m)
        if preview and level == 0:
            colour = mesh.color_attributes.new(name="Pigment", type="FLOAT_COLOR", domain="POINT")
            colour.data.foreach_set("color", [x for c in m.c for x in (*c, 1.)])
            objects.append((name, mesh))

while len(blob) % 4:
    blob.append(0)
gltf["buffers"] = [dict(byteLength=len(blob))]
header = json.dumps(gltf, separators=(",", ":"), allow_nan=False).encode()
header += b" " * (-len(header) % 4)
glb = struct.pack("<4sII", b"glTF", 2, 28 + len(blob) + len(header)) + struct.pack("<I4s", len(header), b"JSON") + header \
    + struct.pack("<I4s", len(blob), b"BIN\0") + blob
script = Path(__file__).resolve()
if not preview:
    (out / "fish-life.glb").write_bytes(glb)
    (out / "fish-life.provenance.json").write_text(json.dumps(dict(
        url="/assets/ocean/fish-life.glb", bytes=len(glb), sha256=hashlib.sha256(glb).hexdigest(),
        source="scripts/blender-ocean/build_fish_life.py", sourceSha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        author="Earth Online contributors", license="Project license (LICENSE)",
        builder="scripts/blender-ocean/build_fish_life.py", blender=bpy.app.version_string,
        species=sorted(SPECIES),
        references=[
            "Miller, D.J. and Lea, R.N. 1972. Guide to the Coastal Marine Fishes of California. CDFG Fish Bulletin 157",
            "Love, M.S., Yoklavich, M. and Thorsteinson, L. 2002. The Rockfishes of the Northeast Pacific. UC Press",
            "NOAA Fisheries, Harbor Seal species profile (Phoca vitulina richardii: adults 1.5-1.8 m)",
        ],
        description="Original procedural reef and kelp-bed fish (rockfishes, surfperches, greenlings, lingcod, "
                    "cabezon) and a harbor seal at three levels of detail, with vertex pigments. No third-party "
                    "texture or geometry."),
        indent=2) + "\n")
    print("wrote", out / "fish-life.glb", len(glb))
else:
    # A review sheet: every species from the side and from above, in its pigments.
    scene = bpy.context.scene
    for ob in list(scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for i, (name, mesh) in enumerate(objects):
        for view in range(2):
            ob = bpy.data.objects.new(f"{name}-{view}", mesh)
            scene.collection.objects.link(ob)
            # Game axes (x, y up, z) to Blender's (x, -z, y).
            ob.rotation_euler = (math.pi / 2, 0, 0) if view == 0 else (0, 0, 0)
            ob.location = ((i % 5) * 1.15, 0, -(i // 5) * 1.0 - view * 0.42)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 5.9
    cam.location = (2.3, -10, -1.25)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    scene.camera = cam
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.background_type = "VIEWPORT"
    scene.display.shading.background_color = (0.55, 0.6, 0.62)
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = 2400
    scene.render.resolution_y = 1600
    scene.render.filepath = preview
    bpy.ops.render.render(write_still=True)
    print("preview", preview)
