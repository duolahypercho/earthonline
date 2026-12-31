#!/usr/bin/env python3
"""Write assets/sf-night-lights.json into the constants block of
eo-render/src/rooms.wgsl (--city-lights).  python3 native/tools/night_lights.py"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "assets", "sf-night-lights.json")
WGSL = os.path.join(HERE, "..", "eo-render", "src", "rooms.wgsl")
BEGIN, END = "// city-lights table: begin (tools/night_lights.py)", "// city-lights table: end"
# linear light of typical LED and lamp spectra, peak channel 1 (INFERRED)
COLOURS = {
    # "warm": about 3000 K as a night camera shows it
    "red": (1.0, 0.02, 0.01), "orange": (1.0, 0.32, 0.02), "amber": (1.0, 0.52, 0.09), "gold": (1.0, 0.64, 0.16),
    "warm": (1.0, 0.72, 0.45), "white": (0.82, 0.92, 1.0), "green": (0.03, 1.0, 0.22), "teal": (0.03, 0.82, 0.74),
    "blue": (0.02, 0.07, 1.0), "purple": (0.32, 0.04, 1.0), "pink": (1.0, 0.07, 0.38),
    "rose": (1.0, 0.084, 0.19),  # (217, 68, 101) as photographed
}
KINDS = {"crown": 0, "flood": 1, "strip": 2, "beacon": 3}
WIDTH = 6


def vec(values):
    return "vec%d<f32>(%s)" % (len(values), ", ".join("%.3f" % v for v in values))


def arr(name, ty, rows):
    return "const %s = array<%s, %d>(\n    %s);\n" % (name, ty, len(rows), ",\n    ".join(rows))


def main():
    with open(TABLE) as f:
        t = json.load(f)
    rows, streets = t["rows"], t["streets"]
    out = "const CL_N: u32 = %du;\n" % len(rows)
    out += arr("CL_AT", "vec4<f32>", [vec((r["x"], r["z"], r["radius_m"], r["cd"])) for r in rows])
    out += arr("CL_Y", "vec4<f32>", [vec((r["ground_m"] + r["y0_m"], r["ground_m"] + r["y1_m"], KINDS[r["kind"]], len(r["colours"]))) for r in rows])
    out += "const CL_WHEN = array<u32, %d>(%s);\n" % (len(rows), ", ".join("%du" % {"both": 0, "plain": 1, "holiday": 2}[r.get("when", "both")] for r in rows))
    out += "const CL_MODEL = array<u32, %d>(%s);\n" % (len(rows), ", ".join("%du" % int(r.get("model", False)) for r in rows))
    out += "const CL_RIBS = array<u32, %d>(%s);\n" % (len(rows), ", ".join("%du" % r.get("ribs", 0) for r in rows))
    out += arr("CL_RGB", "vec3<f32>", [vec(COLOURS[r["colours"][i % len(r["colours"])]]) for r in rows for i in range(WIDTH)])
    out += "const CL_STREETS: u32 = %du;\n" % len(streets)
    out += arr("CL_ST", "vec4<f32>", [vec((*s["a"], *s["b"])) for s in streets])
    out += "const CL_ST_SHARE = array<f32, %d>(%s);\n" % (len(streets), ", ".join("%.2f" % s["share"] for s in streets))
    with open(WGSL) as f:
        src = f.read()
    block = BEGIN + "\n" + out + END
    src = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda _: block, src, flags=re.S)
    with open(WGSL, "w") as f:
        f.write(src)
    print(f"{len(rows)} rows, {len(streets)} streets")


if __name__ == "__main__":
    main()
