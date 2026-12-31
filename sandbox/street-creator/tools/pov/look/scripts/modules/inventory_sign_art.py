"""Artwork decisions for recorded sign faces. Dimensions and poses come from the export."""
from dataclasses import dataclass, field
import math
import re
import textwrap
from pathlib import Path
import json
from functools import lru_cache


def appearance(plate):
    label = " ".join(plate["label"].split())
    return {
        "STOP": "stop-v1",
        "ALL WAY": "allWay-v1",
        "ONE WAY (RA)": "oneWayRight-v1",
        "ONE WAY (LA)": "oneWayLeft-v1",
        "DO NOT ENTER": "doNotEnter-v1",
        "PEDESTRIAN (SYM)": "pedestrian-v1",
        "NO LEFT TURN (SYM)": "noLeftTurn-v1",
        "NO RIGHT TURN (SYM)": "noRightTurn-v1",
        "BIKE (SYM) BIKE ROUTE": "bikeGuide-v1",
        "NPRK ANY TIME": "noParking-v2",
        "NO DBL PKG ANY TIME COMMERCIAL VEH INCLUDED": "noDoubleParking-v2",
        "1 HR PRK 7AM-6PM EXC SUN": "timeParking-v2",
        "SPEED LIMIT 25": "speedLimit-v1",
        "SPEED HUMP": "warning-v1",
        "SCHOOL (SYM) XING/(45 LA-DN)": "school-v1",
        "SCHOOL (SYM) AHEAD": "schoolAhead-v1",
    }.get(label)


@dataclass
class Face:
    background: str = "ivory"
    border: str = "black"
    kind: str = "legend"
    # Centers and available ink boxes in fractions of the measured plate.
    lines: list = field(default_factory=list)
    marks: list = field(default_factory=list)
    stock_inset: str | None = None
    outline: list = field(default_factory=list)

    def line(self, word, y, height, width=.82, color=None, x=.5):
        self.lines.append((word, color or self.border, x, y, width, height))

    def box(self, color, left, bottom, right, top):
        self.marks.append((color, [(left,bottom),(right,bottom),(right,top),(left,top)]))

    def stack(self, words, top=.92, bottom=.08, width=.82, color=None):
        step = (top-bottom)/len(words)
        for i, word in enumerate(words):
            self.line(word, top-step*(i+.5), step*.70, width, color)


def street_cleaning(plate, label):
    face = Face(border="red", kind="street_cleaning")
    times, _, days = label.removeprefix("NPRK ").removesuffix(" STCL").partition(" ")
    w, h = plate["size"]
    r = min(.29*w,.22*h)
    # R30B(CA) puts its P behind the red slash. Preserve the local time
    # and calendar distinctions even where the stock face has no slot.
    cx, cy = .5, .74
    for i in range(48):
        a, b = (i*math.tau/48, (i+1)*math.tau/48)
        points = [(cx+math.cos(t)*r*f/w,cy+math.sin(t)*r*f/h)
                  for t,f in ((a,1),(b,1),(b,.82),(a,.82))]
        face.marks.append(("red", points))
    face.line("P", cy, r*1.31/h, r*1.23/w, "black")
    points = [(-.63,.53),(.53,-.63),(.63,-.53),(-.53,.63)]
    face.marks.append(("red", [(cx+x*r/w,cy+y*r/h) for x,y in points]))
    face.line(times.replace("-", " TO "), .436, .10)
    days = days.replace("INCL HOLIDAY","INCL. HOLIDAY")
    schedule = textwrap.wrap(days, 16, break_on_hyphens=False)
    if schedule:
        face.stack(schedule, .368, .16)
    face.line("STREET SWEEPING", .108, .066)
    return face


def parking(label):
    face = Face(border="green", kind="parking")
    m = re.fullmatch(r'(\d+) HR PRK (\S+) (.*)', label)
    if not m:
        face.stack(textwrap.wrap(label, 15))
        return face
    hours, period, rules = m.groups()
    face.box("green", .055, .675, .39, .945)
    face.line(hours, .81, .20, .25, "ivory", .22)
    face.line("HOUR", .804, .145, .48, x=.665)
    face.line("PARKING", .578, .137)
    face.line(period.replace("-", " TO "), .42, .103)
    rules = rules.replace('""','"').replace("EXC ", "EXCEPT ")
    rules = rules.replace("EXCEPT SUN", "EXCEPT SUNDAY")
    if "PERMITS" in rules:
        days, _, permit = rules.partition(" EXCEPT ")
        face.line(days, .296, .085)
        face.line("EXCEPT "+permit, .147, .087)
    else:
        face.stack(textwrap.wrap(rules, 15), .34, .073)
    return face


def arrow(face, direction, x=.5, y=.5, width=.65, height=.65):
    theta = {"up":0, "left":math.pi/2, "right":-math.pi/2,
             "down_left":math.pi*.75, "down_right":-math.pi*.75}[direction]
    points = [(-.115,-.5),(.115,-.5),(.115,.085),(.42,.085),(0,.5),(-.42,.085),(-.115,.085)]
    c,s = math.cos(theta),math.sin(theta)
    face.marks.append((face.border, [(x+(u*c-v*s)*width,y+(u*s+v*c)*height)for u,v in points]))


def turn_symbol(plate, label):
    """Reconstruct recorded restrictions using the local R3-2 sign proportions."""
    code = plate.get("code", "").split(".")[0]
    if code == "R10-12" and label == "LEFT TURN YIELD ON GREEN (SYM)":
        face = Face(kind="turn_yield")
        face.line("LEFT TURN", .833, .128, .85)
        face.line("YIELD", .634, .154, .76)
        face.line("ON", .452, .126, .46)
        # A circular green indication, sized in physical space on a 30×36 blank.
        w, h = plate["size"]
        rim = [(math.cos(i*math.tau/48), math.sin(i*math.tau/48)) for i in range(48)]
        for color, radius in (("black", .184), ("signal_green", .165)):
            face.marks.append((color, [(.5+radius*x, .21+radius*w/h*y) for x,y in rim]))
        return face

    variants = {
        ("R3-4", "NO U TURN (SYM)"): "no_u_turn",
        ("R3-18", "NO LEFT TURN (SYM)/NO U TURN (SYM)"): "no_left_or_u_turn",
        ("R33(CA)", "NO LEFT TURN (SYM) 4PM-6PM EXC SUN"): "restricted_left_turn",
    }
    kind = variants.get((code, label))
    if not kind:
        return None
    face = Face(kind=kind)
    restricted = kind == "restricted_left_turn"
    w, h = plate["size"]
    size = .91 if restricted else .98
    cy = .638 if restricted else .5

    def mark(color, points):
        # Coordinates are in the square symbol field. Scale by the measured
        # width in both dimensions so the prohibition ring stays circular.
        # The printed geometry faces the observer, including the curved
        # U-turn silhouette and the individual ring segments.
        area = sum(x*v-y*u for (x,y),(u,v) in zip(points,points[1:]+points[:1]))
        if area < 0:
            points = points[::-1]
        face.marks.append((color, [(.5+(x-.5)*size, cy+(y-.5)*size*w/h) for x,y in points]))

    if restricted:
        # The standard left-turn silhouette has a rounded elbow and a
        # broad indented arrowhead. The schedule belongs below the symbol.
        stem = [(.562,.235),(.668,.235),(.668,.584)]
        stem.extend((.584+.084*math.cos(t),.584+.084*math.sin(t)) for t in
                    (math.pi*i/24 for i in range(1,13)))
        stem.extend([(.374,.668),(.374,.563),(.540,.563),(.562,.540)])
        mark("black", stem)
        mark("black", [(.187,.615),(.396,.754),(.416,.739),(.381,.615),(.416,.491),(.396,.476)])
        face.line("4 PM–6 PM", .226, .085, .82)
        face.line("EXCEPT SUN", .108, .072, .82)
    else:
        # The U-turn bends around the left side and points down. For the
        # combined restriction its shaft also carries a left-pointing arm.
        combined = kind == "no_left_or_u_turn"
        x, y = (.515, .587) if combined else (.5, .552)
        outer, inner = (.188,.093) if combined else (.203,.097)
        bend = [(x+outer,.217)]
        bend.extend((x+outer*math.cos(t), y+outer*math.sin(t)) for t in
                    (math.pi*i/28 for i in range(29)))
        end = .474 if combined else .413
        bend.extend([(x-outer,end),(x-inner,end)])
        bend.extend((x+inner*math.cos(t), y+inner*math.sin(t)) for t in
                    (math.pi*i/28 for i in range(28,-1,-1)))
        bend.append((x+inner,.217))
        mark("black",bend)
        shaft = x-(outer+inner)/2
        tip = .273 if combined else .220
        head = .104 if combined else .133
        mark("black",[(shaft,tip),(shaft+head,end+.02),(shaft,end-.015),(shaft-head,end+.02)])
        if combined:
            mark("black",[(.61,.327),(.665,.327),(.665,.420),(.350,.420),(.350,.327)])
            mark("black",[(.178,.374),(.374,.495),(.341,.374),(.374,.251)])

    # Local FHWA R3-2 art uses a 31.5 inch ring and a 25.5 inch opening
    # within a 36 inch blank. The slash crosses from upper left to lower right.
    ring = [(math.cos(i*math.tau/64), math.sin(i*math.tau/64)) for i in range(65)]
    for a,b in zip(ring,ring[1:]):
        mark("red",[(.5+.4375*a[0],.5+.4375*a[1]),(.5+.354167*a[0],.5+.354167*a[1]),
                    (.5+.354167*b[0],.5+.354167*b[1]),(.5+.4375*b[0],.5+.4375*b[1])])
    mark("red",[(.171,.770),(.230,.829),(.829,.230),(.770,.171)])
    return face


def object_marker(plate, label):
    """Draw a Type P object marker on its measured blank, in face-local inches."""
    code = plate.get("code", "")
    side = {"TYPE-P(CA).0001": "LEFT", "TYPE-P(CA).0002": "RIGHT"}.get(code)
    if not side or label != "TYPE P " + side:
        return Face("zinc", "zinc", "unresolved")
    width, height = (dimension / .0254 for dimension in plate["size"])
    if not (math.isclose(width, 12) and math.isclose(height, 36)):
        return Face("zinc", "zinc", "unresolved")
    face = Face("black", "black", "type_p_" + side.lower())
    # The one-inch chamfers and four-inch perpendicular stripe breadth come
    # from the Type P schedule. Work in inches to preserve the 45° diagonals.
    outline = [(1, 0), (width-1, 0), (width, 1), (width, height-1),
               (width-1, height), (1, height), (0, height-1), (0, 1)]
    face.outline = [(x / width, y / height) for x, y in outline]

    def project(point):
        x, y = point
        return y - (x if side == "RIGHT" else width - x)

    def clip(points, limit, direction):
        result = []
        for a, b in zip(points, points[1:] + points[:1]):
            pa, pb = project(a) - limit, project(b) - limit
            if pa * direction >= 0:
                result.append(a)
            if pa * pb < 0:
                t = pa / (pa - pb)
                result.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        return result

    band = 4 * math.sqrt(2)
    for k in range(-2, 4):
        start = 1 + 2 * band * k
        stripe = clip(clip(outline, start, 1), start + band, -1)
        if len(stripe) >= 3:
            face.marks.append(("yellow", [(x / width, y / height) for x, y in stripe]))
    return face


@lru_cache(maxsize=1)
def pedestrian_graphics():
    source=Path(__file__).resolve().parents[4]/"native/eo-render/examples/street_frame/crossing_faces.json"
    return {(v["code"],v["legend"],v.get("arrow_dir")):v for v in json.loads(source.read_bytes())}


def layout(plate):
    c = plate["category"]
    label = " ".join(plate["label"].split())
    design=pedestrian_graphics().get((plate.get("code"),label,plate.get("arrow_dir")))
    if design:
        face=Face(design["background"],design.get("border","black"),design.get("kind","crossing_marker" if design["background"]=="fluorescent" else "bilingual"))
        face.marks.extend(design["marks"])
        face.lines.extend(design["lines"])
        return face
    turn = turn_symbol(plate, label)
    if turn is not None:
        return turn
    if c == "OTHER REGULATORY" and label == "EXC BUSES" and plate.get("code") == "R(SF).0059":
        face = Face("ivory", "black", "bus_exemption")
        # The surveyed 12 x 18 inch plate takes a separate line for each word.
        # Fit each word to its ink extents, leaving a quiet border all around.
        face.line("EXC", .67, .206, .76)
        face.line("BUSES", .33, .186, .84)
        return face
    if c == "PROVISIONAL":
        return Face("zinc","zinc","unresolved")
    if c == "STREET NAME":
        face = Face("green","ivory","street_name")
        # The native sign atlas capitalizes the first letter of each
        # token. A number starts a token too, so its ordinal stays lowercase.
        face.line(" ".join(word.capitalize() for word in label.split()), .5, .60, .87)
        return face
    if c == "STREET CLEANING":
        return street_cleaning(plate, label)
    if c in ("PARKING","PARKING:RPP"):
        return parking(label)
    if c == "TRANSIT STOP":
        face = Face(border="red",kind="transit")
        face.box("red",.055,.71,.945,.94)
        face.line("MUNI", .826, .158, .72, "ivory")
        routes = textwrap.wrap("  ".join(plate["routes"]), 10)
        if routes:
            face.stack(routes, .64, .30, color="black")
        face.line("STOP "+plate["code"], .165, .10, color="black")
        return face
    if label == "(H/C SYM) PARK ONLY/MIN FINE $250":
        face = Face("blue","ivory","accessible",stock_inset="disabledParking-v2")
        face.line("MINIMUM FINE", .17, .069)
        face.line("$250", .075, .076)
        return face
    if label.startswith("SPEED LIMIT ") or label.startswith("SCHOOL/SPEED LIMIT "):
        speed = re.search(r"LIMIT (\d+)",label)[1]
        face = Face(kind="speed")
        if label.startswith("SCHOOL/"):
            face.box("yellow", .055, .81, .945, .945)
            face.line("SCHOOL", .88, .084)
            face.line("SPEED LIMIT", .71, .093)
            face.line(speed, .48, .28)
            face.stack(["WHEN CHILDREN","ARE PRESENT"], .277,.065)
        else:
            face.line("SPEED", .823, .148)
            face.line("LIMIT", .614, .148)
            face.line(speed, .298, .335)
        return face
    if label in ("MUNI LOCAL (FLAG) BLUE","MUNI LANDOR FLAG - TYPE 2","MUNI LANDOR FLAG - TYPE 6"):
        face = Face("blue","ivory","transit_flag")
        face.line("MUNI", .5, .32)
        return face
    if label == "BIKE WAYFINDING SIGN":
        # The destination is absent. Show only the standard bike route marker.
        return Face("green","ivory","bike_wayfinding",stock_inset="bikeGuide-v1")
    if label == "POWELL ST. CABLE CAR DECALS":
        face = Face("ivory","black","cable_car")
        face.stack(["POWELL ST.","CABLE CAR"])
        return face
    if label in ("TYPE P RIGHT", "TYPE P LEFT"):
        return object_marker(plate, label)
    if label in ("(45 LA-DN)","(45 RA-DN)"):
        face = Face("yellow","black","arrow")
        arrow(face,"down_left" if "LA" in label else "down_right")
        return face
    if label in ("(LA) WHITE ON GREEN","VA (WHITE ON BLUE) TSUNAMI"):
        face = Face("green" if "GREEN" in label else "blue","ivory","arrow")
        arrow(face,"left" if "GREEN" in label else "up")
        return face
    if label.startswith("YIELD HERE TO PED"):
        face = Face(kind="yield")
        face.marks.append(("red",[(.30,.91),(.70,.91),(.50,.59)]))
        face.marks.append(("ivory",[(.363,.871),(.637,.871),(.50,.65)]))
        face.line("YIELD", .81, .054, .21, "red")
        face.line("HERE TO", .51, .112)
        face.line("PEDESTRIANS", .36, .1)
        arrow(face, "left" if "(LA)" in label else "right", y=.174, height=.19)
        return face
    if label.startswith("NO PED XING"):
        face = Face()
        face.stack(["NO PEDESTRIAN","CROSSING","USE CROSSWALK"], .90, .33)
        arrow(face, "left" if "(LA)" in label else "right", y=.194, height=.22)
        return face
    if label == "SCHOOL (SYM)/SCHOOL":
        face = Face("yellow","black","school")
        face.line("SCHOOL", .5, .24)
        return face
    if label == "PEDESTRIAN (SYM) XING/(45 LA-DN)":
        face = Face("yellow","black","pedestrian")
        face.stack(["PEDESTRIAN","CROSSING"], .91, .47)
        arrow(face,"down_left", y=.28, height=.31, width=.42)
        return face
    if label == "START CROSSING ONLY ON (PED SYM)SIGNAL/CHINESE SAME MESSAGE":
        face = Face()
        face.stack(["START CROSSING","ONLY ON","WALK SIGNAL"])
        return face
    if label.startswith("TANSAT") or label.startswith("TANP ANY TIME"):
        face = Face(border="red",kind="tow")
        face.box("red",.055,.715,.945,.94)
        face.line("TOW AWAY", .825, .125, .79, "ivory")
        face.stack(["NO STOPPING" if label.startswith("TANSAT") else "NO PARKING","ANY TIME"],.655,.091)
        return face
    if label.startswith("NPPZ"):
        face = Face(border="red",kind="parking_zone")
        # The inventory contains an abbreviation only. Keep it literal.
        face.stack(["NPPZ"] + textwrap.wrap(label[4:].strip(),16))
        return face
    if c == "OTHER WARNING" and label == "AHEAD":
        face = Face("yellow","black","plaque")
        face.line("AHEAD", .5, .49)
        return face
    if c == "OTHER WARNING" and label == "SIGNAL AHEAD (SYM)":
        face = Face("yellow","black","signal")
        face.box("black",.39,.19,.61,.81)
        for y,color in [(.70,"red"),(.50,"yellow"),(.30,"green")]:
            face.marks.append((color,[(.5+.074*math.cos(i*math.tau/24),y+.074*math.sin(i*math.tau/24)) for i in range(24)]))
        return face
    if c == "OTHER WARNING" and label.startswith("WARNING-SUSPICIOUS"):
        face = Face(border="red",kind="notice")
        face.line("WARNING",.81,.18)
        face.stack(["REPORT SUSPICIOUS","ACTIVITY TO POLICE","IMMEDIATELY"], .66, .075, color="black")
        return face
    if label == "NO LITTERING (SYM)-IT SHALL BE UNLAWFULÂ¿":
        label = "NO LITTERING"
    if label.startswith("TA (SYM)"):
        label = label.replace("TA (SYM)", "TOW AWAY",1)
    if label.startswith("TANS "):
        label = label.replace("TANS ", "TOW AWAY NO STOPPING ",1)
    label = label.replace("NPRK","NO PARKING").replace("PLO","PASSENGER LOADING ONLY")
    label = label.replace("SCHL","SCHOOL").replace("EXC ","EXCEPT ").replace("VEH ","VEHICLES ")
    label = label.replace("(LA)","LEFT").replace("(RA)","RIGHT").replace("(VA)","STRAIGHT")
    label = label.replace("(LA-VA)","LEFT OR STRAIGHT").replace("(SYM)","").replace(" / ","/")
    label = label.replace("PED XING","PEDESTRIAN CROSSING").replace("PED & BIKE","PEDESTRIANS & BIKES")
    label = label.replace("PED ","PEDESTRIANS ").replace("PEDS","PEDESTRIANS")
    label = " ".join(label.split())
    face = Face()
    if plate["sign_class"] == "GUIDE":
        face = Face("green","ivory","guide")
    elif plate["sign_class"] == "WARNING":
        face = Face("yellow","black","warning")
    if any(k in label for k in ("NO PARKING","TOW AWAY","NO STOPPING")):
        face.border = "red"
    if label.startswith("NO RIGHT TURN ON RED"):
        face.stack(["NO RIGHT TURN","ON RED"])
    elif label.startswith("NO LEFT TURN/NO U TURN"):
        face.stack(["NO LEFT TURN","NO U-TURN"])
    elif label.startswith("NO LEFT TURN "):
        face.stack(["NO LEFT TURN"]+textwrap.wrap(label[len("NO LEFT TURN "):], 16))
    elif label.startswith("LEFT TURN YIELD ON GREEN"):
        face.stack(["LEFT TURN","YIELD","ON GREEN"])
    elif label in ("RIGHT LANE MUST TURN RIGHT","LEFT LANE MUST TURN LEFT"):
        turn = label.split()[0]
        face.stack([turn+" LANE","MUST TURN",turn], .94, .32)
        arrow(face,turn.lower(),y=.19,height=.20,width=.46)
    elif label in ("RIGHT TURN ONLY","LEFT TURN ONLY","KEEP RIGHT"):
        arrow(face,"left" if label.startswith("LEFT") else "right",y=.64,height=.43,width=.57)
        face.line(label, .224, .16)
    elif label.startswith("RIGHT LANE MUNI"):
        face.stack(["RIGHT LANE","MUNI, TAXIS","AND RIGHT TURNS","ONLY AT ALL TIMES"])
    else:
        lines = [s for item in label.split("/") for s in textwrap.wrap(item, 15, break_on_hyphens=False)]
        face.stack(lines)
    return face
