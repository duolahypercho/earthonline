"""Rebuild metric placement data from the verified shell and fitted-room exports."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

# The portal and its hardware were drawn in this survey frame. The shell
# builder uses these same values when cutting the opening for a 96 cm leaf.
ACROSS_M = 1.308
DEPTH_M = 1.295
SETBACK = 0.34


def entrance(door):
    # Four millimetres of clearance, 27 mm jambs and the stepped casing
    # from beaver_entry.door_frame. The outer reveals meet the fixed shell.
    a, b = door["bounds"]
    margin = (0.004 + 0.027) / ACROSS_M + 0.041
    return dict(
        bounds=[[4.94, -0.015, 0], [6.97, 2.925, 0.57]],
        returns=[5.16, 6.75],
        casing=[a[0] - margin, b[0] + margin],
        metres_per_unit=[ACROSS_M, DEPTH_M],
        landing_edge=-0.33,
        recess=SETBACK,
        reveal=0.15,
    )


def clearance(data, photo, fitted=False):
    """Tuck loose seats and recess wall furniture on the narrower survey plan."""
    moves = []

    def move(group, dx=0, dz=0, seat=None):
        components = group["components"]
        boxes = group["boxes"]
        if seat is not None:
            components = [c for c in components if c.partition(" - ")[0] == seat]
            # Every export has six seat boxes directly after the tabletop.
            names = ["dining-chair", "dining-chair-rear", "dining-chair-west-front",
                     "dining-chair-west-rear", "dining-chair-east-front", "dining-chair-east-rear"]
            boxes = [boxes[-6 + names.index(seat)]]
        if not components or not boxes:
            raise ValueError("Unpaired rendered and solid furniture")
        moves.append(dict(components=components, boxes=boxes, offset_m=[dx, dz]))

    for group in data["metric_assemblies"]:
        names = {n.partition(" - ")[0] for n in group["components"]}
        if "oak-dining-table" in names:
            if fitted:
                for side, dx in (("west", 0.13), ("east", -0.23)):
                    for end in ("front", "rear"):
                        move(group, dx, seat=f"dining-chair-{side}-{end}")
            elif photo:
                move(group, -0.11, seat="dining-chair")
                move(group, 0.19, seat="dining-chair-rear")
            else:
                move(group, dz=-0.13, seat="dining-chair-rear")
        elif "oak-sideboard" in names and photo and not fitted:
            move(group, -0.08)
        elif "base-cabinets" in names:
            if photo:
                # Recess the run 9.5 cm into its 14 cm backing. The shelves,
                # tile and refrigerator remain in front of the wall.
                built_in = {"base-cabinets", "oven-range", "range-hood", "enamel-stockpot",
                            "sink-basin", "brass-faucet"}
                moves.append(dict(
                    components=sorted(names & built_in),
                    boxes=group["boxes"][:-3],
                    offset_m=[-0.095, 0],
                    align_to_back_at=group["anchor"],
                ))
            else:
                # The shorter cabinet run can slide back to the return.
                move(group, dz=0.11)
    # The fitted export used the former 1.25 plan multiplier. Both endpoints
    # are metres across per parcel unit. Wider rooms retain the original pose.
    return dict(across_range=[ACROSS_M / 1.25, ACROSS_M], placements=moves)


def fitted_assemblies(shell, fitted, nodes):
    """Recover the metre axes that the fitted export mapped into its source parcel."""
    if shell["sha256"] != fitted["house_sha256"]:
        raise ValueError("Fitted room and collision source disagree")
    indices = {old: new for new, old in enumerate(fitted["replaced_boxes"])}
    assemblies = []
    for group in shell["metric_assemblies"]:
        # The built-in kitchen mixes replacement and original cabinets. Only rigid
        # groups replaced in full have one new frame for all their parts.
        if not group["boxes"] or not all(i in indices for i in group["boxes"]):
            continue
        first = group["boxes"][0]
        lo, hi = shell["boxes"][first]
        corners = fitted["boxes"][indices[first]]
        axes = [
            [(p - q) / (hi[i] - lo[i]) for p, q in zip(corners[j], corners[0])]
            for i, j in enumerate((1, 3, 4))
        ]
        anchor = [(p + q) / 2 for p, q in zip(corners[0], corners[5])]
        anchor[1] = group["anchor"][1]
        names = set(group["components"])
        if "oak-dining-table" in names:
            names.update(("Folded striped kitchen linen", "Hand-thrown mixing bowl"))
        components = sorted(
            n["name"] for n in nodes if n["name"].partition(" - ")[0] in names
        )
        if not components or len(set(components)) != len(components):
            raise ValueError("Missing or duplicate fitted assembly meshes")
        assemblies.append(dict(anchor=anchor, components=components,
                               boxes=[indices[i] for i in group["boxes"]], parcel_axes=axes))
    return assemblies


def verified_model(path, manifest):
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Source changed at {path}")
    return model


def update(path, manifest, indent, check):
    result = (json.dumps(manifest, indent=indent) + "\n").encode()
    if result != path.read_bytes():
        if check:
            raise ValueError(f"Stale placement data in {path}")
        path.write_bytes(result)


def refresh(check):
    builds = Path(__file__).resolve().parents[2] / "public/assets/buildings"
    photo = builds / "beaver-terrace/finishes/patina/furniture/photo"
    for folder in (photo.parent, photo):
        path = folder / "terrace.provenance.json"
        shell = json.loads(path.read_bytes())
        verified_model(folder / "terrace.glb", shell)
        shell["metric_portal"] = entrance(shell["door"])
        shell["clearance"] = clearance(shell, folder == photo)
        update(path, shell, 1, check)
    directory = photo / "fitted-dining"
    path = directory / "fitted-room.provenance.json"
    fitted = json.loads(path.read_bytes())
    data = verified_model(directory / "fitted-room.glb", fitted)
    size, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON":
        raise ValueError("Missing fitted geometry table")
    nodes = json.loads(data[20:20 + size])["nodes"]
    fitted["metric_assemblies"] = fitted_assemblies(shell, fitted, nodes)
    fitted["clearance"] = clearance(fitted, True, fitted=True)
    update(path, fitted, 2, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    refresh(parser.parse_args().check)
