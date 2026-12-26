"""Bind a street inspection to the same pavement and camera as the walk."""
import hashlib
import json
from pathlib import Path


def proof_for(blob, expected, *, animated):
    data = json.loads(blob)
    route = data.get("proof", {})
    if (route.get("street_sha256") != expected["street.glb"]
            or route.get("camera_path_sha256") != expected["camera_path.json"]):
        raise ValueError("Vehicle check was made for another street or walking route")
    source = route.get("source_file")
    if not source or source != Path(source).name or not route.get("source_sha256"):
        raise ValueError("Missing source for vehicle check")
    if ("motion" in data) != animated:
        raise ValueError("Unexpected vehicle playback mode")
    if animated:
        motion = data["motion"]
        if (motion.get("street_sha256") != expected["street.glb"]
                or motion.get("source_sha256") != route.get("source_sha256")):
            raise ValueError("Vehicle motion belongs to another street or vehicle check")
        if motion.get("fps") != 30 or len(motion.get("frames", [])) < 2:
            raise ValueError("Incomplete vehicle playback")
    return route


def verify(path, expected, signature):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != signature:
        raise ValueError("Changed vehicle inspection file " + path.name)
    return proof_for(blob, expected, animated=path.name.endswith(".motion.json"))
