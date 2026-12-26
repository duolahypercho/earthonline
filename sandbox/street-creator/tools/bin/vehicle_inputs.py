"""Bind inspection sidecars to one local street cook and its checked sources."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
SCENE_INPUTS = ("metadata.json", "street.glb", "terrain_skirt.glb", "horizon.glb",
                "props.json", "buildings.json", "camera_path.json", "frontage.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_label(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Invalid label: {name}")
    return name


def export(label, site, scene=None):
    folder = ROOT / "check" / local_label(label) / f"place_{site:02}"
    assert folder.resolve().parents[1] == ROOT / "check"
    assert read(folder / "cpu_verify.json")["verdict"] == "PASS"
    if scene is not None:
        scene = scene.resolve()
        if scene.name == "scene.blend":
            scene = scene.parent
        assert scene.parent.parent == ROOT / "render" and scene.name == folder.name
        assert (scene / "scene.blend").is_file()
        used = Path(read(scene / "scene_audit.json")["export_dir"]).resolve()
        assert used.parents[1] == ROOT / "check" and used.name == folder.name
        for name in SCENE_INPUTS:
            assert digest(used / name) == digest(folder / name), name
    return folder


def output_dir(path):
    folder = path.resolve()
    if LOGS not in folder.parents:
        raise ValueError("Fresh sidecars require an output subfolder under logs")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def provenance(folder, source):
    return dict(label=folder.parent.name, source_file=source.name,
                source_sha256=digest(source), street_sha256=digest(folder / "street.glb"),
                camera_path_sha256=digest(folder / "camera_path.json"))


def check_sedan_motion(label, scene, path):
    """Verify the fresh sidecar and its current scene before a replay."""
    folder = export(label, 1, scene)
    path = path.resolve()
    assert LOGS in path.parents and path.name == "place_01.motion.json"
    check = read(path)
    receipt = check["proof"]
    source, pair = pair_source(label, LOGS / receipt["source_file"])
    assert receipt == provenance(folder, source)
    assert check["origin"] == read(folder / "metadata.json")["origin_game_xyz"]
    assert check["sha256"] == pair["vehicle"]["sha256"]
    assert check["asset"] == pair["vehicle"]["asset"]
    assert check["wheelbase_m"] == pair["vehicle"]["wheelbase_m"]
    motion = check["motion"]
    assert motion["source_sha256"] == receipt["source_sha256"]
    assert motion["street_sha256"] == receipt["street_sha256"]
    assert motion["camera_source"] == "grounded-tracking" and motion["eye_height_m"] == 1.65
    assert motion["camera_sha256"] == camera_digest(motion["frames"])
    assert motion["clearance_m"] > .4 and motion["between_cars_m"] > .3
    assert motion["max_tread_error_m"] < .003
    assert len(motion["frames"]) == 301 and motion["fps"] == 30
    return check


def camera_digest(frames):
    data = json.dumps([frame[:6] for frame in frames], separators=(",",":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def pair_source(label, proof):
    source = proof.resolve() if proof else LOGS / f"pair-{local_label(label)}-01.json"
    assert source.parent == LOGS and source.name.startswith("pair-") and source.name.endswith("-01.json")
    data = read(source)
    accepted = read(ROOT / "render/atCrossing/place_01/car_scale.json")
    assert data["passage"] and data["vehicle"] == accepted["vehicle"]
    assert data["way"] == "37610422" and data["body_clearance_m"] > .4 and data["between_cars_m"] > .3
    return source, data


def bus_proof_file(label, category="playback"):
    binding = LOGS / f"bus-proof-{local_label(label)}.json"
    series = "centerLock"
    if binding.is_file():
        selected = read(binding)
        series = local_label(selected["series"])
        assert selected["label"] == label
        assert selected["sha256"] == digest(LOGS / f"route-crosscheck-playback-{series}-{label}-03.json")
    return LOGS / f"route-crosscheck-{category}-{series}-{label}-03.json"


def bus_source(label, folder):
    source = bus_proof_file(label)
    route = read(source)
    assert route["site"] == folder.name and route["label"] == label
    assert route["street_sha256"] == digest(folder / "street.glb")
    assert route["body"]["body"]["outside_m2"] == 0 and route["minimum_vertical_clearance_m"] > 0
    station = LOGS / route["motion_file"]
    assert station.resolve().parent == LOGS
    contact = bus_proof_file(label, "contacts")
    overhead = bus_proof_file(label, "overhangs")
    assert digest(station) == route["motion_sha256"]
    assert digest(contact) == route["contact_sha256"]
    assert digest(overhead) == route["overhang_sha256"]
    samples = route["poses"]
    assert len(samples) == 435
    assert [p["index"] for p in samples] == list(range(435))
    for p in samples:
        assert max(p["tread_gap_m"].values()) <= .012
        assert max(abs(v) for v in p["axle_suspension_m"].values()) <= .075
        assert set(p["ground_tags"].values()) <= {"asphalt", "junction_pad", "gutter"}
    old = read(ROOT / "render/busFinalWide/place_03/bus_96.json")
    assert route["vehicle"]["sha256"] == old["sha256"]
    assert abs(route["vehicle"]["wheelbase"] - old["wheelbase_m"]) < 1e-5
    repo = Path(read(ROOT / "repo.local.json")["asset_root"])
    assert digest(repo / old["asset"]) == old["sha256"]
    assert samples[96]["rear_axle_xyz"][:2] == old["rear_axle_xyz"][:2]
    assert samples[96]["heading_xy"] == old["heading_xy"]
    return source, route, old
