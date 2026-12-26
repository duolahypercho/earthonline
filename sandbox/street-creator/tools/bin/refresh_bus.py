"""Transfer a checked 450-frame reference to a new, independently solved road.

Only the original geometry is eligible for the captured-reference regression.
For a new export, carry its measured contact and surface deltas into the old
frames. This code deliberately does not call the schedule under test.
"""
import numpy as np


def road_axes(forward, grade):
    up = np.column_stack([-grade, np.ones(len(grade))])
    up /= np.linalg.norm(up, axis=1)[:, None]
    nose = np.column_stack([forward, np.sum(forward * grade, axis=1)])
    nose /= np.linalg.norm(nose, axis=1)[:, None]
    return np.stack([np.cross(up, nose), up, nose], axis=2)


def hub_distance(position, axes, roll, travel, pivot, rear, wheel):
    offset = pivot - rear
    if wheel.startswith("R"):
        x, y, z = offset
        c, s = np.cos(roll), np.sin(roll)
        offset = np.column_stack([c*x + s*y, c*y - s*x, np.full(len(c), z)])
    else:
        offset = np.broadcast_to(offset, position.shape)
    hub = position + (axes @ offset[:, :, None])[:, :, 0]
    hub[:, 2] += travel
    steps = np.linalg.norm(np.diff(hub, axis=0), axis=1)
    assert np.all(steps > 0)
    return np.r_[0., np.cumsum(steps)]


def refresh(original, fresh, old_field, field, parts, pivots, reference):
    """Return reference frames derived from geometry only, plus an audit summary."""
    before, after = original["poses"], fresh["poses"]
    assert len(before) == len(after) == 435 and len(reference) == 450
    assert original["vehicle"] == fresh["vehicle"]
    assert [f["frame"] for f in reference] == list(range(450))
    for i, (a, b) in enumerate(zip(before, after)):
        assert a["index"] == b["index"] == i
        assert a["rear_axle_xyz"][:2] == b["rear_axle_xyz"][:2]
        assert a["heading_xy"] == b["heading_xy"]
        assert a["steering_deg"] == b["steering_deg"]
    path = np.array([p["rear_axle_xyz"][:2] for p in before])
    distance = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    stations = np.asarray([f["distance_m"] for f in reference])
    assert np.all(np.diff(distance) > 0.)
    assert np.allclose(stations, np.linspace(0., distance[-1], 450), rtol=0., atol=1e-8)

    def interpolate(poses, field_name, component=None):
        values = [p[field_name] if component is None else p[field_name][component] for p in poses]
        return np.interp(stations, distance, values)

    position = np.array([f["rear_axle_xyz"] for f in reference])
    new_position = position.copy()
    new_position[:, 2] += (interpolate(after, "rear_axle_xyz", 2)
                           - interpolate(before, "rear_axle_xyz", 2))
    heading = np.array([f["forward_xy"] for f in reference])
    old_grade = np.array([f["grade_xy"] for f in reference])
    grade_delta = np.column_stack([interpolate(after, "grade_xy", k)
                                   - interpolate(before, "grade_xy", k) for k in range(2)])
    old_axes = road_axes(heading, old_grade)
    new_axes = road_axes(heading, old_grade + grade_delta)
    offset = np.array([0., 1., 4.5])
    aim = np.array([f["target_xyz"] for f in reference])
    new_aim = aim + (new_position - position) + (new_axes - old_axes) @ offset

    eye = np.array([f["camera_xyz"] for f in reference])
    new_eye = eye.copy()
    dz = field.sample(eye[:, :2])[0] - old_field.sample(eye[:, :2])[0]
    assert np.isfinite(dz).all()
    weights = np.exp(-.5 * (np.arange(-12, 13)/4.)**2)
    new_eye[:, 2] += np.convolve(np.pad(dz, 12, mode="edge"), weights/weights.sum(), "valid")

    rear, meshes = parts
    old_roll = np.radians(interpolate(before, "rear_roll_deg"))
    new_roll = np.radians(interpolate(after, "rear_roll_deg"))
    spins = {}
    for wheel, pivot in pivots.items():
        bands = [mesh.reshape(-1, 3) for name, mesh in meshes
                 if name.startswith("Tyre_") and name.endswith(wheel)]
        assert bands
        tyre = np.vstack(bands)
        radius = np.linalg.norm((tyre - pivot)[:, 1:], axis=1).max()
        assert radius > 0.
        old_distance = hub_distance(position, old_axes, old_roll,
                                    interpolate(before, "axle_suspension_m", wheel), pivot, rear, wheel)
        new_distance = hub_distance(new_position, new_axes, new_roll,
                                    interpolate(after, "axle_suspension_m", wheel), pivot, rear, wheel)
        spins[wheel] = np.asarray([f["spin_rad"][wheel] for f in reference]) + (
            new_distance - old_distance) / radius

    frames = [dict(rear_axle_xyz=new_position[i], target_xyz=new_aim[i], camera_xyz=new_eye[i],
                   spin_rad={k: v[i] for k, v in spins.items()}) for i in range(len(reference))]
    report = dict(frames=len(frames), poses=len(before),
                  peak_axle_height_delta_m=float(np.abs(new_position - position).max()),
                  peak_aim_delta_m=float(np.abs(new_aim - aim).max()),
                  peak_camera_height_delta_m=float(np.abs(new_eye - eye).max()),
                  peak_spin_delta_rad=float(max(abs(f["spin_rad"][k] - reference[i]["spin_rad"][k])
                                                 for i, f in enumerate(frames) for k in pivots)))
    return frames, report
