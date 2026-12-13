"""Body controls in Rowan's unposed coordinate frame, in metres."""
from math import exp


def _ramp(lo, hi, x):
    t = max(0., min(1., (x - lo) / (hi - lo)))
    return t * t * (3 - 2*t)


def _bell(x, center, radius):
    return exp(-((x - center) / radius)**2)


def jaw_influence(y, z):
    # Put the motion into the tissue underneath the chin. Fall off before
    # reaching the collar or wrapping around the back of the skull.
    return _ramp(1.492, 1.546, y) * _ramp(-0.041, 0.066, z)


def _sleeve(a, y, z):
    """Radial motion perpendicular to the upper arm and forearm, fading at the cuff."""
    # Project onto the two bones. A soft transition protects the elbow crease
    # and keeps the folded patch and its stitching on the same displacement field.
    def segment(start, end, peak, spread):
        dx, dy, dz = (b - a for a, b in zip(start, end))
        x0, y0, z0 = a - start[0], y - start[1], z - start[2]
        t = (x0*dx + y0*dy + z0*dz) / (dx*dx + dy*dy + dz*dz)
        scale = _bell(t, peak, spread)
        return t, ((x0 - dx*t)*scale, (y0 - dy*t)*scale, (z0 - dz*t)*scale)

    shoulder = (0.185, 1.435, 0.)
    elbow = (0.412, 1.250, -0.014)
    wrist = (0.603, 1.061, 0.028)
    upper_t, upper = segment(shoulder, elbow, 0.47, 0.46)
    fore_t, fore = segment(elbow, wrist, 0.33, 0.36)
    bend = _ramp(0.85, 1.13, upper_t)
    envelope = _ramp(0.175, 0.258, a) * (1 - _ramp(0.61, 0.81, fore_t))
    return tuple(envelope * (0.19*(1-bend)*u + 0.16*bend*f) for u, f in zip(upper, fore))


def morphs(p, part):
    """Return displacements shared across coincident shell, trim and seam vertices."""
    if part not in ('coat', 'trousers', 'neck') or p[1] <= 0.17:
        return
    x, y, z = p
    a = abs(x)
    sign = 1 if x >= 0 else -1
    torso = (1 - _ramp(0.178, 0.284, a)) * (1 - _ramp(1.415, 1.492, y))
    front = _ramp(-0.060, 0.090, z)
    # Shape the lower ribs and the softer abdominal wall independently.
    # All these fields cross the jacket hem and the belt continuously.
    waist = torso * _bell(y, 1.103, 0.146)
    belly = torso * _bell(y, 1.065, 0.138)
    waist_dx = x * 0.184 * waist
    waist_dz = z * (0.10 * waist + 0.175 * front * belly)
    yield 'Waist', (waist_dx, 0., waist_dz)
    hips = torso * _bell(y, 0.895, 0.127)
    hip_dx = x * 0.133 * hips
    yield 'Hip width', (hip_dx, 0., z * 0.043 * hips)
    seat = _bell(y, 0.876, 0.094) * _bell(a, 0.079, 0.081)
    seat *= _ramp(0.018, 0.110, -z)
    yield 'Seat', (x * 0.041 * seat, 0.005 * seat, -0.024 * seat)

    if part == 'trousers':
        # Move away from each leg's local axis, pinning the inseam and
        # preserving the patella, cuff and ankle where the surface meets the shoe.
        above_cuff = _ramp(0.17, 0.255, y)
        shin = _bell(y, 0.347, 0.103) * above_cuff
        thigh = _bell(y, 0.70, 0.143) * (1 - _ramp(0.78, 0.92, y))
        radial = (a - 0.114 + 0.017 * _ramp(0.45, 0.80, y)) * _ramp(0.005, 0.084, a)
        calf_dx = sign * 0.19 * radial * shin
        calf_dz = (z + 0.005) * (0.23 - 0.12*front) * shin
        yield 'Calves', (calf_dx, 0., calf_dz)
        leg_dx = sign * radial * 0.18 * thigh + 0.54 * calf_dx
        leg_dz = (z - 0.008) * 0.174 * thigh + 0.55 * calf_dz
        yield 'Leg build', (leg_dx, 0., leg_dz)
        yield 'Lean muscle', (0.66*leg_dx - 0.18*waist_dx, 0.003*seat,
                              0.74*leg_dz - 0.012*seat + 0.004*thigh*front)
        yield 'Body fat', (0.90*waist_dx + 0.68*hip_dx + 0.66*leg_dx,
                           0., 1.16*waist_dz - 0.016*seat + 0.68*leg_dz)
        return

    # The scapulae sit wider than the sternum and slightly above the chest.
    chest = torso * _bell(y, 1.316, 0.114)
    pec = front * chest * _bell(a, 0.088, 0.084)
    blade = (1-front) * torso * _bell(y, 1.346, 0.121) * _bell(a, 0.105, 0.083)
    chest_dx = x * 0.095 * chest
    chest_dz = z * 0.083 * chest + 0.015 * pec
    yield 'Chest', (chest_dx, 0., chest_dz)
    yield 'Upper back', (x * 0.081 * blade, 0.002 * blade, -0.019 * blade)

    # Spread the clavicles across the deltoid, returning to the original
    # elbow position. A fixed wrist lets existing hand IK work at any build.
    cap = _ramp(0.051, 0.21, a) * (1 - _ramp(0.239, 0.419, a))
    cap *= _ramp(1.137, 1.360, y) * (1 - _ramp(1.449, 1.516, y))
    yield 'Shoulders', (sign*0.025*cap, 0.007*cap, z*0.067*cap)
    ax, ay, az = _sleeve(a, y, z) if a > 0.175 else (0., 0., 0.)
    yield 'Arm build', (sign*ax, ay, az)
    yield 'Lean muscle', (0.68*chest_dx + sign*(0.013*cap + 0.76*ax) - 0.18*waist_dx,
                          0.005*cap + 0.76*ay, 0.73*chest_dz - 0.012*blade + 0.76*az)
    yield 'Body fat', (0.90*waist_dx + 0.68*hip_dx + 0.44*chest_dx + sign*0.52*ax,
                       0.52*ay, 1.16*waist_dz + 0.40*chest_dz + 0.52*az - 0.016*seat)
