# SPDX-License-Identifier: Apache-2.0
"""Pose and tread observations for the studio's one-second level walk."""
from math import acos, degrees, hypot, isfinite
from statistics import fmean


def _bend(hip, knee, ankle):
    # Match eo-agents pose_edit::knee_bend_deg. Straight is zero degrees.
    thigh = [k - h for h, k in zip(hip, knee)]
    shin = [a - k for k, a in zip(knee, ankle)]
    length = hypot(*thigh) * hypot(*shin)
    if not length:
        raise ValueError("Zero-length leg segment")
    cosine = sum(a * b for a, b in zip(thigh, shin)) / length
    return degrees(acos(max(-1, min(1, cosine))))


def _range(track, ticks):
    if not ticks:
        return None
    lo = min(ticks, key=track.__getitem__)
    hi = max(ticks, key=track.__getitem__)
    return dict(min=round(track[lo], 3), min_tick=lo, max=round(track[hi], 3), max_tick=hi)


def _spans(ticks):
    spans = []
    for tick in ticks:
        if spans and spans[-1][1] + 1 == tick:
            spans[-1][1] = tick
        else:
            spans.append([tick, tick])
    return spans


def _landing(track):
    halves = [range(31), range(30, 61)]
    changes = [b - a for a, b in zip(track, track[1:])]
    peak = max(range(60), key=lambda t: abs(changes[t]))
    return dict(half_ranges_mm=[_range(track, ticks) for ticks in halves],
                excursions_mm=[round(max(track[t] for t in ticks) - min(track[t] for t in ticks), 3)
                               for ticks in halves],
                max_step_mm=round(abs(changes[peak]), 3), max_step_end_tick=peak + 1,
                drop_38_to_42_mm=round(track[38] - track[42], 3))


def measure(frames):
    """Read the 61 native pose receipts without the duplicate replay sample."""
    ticks = range(61)
    if [f["tick"] for f in frames] != list(ticks):
        raise ValueError("Expected consecutive ticks 0 through 60")
    pelvis, contacts = [], []
    hips_y, head_y = [], []
    knees = ([], [])
    sides = ("Left", "Right")
    for f in frames:
        t = f["tick"]
        if f["speed_m_s"] != 1.30 or f["heading_deg"] != 0:
            raise ValueError(f"Expected a straight 1.30 m/s walk at tick {t}")
        xyz = {j["name"]: j["xyz"] for j in f["joints"]}
        if any(len(p) != 3 or not all(map(isfinite, p)) for p in xyz.values()):
            raise ValueError(f"Invalid joint coordinates at tick {t}")
        # studio.rs groups tread by bind X, left first. Check posed anatomy
        # independently. Camera side and screen X do not define laterality.
        if xyz["LeftUpLeg"][0] <= xyz["RightUpLeg"][0]:
            raise ValueError(f"Expected actor left along stage +X at tick {t}")
        left, right = f["tread"]["touching"]
        contacts.append((bool(left), bool(right)))
        # trace() has already applied the instance scale and translation.
        pelvis.append(1000 * xyz["Hips"][0])
        hips_y.append(1000 * xyz["Hips"][1])
        head_y.append(1000 * xyz["Head"][1])
        for i, side in enumerate(sides):
            knees[i].append(_bend(xyz[side+"UpLeg"], xyz[side+"Leg"], xyz[side+"Foot"]))

    center = fmean(pelvis)
    result = dict(
        method="60 Hz, inclusive tick pairs. Contact requires an indexed tread vertex. "
               "Hips X is positive left. Toward is signed from the sample mean toward the sole "
               "supporting side. Knee bend is zero when straight.",
        pelvis_x_mm=_range(pelvis, ticks),
        pelvis_mean_x_mm=round(center, 3),
        pelvis_excursion_mm=round(max(pelvis) - min(pelvis), 3),
        pelvis_y=_landing(hips_y),
        head_y=_landing(head_y),
        double_support_ticks=_spans(t for t in ticks if all(contacts[t])),
        no_support_ticks=_spans(t for t in ticks if not any(contacts[t])),
    )
    for i, side in enumerate(sides):
        stance = [t for t in ticks if contacts[t][i]]
        single = [t for t in stance if not contacts[t][1-i]]
        swing = [t for t in ticks if not contacts[t][i]]
        sign = 1 if i == 0 else -1
        toward = [sign * (x - center) for x in pelvis]
        result[side.lower()] = dict(
            single_support_ticks=_spans(single),
            swing_ticks=_spans(swing),
            single_support_toward_mm=_range(toward, single),
            mean_toward_mm=round(fmean(toward[t] for t in single), 3) if single else None,
            knee_bend_deg=dict(
                stance=_range(knees[i], stance), single_support=_range(knees[i], single),
                swing=_range(knees[i], swing),
            ),
        )
    return result
