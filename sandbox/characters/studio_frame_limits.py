# SPDX-License-Identifier: Apache-2.0
"""Review one final native studio pose, with optional endpoint speed.

Pass raw receipts from one take in capture order. A complete review covers
the current pose and the supplied interval, never unobserved ticks or snap.
Without rotations the available elbow and knee angles are unsigned.
"""
import math

import studio_angle_checks as angles
import studio_limit_checks as limits



# Review the fitted arm independently of the existing native limits. None
# means the evidence cannot support that reading, never a neutral sample.
_ELBOW_REVIEW_DEG = 18.


def _arm_unknown(reason, palmar=None):
    return dict(wrist_palmar_deg=palmar, elbow_side_deg=None, elbow_departure_deg=None,
                rest_flex_deg=None, classification="unavailable", reason=reason,
                review_above_deg=_ELBOW_REVIEW_DEG)


def _arm_reading(side, parents, actor, fit, native):
    """Positive wrist bend points into the palm on either hand.

    Positive elbow side points along upper × forearm in the fitted rest
    pose, carried by the upper arm. Departure is the unsigned angle of
    the current forearm out of that plane. This is a rig review signal,
    independent of the elbow flexion gate and of clinical joint axes.
    """
    a = 10 if side == "left" else 29
    hand = a + 2
    bend = native.get(side + "_wrist_bend_deg")
    palmar = None
    if bend is not None and all(parents[hand+j] == hand for j in (4, 7, 13)):
        # The native normal is forearm × radius on both sides. Its
        # right-hand sign is opposite to hand_local_basis in pose_pool.
        palmar = bend if side == "left" else -bend

    def unknown(why):
        return _arm_unknown(why, palmar)

    local = actor["local_xyzw"]
    if local is None or actor["rotation"] is None:
        return unknown("Missing fitted rotations")
    if not isinstance(fit, str) or len(fit) != 64 or any(c not in "0123456789abcdefABCDEF" for c in fit):
        return unknown("Missing fitted identity")
    if parents[a-1] != 3 or any(parents[j] != j-1 for j in (a, a+1, hand)):
        return unknown("Unexpected fitted arm chain")
    if any(abs(actor["stretch"][j])*1000. > angles.MAX_STRETCH_MM for j in (a+1, hand)):
        return unknown("Unreliable fitted arm lengths")

    p = actor["xyz"]
    upper = limits._unit(limits._sub(p[a+1], p[a]))
    lower = limits._unit(limits._sub(p[hand], p[a+1]))
    # Native local_xyzw stores parent-relative deltas from the fitted
    # bind. Remove the instance and ancestors in order. Both vectors
    # then live in the same upper-arm frame. Undo only the elbow delta
    # on the forearm to recover its rest direction.
    def inverse(q):
        x, y, z, w = limits._unit(q)
        return (-x, -y, -z, w)

    for q in (actor["rotation"], *local[:4], local[a-1], local[a]):
        qi = inverse(q)
        upper = limits._rotate(qi, upper)
        lower = limits._rotate(qi, lower)
    rest = limits._rotate(inverse(local[a+1]), lower)
    raw = limits._cross(upper, rest)
    if math.hypot(*raw) <= .1:
        return unknown("Fitted arm too straight or folded to define a rest plane")
    rest_flex = limits._angle(upper, rest)
    if rest_flex > limits.ELBOW[1]:
        return unknown("Implausible fitted rest bend")
    normal = limits._unit(raw)
    # The fitted plane must agree with the native forward-flexion
    # convention. A reversed or nearly longitudinal axis is ambiguous.
    lateral = math.hypot(upper[1], upper[2])
    if lateral <= .1 or -normal[0] < .5*lateral:
        return unknown("Fitted rest plane disagrees with the upper-arm hinge")
    signed = math.degrees(math.asin(max(-1., min(1., limits._dot(normal, lower)))))
    # Avoid classifying mathematically equal boundary angles differently
    # after a rotation or a mirror of the same pose.
    review = abs(signed) > _ELBOW_REVIEW_DEG and not math.isclose(abs(signed), _ELBOW_REVIEW_DEG)
    return dict(wrist_palmar_deg=palmar, elbow_side_deg=signed, elbow_departure_deg=abs(signed),
                rest_flex_deg=rest_flex, review_above_deg=_ELBOW_REVIEW_DEG,
                classification="review" if review else "typical",
                reason="Forearm departs from the fitted rest plane" if review else None)


def _unpack(data):
    if not isinstance(data, dict) or type(data.get("tick")) is not int:
        raise ValueError("Expected a raw receipt with an integer tick")
    rows = data.get("joints")
    if not isinstance(rows, (list, tuple)) or len(rows) != len(angles.NAMES):
        raise ValueError("Expected 55 final joint records")
    for i, (row, name) in enumerate(zip(rows, angles.NAMES)):
        if not isinstance(row, dict) or row.get("name") != name or "parent" not in row:
            raise ValueError(f"Expected {name} and its parent at joint {i}")
    actor = dict(id="pose", xyz=[j.get("xyz") for j in rows],
                 stretch=[j.get("stretch") for j in rows],
                 local_xyzw=data.get("local_xyzw"), rotation=data.get("instance_xyzw"))
    return data["tick"], [j["parent"] for j in rows], actor


def _pose(out, tick, parents, actor):
    issues = out["issues"]
    missing = [k for k in ("local_xyzw", "rotation") if actor[k] is None]
    if missing:
        fields = ["instance_xyzw" if k == "rotation" else k for k in missing]
        issues.append("Missing " + " and ".join(fields) +
                      ". Shoulders unverified, elbow and knee angles unsigned.")
        actor = dict(actor, local_xyzw=None)
    else:
        angles._rotation(actor["rotation"], f"instance at tick {tick}")
    frame = dict(tick=tick, people=[actor])
    check = limits.audit_limits([frame], [{"id": "pose"}], parents)["pose"]
    out["angles_deg"] = {k: v["min"] for k, v in check["ranges"].items() if k.endswith("_deg")}
    for side, count in check["uncertain_knee_sign"].items():
        if count:
            issues.append(f"{side.title()} knee direction uncertain. Flexion is unsigned.")
    for key in check["violations"]:
        value = out["angles_deg"][key]
        name = key[:-4].replace("_", " ").capitalize()
        if key.endswith("_wrist_excess_deg"):
            issues.append(f"{name.split()[0]} wrist exceeds coupled bend/deviation limit by {value:.2f}°.")
        else:
            lo, hi = check["ranges"][key]["limits"]
            issues.append(f"{name} {value:.2f}° outside {lo:.2f}° to {hi:.2f}°.")
    if missing:
        return
    # The single-sample core checks stretch without inventing a prior pose.
    audit = angles._audit_one([(tick, actor)], 60.)
    peak = audit["peak_stretch_mm"]
    if not math.isfinite(peak["value"]):
        raise ValueError("Non-finite bone length error")
    out["peak_stretch_mm"] = peak
    for row in audit["stretch_violations"]:
        issues.append(f"{row['joint']} length error {row['mm']:.4f} mm exceeds {angles.MAX_STRETCH_MM:g} mm.")
    out["complete"] = check["complete"]


def frame_check(data, previous=None):
    """Return display-ready diagnostics. Incomplete records never pass."""
    out = {"pass": False, "complete": False, "angles_deg": {}, "issues": [],
           "peak_stretch_mm": None, "peak_deg_s": None, "interval_ticks": None}
    out["arm_review"] = {s: _arm_unknown("Incomplete pose") for s in ("left", "right")}
    try:
        tick, parents, actor = _unpack(data)
        _pose(out, tick, parents, actor)
        for side in out["arm_review"]:
            try:
                out["arm_review"][side] = _arm_reading(side, parents, actor, data.get("fit"), out["angles_deg"])
            except (TypeError, ValueError, ArithmeticError, KeyError, IndexError):
                out["arm_review"][side] = _arm_unknown("Invalid fitted arm data")
        if previous is not None and out["peak_stretch_mm"] is not None:
            start, old_parents, old = _unpack(previous)
            if start >= tick:
                raise ValueError(f"Previous tick {start} must precede tick {tick}")
            if old_parents != parents or any(previous.get(k) != data.get(k)
                                              for k in ("subject", "model", "fit", "manifest")):
                raise ValueError("Previous receipt has a different subject, fit or skeleton")
            angles._rotation(old["rotation"], f"previous instance at tick {start}")
            # Studio captures can skip native ticks. Keep actual tick labels
            # and report only the shortest rotation over the elapsed interval.
            delta = tick - start
            pair = angles._audit_one([(start, old), (tick, actor)], 60. / delta)
            out["interval_ticks"] = delta
            out["peak_deg_s"] = pair["peak_deg_s"]
            for row in pair["speed_violations"]:
                out["issues"].append(f"{row['joint']} {row['deg_s']:.2f}°/s over ticks "
                                     f"{start}–{tick} exceeds {angles.MAX_DEG_S:g}°/s.")
        out["pass"] = out["complete"] and not out["issues"]
    except (TypeError, ValueError, ArithmeticError, KeyError, IndexError) as error:
        out["complete"] = False
        out["issues"].append(f"Review incomplete. {error}")
    return out
