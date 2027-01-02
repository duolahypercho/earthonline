"""The light volume and sky owner must agree on one matched visible composite."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import haze_pair as verify
if __package__:
    from .test_lumen_receipts import frozen_surfaces
else:
    from test_lumen_receipts import frozen_surfaces


def save(path, item):
    path.write_text(json.dumps(item))


def fixture(path, arm):
    frozen_surfaces(path, True, glass=True)
    load = verify.lumen.read
    camera = path / "capture" / "shots.json"
    poses = load(camera)
    poses[0]["weather"], poses[1]["weather"] = "fog", "clear"
    save(camera, poses)
    args = ["--devlogs", "--sync-capture", "--msaa", "1", "--lumen", "--lumen-hit-cache",
            "--one-light-cache", "--bounce-by-ray", "--ray-waves", "--surface-lighting",
            "--light-field", "--radiance-cache", "--lumen-screen-probes", "--no-dynamic-res",
            "--lit-fog", "1", "--no-lumen-haze" if arm == "control" else "--lumen-haze"]
    if arm == "software":
        args.append("--software-rays-only")
    meta = load(path / "inputs.json")
    meta["args"] += args
    meta["camera"]["sha256"] = verify.lights.digest(camera.read_bytes())
    save(path / "inputs.json", meta)
    for i, spec in enumerate(poses):
        frame = (i + 1) * 72
        source = path / (spec["name"] + ".json")
        shot = load(source)
        shot.update(input=spec, weather=spec["weather"])
        shot["command_line"][-2:-2] = args
        taa = shot["taa"]
        taa["water_ppr"] = dict(attached=True, draw_called=True, shot_frame=72, scene_frame=frame,
                                receiver_encoded=True, receiver_path="copy", active_size=[32, 18],
                                sea_copy=True, fogged=False, receiver_skipped=False)
        receipt = taa["lumen_evidence"]
        support = receipt["receivers"]
        support["thin_sheet_front"] = dict(valid=2, no_result=574, size=[32, 18])
        shot["rt"]["shot"]["reflect"] = dict(glass_traced_last_frame=True)
        status = dict(owner=verify.OWNER, on=True, active=True, fallback_reason=None, frames=72)
        volume = dict(state="measured", owner=verify.OWNER, cells=4, dims=[1, 2, 2], lit=2,
                      attenuated=3, lit_and_attenuated=1, transmission_range=[.6, 1],
                      sample=dict(cell=[0, 1, 0], linear_rgb=[.25, 0, .5], transmission=.6))
        if arm == "software":
            shot["rt"]["gi"].update(live=False, config=None)
            shot["rt"]["shot"].update(gi=dict(frames=0, traced_frames=0), reflect=dict(glass_traced_last_frame=False))
            passes = receipt["draw_submissions"]["passes"]
            for key in passes:
                passes[key] = passes["probe_visibility"].copy()
            receipt = taa["lumen_evidence"] = dict(status="no_surface_cache_or_gi", regional=False,
                shot_frame=72, draw_submissions=receipt["draw_submissions"])
            status.update(active=False, fallback_reason="no traced scene for this view", frames=0, frames_without_grids=72)
        elif arm == "control":
            support["translucency_volume"] = dict(state="unavailable", reason="disabled")
            status = None
        else:
            support["translucency_volume"] = volume
        keep = .75 if arm == "grid" else 1.
        samples = [dict(pixel=[x, y], before=[1, 1, 1], scatter=[.125, 0, 0], after=[keep+.125, keep, keep],
                        keep=keep, uses=1, distance=10, sea_stop=False, water_writers=0, water_rgb=None,
                        hdr_rgb=[1, 1, 1], glass_depth=0, glass_through=0)
                   for y in range(18) for x in range(32)]
        if i == 0:
            samples[0].update(sea_stop=True, water_writers=1, water_rgb=[1, 1, 1])
        elif arm != "software":
            samples[1].update(glass_depth=.5, glass_through=.5)
        receipt["haze_receivers"] = dict(state="recorded", sky_frame=4000+frame, shot_frame=72,
                                          size=[32, 18], samples=samples, haze=status)
        save(source, shot)


class HazePair(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.paths = [Path(work.name, arm) for arm in verify.ARMS]
        for path, arm in zip(self.paths, verify.ARMS):
            fixture(path, arm)

    def invoke(self, *paths):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            result = verify.main([str(p) for p in paths or self.paths])
        return result, json.loads(out.getvalue()) if out.getvalue() else {}, err.getvalue()

    def edit(self, arm, pose, mutate, expected=2):
        path = self.paths[arm] / (pose + ".json")
        data = verify.lumen.read(path)
        shot = data["taa"]["lumen_evidence"]
        mutate(data, shot, shot["haze_receivers"])
        original = path.read_bytes()
        try:
            save(path, data)
            code, report, err = self.invoke()
            self.assertEqual(code, expected, err or report)
        finally:
            path.write_bytes(original)

    def test_real_receiver_pair_not_only_an_active_volume(self):
        code, report, err = self.invoke()
        self.assertEqual(code, 0, err)
        self.assertEqual(report["observations"][0]["paired"], dict(water=1, glass=0))
        self.assertEqual(report["observations"][1]["paired"], dict(water=0, glass=1))
        self.assertEqual(self.invoke(*reversed(self.paths))[0], 2)
        self.edit(1, "grove", lambda d, s, r: d["resolved"].update(fov_y_deg=55))
        self.edit(1, "crowd", lambda d, s, r: d["command_line"].insert(1, "--extra-default"))
        self.edit(0, "grove", lambda d, s, r: s.pop("haze_receivers"))
        self.edit(0, "crowd", lambda d, s, r: s["receivers"].pop("translucency_volume"))

    def test_rejects_hidden_water_and_wrong_or_missing_copy(self):
        for change in (dict(water_writers=0, water_rgb=None), dict(water_writers=2, water_rgb=None),
                       dict(sea_stop=False), dict(hdr_rgb=[.25, 1, 1]), dict(distance=11)):
            with self.subTest(change=change):
                self.edit(1, "grove", lambda d, s, r: r["samples"][0].update(change), 1)
        self.edit(0, "grove", lambda d, s, r: d["taa"]["water_ppr"].update(receiver_encoded=False))
        self.edit(0, "grove", lambda d, s, r: d["taa"]["water_ppr"].update(scene_frame=71))

    def test_rejects_wrong_or_untraced_glass(self):
        self.edit(1, "crowd", lambda d, s, r: r["samples"][1].update(glass_depth=.625), 1)
        self.edit(1, "crowd", lambda d, s, r: r["samples"][1].update(glass_through=0))
        self.edit(0, "crowd", lambda d, s, r: s["receivers"]["trace_submissions"].update(ray_glass="disabled"))
        self.edit(0, "crowd", lambda d, s, r: s["receivers"].update(thin_sheet_front=None))

    def test_single_or_skipped_only_for_fallback(self):
        def skipped(d, s, record):
            record["haze"].update(fallback_reason="fog_pass_skipped", frames_skipped=1)
            for item in record["samples"]:
                item.update(uses=0, scatter=[0, 0, 0], after=item["before"])
        self.edit(2, "crowd", skipped, 0)
        self.edit(2, "grove", lambda d, s, r: r["haze"].update(fallback_reason="disabled"))
        self.edit(2, "crowd", lambda d, s, r: d["rt"]["gi"].update(live=True))
        self.edit(2, "crowd", lambda d, s, r: r["samples"][0].update(keep=.75, after=[.875, .75, .75]))
        self.edit(1, "crowd", lambda d, s, r: r["samples"][0].update(uses=0))

    def test_rejects_double_integration_bad_owner_missing_stale_or_off_grid(self):
        self.edit(0, "crowd", lambda d, s, r: r["haze"].update(owner="another fog pass"))
        self.edit(0, "grove", lambda d, s, r: r.update(shot_frame=71))
        self.edit(0, "grove", lambda d, s, r: r["samples"].pop())
        for change in (dict(pixel=[0, 0]), dict(uses=2), dict(uses=0),
                       dict(after=[.78125, .5625, .5625]), dict(keep=float("nan"))):
            with self.subTest(change=change):
                self.edit(0, "crowd", lambda d, s, r: r["samples"][1].update(change))


if __name__ == "__main__":
    unittest.main()
