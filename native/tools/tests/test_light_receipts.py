"""Functional checks for the native fixed-light receipt verifier."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import light_receipts as check


def save(path, value):
    path.write_text(json.dumps(value))


def replace(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    save(path, data)


def fixture(root, reference=False):
    poses = [{"name": "street", "time_of_day": 14}, {"name": "shop", "time_of_day": 22}]
    (root / "capture").mkdir(parents=True)
    camera = root / "capture/shots.json"
    save(camera, poses)
    args = ["--shots", "plan", "--play-look", "--light-samples", "--scene-light-capture",
            "--virtual-shadow-maps", "--no-restir-di" if reference else "--restir-di"]
    save(root / "inputs.json", dict(args=args, commits={"test": "a"*40},
         camera=dict(path="capture/shots.json", sha256=hashlib.sha256(camera.read_bytes()).hexdigest()),
         light_check=dict(reference=reference, frames=72, poses=["street", "shop"], probes="renderer defaults")))
    receipts = []
    for i, spec in enumerate(poses):
        name = spec["name"]
        frame = (i+1)*72
        entry = dict(name=name, frame=frame)
        receipts.append(entry)
        # Grayscale ramp. The first stored PFM row is the bottom of the image.
        add = 0 if reference else 2
        values = [float(x + add) for x in range(100)]
        pfm = b"PF\n10 10\n-1.0\n" + b"".join(struct.pack("<fff", v, v, v) for v in values)
        (root / (name+".scene.pfm")).write_bytes(pfm)
        (root / (name+".png")).write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 10, 10))
        luminance = {f"p{q:02d}": values[math.floor(99*q/100+0.5)] for q in (1, 10, 50, 90, 99)}
        scene = dict(source="10x10 Rgba16Float mips 1", frames_noted=frame, png=name+".png",
                     cd_per_unit=1, luminance_cd_m2=dict(n=100, **luminance))
        save(root / (name+".scene.json"), scene)
        sample = dict(stride=8, candidates=30, mapped=27, misses=3, overflow=1)
        counters = dict(plans=72, requested=76, mapped=68, unmapped=8, allocations=5,
                        invalidated=3, evicted=1, static_redraws=8, static_reuse=60,
                        posed_redraws=68, receipts=70, depth_samples=sample)
        pages = dict(active=True, allocated=True, fallback_reason="projected_c0_overlap",
                     mapped=1, requested=2, totals=dict(counters, held=4),
                     shot=dict(counters, held_before=3, held_after=4))
        taa = dict(frames=72, fixed_frames=72, scene_light=scene, feedback=dict(virtual_shadow_maps=pages))
        full_pixels = [[5, 5], [5, 8], [3, 8], [8, 8]]
        half_pixels = [[3, 3], [3, 4], [1, 4], [4, 4]]
        layer = dict(size=[10, 10], side=1, patches=[dict(pixel=p, origin=p, rgba=[1, 0, 0, .5]) for p in full_pixels])
        samples = dict(frame=frame, uv=check.UV, layers=dict(normal=layer, diffuse_factor=layer, resolved=layer))
        masks = dict(frame=frame, count=4, opaque=15, glass=0, no_primary=0,
                     opaque_with_response=15, nonzero_di_texel=None)
        sources = dict(attempted=1, kept=1, overflow=0, capacity=1024, eligible=1,
                       eligible_words=[1], eligible_by_kind={"0": 1}, clustered_eligible=1,
                       unclustered_eligible=0)
        routes = dict(active=not reference, fallback_reason="disabled" if reference else None,
                      path="clustered" if reference else "stochastic", source_list="sky_frame",
                      eligible_diffuse_routes=dict(stochastic=0 if reference else 15,
                                                   clustered=15 if reference else 0, path_trace=0))
        if reference:
            entry.update(reference=True)
        else:
            masks.update(nonzero_di_texel=15)
            samples["layers"]["restir_diffuse"] = dict(size=[5, 5], side=1,
                patches=[dict(pixel=p, origin=p, rgba=[2, 2, 2, 1]) for p in half_pixels])
            size = [5, 5, 10, 10]
            views = []
            data = bytearray()
            for index in range(72):
                views.append(dict(active=[10, 10], allocation=[10, 10], previous=[10, 10],
                                  had_history=index > 0, parity=index%2))
                data.extend(bytes(144) + struct.pack("<5I", *size, i*72+index)
                            + bytes(44) + struct.pack("<I", 1) + bytes(64))
            data.extend(bytes(8*4*64))
            path = root / (name+".restir.bin")
            path.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            taps = [[2, 2], [2, 4], [1, 4], [4, 4]]
            entry.update(sha256=sha, schema="restir-shot-v1", probes=taps, min_lights=1, max_lights=1)
            routes.update(dispatch=frame-1, active_size=[10, 10], allocation_size=[10, 10],
                          ordered=False, fresh_pick=False, final_visibility=False)
            taa["restir_inputs"] = dict(counts=[1]*72, views=views, first_seed=i*72, file=path.name,
                bytes=len(data), sha256=sha, source="standalone_restir_di", scene_frame=frame,
                frames=72, size=size, half_xy=taps, ordered_proposals=False, split_direct=False,
                schema="restir-shot-v1", merged=False, final_visibility=False, sample_from=65,
                final_list=sources)
        direct = dict(routes=routes, receiver_probes=masks, sky_frame=sources,
                      local_atlas=dict(active=False, fallback_reason="disabled"),
                      source_status="standalone_inactive" if reference else "sky_frame",
                      vsm=dict(active=True, fallback_reason="projected_c0_overlap", mapped=1))
        save(root / (name+".json"), dict(name=name, file=name+".png", input=spec, weather="clear",
            time_of_day=spec["time_of_day"], resolved=dict(eye=[i, 2, 3], yaw_rad=0, pitch_rad=0, fov_y_deg=60),
            taa=taa, light_samples=samples, light_lists=dict(gathered_by_kind={"0": 1}),
            direct_lighting=direct))
    save(root / "light-check.json", receipts)
    return root


class LightingReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.on = fixture(Path(tmp.name) / "on")
        self.off = fixture(Path(tmp.name) / "off", reference=True)
        self.path = self.on / "shop.json"

    def test_two_poses_full_and_half_addressing_and_bottom_row(self):
        result = check.verify(self.on, self.off)
        street, shop = result["poses"]
        for got, expected in zip(street["shot"]["linear"]["probes_cd_m2"], [47, 17, 15, 20]):
            self.assertAlmostEqual(got, expected, places=12)
        self.assertEqual(shop["shot"]["frame"], 144)
        self.assertAlmostEqual(shop["linear_difference_cd_m2"]["mean_signed"], 2)
        self.assertEqual(shop["shot"]["vsm"]["returned_depth_samples"]["misses"], 3)
        self.assertEqual(shop["shot"]["vsm"]["fallback"], "projected_c0_overlap")
        self.assertFalse(shop["against"]["lights"]["active"])

    def test_unavailable_vsm_does_not_claim_zero_misses(self):
        def edit(row):
            fallback = dict(active=False, fallback_reason="atlas_too_small")
            row["taa"]["feedback"]["virtual_shadow_maps"] = dict(fallback, allocated=False, shot=None)
            row["direct_lighting"]["vsm"] = dict(fallback, mapped=None)
        replace(self.path, edit)
        pages = check.verify(self.on)["poses"][1]["shot"]["vsm"]
        self.assertTrue(pages["requested"])
        self.assertFalse(pages["active"])
        self.assertNotIn("returned_depth_samples", pages)
        self.assertEqual(pages["fallback"], "atlas_too_small")

    def test_reject_cross_frame_stale_masks_wrong_pixel_and_bad_counts(self):
        original = self.path.read_bytes()
        for key, edit in [
            ("frame", lambda r: r["light_samples"].update(frame=72)),
            ("scene", lambda r: r["taa"]["restir_inputs"].update(scene_frame=72)),
            ("dispatch", lambda r: r["direct_lighting"]["routes"].update(dispatch=0)),
            ("camera", lambda r: r["input"].update(name="street")),
            ("parity", lambda r: r["taa"]["restir_inputs"]["views"][5].update(parity=0)),
            ("receiver", lambda r: r["direct_lighting"]["receiver_probes"].update(opaque=31)),
            ("ownership", lambda r: r["direct_lighting"]["routes"]["eligible_diffuse_routes"].update(clustered=1)),
            ("eligible", lambda r: r["direct_lighting"]["sky_frame"].update(eligible_words=[2])),
            ("sample", lambda r: r["light_samples"]["layers"]["restir_diffuse"]["patches"][0].update(pixel=[2, 2])),
            ("page", lambda r: r["taa"]["feedback"]["virtual_shadow_maps"]["shot"].update(mapped=66)),
            ("miss", lambda r: r["taa"]["feedback"]["virtual_shadow_maps"]["shot"]["depth_samples"].update(misses=4)),
            ("active", lambda r: r["direct_lighting"]["vsm"].update(active=False)),
        ]:
            with self.subTest(key=key):
                self.path.write_bytes(original)
                replace(self.path, edit)
                with self.assertRaises(ValueError):
                    check.verify(self.on)

    def test_corrupt_linear_payload_and_stale_di(self):
        path = self.on / "street.scene.pfm"
        old = path.read_bytes()
        for bad in [old[:-4], old[:-4] + struct.pack("<f", float("nan")),
                    (self.off / path.name).read_bytes(), old.replace(b"-1.0", b"+1.0")]:
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                check.verify(self.on)
        path.write_bytes(old)
        (self.off / "shop.restir.bin").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "stochastic"):
            check.verify(self.off)

    def test_merged_fresh_picks_and_rehashed_incorrect_header(self):
        shot = json.loads(self.path.read_text())
        di = shot["taa"]["restir_inputs"]
        source = self.on / di["file"]
        data = source.read_bytes()
        # One ranked input slot per frame and a single fresh tap per probe.
        ranked = bytearray(b"".join(data[i*276:(i+1)*276] + bytes(4) for i in range(72)))
        ranked.extend(bytes(8*4*32))
        di.update(ordered_proposals=True, merged=True, split_direct=True, schema="restir-shot-v4")
        direct = shot["direct_lighting"]
        direct["source_status"] = "merged_list_requires_restir_inputs"
        direct["routes"].update(path="split_direct", source_list="merged_dynamic", fresh_pick=True, ordered=True)
        # Distinct raw lists cannot be interpreted as stable lamp identities.
        di["final_list"].update(eligible=0, eligible_words=[0], eligible_by_kind={})

        def update():
            source.write_bytes(ranked)
            di.update(bytes=len(ranked), sha256=hashlib.sha256(ranked).hexdigest())
            save(self.path, shot)
            replace(self.on / "light-check.json", lambda r: r[1].update(sha256=di["sha256"], schema=di["schema"]))

        update()
        lights = check.verify(self.on)["poses"][1]["shot"]["lights"]
        self.assertEqual(lights["submitted_di"]["eligible"], 0)
        self.assertEqual(lights["sky"]["eligible"], 1)
        ranked[208] = 0
        update()
        with self.assertRaisesRegex(ValueError, "DI frame header"):
            check.verify(self.on)

    def test_missing_completion_keeps_fallback_diagnostic(self):
        (self.on / "light-check.json").unlink()
        replace(self.path, lambda r: r["direct_lighting"]["routes"].update(
            active=False, fallback_reason="ray_queries_unavailable"))
        with self.assertRaisesRegex(ValueError, "ray_queries_unavailable"):
            check.verify(self.on)

    def test_reject_mismatched_pose_or_release(self):
        replace(self.off / "shop.json", lambda r: r["resolved"].update(yaw_rad=.3))
        with self.assertRaisesRegex(ValueError, "camera"):
            check.verify(self.on, self.off)
        replace(self.off / "inputs.json", lambda r: r["commits"].update(test="b"*40))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            check.verify(self.on, self.off)


if __name__ == "__main__":
    unittest.main()
