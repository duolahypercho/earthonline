"""Private play proof must reject a stale image and refuse any non-play host."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import editor_proof, proof


class EditorProofTests(unittest.TestCase):
    def test_editor_stops_only_its_own_host_on_completion_or_exception(self):
        import tempfile
        from unittest.mock import patch
        for error in (None, ValueError("missing frame")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as root:
                live = Path(root) / "private"
                live.mkdir()
                signal = live / "editor.finished"

                def inspect(host, report):
                    self.assertEqual(live, host)
                    self.assertFalse(signal.exists())
                    if error:
                        raise error

                with patch.object(editor_proof, "inspect", side_effect=inspect):
                    if error:
                        with self.assertRaisesRegex(ValueError, "missing frame"):
                            proof.inspect_editor(live, Path(root))
                    else:
                        proof.inspect_editor(live, Path(root))
                self.assertTrue(signal.is_file())
                self.assertFalse((Path(root) / signal.name).exists())

    def test_play_report_rejects_gpu_errors_even_after_ready_and_clean_exit(self):
        import io
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root, patch.object(proof, "inspect_play"):
            for message in ("gpu: uncaptured error: Validation Error", "gpu: device lost (Unknown)",
                            "car-sharp-reflections: the windows keep their maps: "
                            "pipeline initialization failed: Validation Error"):
                with self.subTest(message=message):
                    out = io.StringIO()
                    cmd = [sys.executable, "-c", "print('Earth live READY'); print(" + repr(message) + ")"]
                    with self.assertRaisesRegex(ValueError, "renderer"):
                        proof.play_report(cmd, root, {"EO_LIVE_DIR": root}, out, Path(root))
                    self.assertIn(message, out.getvalue())

    def test_guarded_pipeline_validation_cannot_pass_as_a_capability_fallback(self):
        # Real scoped errors. These are not accompanied by an uncaptured error.
        car = ("car-sharp-reflections: the windows keep their maps: "
               "pipeline initialization failed: Validation Error")
        glass = ("glass by material: the plain panes' shader did not build, they keep the general one: "
                 "Ok(Err(pipeline initialization failed: Validation Error")
        for message in (car, glass,
                        "  In Device::create_pipeline_layout, label = 'agent-car-glass-rays-layout'",
                        "  In Device::create_render_pipeline, label = 'draw-blend-rt-plain'",
                        "  In Device::create_compute_pipeline, label = 'agent-car-rt-maps'"):
            with self.subTest(message=message):
                self.assertTrue(proof.renderer_error(message + "\n"))
        for allowed in ("car-rt: off: no traced car draw available",
                        'query device {"reason":"hardware ray queries disabled by --software-rays-only"}',
                        'reflections {"reason":"ray queries unavailable","fallback":"screen reflections"}',
                        "car-sharp-reflections: the windows keep their maps: no acceleration structure binding available",
                        "build pipeline=(wgpu internal) Indirect draw validation pipeline kind=compute ok=true"):
            with self.subTest(allowed=allowed):
                self.assertFalse(proof.renderer_error(allowed + "\n"))

    def test_editor_preflight_uses_the_built_play_parser_before_taking_the_worker(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            wrapper = folder / "run-eo.sh"
            wrapper.touch()
            report = folder / "editor"
            args = ["--play", "--no-smooth-time", "--shadow-map", "2048"]
            with patch.object(proof, "revision", return_value="b" * 40), \
                 patch.object(proof, "build", return_value=folder / "eo-app"), \
                 patch.object(proof.subprocess, "run") as run, \
                 patch.object(proof.release, "take_lock") as admit:
                run.return_value.returncode = 1
                run.return_value.stderr = "unknown argument --shadow-map"
                with self.assertRaisesRegex(ValueError, "unknown argument --shadow-map"):
                    proof.execute(folder, wrapper, folder, report, args, editor_check=True)
                self.assertEqual(run.call_args.args[0][:3], [wrapper, folder / "eo-app", "--switch-census"])
                self.assertEqual(proof.release.load_json(report / "editor-arguments.json", {})["launch"], args)
                admit.assert_not_called()
                run.return_value.returncode = -15
                run.return_value.stderr = run.return_value.stdout = ""
                with self.assertRaisesRegex(ValueError, "parser did not complete .*exit -15"):
                    proof.editor_launch(wrapper, folder / "eo-app", folder, report, args)
                admit.assert_not_called()

    def test_interrupted_census_rechecks_in_release_window_and_refuses_stale_output(self):
        import contextlib
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            wrapper = folder / "run-eo.sh"
            wrapper.touch()
            report = folder / "editor"
            args = ["--play", "--no-smooth-time"]
            attempts = []
            window = []

            @contextlib.contextmanager
            def exclusive(*args):
                window.append("inside")
                try:
                    yield
                finally:
                    window.clear()

            def interrupt(*args, **kwargs):
                attempts.append(bool(window))
                if len(attempts) == 1:
                    proof.release.save_json(report / "editor-launch.json", {"parser": "play"})
                    return proof.subprocess.CompletedProcess([], -9, "", "")
                return proof.subprocess.CompletedProcess([], 0, "", "")

            with patch.object(proof, "revision", return_value="a" * 40), \
                 patch.object(proof, "build", return_value=folder / "eo-app"), \
                 patch.object(proof.subprocess, "run", side_effect=interrupt), \
                 patch.object(proof.release, "take_lock", return_value=(contextlib.nullcontext(), None)), \
                 patch.object(proof.release, "release_window", side_effect=exclusive), \
                 patch.object(proof, "play_report") as play:
                with self.assertRaisesRegex(ValueError, "did not resolve"):
                    proof.execute(folder, wrapper, folder, report, args, editor_check=True, wait_for_worker=True)
                self.assertEqual(attempts, [False, True])
                play.assert_not_called()

    def test_fixed_tracer_capture_never_silently_clamps_or_loses_its_evidence(self):
        flags = ["--pt-reference", "--scene-light-capture"]
        plan = proof.path_trace_plan
        self.assertEqual(plan("--shots", flags, 1024, False), {"requested_frames": 1024, "reference": True})
        self.assertEqual(plan("--shots", ["--path-trace", flags[1]], 72, False),
                         {"requested_frames": 72, "reference": False})
        for frames in (0, 64, 73, 1023, 1032, 1024.0, True):
            with self.assertRaises(ValueError):
                plan("--shots", flags, frames, False)
        for args in (flags[:1], flags[1:], flags + ["--no-pt-reference"],
                     flags + ["--no-path-trace"], flags + ["--no-scene-light-capture"]):
            with self.assertRaises(ValueError):
                plan("--shots", args, 1024, False)
        for mode, fixed in (("--play", False), ("--clip", False), ("--shots", True)):
            with self.assertRaises(ValueError):
                plan(mode, flags, 1024, fixed)

    def test_local_shadow_camera_uses_presented_first_person_state_in_private_play(self):
        from unittest.mock import Mock
        switch = editor_proof.local_shadow_camera
        initial = dict(offscreen=True, editable=True, player={"first_person": False},
                       presented_frame=20, revision="a-1", presented_revision="a-1")
        accepted = dict(initial, player={"first_person": True}, presented_frame=22,
                        revision="a-2", presented_revision="a-2")
        request = Mock()
        with self.assertRaises(ValueError):
            switch(dict(initial, offscreen=False), request, Mock())
        self.assertIs(switch(accepted, request, Mock()), accepted)
        request.assert_not_called()
        status = Mock(side_effect=[dict(accepted, presented_frame=20),
                                   dict(initial, presented_frame=21), accepted])
        self.assertIs(switch(initial, request, status), accepted)
        self.assertEqual(status.call_count, 3)
        request.assert_called_once()
        self.assertEqual(request.call_args.args, ("play",))
        self.assertEqual(request.call_args.kwargs["revision"], "a-1")
        self.assertEqual(request.call_args.kwargs["input"], {"first_person": True, "duration_ms": 250})
        with self.assertRaisesRegex(ValueError, "never presented"):
            switch(initial, request, lambda: initial)

    def test_light_baseline_restarts_on_a_streamed_scene_or_camera_change(self):
        def state(frame, gen=5, camera=2, pending=0, enabled=True):
            world = dict(active=enabled, static_generation=gen if enabled else None,
                         observation_epoch=gen if enabled else None, reset=None)
            tiles = dict(available=True, pending=pending, eligible=5, installed=5 - pending)
            return dict(revision="r", presented_revision="r", presented_frame=frame, camera=camera,
                        rendering=dict(lumen=dict(world_cache=world), rt_scene=dict(far_tiles=tiles)))

        samples = iter([state(1, 2), state(98), state(172, pending=1), state(201, camera=3),
                        state(290), state(290), state(385), state(386)])
        stable = editor_proof.stable_light_view(lambda: next(samples), "r")
        self.assertEqual((stable["first"], stable["frame"], stable["generation"]), (290, 386, 5))
        control = iter([state(4, enabled=False), state(100, enabled=False)])
        self.assertIsNone(editor_proof.stable_light_view(lambda: next(control), "r")["generation"])
        with self.assertRaisesRegex(ValueError, "did not settle"):
            editor_proof.stable_light_view(lambda: state(1), "r")
        with self.assertRaisesRegex(ValueError, "presented revision"):
            editor_proof.stable_light_view(lambda: state(1), "another")
        with self.assertRaisesRegex(ValueError, "no static generation"):
            editor_proof.stable_light_view(lambda: state(1, None), "r")

    def test_ordinary_editor_waits_for_ground_contact_without_moving_the_camera(self):
        def state(frame, y=76.155754, feet=74.5):
            return dict(revision="play-1", presented_revision="play-1", presented_frame=frame,
                        player=dict(first_person=False, feet=[2., feet, 4.]), placement_m=[2., 3., 4.],
                        camera=dict(eye_m=[2., y, 4.], forward=[1., 0., 0.], fov_y_deg=50.))

        initial = state(100, 76.157478)
        stable = state(106)
        snapshots = iter([state(101, 76.157478), state(102, feet=74.6), state(103, feet=74.6),
                          state(104), state(104), state(105), stable])
        self.assertIs(editor_proof.settled_camera(initial, lambda: next(snapshots)), stable)
        with self.assertRaisesRegex(ValueError, "did not settle"):
            editor_proof.settled_camera(initial, lambda: initial)
        with self.assertRaisesRegex(ValueError, "revision"):
            editor_proof.settled_camera(initial, lambda: dict(stable, revision="play-2",
                                                             presented_revision="play-2"))

    def test_shadow_baseline_waits_for_pose_lens_and_placement_after_f5(self):
        from unittest.mock import Mock

        def sample(n, angle=50., eye=2., target=9.):
            return dict(revision="view-3", presented_revision="view-3", presented_frame=n,
                        player=dict(first_person=True), placement_m=[target, 2., 0.],
                        camera=dict(eye_m=[eye, 4., 3.], forward=[0., 0., 1.], fov_y_deg=angle))

        begin = sample(65, 55.477, 1.)
        stable = sample(76)
        status = Mock(side_effect=[
            sample(69, 50.14, 1.95), sample(70, 50.14), sample(71, 50.14),
            sample(72, target=8.), sample(73, target=8.), sample(74),
            sample(74), sample(75), stable,
        ])
        wait = editor_proof.settled_shadow_camera
        self.assertIs(wait(begin, status), stable)
        with self.assertRaisesRegex(ValueError, "did not settle"):
            wait(begin, lambda: sample(66))
        with self.assertRaisesRegex(ValueError, "left first-person"):
            wait(begin, lambda: dict(sample(66), player=dict(first_person=False)))
        with self.assertRaisesRegex(ValueError, "revision"):
            wait(begin, lambda: dict(sample(66), revision="view-4", presented_revision="view-4"))

    def test_local_shadow_evidence_cannot_borrow_a_status_frame(self):
        atlas = {"frame": 87, "status": "disabled"}
        frame = dict(revision="abc-2", presented_revision="abc-2", presented_frame=87, native_frame=True)
        sample = editor_proof.local_shadow_frame
        self.assertEqual(sample(frame)["atlas"]["status"], "unavailable")
        frame["rendering"] = {"vehicle_ground": {"local_shadow_atlas": atlas}}
        self.assertEqual(sample(frame), dict(revision="abc-2", presented_frame=87, atlas=atlas))
        for change in [dict(presented_frame=88), dict(native_frame=False), dict(presented_revision="abc-1")]:
            with self.assertRaises(ValueError):
                sample({**frame, **change})
        with self.assertRaisesRegex(ValueError, "--editor-check"):
            proof.execute(None, None, None, None, ["--play"], atlas_check=True)

    def test_light_check_requires_the_selected_pass_and_fixed_shots(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            camera = Path(root) / "camera.json"
            camera.write_text('[{"name":"room"}]')
            flags = ["--play-look", "--restir-di", "--scene-light-capture", "--light-samples"]
            self.assertEqual(proof.light_plan("--shots", flags, camera), ["room"])
            off = flags + ["--no-restir-di"]
            self.assertEqual(proof.light_plan("--shots", off, camera, reference=True), ["room"])
            with self.assertRaises(ValueError):
                proof.light_plan("--shots", flags, camera, reference=True)
            for mode in ("--play", "--bench", "--clip"):
                with self.assertRaises(ValueError):
                    proof.light_plan(mode, flags, camera)
            for flag in flags:
                with self.assertRaises(ValueError):
                    proof.light_plan("--shots", flags + ["--no-" + flag[2:]], camera)
            for invalid in ('[]', '[{"name":"../room"}]', '[{"name":"a"},{"name":"a"}]'):
                camera.write_text(invalid)
                with self.assertRaises(ValueError):
                    proof.light_plan("--shots", flags, camera)

    def test_light_sidecar_must_match_the_last_saved_scene_and_all_probes(self):
        import hashlib
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "room.png").write_bytes(b"image")
            (folder / "room.scene.pfm").write_bytes(b"linear")
            data = folder / "room.restir.bin"
            data.write_bytes(b"probe")
            frames = proof.LIGHT_FRAMES
            di = dict(source="standalone_restir_di", file=data.name, bytes=5,
                      scene_frame=frames + 1, frames=frames, counts=[8] * frames,
                      views=[{}] * frames, half_xy=[[1, 2]] * 4,
                      sha256=hashlib.sha256(data.read_bytes()).hexdigest())

            def check(**overrides):
                sample = dict(taa=dict(frames=frames, fixed_frames=frames, restir_inputs={**di, **overrides},
                                       scene_light=dict(frames_noted=frames + 1)))
                (folder / "room.json").write_text(json.dumps(sample))
                proof.verify_light_shots(folder, ["room"])

            check()
            self.assertEqual(json.loads((folder / "light-check.json").read_text())[0]["max_lights"], 8)
            for change in (dict(scene_frame=frames), dict(views=[]), dict(half_xy=[]),
                           dict(counts=[1]), dict(file="other.restir.bin"), dict(source="inactive")):
                with self.assertRaises(ValueError):
                    check(**change)
            data.write_bytes(b"stale")
            with self.assertRaises(ValueError):
                check()
            with self.assertRaises(ValueError):
                proof.verify_light_shots(folder, ["room"], reference=True)
            path = folder / "room.json"
            receipt = json.loads(path.read_text())
            del receipt["taa"]["restir_inputs"]
            path.write_text(json.dumps(receipt))
            data.unlink()
            proof.verify_light_shots(folder, ["room"], reference=True)
            (folder / "room.scene.pfm").unlink()
            with self.assertRaises(ValueError):
                proof.verify_light_shots(folder, ["room"], reference=True)

    def test_coverage_reads_a_delayed_draw_in_the_same_revision(self):
        def state(sample):
            return dict(presented_frame=9, revision="play-3", presented_revision="play-3",
                        rendering=dict(lumen_observation=sample))

        sample = dict(state="recorded", frame=7, revision=3, submissions=dict(shot_frame=7))
        replies = iter([state(None), state(sample)])
        self.assertEqual(editor_proof.coverage_sample(lambda: next(replies), "play-3"), sample)
        for change in (dict(frame=10), dict(revision=2), dict(submissions={}), dict(state="unavailable")):
            with self.assertRaises(ValueError):
                editor_proof.coverage_sample(lambda: state({**sample, **change}), "play-3")
        self.assertEqual(editor_proof.coverage_sample(lambda: state(None), "play-3")["state"], "waiting")
        fallback = dict(state="unavailable", revision=3, reason="Surface cache detached")
        self.assertEqual(editor_proof.coverage_sample(lambda: state(fallback), "play-3"), fallback)

    def test_feed_comes_from_the_scene_store_not_the_release_coordinator(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"EO_PERF_HOME": "shared-scene", "BENCH_BOT_HOME": "proof"}):
            self.assertEqual(proof.editor_home(), Path("shared-scene").absolute())

    def test_rows_must_match_the_presented_page_and_report_refusals(self):
        check = editor_proof.check_panel
        panel = dict(title="Errors", rows=[dict(value="refused", note="invalid fov")])
        check(panel, "Errors")
        for invalid in [None, dict(panel, title="Tasks"), dict(panel, rows=[]),
                        dict(panel, rows=[dict(value="No errors")])]:
            with self.assertRaises(ValueError):
                check(invalid, "Errors")
        with self.assertRaises(ValueError):
            check(panel, None)
        with self.assertRaises(ValueError):
            check(dict(panel, title="Tasks", task_seq=7, warning="stale"), "Tasks")

    def test_logs_show_recorded_events_and_return_to_live_after_editor_input(self):
        controls = [dict(label=k, value=v) for k, v in (
            ("Logging", "On"), ("Log view", "Live"), ("Severity", "All"), ("Clear buffer", "Clear…"))]
        source = dict(label="Recorded", value="1")
        event = dict(label="0.08s  INF", value="DEV:UI", note="Opened the drawer")
        def check(rows):
            editor_proof.check_panel(dict(title="Logs", rows=rows), "Logs")
        check(controls + [source, event])
        check(controls + [dict(source, value="0")])
        check(controls + [dict(label="Entries hidden", value="--no-devlogs-hud")])
        for bad in [controls, controls + [source], controls + [source, dict(event, note=None)],
                    controls + [dict(source, value="unknown"), event]]:
            with self.assertRaises(ValueError):
                check(bad)
        for i, value in enumerate(("?", "Paused", "Errors", "Confirm")):
            changed = controls.copy()
            changed[i] = dict(changed[i], value=value)
            with self.assertRaises(ValueError):
                check(changed + [source, event])

    def test_first_editor_event_must_match_the_real_ring_and_launch_mode(self):
        controls = [dict(label=k, value=v) for k, v in (
            ("Logging", "On"), ("Log view", "Live"), ("Severity", "All"), ("Clear buffer", "Clear…"))]
        source = dict(label="Recorded", value="1000")
        event = dict(label="0.08s  INF", value="DEV:UI", note="Opened the drawer")
        record = dict(seq=999, time_s=0.081, level="INF", tag="DEV:UI", message=event["note"])
        def verify(rows, flags=("--devlogs",), enabled=True):
            def request(command, **kwargs):
                self.assertEqual(command, "logs")
                return dict(enabled=enabled, lines=[record, dict(record, seq=1001, message="newer")])
            return editor_proof.log_receipt(dict(title="Logs", rows=rows), flags, request)
        rows = controls + [source, event]
        self.assertEqual(verify(rows)["event"], record)
        off = [dict(controls[0], value="Off")] + controls[1:] + [dict(source, value="0")]
        hidden = controls + [dict(label="Entries hidden", value="--no-devlogs-hud")]
        self.assertEqual(verify(off, ["--no-devlogs"], False)["state"], "disabled")
        filtered = ["--devlogs-filter", "ui"]
        self.assertEqual(verify(rows, ["--no-devlogs"] + filtered)["state"], "matched")
        self.assertEqual(verify(off, filtered + ["--no-devlogs"], False)["state"], "disabled")
        with self.assertRaises(ValueError):
            verify(off, filtered, False)
        self.assertEqual(verify(hidden, ["--devlogs", "--no-devlogs-hud"])["state"], "hidden")
        for bad in (off, hidden, controls + [dict(source, value="0")],
                    controls + [dict(source, value="998"), event]):
            with self.assertRaises(ValueError):
                verify(bad)
        for changes in (dict(label="0.08s  INFO"), dict(label="0.09s  INF"),
                        dict(value="DEV:APP"), dict(note="newer")):
            with self.assertRaises(ValueError):
                verify(rows[:-1] + [dict(event, **changes)])
        with self.assertRaises(ValueError):
            verify(rows, enabled=False)

    def test_selected_light_cannot_be_replaced_by_its_page_name(self):
        panel = dict(title="Point lights", rows=[dict(label="Light", value="inspection")])
        editor_proof.check_panel(panel, "Point lights", {"Light": "inspection"})
        panel["rows"][0]["value"] = "—"
        with self.assertRaises(ValueError):
            editor_proof.check_panel(panel, "Point lights", {"Light": "inspection"})

    def test_task_feed_is_available_before_private_host_startup(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from earth_perf import task_feed

        with TemporaryDirectory() as temp:
            base = Path(temp)
            live = base / "private"
            live.mkdir()
            source = base / task_feed.FILE
            env = dict(EO_EDITOR_CHECK="1", EO_LIVE_DIR=str(live), EO_EDITOR_TASK_FEED=str(source))

            def at_launch(*args, **kwargs):
                self.assertEqual((live / task_feed.FILE).readlink(), source)
                raise RuntimeError("skip launch")

            with patch.object(proof.subprocess, "Popen", side_effect=at_launch):
                with self.assertRaisesRegex(RuntimeError, "skip launch"):
                    proof.play_report([], base, env, None, base)

    def task_board(self, count=533):
        import time
        from tempfile import TemporaryDirectory
        from earth_perf import task_feed

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        live = base / "private"
        live.mkdir()
        source = base / task_feed.FILE
        (live / task_feed.FILE).symlink_to(source)
        rows = [dict(id=f"T-{seq}", seq=seq) for seq in range(1, count + 1)]
        journal = dict(version=1, time=time.time(), tasks=rows, total=count, latest_seq=count, activity=[])
        task_feed.publish(base, journal)
        return base, live, source, journal

    def test_viewport_proves_the_first_last_and_returned_page_on_the_shared_sequence(self):
        from earth_perf import release, task_feed
        base, live, _, journal = self.task_board()
        ids = [row["id"] for row in journal["tasks"]]
        rows = [dict(frame=10 + i, page=page, count=9, seq=533,
                     ids=ids[(page - 1) * task_feed.PAGE_SIZE:page * task_feed.PAGE_SIZE])
                for i, page in enumerate((1, 9, 1))]
        doc = live / "editor-pages.json"
        release.save_json(doc, dict(pages=rows, closed_frame=13))
        editor_proof.check_task_pages(live, base)
        result = release.load_json(base / doc.name, {})
        self.assertEqual((result["state"], result["total"]), ("verified", 533))
        for broken in (dict(page=2), dict(frame=10), dict(seq=534), dict(ids=ids[:21]),
                       dict(ids=ids[-20:]), dict(ids=[ids[-1]] * 21)):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                release.save_json(doc, dict(pages=[rows[0], dict(rows[1], **broken), rows[2]], closed_frame=13))
                editor_proof.check_task_pages(live, base)
        # A new event may reorder a page after the frames were submitted.
        journal["tasks"][0]["seq"] = 534
        task_feed.publish(base, dict(journal, latest_seq=534))
        release.save_json(doc, dict(pages=rows, closed_frame=13))
        editor_proof.check_task_pages(live, base)
        for middle, last in ((dict(rows[1], ids=ids[:21]), rows[2]),
                             (rows[1], dict(rows[2], ids=ids[:64][::-1]))):
            release.save_json(doc, dict(pages=[rows[0], middle, last], closed_frame=13))
            with self.assertRaisesRegex(ValueError, "Displayed Tasks"):
                editor_proof.check_task_pages(live, base)
        release.save_json(doc, dict(pages=rows, closed_frame=12))
        with self.assertRaisesRegex(ValueError, "return to play"):
            editor_proof.check_task_pages(live, base)

    def test_complete_single_page_is_reported_separately_and_old_truncation_fails(self):
        from earth_perf import release
        base, live, source, journal = self.task_board(1)
        doc = live / "editor-pages.json"
        page = dict(frame=5, page=1, count=1, seq=1, ids=["T-1"])
        release.save_json(doc, dict(pages=[page], closed_frame=6))
        editor_proof.check_task_pages(live, base)
        self.assertEqual(release.load_json(base / doc.name, {})["state"], "single_page")
        release.save_json(source, dict(journal, total=543))
        with self.assertRaisesRegex(ValueError, "Truncated task journal"):
            editor_proof.check_task_pages(live, base)

    def test_incomplete_or_mixed_journal_cannot_pass_as_one_publication(self):
        from earth_perf import release
        base, _, source, _ = self.task_board()
        last = base / "editor-work-8.json"
        part = release.load_json(last, {})
        for changes in (dict(time=1), dict(page=7), dict(tasks=part["tasks"][:-1]),
                        dict(tasks=[dict(id="T-1", seq=1)] + part["tasks"][1:])):
            release.save_json(last, dict(part, **changes))
            with self.assertRaises(ValueError):
                editor_proof._journal(source)
        last.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete task journal"):
            editor_proof._journal(source)

    def test_paged_disconnect_is_private_and_cleans_up_even_on_failure(self):
        from earth_perf import task_feed, release
        import time
        for fail in (False, True):
            base, live, source, journal = self.task_board()
            dest = live / task_feed.FILE
            frame = 0

            def status():
                nonlocal frame
                frame += 1
                stale = not dest.is_symlink()
                pages = editor_proof._journal(dest.resolve())
                self.assertEqual(len(pages), 9)
                rows = [dict(label="In progress")]
                if stale:
                    self.assertGreater(time.time() - pages[-1]["time"], 15)
                    self.assertEqual(editor_proof._journal(source)[-1]["time"], journal["time"])
                    if fail:
                        raise ValueError("lost viewport")
                    rows.insert(0, dict(label="Task service", value="Stale"))
                    journal["tasks"][-1]["seq"] = 534
                    task_feed.publish(base, dict(journal, time=time.time(), latest_seq=534))
                # A fresh head with an old sequence on the first reply is not recovery.
                seq = 533 if frame == 3 else pages[0]["latest_seq"]
                return dict(presented_frame=frame, editor_panel=dict(
                    title="Tasks", rows=rows, task_seq=seq, warning="Task feed stale" if stale else None))

            if fail:
                with self.assertRaisesRegex(ValueError, "lost viewport"):
                    editor_proof.check_feed(live, base, status)
            else:
                editor_proof.check_feed(live, base, status)
                events = release.load_json(base / "editor-feed.json", [])
                self.assertEqual([e["seq"] for e in events], [533, 533, 534])
                self.assertEqual([e["frame"] for e in events], [1, 2, 4])
            self.assertEqual(list(live.iterdir()), [dest])
            self.assertEqual(dest.readlink(), source)
            self.assertEqual(len(editor_proof._journal(source)), 9)

    def test_private_reconnect_preserves_the_live_producer_and_observes_new_work(self):
        from tempfile import TemporaryDirectory
        from earth_perf import task_feed
        import json
        import time

        with TemporaryDirectory() as temp:
            base = Path(temp)
            live = base / "private"
            live.mkdir()
            source = base / task_feed.FILE
            target = live / task_feed.FILE
            target.symlink_to(source)
            task_feed.publish(base, dict(time=time.time(), tasks=[dict(seq=1)]))
            frame = 0

            def status():
                nonlocal frame
                frame += 1
                snap = json.loads(target.read_text())
                stale = time.time() - snap["time"] > 15
                if stale:
                    self.assertFalse(target.is_symlink())
                    self.assertLess(time.time() - json.loads(source.read_text())["time"], 15)
                    task_feed.publish(base, dict(time=time.time(), tasks=[dict(seq=2)]))
                rows = [dict(label="In progress")]
                # The first stale warning still has the previous frame's rows.
                if stale and frame > 2:
                    rows.insert(0, dict(label="Task service", value="Stale"))
                return dict(presented_frame=frame, editor_panel=dict(
                    title="Tasks", rows=rows, task_seq=snap["tasks"][0]["seq"],
                    warning="Task feed stale" if stale else None))

            editor_proof.check_feed(live, base, status)
            self.assertTrue(target.is_symlink())
            events = json.loads((base / "editor-feed.json").read_text())
            self.assertEqual([e["seq"] for e in events], [1, 1, 2])
            self.assertEqual([e["frame"] for e in events], [1, 3, 4])

    def test_reject_stale_missing_or_invalid_presentation(self):
        row = dict(revision="play-4", presented_revision="play-4", presented_frame=42)
        self.assertEqual(editor_proof.presented(row, "play-4"), "play-4")
        for bad in (dict(presented_frame=0), dict(presented_frame=True),
                    dict(presented_revision="play-3"), dict(revision=None)):
            with self.assertRaises(ValueError):
                editor_proof.presented({**row, **bad})
        with self.assertRaises(ValueError):
            editor_proof.presented(row, "play-2")

    def test_retry_must_retain_the_session_change_and_first_frame(self):
        row = dict(revision="play-5", presented_revision="play-5", presented_frame=15,
                   actor="owner", applied={"fov": 50}, change=5, presentation="presented")
        replay = dict(row, replayed=True)
        editor_proof.check_replay(row, replay)
        for bad in (dict(actor="another"), dict(presented_frame=16), dict(change=6),
                    dict(replayed=False), dict(superseded=["fov"]), dict(applied={"fov": 65})):
            with self.assertRaisesRegex(ValueError, "Replay"):
                editor_proof.check_replay(row, dict(replay, **bad))

    def test_session_and_field_must_match_the_presented_change(self):
        trace = [dict(change=1, actor="one", presented_frame=10, applied={"at.asset/a": 2}),
                 dict(change=2, actor="two", presented_frame=11, applied={"at.asset/b": 3})]
        a = dict(id=1, actor="one", presented_frame=10, fields=["at.asset/a"])
        b = dict(id=2, actor="two", presented_frame=11, fields=["at.asset/b"])
        self.assertEqual(editor_proof.check_events(trace, dict(gap=False, events=[a, b])), [a, b])
        for changed in [dict(actor="two"), dict(presented_frame=9), dict(fields=["at.asset/b"]),
                        dict(superseded=["at.asset/a"])]:
            with self.assertRaisesRegex(ValueError, "session"):
                editor_proof.check_events(trace, dict(gap=False, events=[{**a, **changed}, b]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            editor_proof.check_events(trace, dict(gap=True, events=[a, b]))

    def test_scope_readback_rejects_unrelated_edits_and_wrong_inheritance(self):
        before = [("asset/a", "gloss"), ("table", None)]
        a = {"from": "asset/a", "value": "gloss"}
        b = {"from": "table", "value": None}
        editor_proof.validate_scope(a, b, before)
        for wrong in (a, {"from": "world", "value": None}, {"from": "table"}):
            with self.assertRaisesRegex(ValueError, "Scoped edit"):
                editor_proof.validate_scope(a, wrong, before)

    def test_does_not_replace_read_only_checks(self):
        for args in (["--play"], ["--play","--no-smooth-time","--switch-report"],
                     ["--play","--no-smooth-time","--no-live-editor"], ["--bench"]):
            with self.assertRaisesRegex(ValueError, "editor-check"):
                proof.execute(None, None, None, None, args, editor_check=True)
