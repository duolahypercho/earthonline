"""The proof track's tools: each check finds a planted fault (plan part 2, "every check is checked").

  python3 -I -m unittest discover -s native/tools/tests -p 'test_proof_tools.py' -v
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


registry = load("switch_registry", ROOT / "native/tools/switch_registry.py")
ledger = load("step_ledger", ROOT / "native/tools/step_ledger.py")
layers = load("layer_manifest", ROOT / "scripts/world-data/layer_manifest.py")
passes = load("pass_timer_census", ROOT / "native/tools/pass_timer_census.py")

PLANTED = '''
fn parse(s: &str) {
    match s {
        "--qa-planted-inert" | "--no-qa-planted-inert" => {}
        "--qa-live" => {}
        _ => {}
    }
}
fn live() -> bool { std::env::args().any(|a| a == "--qa-live") }
fn helper() -> bool { last_switch(&std::env::args().collect::<Vec<_>>(), "qa-helper").unwrap_or(false) }
fn refused() -> bool { std::env::args().any(|a| a == "--qa-refused") }
#[cfg(test)]
mod tests {
    #[test]
    fn t() { assert!(std::env::args().any(|a| a == "--qa-test-only")); }
}
'''


def accepted(name):
    v = {"verdict": "accepted"}
    return {"name": name, "main": v, "main_play_look": v, "play": v, "net": v, "ui": v}


def refused(name):
    v = {"verdict": "unknown"}
    return {"name": name, "main": v, "main_play_look": v, "play": v, "net": v, "ui": v}


class TestReports(unittest.TestCase):
    def test_the_report_shows_the_validation_cause_and_keeps_the_gate_message(self):
        ci = load("test_report_runner", ROOT / "scripts/ci/run-tests.py")
        panic = ("thread 'bind' panicked at /checkout/native/eo-render/src/pass.rs:10:3:\n"
                 "wgpu error: Validation Error\n\nCaused by:\n"
                 "   In Device::create_pipeline_layout\n   Binding 8 is missing\n\n"
                 "unrelated debug dump\n")
        self.assertEqual(ci.first_panic(panic), "wgpu error: Validation Error")
        self.assertEqual(ci.reported_panic(panic), "eo-render/src/pass.rs:10:3 wgpu error: Validation Error "
                                                  "In Device::create_pipeline_layout Binding 8 is missing")
        other = "thread 'seat' panicked at eo-player/tests/seat.rs:4:6:\nwrong height\n\nraw data"
        self.assertEqual(ci.reported_panic(other), "eo-player/tests/seat.rs:4:6 wrong height")
        self.assertEqual(ci.reported_panic("terminated"), "terminated")


class SwitchRegistry(unittest.TestCase):
    def test_package_uses_the_extracted_binary_and_catches_a_changed_launch(self):
        from unittest import mock
        import copy
        import subprocess

        with tempfile.TemporaryDirectory(prefix="release profiles ") as tmp:
            bundle = Path(tmp).resolve()
            binary = bundle / "eo-app.exe"
            expected = {"profiles": {"play": {"quality": "high", "resolved": {"boats": True}},
                                     "medium": {"quality": "medium", "resolved": {"boats": False}}},
                        "aliases": {"boat": "boats"}}
            (bundle / "switches.json").write_text(json.dumps({"launch": expected}))

            def run(cmd, **kwargs):
                self.assertEqual(cmd[:2], [str(binary), "--switch-census"])
                self.assertEqual(kwargs["cwd"], bundle)
                self.assertFalse(Path(kwargs["env"]["EO_UI_SETTINGS"]).exists())
                self.assertEqual(Path(cmd[2]).read_text().strip(), "")
                Path(cmd[3]).write_text(json.dumps({"launch": actual}))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(registry, "OUT_DIR", bundle), \
                 mock.patch.object(registry, "RUN_EO", bundle / "no-wrapper"), \
                 mock.patch.object(registry.subprocess, "run", side_effect=run):
                actual = copy.deepcopy(expected)
                registry.check_package_profiles(binary)
                actual["profiles"]["play"]["resolved"]["boats"] = False
                with self.assertRaisesRegex(SystemExit, "play.*boats"):
                    registry.check_package_profiles(binary)
                actual = copy.deepcopy(expected)
                del actual["profiles"]["medium"]
                with self.assertRaisesRegex(SystemExit, "medium"):
                    registry.check_package_profiles(binary)
                actual = copy.deepcopy(expected)
                actual["aliases"].clear()
                with self.assertRaisesRegex(SystemExit, "aliases"):
                    registry.check_package_profiles(binary)

    def test_editor_socket_is_platform_specific_but_every_profile_stays_exact(self):
        from unittest import mock
        import copy

        data = json.loads((registry.OUT_DIR / "switches.json").read_text(encoding="utf-8"))["launch"]
        play = {"play", "low", "medium", "high", "hyper", "shared", "trial"}
        self.assertEqual(set(data["profiles"]), play | {"bare", "capture", "connected", "title"})
        self.assertEqual({n for n, p in data["profiles"].items() if "--play" in p["arguments"]}, play)
        keys = ("live-editor", "hot-reload")
        binary = ROOT / "eo-app"
        for backend in ("nt", "posix"):
            host = copy.deepcopy(data)
            for name in play:
                for key in keys:
                    self.assertIs(data["profiles"][name]["resolved"][key], True)
                    host["profiles"][name]["resolved"][key] = backend == "posix"

            def request(*args, **kwargs):
                return {"launch": copy.deepcopy(host)}

            with mock.patch.object(registry, "os") as platform, \
                 mock.patch.object(registry, "census_request", side_effect=request):
                platform.name = backend
                registry.check_package_profiles(binary)
                self.assertEqual(registry.run_census(binary, [])["launch"], data)
                for name in sorted(play):
                    resolved = host["profiles"][name]["resolved"]
                    for key in keys:
                        correct = resolved.pop(key)
                        for invalid in (None, not correct, int(correct)):
                            if invalid is not None:
                                resolved[key] = invalid
                            with self.subTest(backend=backend, name=name, key=key, value=invalid):
                                with self.assertRaisesRegex(SystemExit, f"{name}.*{key}"):
                                    registry.check_package_profiles(binary)
                        resolved[key] = correct
                host["profiles"]["bare"]["resolved"]["hot-reload"] = False
                with self.assertRaisesRegex(SystemExit, "bare.*hot-reload"):
                    registry.check_package_profiles(binary)
                del host["profiles"]["bare"]["resolved"]["hot-reload"]
                host["profiles"]["play"]["resolved"]["car-own-drive"] = False
                with self.assertRaisesRegex(SystemExit, "play.*car-own-drive"):
                    registry.check_package_profiles(binary)

    def test_release_parser_test_uses_a_private_request_and_fails_on_missing_output(self):
        from unittest import mock
        import subprocess

        request = json.dumps({"launch": ["--play", "--no-boats", "--boats"]})
        answer = {"resolved": {"boats": True}, "controls": {}}

        def run(cmd, **kwargs):
            self.assertEqual(cmd[:5], ["cargo", "test", "--release", "-p", "eo-app"])
            self.assertIn("switch_census::tests::offline_parser_census", cmd)
            self.assertIn("--exact", cmd)
            self.assertEqual(kwargs["cwd"], registry.NATIVE)
            env = kwargs["env"]
            self.assertEqual(env["EO_TEST_SWITCH_CWD"], str(Path.cwd()))
            path = Path(env["EO_TEST_SWITCH_CENSUS"])
            self.assertEqual(path.read_text(), request)
            self.assertFalse(Path(env["EO_UI_SETTINGS"]).exists())
            path.with_name("census.json").write_text(json.dumps(answer))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(registry.subprocess, "run", side_effect=run):
            self.assertEqual(registry.census_request("parser-tests", request), answer)
        for status in [0, 1]:
            with mock.patch.object(registry.subprocess, "run",
                                   return_value=subprocess.CompletedProcess([], status, "no matching test", "")):
                with self.assertRaisesRegex(SystemExit, "no matching test"):
                    registry.census_request("parser-tests", request)

    def test_value_examples_do_not_turn_malformed_flags_into_bare_switches(self):
        raw = {"feature": "stop", "parser": {"--stop": {"play": "error"}},
               "on": "--stop", "off": None, "read": True, "play_look_default": None}
        example = {"label": "route", "example": ["--stop", "14"], "modes": ["play"]}
        complete = dict(raw, argument=example)
        self.assertFalse(registry.player_feature(raw))
        self.assertFalse(registry.player_feature(dict(raw, argument=dict(example, modes=[]))))
        self.assertTrue(registry.player_feature(complete))
        old = {"switches": [complete]}
        record, = registry.recorded_census(old)["names"]
        self.assertEqual(record["play"]["verdict"], "error")
        self.assertEqual(record["argument"], example)
        self.assertEqual(registry.launch_changes(old, {"switches": [raw]})["stop"], {"retired"})
        edited = dict(complete, argument=dict(example, modes=["play", "net"]))
        self.assertEqual(registry.launch_changes(old, {"switches": [edited]})["stop"], {"argument"})

    def test_inspect_keeps_order_and_arguments_on_the_offline_census_path(self):
        import contextlib
        import io
        from unittest import mock

        launch = ["--play", "--no-boats", "--boats", "--settings-layer", "file with spaces.json"]
        probe = ["inspect", "--eo-app", sys.executable, "--", *launch]
        report = {"resolved": {"boats": True}, "controls": {"boats": {"on": "--boats"}}}
        output = io.StringIO()
        with mock.patch.object(registry, "census_request", return_value=report) as request:
            with contextlib.redirect_stdout(output):
                self.assertEqual(registry.main(probe), 0)
            self.assertEqual(json.loads(request.call_args.args[1]), {"launch": launch})
            self.assertEqual(json.loads(output.getvalue()), report)
            request.return_value = {"names": [], "launch": {}}
            with self.assertRaisesRegex(SystemExit, "rebuild"):
                registry.main(probe)

    def test_a_decision_alone_exercises_the_census_owner_and_linked_crate(self):
        select = load("test_changed", ROOT / "scripts/test-changed.py")
        control = "native/tools/registry/switches.json"
        self.assertEqual(select.control_targets({control}, "HEAD"), {"eo-app"})
        self.assertEqual(select.control_targets({"README.md"}, "HEAD"), set())
        previous = dict(features=["light"], owner="eo-look",
                        test="native/eo-render/src/camera.rs#meters", decision="optional")
        untouched = dict(features=["ride"], owner="eo-sim",
                         test="native/eo-player/src/car.rs#ride", decision="normal")
        before = [previous, untouched]
        self.assertEqual(select.review_crates(before, list(reversed(before))), {"eo-app"})
        accepted = dict(previous, decision="normal")
        self.assertEqual(select.review_crates(before, [untouched, accepted]),
                         {"eo-look", "eo-render", "eo-app"})
        self.assertEqual(select.review_crates([], [untouched]), {"eo-sim", "eo-player", "eo-app"})
        with self.assertRaises(ValueError):
            select.review_crates([], [dict(previous, test="elsewhere.rs#meters")])

    def test_commented_quoted_and_ignored_checks_cannot_justify_a_default(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "checks.rs"
            source.write_text('''
                /* #[test] fn old() {} */
                // #[test] fn commented() {}
                const EXAMPLE: &str = r#"#[test] fn example() {}"#;
                #[ignore] #[test] fn missing() {}
                #[test] #[ignore = "not running"] fn skipped() {}
                #[test] #[should_panic] fn rejects() {}
                #[test] fn active() {}
            ''')
            self.assertEqual(registry.active_tests(source), {"rejects", "active"})

    def test_shader_fragments_inside_tests_cannot_hide_real_launch_controls(self):
        rust = r'''#[cfg(test)]
mod tests {
    fn quoted() {
        assert!(shader.contains("if (visible) {"));
        let fragment = r##"{
            "}" {
        "##;
        let close = '}'; // } }
        /* } /* { */ } */
        let flag = "--test-only";
    }
}
pub const SWITCH: &'static str = "--no-underground-cull";'''
        lines = rust.splitlines()
        self.assertEqual(registry.non_test_lines(rust), [(len(lines), lines[-1])])

    def test_a_census_example_does_not_supply_a_missing_engine_reader(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "native" / "eo-app" / "src"
            examples = source / "switch_census" / "arguments.rs"
            examples.parent.mkdir(parents=True)
            examples.write_text('fn example() { command.push("--qa-scene"); }')
            main = source / "main.rs"
            main.write_text('fn parse() { match arg {\n    "--qa-scene" => {}\n} }')
            sites = registry.scan([main, examples])["--qa-scene"]
            self.assertEqual([s["kind"] for s in sites], ["noop_arm"])

    def test_a_planted_inert_switch_and_a_refused_one_are_caught(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eo-qa" / "src" / "lib.rs"
            f.parent.mkdir(parents=True)
            f.write_text(PLANTED)
            sites = registry.scan([f])
            self.assertIn("--qa-planted-inert", sites)
            self.assertIn("--qa-helper", sites)  # a bare name through a switch helper, nested call and all
            self.assertNotIn("--qa-test-only", sites)  # test modules are left out
            census = {"names": [accepted(n) for n in sites if n != "--qa-refused"] + [refused("--qa-refused")], "play_look_defaults": []}
            reg, md = registry.build(None, files=[f], census=census)
            status = {r["feature"]: r["status"] for r in reg["switches"]}
            self.assertEqual(status["qa-planted-inert"], ["accepted_unread"])
            self.assertEqual(status["qa-live"], [])
            self.assertEqual(status["qa-helper"], [])
            self.assertEqual(status["qa-refused"], ["refused"])
            self.assertIn("qa-planted-inert", md)

    def test_callback_registration_alone_does_not_prove_a_read(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "eo-qa" / "src"
            home.mkdir(parents=True)
            table, module = home / "main.rs", home / "paint.rs"
            table.write_text('''const QA_SWITCHES: &[Pair] = &[
    ("qa-sky", eo_qa::paint::set_sky, eo_qa::paint::sky),
    ("qa-tree", eo_qa::paint::set_tree, eo_qa::paint::tree),
];''')
            module.write_text("""pub fn sky() -> bool { true }
pub fn tree() -> bool { true }
pub fn draw() { if sky() { paint(); } }
""")
            sites = registry.scan([table, module])
            self.assertEqual(sites["--qa-sky"][0]["via"], "carrier")
            self.assertIsNone(sites["--no-qa-tree"][0]["via"])

    def test_generated_sky_names_need_a_renderer_read(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eo-render" / "src" / "sky.rs"
            f.parent.mkdir(parents=True)
            f.write_text("""pub struct SkyOptions {
    pub cloud_qa: bool,
    pub contact: bool,
    pub sunset_qa: bool,
    pub light_level: u8,
}
fn paint(s: &mut SkyOptions) {
    s.sunset_qa = true;
    if s.cloud_qa || s.contact { paint_clouds(); }
}
""")
            sites = registry.scan([f])
            self.assertEqual(sites["--cloud-qa"][0]["via"], "carrier")
            self.assertEqual(sites["--no-contact-shadows"][0]["via"], "carrier")
            self.assertNotIn("--contact", sites)
            self.assertNotIn("--light-level", sites)
            self.assertIsNone(sites["--sunset-qa"][0]["via"])

    def test_a_name_only_in_a_switch_list_is_read_by_nothing(self):
        # round 2's critic: `--no-camera-style` was named only in GG3_SWITCHES, and the planted
        # `meter_highlights: true` left the registry fresh
        text = '''
pub const GG3_SWITCHES: &[&str] = &["--no-qa-listed", "--no-qa-read"];
pub fn from_args(args: &[String]) -> F {
    let has = |s: &str| args.iter().any(|a| a == s);
    F { read: !has("--no-qa-read"), listed: true }
}
pub const BIT_A: u32 = 1;
pub const BIT_B: u32 = 2;
pub const ALL: u32 = BIT_A | BIT_B;
pub const SWITCHES: [(&str, u32); 2] = [
    ("--no-qa-bit-used", BIT_A),
    ("--no-qa-bit-unused", BIT_B),
];
pub fn on() -> bool { bits() & BIT_A != 0 }
pub const VEG_SWITCHES: [(&str, &str, fn(&mut V) -> &mut bool); 2] = [
    ("--qa-field-read", "--no-qa-field-read", |v| &mut v.field_read),
    ("--qa-field-dead", "--no-qa-field-dead", |v| &mut v.field_dead),
];
pub fn flags(v: &V) -> bool { v.field_read }
pub const FX_SWITCHES: &[&str] = &["--no-qa-by-index"];
pub const OPT_SWITCHES: &[&str] = &["--qa-zipped"];
const OPT_BITS: [u16; 1] = [ZIP_BIT];
pub fn fx(args: &[String]) -> u16 {
    let v = FX_SWITCHES.iter().enumerate().filter(|(_, s)| args.contains(s)).count() as u16;
    for (name, b) in OPT_SWITCHES.iter().zip(OPT_BITS) { let _ = (name, b); }
    v
}
pub fn zipped() -> bool { fx_on(ZIP_BIT) }
pub fn part_in(args: &[String], name: &str) -> bool { !args.iter().any(|a| a.strip_prefix("--no-") == Some(name)) }
pub fn part(name: &str) -> bool { part_in(&std::env::args().collect::<Vec<_>>(), name) }
pub fn uses() -> bool { part("qa-wrapped") }
pub fn wgsl(on: &dyn Fn(&str) -> bool) -> String { format!("{}", on("qa-closure")) }
pub fn shader() -> String { wgsl(&|n| part(n)) }
'''
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eo-qa" / "src" / "lib.rs"
            f.parent.mkdir(parents=True)
            f.write_text(text)
            sites = registry.scan([f])
            census = {"names": [accepted(n) for n in sites], "play_look_defaults": []}
            reg, md = registry.build(None, files=[f], census=census)
            by = {r["feature"]: (r["read_by"], r["status"]) for r in reg["switches"]}
            self.assertEqual(by["qa-listed"], (None, ["accepted_unread"]))
            self.assertEqual(by["qa-read"], ("direct", []))
            self.assertEqual(by["qa-bit-used"], ("carrier", []))
            self.assertEqual(by["qa-bit-unused"], (None, ["accepted_unread"]))  # only ALL names its bit
            self.assertEqual(by["qa-field-read"], ("carrier", []))
            self.assertEqual(by["qa-field-dead"], (None, ["accepted_unread"]))
            self.assertEqual(by["qa-by-index"], ("index", ["read_by_index"]))
            self.assertEqual(by["qa-zipped"], ("carrier", []))
            self.assertEqual(by["qa-wrapped"], ("direct", []))  # through a wrapper of a helper
            self.assertNotIn("--qa-wrapped", sites)  # the helper reads only the --no- form
            self.assertEqual(by["qa-closure"], ("direct", []))  # through a closure a helper fills
            self.assertEqual(reg["census"]["accepted_unread"], ["qa-bit-unused", "qa-field-dead", "qa-listed"])
            # the plant: wire the read switch to nothing
            f.write_text(text.replace('read: !has("--no-qa-read")', "read: true"))
            sites2 = registry.scan([f])
            reg2, _ = registry.build(None, files=[f], census={"names": [accepted(n) for n in sites2], "play_look_defaults": []}, old=reg)
            self.assertIn("qa-read", reg2["census"]["accepted_unread"])
            self.assertTrue(any("qa-read: status" in e for e in registry.compare(reg, reg2)))
            # and once regenerated and committed, the ratchet against the base still fails
            grown, note = registry.ratchet(reg2, reg)
            self.assertIsNone(note)
            self.assertIn("qa-read: joined the census list accepted_unread", " ".join(grown))
            self.assertEqual(registry.ratchet(reg, reg), ([], None))
            self.assertEqual(registry.ratchet(reg2, {**reg, "rule": 1})[0], [])

    def _reg(self, path, text, old=None):
        path.write_text(text)
        sites = registry.scan([path])
        census = {"names": [accepted(n) for n in sites if n != "--qa-refused"] + [refused("--qa-refused")], "play_look_defaults": []}
        return registry.build(None, files=[path], census=census, old=old)

    def test_moved_lines_keep_the_registry_fresh_and_a_new_switch_makes_it_stale(self):
        # round 1's registry stored every site's line number: any edit above a site made it stale
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eo-qa" / "src" / "lib.rs"
            f.parent.mkdir(parents=True)
            reg, md = self._reg(f, PLANTED)
            for r in reg["switches"]:
                r["added"], r["added_commit"] = "2026-12-01", "c4d7fdcd"
            moved, _ = self._reg(f, "\n\n// a comment\n" + PLANTED, old=reg)
            self.assertEqual(registry.compare(reg, moved), [])
            self.assertEqual(moved["switches"][0]["added_commit"], "c4d7fdcd")  # kept, not re-blamed
            grown, _ = self._reg(f, PLANTED.replace('"--qa-live" => {}', '"--qa-live" => {}\n        "--qa-planted-new" => {}'), old=reg)
            errs = " ".join(registry.compare(reg, grown))
            self.assertIn("qa-planted-new: named in code", errs)

    def test_only_switch_lists_give_bare_names(self):
        # round 1 listed the bench's pass table rows ("cull", 0) as switches --cull and --no-cull
        src = 'const SERIAL: &[(&str, usize)] = &[\n    ("cull", 0),\n];\nconst SET_A_SWITCHES: &[(&str, u32)] = &[\n    ("leaf-litter", SET_A_LEAF_LITTER),\n];\n'
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "eo-qa" / "src" / "lib.rs"
            f.parent.mkdir(parents=True)
            f.write_text(src + 'pub const ENV_SWITCHES: [&str; 2] =\n    ["bed-ripples", "fish-life"];\n')
            sites = registry.scan([f])
            self.assertNotIn("--cull", sites)
            self.assertIn("--leaf-litter", sites)
            self.assertIn("--no-leaf-litter", sites)
            self.assertIn("--bed-ripples", sites)
            self.assertIn("--no-fish-life", sites)

    MODULE = """
pub const SWITCHES: [&str; 2] = ["--qa-module", "--no-qa-module"];
pub const SPARE_SWITCHES: [&str; 2] = ["--qa-uncalled", "--no-qa-uncalled"];
pub fn accepts(arg: &str) -> bool { SWITCHES.contains(&arg) || SPARE_SWITCHES.contains(&arg) }
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}
pub fn on() -> bool {
    let brace = '{';
    on_in(&std::env::args().collect::<Vec<_>>())
}
fn spare_in(args: &[String]) -> bool { args.iter().any(|a| a == SPARE_SWITCHES[0]) }
pub fn spare() -> bool { spare_in(&[]) }
#[cfg(test)]
mod tests {
    fn t() { assert!(super::spare()); }
}
"""
    CALLER = """
fn parses(s: &str) {
    match s {
        s if crate::quiet::accepts(s) => {}
    }
}
fn draw() {
    if crate::quiet::on() {}
}
"""

    def _files(self, d, texts):
        out = []
        for name, text in texts.items():
            f = Path(d) / "eo-qa" / "src" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)
            out.append(f)
        return out

    def _status(self, files):
        sites = registry.scan(files)
        census = {"names": [accepted(n) for n in sites], "play_look_defaults": []}
        reg, _ = registry.build(None, files=files, census=census)
        return {r["feature"]: (r["read_by"], r["status"]) for r in reg["switches"]}

    def test_a_module_reads_its_switch_list_when_its_reader_is_called_elsewhere(self):
        with tempfile.TemporaryDirectory() as d:
            by = self._status(self._files(d, {"quiet.rs": self.MODULE, "lib.rs": self.CALLER}))
            self.assertEqual(by["qa-module"], ("module", []))
            # `spare()` is called by its own tests only, and `accepts` reads nothing
            self.assertEqual(by["qa-uncalled"], (None, ["accepted_unread"]))

    def test_a_module_whose_on_nobody_calls_is_still_reported(self):
        with tempfile.TemporaryDirectory() as d:
            caller = self.CALLER.replace("if crate::quiet::on() {}", "")
            by = self._status(self._files(d, {"quiet.rs": self.MODULE, "lib.rs": caller}))
            self.assertEqual(by["qa-module"], (None, ["accepted_unread"]))

    def test_multiple_pairs_require_their_own_reachable_value_read(self):
        text = """
pub const SLATS: [&str; 2] = ["--qa-slats", "--no-qa-slats"];
pub const COVER: [&str; 2] = ["--qa-cover", "--no-qa-cover"];
pub const SPARE: [&str; 2] = ["--qa-spare", "--no-qa-spare"];
fn last_of(args: &[String], pair: &[&str; 2]) -> bool {
    args.iter().rev().find(|a| pair.contains(&a.as_str())).is_some_and(|a| a == pair[0])
}
pub fn active(args: &[String]) -> bool {
    let _ = SPARE.contains(&"");
    let slats = args.iter().rev().find(|a| SLATS.contains(&a.as_str())).is_some_and(|a| a == SLATS[0]);
    slats && last_of(args, &COVER)
}
"""
        with tempfile.TemporaryDirectory() as d:
            def status(body, call="fn run() { let _ = quiet::active(&[]); }"):
                return self._status(self._files(d, {"quiet.rs": body, "main.rs": call}))
            result = status(text)
            self.assertEqual(result["qa-slats"], ("module", []))
            self.assertEqual(result["qa-cover"], ("module", []))
            self.assertEqual(result["qa-spare"], (None, ["accepted_unread"]))
            self.assertEqual(status(text, "")["qa-slats"], (None, ["accepted_unread"]))
            self.assertEqual(status(text.replace("a == pair[0]", "true"))["qa-cover"], (None, ["accepted_unread"]))

    def test_device_permission_is_consumed_by_the_renderers_value_pair_reader(self):
        renderer = ROOT / "native/eo-render/src"
        sites = registry.scan([renderer / "rt_scene/query_device.rs", renderer / "lib.rs"])
        for name in ("--software-rays-only", "--no-software-rays-only"):
            self.assertIn("module", [site.get("via") for site in sites[name]])

    def test_value_pair_reader_only_counts_its_actual_argument(self):
        text = """
pub const ACTIVE: [&str; 2] = ["--qa-active", "--no-qa-active"];
pub const SPARE: [&str; 2] = ["--qa-spare", "--no-qa-spare"];
fn selected(raw: &[String], pair: [&str; 2]) -> bool {
    raw.iter().rev()
        .find(|arg| pair.contains(&arg.as_str()))
        .is_some_and(|arg| *arg == pair[0])
}
pub fn active() -> bool {
    selected(crate::args(), ACTIVE) || accepts(crate::args(), SPARE)
}
pub fn accepts(raw: &[String], pair: [&str; 2]) -> bool {
    selected(raw, SPARE)
}
"""
        with tempfile.TemporaryDirectory() as d:
            def status(source, caller="fn start() { quiet::active(); }"):
                return self._status(self._files(d, {"quiet.rs": source, "main.rs": caller}))
            result = status(text)
            self.assertEqual(result["qa-active"], ("module", []))
            self.assertEqual(result["qa-spare"], (None, ["accepted_unread"]))
            for source, caller in [
                (text, ""),
                (text.replace("*arg == pair[0]", "true"), "fn start() { quiet::active(); }"),
                (text.replace("selected(crate::args(), ACTIVE)", "other::selected(crate::args(), ACTIVE)"),
                 "fn start() { quiet::active(); }"),
            ]:
                self.assertEqual(status(source, caller)["qa-active"], (None, ["accepted_unread"]))

    def test_grouped_pairs_require_a_live_reader_and_an_actual_choice(self):
        definition = 'pub const QA_SWITCHES: [&str; 2] =\n    ["--qa-on", "--no-qa-on"];'
        parser = """
const PAIRS: [[&str; 2]; 1] = [
    quiet::QA_SWITCHES,
];
pub fn read(arg: &str) -> bool {
    if let Some(i) = PAIRS.iter().position(|p| p.contains(&arg)) {
        return arg == PAIRS[i][0];
    }
    false
}
"""
        with tempfile.TemporaryDirectory() as d:
            def status(body, caller):
                return self._status(self._files(d, {
                    "quiet.rs": definition, "group.rs": body, "main.rs": caller,
                }))["qa-on"]
            caller = "fn run(arg: &str) { let _ = group::read(arg); }"
            self.assertEqual(status(parser, caller), ("module", []))
            self.assertEqual(status(parser, ""), (None, ["accepted_unread"]))
            self.assertEqual(status(parser.replace("arg == PAIRS[i][0]", "true"), caller),
                             (None, ["accepted_unread"]))

    def test_a_new_registry_cannot_approve_a_lost_call_or_a_changed_default(self):
        with tempfile.TemporaryDirectory() as d:
            def measured(source):
                files = self._files(d, {
                    "quiet.rs": self.MODULE, "lib.rs": source,
                    "switch_census/activation.rs": "fn explain() -> bool { crate::quiet::on() }",
                })
                sites = registry.scan(files)
                return registry.build(None, files=files, census={
                    "names": [accepted(n) for n in sites], "play_look_defaults": [],
                    "launch": {"aliases": {}, "prerequisites": {}, "profiles": {
                        "play": {"quality": "high", "arguments": ["--play"], "inserted": [],
                                 "resolved": {"qa-module": True}}}}})[0]
            base = measured(self.CALLER)
            broken = measured(self.CALLER.replace("if crate::quiet::on() {}", ""))
            errors = registry.review_errors(base, broken, [], [])
            self.assertTrue(any("qa-module" in e and "read" in e for e in errors), errors)
            rebuilt = measured(self.CALLER)
            self.assertEqual(registry.review_errors(base, rebuilt, [], []), [])
            rebuilt["launch"]["inactive"] = {"qa-module": "No active reader"}
            self.assertIn("inactive", registry.launch_changes(base, rebuilt)["qa-module"])
            self.assertIn("inactive", registry.launch_changes(rebuilt, base)["qa-module"])
            del rebuilt["launch"]["inactive"]
            for key, value in [
                ("mode_requirements", {"net": {"inactive_reason": "The server owns this action."}}),
                ("implied_by", ["qa-apron"]),
            ]:
                rebuilt["launch"][key] = {"qa-module": value}
                for before, after in ((base, rebuilt), (rebuilt, base)):
                    self.assertEqual(registry.launch_changes(before, after)["qa-module"], {key})
                    self.assertTrue(any("qa-module" in error for error in registry.review_errors(before, after, [], [])))
                del rebuilt["launch"][key]
            rebuilt["launch"]["profiles"]["play"]["resolved"]["qa-module"] = False
            self.assertIn("play", registry.launch_changes(base, rebuilt)["qa-module"])
            invalid = [{"features": ["qa-module"], "owner": "eo-app", "decision": "experimental"}]
            failures = registry.review_errors(base, rebuilt, [], invalid)
            self.assertTrue(any("condition" in e for e in failures))
            self.assertTrue(any("behavior test" in e for e in failures))
            review = [dict(invalid[0], condition="Exercise both paths in play",
                           reason="Keep this opt-in pending the key test",
                           test="native/eo-app/src/switch_census.rs#switch_census_knows_a_real_switch_and_refuses_a_made_up_one")]
            self.assertEqual(registry.review_errors(base, rebuilt, [], review), [])
            self.assertTrue(registry.review_errors(base, rebuilt, review, review))
            self.assertTrue(registry.review_errors(base, broken, [], [dict(review[0], decision="normal")]))
            normal = [dict(review[0], decision="normal")]
            self.assertTrue(any("fresh play" in e for e in registry.review_errors(base, rebuilt, [], normal)))
            lost = [dict(review[0], test="native/eo-app/src/switch_census.rs#removed_behavior_test")]
            self.assertTrue(any("behavior test" in e for e in registry.review_errors(base, base, lost, lost)))
            self.assertTrue(any("lost its shipping decision" in e for e in registry.review_errors(base, base, normal, [])))

    def test_a_private_wrapper_does_not_spread_to_other_fns_of_its_name(self):
        guards = 'fn launched(a: &[String], on: &str) -> bool { crate::last_switch(a, on) }\npub fn x() { launched(&[], "qa-wrapped-here"); }\n'
        other = 'pub fn launched(label: &str) {}\npub fn part(label: &str) { launched(label) }\npub fn y() { part("qa-label"); }\n'
        with tempfile.TemporaryDirectory() as d:
            sites = registry.scan(self._files(d, {"guards.rs": guards, "other.rs": other}))
            self.assertIn("--qa-wrapped-here", sites)
            self.assertNotIn("--qa-label", sites)

    def test_streams_match_whole_words(self):
        # round 1 put agent-density under SU because "age" is in "agent"
        self.assertEqual(registry.stream_of("agent-density", ["eo-app"])[0], "CH")
        self.assertEqual(registry.stream_of("aged-aggregate", ["eo-app"])[0], "ST")
        self.assertEqual(registry.stream_of("lamps", [])[0], "LI")

    def test_a_readme_edit_that_moves_lines_keeps_the_registry_fresh(self):
        # found by a shallow-clone run of the CI step: README line numbers were stored
        reg, _ = registry.build(None, census=registry.recorded_census(json.loads((registry.OUT_DIR / "switches.json").read_text())))
        for d in reg["documented"]:
            self.assertTrue(all(":" not in w for w in d["docs"]), d)

    def test_the_tracked_registry_is_fresh(self):
        self.assertEqual(registry.check(registry.OUT_DIR, None), [])


class StepLedger(unittest.TestCase):
    PLAN = "| Step | What |\n| --- | --- |\n| **EN12** The switch registry | x |\n| **V2a** Light under trees | y |\n| **LI0** | Truth tools: z |\n"

    def test_the_plan_rows_are_read(self):
        steps = ledger.plan_steps(self.PLAN)
        self.assertEqual([s["id"] for s in steps], ["EN12", "V2a", "LI0"])
        self.assertEqual(steps[1]["stream"], "VG")
        self.assertTrue(steps[2]["title"].startswith("Truth tools"))

    def test_planted_bad_rows_are_refused(self):
        steps = ledger.plan_steps(self.PLAN)
        bad = [
            {"id": "XX1", "rung": 1, "commit": "a", "evidence": "e"},
            {"id": "EN12", "rung": 2},
            {"id": "V2a", "rung": 7, "commit": "a", "evidence": "e", "built_by": "me", "confirmed_by": "me"},
            {"id": "LI0", "rung": 1, "commit": "a", "evidence": "e", "note": "done"},
        ]
        errs = " ".join(ledger.validate(steps, bad))
        for want in ("not a step", "needs a commit", "not the builder", "name the rung"):
            self.assertIn(want, errs)
        self.assertEqual(ledger.validate(steps, [{"id": "EN12", "rung": 1, "commit": "a", "evidence": "e"}], commits=False), [])

    def test_round_one_critics_plants_are_refused(self):
        # each was accepted by round 1's validate
        steps = ledger.plan_steps(self.PLAN)
        ok = {"id": "EN12", "rung": 2, "commit": "c4d7fdcd", "evidence": "e", "built_by": "me"}
        self.assertEqual(ledger.validate(steps, [ok]), [])
        cases = [
            ([ok, {**ok, "rung": 1}], "two rows for one step"),
            ([{**ok, "rung": 3}], "needs its proof"),
            ([{**ok, "rung": 7, "proof": "p", "confirmed_by": "other"}], "date and the confirmer's evidence"),
            ([{**ok, "reviews": [{"by": "me", "on": "2026-12-09", "rung": 2, "evidence": "x"}]}], "not the builder"),
            ([{**ok, "reviews": [{"by": "critic", "rung": 2}]}], "a rung, a date and its evidence"),
        ]
        if ledger.commit_missing("c4d7fdcd") is not None:  # a shallow clone (CI) cannot tell
            cases.append(([{**ok, "commit": "0badc0de"}], "not in the repository"))
        for rows, want in cases:
            self.assertIn(want, " ".join(ledger.validate(steps, rows)), rows)

    def test_a_review_sets_the_standing_rung_and_a_step_can_fall(self):
        r = {"id": "EN12", "rung": 3}
        self.assertEqual(ledger.standing(r), (3, "claimed"))
        self.assertEqual(ledger.standing({**r, "reviews": [{"rung": 3}]}), (3, "reviewed"))
        self.assertEqual(ledger.standing({**r, "reviews": [{"rung": 3}, {"rung": 2}]}), (2, "fallen"))


class LayerManifest(unittest.TestCase):
    def test_refresh_updates_only_reviewed_tables_even_with_a_shared_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp).resolve()
            folder = native / "eo-fixture/data"
            folder.mkdir(parents=True)
            data = folder / "cars.json"
            extra = folder / "cars.provenance.json"
            note = folder / "cars.NOTICE.txt"
            data.write_text("first")
            extra.write_text("source")
            note.write_text("Original measurements. Apache-2.0\n")
            layers.refresh_notices([data, extra], native)
            first = note.read_text()
            old_digest = layers.sha256(data)
            data.write_text("second")
            extra.write_text("unreviewed")
            layers.refresh_notices([data], native)
            layers.refresh_notices([data], native)
            self.assertEqual(note.read_text(), first.replace(old_digest, layers.sha256(data)))
            with self.assertRaises(ValueError):
                layers.refresh_notices([native / "eo-fixture/data/cars.NOTICE.txt"], native)

    def test_a_layer_without_a_notice_and_a_changed_file_are_found(self):
        with tempfile.TemporaryDirectory() as d:
            place = Path(d)
            (place / "a.json").write_text("{}")
            (place / "a.NOTICE.txt").write_text("License: PDDL 1.0\nOutput sha256: " + "0" * 64 + " (a.json)\nProduced by: scripts/x.py\n")
            (place / "b.bin.gz").write_bytes(b"x")
            ls = layers.layers(place)
            self.assertEqual([(n, nt is not None) for n, _, nt in ls], [("a.json", True), ("b.bin.gz", False)])
            r = layers.row("a.json", place / "a.json", place / "a.NOTICE.txt", [("eo-x", 'load("a.json")')], {})
            self.assertEqual(r["licences"], ["PDDL-1.0"])
            self.assertIs(r["digest_matches_notice"], False)
            self.assertEqual(r["readers"], ["eo-x"])
            self.assertIs(r["builder_in_repo"], False)

    def test_a_crate_table_without_a_notice_is_listed(self):
        with tempfile.TemporaryDirectory() as d:
            native = Path(d)
            data = native / "eo-qa" / "data"
            data.mkdir(parents=True)
            (data / "kept.json").write_text("{}")
            (data / "kept.NOTICE.txt").write_text("CC0\n")
            (data / "planted.json.gz").write_bytes(b"x")
            (data / "build-kept.py").write_text("")
            (native / "assets").mkdir()
            (native / "assets" / "people-motions-manifest.json").write_text("{}")
            got = [(Path(n).name, nt is not None) for n, _, nt in layers.crate_tables(native)]
            # round 3: an asset manifest is a table too
            self.assertEqual(got, [("people-motions-manifest.json", False), ("kept.json", True), ("planted.json.gz", False)])

    def test_tables_compiled_in_or_planted_under_src_are_tables(self):
        # round 2's critic: scripts/world-data/sources/*.json compiled in, native/assets/dem-manifest.json
        # and a table planted under native/<crate>/src/ were in neither list
        with tempfile.TemporaryDirectory() as d:
            native = Path(d)
            src = native / "eo-qa" / "src"
            src.mkdir(parents=True)
            outside = Path(d) / "elsewhere"
            outside.mkdir()
            (outside / "standards.json").write_text("{}")
            (src / "lib.rs").write_text('const A: &[u8] = include_bytes!("../../elsewhere/standards.json");\nconst S: &str = include_str!("draw.wgsl");\n')
            (src / "draw.wgsl").write_text("")
            (src / "planted.json").write_text('{"license": "CC0-1.0"}')
            (src / "LICENSE").write_text("MIT")
            got = {Path(n).name: (nt is not None) for n, _, nt in layers.crate_tables(native)}
            self.assertEqual(sorted(got), ["planted.json", "standards.json"])
            r = layers.row("planted.json", src / "planted.json", None, [], {})
            self.assertEqual((r["notice"], r["licences"]), ("self", ["CC0-1.0"]))

    def test_the_real_sources_and_dem_manifest_are_counted(self):
        names = {n for n, _, _ in layers.crate_tables(layers.NATIVE)}
        self.assertIn("scripts/world-data/sources/california-street-standards.json", names)
        self.assertIn("native/assets/dem-manifest.json", names)

    def test_every_open_gap_is_listed_and_the_list_only_shrinks(self):
        # round 1 passed a changed digest, a missing licence and missing builders, and held the
        # crate tables under a count anyone could raise
        man = layers.build()
        known = layers.known_gaps(layers.KNOWN_GAPS.read_text())
        self.assertEqual(layers.gap_errors(man, known, None), [])
        self.assertIn(("gaps", "digest_differs_from_notice", "sf-footprint-supplement.json"), known)
        planted = {**man, "gaps": {**man["gaps"], "no_licence": man["gaps"]["no_licence"] + ["qa-planted.json"]}}
        self.assertIn("qa-planted.json: a provenance gap not listed", " ".join(layers.gap_errors(planted, known, None)))
        fixed = {**man, "gaps": {**man["gaps"], "digest_differs_from_notice": []}}
        self.assertIn("fixed: delete its entry", " ".join(layers.gap_errors(fixed, known, None)))
        grown = known | {("gaps", "no_licence", "qa-planted.json")}
        self.assertIn("the list only shrinks", " ".join(layers.gap_errors(planted, grown, known)))
        self.assertEqual(man["gaps"]["no_notice"], [])


class PassTimers(unittest.TestCase):
    def test_the_census_counts_every_site(self):
        c = passes.census()
        self.assertEqual(c["counts"]["sites"], sum(c["counts"][k] for k in passes.STATES))
        self.assertGreater(c["counts"]["sites"], 50)

    def test_the_tracked_census_is_fresh_and_a_planted_untimed_pass_is_counted(self):
        self.assertEqual(json.loads(passes.OUT.read_text()), passes.census())
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "native" / "eo-qa" / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text(
                'fn a(e: &mut E) { e.begin_render_pass(&D { label: Some("qa timed"), timestamp_writes: tw, ..Default::default() }); }\n'
                'fn b(e: &mut E) { e.begin_compute_pass(&C { label: Some("qa planted"), timestamp_writes: None }); }\n'
                '\n\nfn c(e: &mut E) { e.begin_render_pass(&desc); }\n'
                'fn d(e: &mut E) { e.begin_compute_pass(&C { label: Some("qa lit"), timestamp_writes: Some(W { query_set: q }) }); }\n'
                # round 2's critic: an Option that is always None read as timed
                'fn f(e: &mut E) {\n    let tw = None;\n    e.begin_compute_pass(&C { label: Some("qa never filled"), timestamp_writes: tw });\n}\n')
            root, native = passes.ROOT, passes.NATIVE
            passes.ROOT, passes.NATIVE = Path(d), Path(d) / "native"
            try:
                c = passes.census()
            finally:
                passes.ROOT, passes.NATIVE = root, native
            self.assertEqual(c["counts"], {"sites": 5, "timed": 1, "conditional": 1, "untimed": 2, "unknown": 1})
            self.assertEqual([s["n"] for s in c["sites"]], [1, 2, 3, 4, 5])

    def test_only_test_code_is_left_out_of_the_census(self):
        go = 'e.begin_compute_pass(&C { label: Some("%s"), timestamp_writes: None });'
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "native" / "eo-qa" / "src"
            (src / "deep").mkdir(parents=True)
            (src / "lib.rs").write_text(
                "#[test]\nfn bare() {\n    " + go % "qa bare test" + "\n}\n"
                "fn one(e: &mut E) { " + go % "qa one" + " }\n"
                # a shader's and a format's braces are no code
                '#[cfg(test)]\nmod tests {\n    const A: &str = r#"\n}\n}\n"#;\n    const B: &str = "}}";\n    fn t() { ' + go % "qa in tests" + " }\n}\n"
                "fn two(e: &mut E) { " + go % "qa two" + " }\n"
                "struct S {\n    #[cfg(test)]\n    seen: u32,\n}\n"
                "fn three(e: &mut E) { " + go % "qa three" + " }\n"
                "#[cfg(test)]\nmod outer;\nmod kept;\n")
            (src / "outer.rs").write_text('#[path = "deep/inner.rs"]\nmod inner;\n')
            (src / "deep" / "inner.rs").write_text("fn t() { " + go % "qa inner" + " }\n")
            (src / "kept.rs").write_text("fn four(e: &mut E) { " + go % "qa four" + " }\n")
            root, native = passes.ROOT, passes.NATIVE
            passes.ROOT, passes.NATIVE = Path(d), Path(d) / "native"
            try:
                c = passes.census()
            finally:
                passes.ROOT, passes.NATIVE = root, native
            self.assertEqual(sorted(s["label"] for s in c["sites"]), ["qa four", "qa one", "qa three", "qa two"])

    def test_untimed_passes_only_shrink(self):
        # round 2's critic: a planted untimed pass, then --write, passed --check
        now = passes.census()
        base = json.loads(json.dumps(now))
        f = next(iter(now["by_file"]))
        base["by_file"][f]["untimed"] = now["by_file"][f]["untimed"] - 1
        self.assertIn("grew", " ".join(passes.ratchet(now, base)))
        self.assertEqual(passes.ratchet(now, now), [])
        self.assertEqual(passes.ratchet(now, {**base, "rule": 1}), [])  # another rule is not compared


if __name__ == "__main__":
    unittest.main()
