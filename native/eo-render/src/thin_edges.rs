//! `--thin-edges-keep-light`: a surface one pixel wide takes the light of the surfaces beside it.
//!
//! The bounce light and the sun's shadow are traced for every second pixel each way and spread
//! over the picture by depth (rt_composite.wgsl). A thin surface that lies on an odd column or row
//! only, the edge of a casing, a leaf, a rail, has no sample at its own depth. All four round it
//! are then refused and the first guess of the city pass stays: a whole open sky, and the shadow
//! map's sun, also in a room. Edges showed as bright dashes, one for every two pixels the edge
//! moves across. With this switch such a pixel takes the sample nearest in depth, of a surface
//! that faces its own side where there is one.
//!
//! In a room any distance will do, for the open sky is never right there; and with no sample of
//! the sun at all (the surfaces round it are all turned from it) it has no sun. Outdoors the
//! sample must lie within 0.3 m and a tenth of the distance: a wire far before a wall does see
//! the open sky.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--thin-edges-keep-light", "--no-thin-edges-keep-light"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Whether the composite's text has it: with the switch, or in a lab, where the toggle
/// `thin_edges_keep_light` turns it on and off by a uniform.
fn built() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    on() || crate::lab::enabled()
}

/// Two in the sum of the composite's `restir.w`.
pub(crate) fn active() -> bool {
    built() && crate::lab::toggle_bool("thin_edges_keep_light", on())
}

pub fn status() -> serde_json::Value {
    serde_json::json!({ "built": built(), "active": active() })
}

/// The metres to the sample a pixel outdoors may take, and whether it is in a room: seen from the
/// room's side, 0.35 m nearer the eye, since a door's leaf and a window's frame stand in the wall,
/// just outside the room's volume, and a volume begins at a third of its full weight there.
const REACH: &str = "0.3 + 0.1 * vd";
const ROOM: &str = "max(in_box, iv_eval(rel * (1.0 - 0.35 / max(length(rel), 0.7)) + look.cam_pos.xyz).seal_sky) > 0.2";

const BOUNCE: &str = "        if (s.w > 0.0) {
            let ga = textureLoad(rc_gb_a, p, 0);
            let gb = textureLoad(rc_gb_b, p, 0);
            let n = n_up;
";
const SUN: &str = "            s = rc_upsample_shadow(rc_shadow, rc_shadow_z, p, vd, n_up);
";

/// Puts it into the composite's text; all its work is behind the refusal of the four samples.
pub(crate) fn mend(source: &mut String) {
    use crate::rt_waves::swap;
    if !built() {
        return;
    }
    let room = if source.contains("let in_iv = iv_eval(") {
        ROOM
    } else if source.contains("    var in_box = 0.0;\n") {
        "in_box > 0.2"
    } else {
        "false"
    };
    // (the probes' composite, lumen/mod.rs `guarded_composite`, has a `var` there already)
    if source.contains("let s = rc_upsample(rc_gi,") {
        swap(source, "let s = rc_upsample(rc_gi,", "var s = rc_upsample(rc_gi,");
    }
    let bounce = format!(
        "        if (s.w <= 0.0 && rc_view.restir.w > 1.5) {{
            s = te_bounce(p, vd, n_up, select({REACH}, 1e4, {room}));
        }}
{BOUNCE}"
    );
    swap(source, BOUNCE, &bounce);
    let sun = format!(
        "{SUN}            if (s.w <= 0.0 && rc_view.restir.w > 1.5) {{
                s = te_sunlit(p, vd, n_up, {REACH});
                if (s.w <= 0.0 && {room}) {{ s = rc_value(vec4<f32>(0.0), 1.0); }}
            }}
"
    );
    swap(source, SUN, &sun);
    let text = crate::wgsl!("thin_edges.wgsl");
    source.push_str(text);
    source.push_str(&text.replace("te_bounce", "te_sunlit").replace("rc_gi", "rc_shadow"));
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use crate::wgsl_cpu::{Shader, V};
    use wgpu::naga;

    fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        FORCED.with(|f| f.set(Some(on)));
        let out = body();
        FORCED.with(|f| f.set(None));
        out
    }

    fn parsed(label: &str, src: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        m
    }

    #[test]
    fn thin_edges_follow_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-thin-edges-keep-light", "--thin-edges-keep-light"].into_iter()));
        assert!(!requested(["--thin-edges-keep-light", "--no-thin-edges-keep-light"].into_iter()));
    }

    /// Off is the text without a trace of it. On, the additions are all there is, and the shader
    /// builds: with and without rooms, the finer spread and the screen probes' own reading.
    #[test]
    fn the_composite_builds_with_and_without_thin_edges() {
        for (interior_volumes, rt_refine) in [(false, false), (true, false), (false, true), (true, true)] {
            let f = ShaderFeatures { rt_gi: true, rt_shadows: true, interior_volumes, rt_refine, ..ShaderFeatures::NONE };
            let off = look::with_shader_features(f, || with(false, crate::rt_composite::shader_source));
            assert!(!off.contains("te_bounce") && !off.contains("restir.w"), "off");
            let mut texts = vec![("four samples", off.clone())];
            if off.contains("let s = rc_upsample(rc_gi,") {
                let mut owned = off.clone();
                crate::rt_gi::lumen::guarded_composite(&mut owned);
                texts.push(("the probes' own", owned));
            }
            for (path, text) in texts {
                let label = format!("{path}, rooms {interior_volumes}, refined {rt_refine}");
                let mut on = text.clone();
                with(true, || mend(&mut on));
                parsed(&label, &on);
                for call in ["te_bounce(p, vd, n_up,", "te_sunlit(p, vd, n_up,", "fn te_bounce(", "fn te_sunlit("] {
                    assert_eq!(on.matches(call).count(), 1, "{label}: {call}");
                }
                assert_eq!(on.contains("rel * (1.0 - 0.35"), interior_volumes, "{label}: the rooms");
                // without what was added the text is the old one
                let mut back = on[..on.find("\n// (`--thin-edges-keep-light`").expect("the functions")].to_string();
                while let Some(at) = back.find("            if (s.w <= 0.0 && rc_view.restir.w > 1.5) {\n                s = te_sunlit") {
                    let end = at + back[at..].find("\n            }\n").unwrap() + "\n            }\n".len();
                    back.replace_range(at..end, "");
                }
                let at = back.find("        if (s.w <= 0.0 && rc_view.restir.w > 1.5) {\n            s = te_bounce").unwrap();
                let end = at + back[at..].find("\n        }\n").unwrap() + "\n        }\n".len();
                back.replace_range(at..end, "");
                assert!(back.replace("var s = rc_upsample(rc_gi,", "let s = rc_upsample(rc_gi,") == text, "{label}: only additions");
            }
        }
    }

    /// A rail one pixel wide at 2 m, on column 5, before a wall at 2.5 m that faces the eye and
    /// beside a floor that faces up: the even pixels, which hold the samples, miss it.
    #[test]
    fn a_rail_between_two_samples_takes_the_light_beside_it() {
        let f = ShaderFeatures { rt_gi: true, rt_shadows: true, ..ShaderFeatures::NONE };
        let mut src = look::with_shader_features(f, || with(false, crate::rt_composite::shader_source));
        with(true, || mend(&mut src));
        let s = Shader::new(parsed("rail", &src));
        const N: usize = 12;
        const H: usize = N / 2;
        let mut view = s.zeros("RtCompositeView");
        let V::L(rows) = &mut view else { unreachable!() };
        rows[s.member("RtCompositeView", "size")] = V::vec(&[H as f32, H as f32, N as f32, N as f32]);
        s.store(&s.global("rc_view"), view);
        let (eye, up, away) = ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]);
        // by half-resolution column: depth, way it faces, light
        let lay = |cols: [(f32, [f32; 3], f32); H]| {
            let at = |k: usize| cols[k % H];
            for (z, light) in [("rc_gi_z", "rc_gi"), ("rc_shadow_z", "rc_shadow")] {
                s.picture(z, H, (0..H * H).map(|k| V::vec(&[at(k).0, 0.0, 0.0, 0.0])).collect());
                s.picture(light, H, (0..H * H).map(|k| V::vec(&[at(k).2, 0.0, 0.0, 1.0])).collect());
            }
            let n = |k: usize| cols[(k % N) / 2].1.map(|v| v * 0.5 + 0.5);
            s.picture("rc_gb_n", N, (0..N * N).map(|k| V::vec(&[n(k)[0], n(k)[1], n(k)[2], 1.0])).collect());
        };
        let ask = |name: &str, faces: [f32; 3], reach: f32| {
            let got = s.call(name, vec![V::L(vec![V::I(5), V::I(5)]), V::F(2.0), V::vec(&faces), V::F(reach)]).unwrap();
            let got = got.list().to_vec();
            (got[0].floats()[0], got[1].f())
        };
        // column 2 holds pixel 4 and column 3 pixel 6: the rail's two neighbours
        let wall = (2.5, eye, 100.0);
        let floor = (2.1, up, 7000.0);
        lay([wall, wall, wall, floor, wall, wall]);
        for name in ["te_bounce", "te_sunlit"] {
            assert_eq!(ask(name, eye, 1e4), (100.0, 1.0), "{name}: its own side, though the floor is nearer");
            assert_eq!(ask(name, up, 1e4), (7000.0, 1.0), "{name}: its top takes the floor's");
            assert_eq!(ask(name, away, 1e4), (7000.0, 1.0), "{name}: none on its side: the nearest");
            assert_eq!(ask(name, eye, 0.3), (7000.0, 1.0), "{name}: the wall is out of reach");
            assert_eq!(ask(name, eye, 0.05).1, 0.0, "{name}: nothing in reach");
        }
        // sky, and faces turned from the sun, hold no sample
        let none = (-1.0, eye, 9e9);
        lay([none; H]);
        assert_eq!(ask("te_bounce", eye, 1e4).1, 0.0);
        assert_eq!(ask("te_sunlit", eye, 1e4).1, 0.0);
    }
}
