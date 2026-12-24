//! What a pane one can see through mirrors (look.rs `BLEND_GLASS_RT_HOOK`): a bay window over a room
//! one can walk into, a shop front, a lobby. Two switches, both off by default, both live in the lab.
//!
//! `--pane-ray-on-line` (`--no-pane-ray-on-line`): a mirror ray that meets the window's own recess, a
//! soffit or a pier within 0.90 m starts again past it. It started again 0.68 m out from the glass,
//! off its own line, so the mirrored street jumped where such an edge begins: a level cut across the
//! bay, each tree there twice (25 to 48 pixels apart in the home's view 01). Now it goes on along its
//! own line until it is that far out, as the opaque panes' ray does (rt_reflect.wgsl `rr_glass_hit`).
//! As many rays as before.
//!
//! `--pane-leaves` (`--no-pane-leaves`; with `--glass-detail` and the traced leaf shadows): the ray
//! meets the trees' own leaves and the walls' relief, as the opaque panes' does (`rr_leaf_hit`), not
//! the trees' closed stand-ins. One ray more a pixel of such glass.

pub const SWITCHES: [&str; 4] = ["--pane-ray-on-line", "--no-pane-ray-on-line", "--pane-leaves", "--no-pane-leaves"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// The two switches as `args` leave them, the last of each pair.
fn asked<S: AsRef<str>>(args: &[S]) -> [bool; 2] {
    [0, 2].map(|k| args.iter().rev().find_map(|a| SWITCHES[k..k + 2].iter().position(|s| *s == a.as_ref())) == Some(0))
}

/// Whether a command line asks for the trees' own leaves.
pub fn leaves_requested<S: AsRef<str>>(args: &[S]) -> bool {
    asked(args)[1]
}

fn at_start() -> [bool; 2] {
    static ON: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()))
}

/// A ray past its recess is this far out of the wall (m), and follows its own line for at most
/// `ALONG_M`: only one so flat to the wall that this is not enough is moved out for the rest.
const OUT_M: f32 = 0.68;
const ALONG_M: f32 = 1.5;

/// The pane's trace as the switches stand, and the functions it calls.
pub(crate) fn hook(text: String) -> (String, String) {
    let on = at_start();
    let f = crate::look::shader_features();
    let leaves = crate::lab::toggle_bool("pane_leaves", on[1]) && f.glass_detail && f.rt_shadows && f.rt_leaf_shadows;
    written(text, crate::lab::toggle_bool("pane_ray_on_line", on[0]), leaves)
}

fn swap(text: &mut String, at: &str, to: &str, n: usize) {
    assert_eq!(text.matches(at).count(), n, "the see-through pane's trace: {at}");
    *text = text.replace(at, to);
}

fn written(mut text: String, on_line: bool, leaves: bool) -> (String, String) {
    let mut more = String::new();
    if on_line {
        swap(&mut text, "b_orig = world + ng * 0.68;", "b_orig = pm_past_recess(b_orig, b_dir, ng);", 1);
        more += &format!(
            "
// (`--pane-ray-on-line`) The ray from `o` past what it met: on its own line, so the picture runs on where the recess ends.
fn pm_past_recess(o: vec3f, d: vec3f, ng: vec3f) -> vec3f {{
    let out = max(dot(d, ng), 0.0);
    let along = min({OUT_M:?} / max(out, 0.02), {ALONG_M:?});
    return o + d * along + ng * max({OUT_M:?} - along * out, 0.0);
}}
"
        );
    }
    if leaves {
        swap(&mut text, "rt_hit(b_orig, b_dir, 0.04, 380.0)", "pm_hit(b_orig, b_dir)", 2);
        swap(&mut text, "            var b_rad: vec3<f32>;\n", "            let b_on_leaf = !lk_room_glass && pm_leaf(&b_hit, b_orig, b_dir);\n            var b_rad: vec3<f32>;\n", 1);
        if text.contains("if ((b_hit.flags & RT_HF_FOLIAGE) != 0u) {") {
            swap(&mut text, "if ((b_hit.flags & RT_HF_FOLIAGE) != 0u) {", "if (!b_on_leaf && (b_hit.flags & RT_HF_FOLIAGE) != 0u) {", 1);
        }
        more += leaf_search();
        more += "
// (`--pane-leaves`) The scene with the stand-ins of trees that have leaves passed over, then those leaves.
fn pm_hit(o: vec3f, d: vec3f) -> RtHit {
    rt_fine = RT_GLASS_DETAIL;
    let h = rt_hit(o, d, 0.04, 380.0);
    rt_fine = false;
    return h;
}
fn pm_leaf(h: ptr<function, RtHit>, o: vec3f, d: vec3f) -> bool {
    let leaf = rr_leaf_hit(o, d, min(select(380.0, (*h).t, (*h).hit), RR_LEAF_REACH));
    if (leaf.w <= 0.0) { return false; }
    var at: RtHit;
    at.hit = true;
    at.t = leaf.w;
    at.n = leaf.xyz;
    at.albedo = RR_LEAF_ALBEDO;
    at.flags = RT_HF_FOLIAGE;
    *h = at;
    return true;
}
";
    }
    (text, more)
}

/// The opaque panes' search for a leaf (rt_reflect.wgsl), word for word.
fn leaf_search() -> &'static str {
    let pass = crate::wgsl!("rt_reflect.wgsl");
    let from = pass.find("const RR_LEAF_REACH").expect("rt_reflect.wgsl: the leaf search");
    let len = pass[from..].find("// sf:end").expect("rt_reflect.wgsl: its end");
    &pass[from..from + len]
}

#[cfg(test)]
#[path = "pane_mirror_tests.rs"]
mod tests;
