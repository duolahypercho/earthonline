//! `--crown-form` / `--no-crown-form` (off; with `--leaf-light`): a crown that reads as a solid
//! of leaf masses, not as flat cards. A card's own normal points any way at all, so lit and shaded
//! cards mix evenly all over a crown and it shows one flat green. With the switch a leaf's shading
//! normal leans out from the trunk's line, and up where its place in the crown sees the sky: the
//! sun's side and the top are lit, the far side and the underside are not. Each hand-wide clump
//! (0.6 m, fixed to the tree, not to the wind) also takes its own tilt and its own age (a darker
//! old green to a yellower young one), so neighbouring masses part from each other. One rule for
//! every tree whose leaves carry their place in the crown (the survey, park, hill and yard trees).
//! The card's own normal still places its shadow. The distant pictures are not changed: they keep
//! the cards' normals.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `crown_form`.

use std::sync::OnceLock;

/// Where the leaf's own normal is settled, and where the light on its far face reads it.
const NV: &str = "let nv = dot(s.n, v);";
const FAR: &str = "var far = pr_ll_irradiance(-n, in.world) * min(ll_passed(ll_face(seen, -n.y), r, t), vec3<f32>(ao_multi_bounce(screen)));";
const BEHIND: &str = "let behind = dot(-n, l);";

const SHAPE: &str = "{
        // (`--crown-form`, eo-render crown_form.rs)
        let from_trunk = in.world - pr_instances[in.inst].pos;
        let level = vec3<f32>(from_trunk.x, 0.0, from_trunk.z);
        let open_up = clamp(pr_ll_shares(in.leaf_seen).x * 1.3 - 0.2, 0.0, 1.0);
        let out_dir = normalize(level / max(length(level), 0.05) * (1.0 - 0.6 * open_up) + vec3<f32>(0.0, 0.2 + open_up, 0.0));
        let clump = floor(in.local * pr_instances[in.inst].scale * 1.7);
        let h = fract(sin(vec4<f32>(dot(clump, vec3<f32>(12.7, 31.1, 7.47)), dot(clump, vec3<f32>(26.95, 18.33, 24.61)), dot(clump, vec3<f32>(11.35, 27.19, 12.46)), dot(clump, vec3<f32>(41.92, 37.19, 21.83)))) * 43758.5453);
        s.n = normalize(s.n * 0.35 + out_dir * 0.8 + (h.xyz * 2.0 - 1.0) * 0.45);
        s.albedo = s.albedo * mix(vec3<f32>(0.74, 0.80, 0.86), vec3<f32>(1.26, 1.20, 0.90), h.w);
    }
    let nv = dot(s.n, v);";

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--crown-form" || s == "--no-crown-form"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--crown-form"));
    crate::lab::toggle_bool("crown_form", asked)
}

/// props_leaf_lit.wgsl as the modules take it.
pub(crate) fn source(src: &str) -> String {
    if on() { formed(src) } else { src.to_string() }
}

fn formed(src: &str) -> String {
    for hook in [NV, FAR, BEHIND] {
        assert_eq!(src.matches(hook).count(), 1, "crown form: the text it hooks changed: {hook}");
    }
    src.replacen(FAR, &FAR.replace("-n,", "-s.n,").replace("-n.y", "-s.n.y"), 1)
        .replacen(BEHIND, "let behind = dot(-s.n, l);", 1)
        .replacen(NV, SHAPE, 1)
}

#[cfg(test)]
pub(crate) fn formed_for_test(src: &str) -> String {
    formed(src)
}
