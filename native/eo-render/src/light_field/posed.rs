//! Local to the native forward cache gather. Other ray users, including
//! secondary hits and water, retain the ordinary visibility test.
use super::support::one;

pub(super) fn active(guard: bool, args: &[String]) -> bool {
    guard && args.iter().rev().find_map(|arg| match arg.as_str() {
        super::POSED_ON => Some(true),
        super::POSED_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

const GEOMETRY: &str = include_str!("posed.wgsl");
pub(super) const PRIMARY: &str = "// lf-pose: primary";
pub(super) const RETRY: &str = "// lf-pose: retry";

pub(super) fn specialize(mut src: String) -> String {
    use crate::rt_match::{SKIN_GEO_FIRST, SKIN_SLOTS};

    // These insertion points remain available to the optional support recorder.
    one(&mut src, "// lc:member", "pose: LfPoseExit,\n    // lc:member");
    one(&mut src, "// lc:owner", r#"if (h.t <= LF_POSE_RANGE) {
        r.pose = lf_pose_exit(h.instance_index, h.instance_custom_data, h.geometry_index,
            h.primitive_index, h.barycentrics, h.t, d, h.object_to_world, h.world_to_object);
    }
    // lc:owner"#);
    // A degenerate depth normal falls back to the eye vector. Do not let
    // this or a discontinuity manufacture a good camera-facing witness.
    one(&mut src, "// lf:valid-normal", r#"if (lf_pose_patch(p, dx, dy, look.ao_params.y)) {
        lf_pose_n = n;
    }"#);
    one(&mut src, "return !rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.).hit;",
        "return lf_pose_connected(origin,delta,span);");
    src.push_str(&format!("\nconst LF_POSE_FIRST: u32 = {SKIN_GEO_FIRST}u;\nconst LF_POSE_END: u32 = {}u;\n",
        SKIN_GEO_FIRST + SKIN_SLOTS));
    src.push_str(GEOMETRY);
    src
}

pub(super) fn coverage_active(posed: bool, args: &[String]) -> bool {
    posed && args.iter().rev().find_map(|arg| match arg.as_str() {
        super::POSE_COVERAGE_ON => Some(true),
        super::POSE_COVERAGE_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

// Keep the common cache, cascade blend and query termination unchanged.
// Only the forward receiver uses the parallel confidence after the gather.
pub(super) fn with_coverage(mut src: String) -> String {
    one(&mut src, "const LF_POSE_COVERAGE: bool = false;", "const LF_POSE_COVERAGE: bool = true;");
    one(&mut src, "var valid=0.;", r#"var valid=0.;
    lf_pose_mask = 0u;
    lf_pose_mass = 0.;
    lf_pose_peak = 0.;"#);
    let link = "if(!lrc_connected(world+normal*lf_receiver_start(),pos)){continue;}";
    one(&mut src, link, &format!("lf_pose_corner = i; lf_pose_tri = lrc_weight(f,q); {link}"));
    one(&mut src, "valid+=tri;", "valid+=tri; lf_pose_peak = max(lf_pose_peak, weight);");
    let end = "return vec4f(normalized*normalized,clamp(coverage*valid,0.,1.));";
    one(&mut src, end, &format!(
        "let local = lf_pose_coverage(coverage, valid, lf_pose_mass, total, lf_pose_peak);\n    \
        lf_pose_used = lf_pose_used || (lf_pose_mass > 0. && total > lf_pose_peak);\n    \
        lf_pose_confidence += (1. - lf_pose_confidence) * local;\n    {end}"
    ));
    one(&mut src, super::RAW_BLEND, super::POSED_BLEND);
    src
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_field_pose_requires_guard_and_explicit_request() {
        let [on, off] = crate::light_field::POSED_SWITCHES;
        assert!(!active(false, &[on.into()]));
        assert!(!active(true, &[]));
        assert!(!active(true, &[on.into(), off.into()]));
        assert!(active(true, &[off.into(), on.into()]));
        let [on, off] = crate::light_field::COVERAGE_SWITCHES;
        assert!(!coverage_active(false, &[on.into()]));
        assert!(!coverage_active(true, &[]));
        assert!(!coverage_active(true, &[on.into(), off.into()]));
        assert!(coverage_active(true, &[off.into(), on.into()]));
    }

    #[test]
    fn light_field_pose_coverage_gpu_separates_inward_support_from_visibility() {
        let mut src = String::from("const LF_POSE_RANGE: f32 = 0.048;\n");
        for name in ["lf_pose_inward", "lf_pose_coverage"] {
            let start = GEOMETRY.find(&format!("fn {name}(")).unwrap();
            let body = &GEOMETRY[start..];
            src.push_str(&body[..body.find("\n}").unwrap() + 2]);
            src.push('\n');
        }
        src.push_str(r#"
@group(0) @binding(0) var<storage, read_write> out_values: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let n = vec3f(0.,0.,1.);
    let d = normalize(vec3f(1.,0.,-.15));
    let q = lf_pose_inward(n,d,n,n,0.014);
    let base = id.x * 2u;
    if (id.x == 0u) {
        out_values[base] = vec4f(q, lf_pose_inward(n,n,n,n,.002),
            lf_pose_inward(n,d,-n,n,.014), lf_pose_inward(n,d,n,-n,.014));
        out_values[base+1u] = vec4f(lf_pose_inward(n,-n,n,n,.0061),
            lf_pose_inward(vec3f(0.),d,n,n,.007), lf_pose_inward(n,d,n,n,.049),
            lf_pose_inward(n,d,n,n,.036));
    } else if (id.x == 1u) {
        out_values[base] = vec4f(lf_pose_coverage(1.,.75,.25*q,1.,.5),
            lf_pose_coverage(1.,.5,.25*q,1.,.5), lf_pose_coverage(.5,.75,.25*q,1.,.5),
            lf_pose_coverage(1.,.25,.75*q,1.,1.));
        out_values[base+1u] = vec4f(lf_pose_coverage(1.,0.,q,0.,0.),
            lf_pose_coverage(1.,.0625,.9375*q,1.,.5), lf_pose_coverage(1.,.75,0.,1.,.5),
            lf_pose_coverage(0.,.75,.25*q,1.,.5));
    } else {
        let w = normalize(vec3f(.2,0.,1.));
        let v = normalize(vec3f(-1.,0.,.1));
        out_values[base] = vec4f(lf_pose_inward(n,v,w,n,.014),
            lf_pose_coverage(1.,.5,.5,1.,.9999999),
            lf_pose_coverage(1.,.5,.5,1.,.9375),
            lf_pose_coverage(1.,.5,.5,1.,.875));
        out_values[base+1u] = vec4f(0.);
    }
}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 3, 1) else { return };
        let expected = [
            [1., 0., 0., 0., 0., 0., 0., 0.5],
            [1., 2./3., 0.5, 0.25, 0., 0.125, 0.75, 0.],
            [0., 0.5, 2./3., 1., 0., 0., 0., 0.],
        ];
        for (row, want) in rows.iter().zip(expected) {
            for (&actual, value) in row.iter().zip(want) {
                assert!((actual - value).abs() < 0.00001, "{actual} vs {value}");
            }
        }
    }

    #[test]
    fn light_field_pose_visibility_gpu_checks_crossings_and_preserves_next_blocker() {
        // Drive the same posed geometry decoding, owner, outward test and
        // one-step retrace against a deterministic triangle and query stream.
        let mut src = String::from(GEOMETRY);
        src.push_str(r#"
const LF_POSE_FIRST = 4u;
const LF_POSE_END = 6u;
const RT_DYN_BIT = 8388608u;
const RT_LEAF_BIT = 4194304u;
const RT_DYN_KIND_PERSON = 3u;
const RT_DYN_INST_WORDS = 8u;
const RT_DYN_GEO_BASE_W = 24u;
const RT_DYN_GEO_WORDS = 4u;
const RT_DYN_IDX_BASE_W = 56u;
const RT_DYN_VERT_BASE_W = 64u;
var<private> rt_dyn: array<u32, 80>;
struct Lf { cam: vec4f, params: vec4f }
struct Hit { hit: bool, t: f32, pose: LfPoseExit }
var<private> lf: Lf;
var<private> scenario: u32;
var<private> calls: u32;
var<private> last_start: u32;

fn rt_dyn_vpos(i: u32) -> vec3f {
    if (i == 1u) { return vec3f(1.,0.,0.); }
    if (i == 2u) { return vec3f(0.,select(1.,-1.,scenario==8u),0.); }
    return vec3f(0.);
}
fn rt_dynamic_normal(v: vec3f, a: mat4x3f, b: mat4x3f, kind: u32) -> vec3f { return v; }
fn rt_hit_ex(o: vec3f, d: vec3f, start: f32, span: f32, back: bool, cutoff: f32) -> Hit {
    calls++;
    var h: Hit;
    if (calls == 3u) {
        last_start = bitcast<u32>(start);
        // Even the immediate next representable distance must still block.
        h.hit = scenario == 2u && start <= bitcast<f32>(bitcast<u32>(0.000767f) + 1u) && span == 2.;
        return h;
    }
    let camera = calls == 2u;
    if (scenario == 0u || (camera && scenario == 3u)) { return h; }
    h.hit = true;
    var t = select(0.000767,0.00074,camera);
    if (scenario == 9u) { t = 0.014; }
    if (scenario == 10u && camera) { t = 0.002; }
    if (scenario == 11u) { t = 0.; }
    if (scenario == 15u) { t = 0.009; }
    let inst = select(18u,19u,scenario == 4u && camera);
    var custom = RT_DYN_BIT | select(0u,1u,scenario == 5u && camera);
    if (scenario == 16u) { custom |= RT_LEAF_BIT; }
    if (scenario == 17u) { custom = 0u; }
    h.t = t;
    let m = mat4x3f();
    h.pose = lf_pose_exit(inst, custom, select(0u,1u,scenario==6u), 0u, vec2f(.2,.3), t, d, m, m);
    return h;
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    scenario = id.x;
    rt_dyn[4] = select(LF_POSE_FIRST, LF_POSE_FIRST-1u, scenario == 7u);
    rt_dyn[5] = select(3u, 1u, scenario == 18u);
    rt_dyn[12] = LF_POSE_FIRST;
    rt_dyn[13] = 3u;
    for (var i = 0u; i < 3u; i++) {
        rt_dyn[56u+i] = i;
        rt_dyn[64u+5u*i+3u] = pack4x8snorm(vec4f(0.,0.,select(1.,-1.,scenario == 12u),0.));
    }
    let n = vec3f(0.,0.,1.);
    let origin = vec3f(0.);
    lf.cam = vec4f(.25,0.,2.,1.);
    lf.params = vec4f(1.);
    if (lf_pose_patch(lf.cam.xyz,vec3f(select(.002,.05,scenario==13u),0.,0.),vec3f(0.,.002,0.),.001)) {
        lf_pose_n = n;
    }
    let delta = select(n*2.,vec3f(2.,0.,0.),scenario == 14u);
    let visible = lf_pose_connected(origin, delta, 2.);
    let i = 2u * id.x;
    results[i] = vec4f(select(0.,1.,visible),f32(calls),select(0.,1.,last_start == bitcast<u32>(0.000767f) + 1u),lf_pose_next(0.001,0.001));
    let x = 1. / 1024.;
    results[i+1u] = vec4f(lf_pose_next(x,1.),lf_pose_next(-0.,1.),lf_pose_next(-x,1.),
        lf_pose_next(x,bitcast<f32>(bitcast<u32>(x)+1u)));
}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 19, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            let queries = match i { 1 | 2 => 3., 3..=5 | 10 => 2., _ => 1. };
            assert_eq!(row[0], if i <= 1 { 1. } else { 0. }, "visibility case {i}: {row:?}");
            assert_eq!(row[1], queries, "query count case {i}: {row:?}");
            assert_eq!(row[2], if queries == 3. { 1. } else { 0. });
            assert_eq!(row[3], 0.);
            assert_eq!(row[4].to_bits(), (1f32 / 1024.).to_bits()+1);
            assert_eq!(&row[5..], &[0.; 3]);
        }
    }
}
