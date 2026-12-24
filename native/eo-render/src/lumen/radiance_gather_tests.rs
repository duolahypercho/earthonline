//! `lrc_gather` traces only after every corner's cheap tests. It must give what it gave when
//! each corner traced at once: here both run over the same made-up probes and hits, with every
//! veto taken in some cases and none in others.
use wgpu::naga;

const BEFORE: &str = include_str!("radiance_gather_before.wgsl");

/// `fn name(` up to its closing brace at the margin.
fn function(source: &str, name: &str) -> String {
    let head = source.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no {name}"));
    let end = head + source[head..].find("\n}").unwrap_or_else(|| panic!("{name} does not end"));
    format!("{}\n}}\n", &source[head..end])
}

fn program() -> String {
    let interpolation = crate::wgsl!("radiance_interpolation.wgsl");
    let real: String = ["lrc_edge", "lrc_corner", "lrc_weight", "lrc_reproject"].iter().map(|n| function(&interpolation, n)).collect();
    let now = function(&crate::wgsl!("radiance_resolve.wgsl"), "lrc_gather");
    format!(
        r#"
const RC_CASCADES: u32 = 3u;
const RT_F_GLASS: u32 = 1u;
const RT_HF_WATER: u32 = 2u;
const RT_HF_PERSON: u32 = 4u;
const RT_HF_FOLIAGE: u32 = 8u;
struct RtHit {{ hit: bool, t: f32, flags: u32, emissive: vec3f, lrc_dynamic: bool }}
struct Cache {{ origin_spacing: array<vec4f, 3>, dims_pad: array<vec4u, 3>, scroll_offset: array<vec4i, 3>, frame_rot: vec4f }}
struct Probe {{ published: vec4f }}
var<private> rc: Cache;
var<private> rc_probe_state: array<Probe, 192>;
var<private> seed: u32;
fn mix32(x: u32) -> u32 {{
    var h = x * 0x9e3779b1u;
    h = (h ^ (h >> 15u)) * 0x85ebca6bu;
    return h ^ (h >> 13u);
}}
fn chance(k: u32) -> f32 {{ return f32(mix32(seed ^ mix32(k)) >> 8u) / 16777216.; }}
fn rc_toroidal_coord(grid: vec3i, dims: vec3u) -> vec3u {{
    let d = vec3i(dims);
    return vec3u(((grid % d) + d) % d);
}}
fn rc_probe_flat_idx(c: u32, t: vec3u) -> u32 {{ return rc.dims_pad[c].w + (t.z * 4u + t.y) * 4u + t.x; }}
fn lrc_observe(i: u32) {{}}
fn lrc_direction_veto(c: u32, slot: vec3u, d: vec3f, hit: bool) -> u32 {{
    let x = chance(1000u + rc_probe_flat_idx(c, slot));
    return select(select(0u, 44u, x < 0.02), 57u, x < 0.01);
}}
fn lrc_light(c: u32, slot: vec3u, d: vec3f, directional: bool) -> vec4f {{
    let i = rc_probe_flat_idx(c, slot);
    let hit = chance(1u) < 0.5;
    // the depth class of the case's hit or miss, the other one now and then
    let depth = select(65504., 1. + 30. * chance(2000u + i), hit != (chance(3000u + i) < 0.02));
    return vec4f(chance(4000u + i), chance(5000u + i), chance(6000u + i) + d.y * 0.125, depth);
}}
fn rt_blocked(o: vec3f, dir: vec3f, tmin: f32, tmax: f32) -> bool {{
    return mix32(seed ^ bitcast<u32>(dir.x * tmax) ^ mix32(bitcast<u32>(dir.z))) % 24u == 0u;
}}
{real}
{now}
{before}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {{
    let case_ = id.y * grid.x + id.x;
    seed = mix32(case_ + 17u);
    rc.frame_rot = vec4f(0., 0., 0., 100.);
    for (var c = 0u; c < 3u; c++) {{
        rc.origin_spacing[c] = vec4f(0., 0., 0., f32(1u << c));
        rc.dims_pad[c] = vec4u(4u, 4u, 4u, c * 64u);
        rc.scroll_offset[c] = vec4i(i32(case_ % 5u), -i32(case_ % 3u), 2, 0);
    }}
    for (var i = 0u; i < 192u; i++) {{
        let x = chance(100u + i);
        let w = select(select(select(1., 0., x < 0.05), -2., x < 0.03), -1., x < 0.01);
        rc_probe_state[i].published = vec4f(vec3f(chance(200u + i), chance(300u + i), chance(400u + i)) * 0.2, w);
    }}
    // inside the finest grid, or past it now and then
    let world = vec3f(chance(2u), chance(3u), chance(4u)) * select(3., 9., chance(5u) < 0.1);
    let o = world + vec3f(0.05, 0.02, -0.03);
    let d = normalize(vec3f(chance(6u), chance(7u), chance(8u)) - 0.5 + vec3f(1e-3));
    let h = RtHit(chance(1u) < 0.5, select(50., 0.5, chance(9u) < 0.05), select(0u, 1u, chance(10u) < 0.02), vec3f(0.), chance(11u) < 0.02);
    results[case_ * 2u] = lrc_gather(world, o, d, h);
    results[case_ * 2u + 1u] = lrc_gather_before(world, o, d, h);
}}
"#,
        before = BEFORE,
    )
}

#[test]
fn lumen_radiance_cache_gather_traces_after_its_tests_and_the_program_is_valid() {
    let src = program();
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let now = function(&crate::wgsl!("radiance_resolve.wgsl"), "lrc_gather");
    assert!(now.find("rt_blocked").unwrap() > now.find("lrc_direction_veto").unwrap());
    assert!(now.find("rt_blocked").unwrap() > now.find("lrc_light(").unwrap());
}

#[test]
#[ignore = "requires a GPU: compares the old and new gather bit for bit"]
fn lumen_radiance_cache_gather_gives_the_same_bits_gpu() {
    let Some(rows) = crate::metal_energy_tests::read_grid(program(), 64, 64) else { return };
    let mut lit = 0;
    for (i, row) in rows.iter().enumerate() {
        let bits = |half: &[f32]| half.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&row[..4]), bits(&row[4..]), "case {i}: {row:?}");
        lit += usize::from(row[3] > 0.);
    }
    // both ways out were taken: the whole gather and a veto
    assert!(lit > rows.len() / 10 && lit < rows.len() * 9 / 10, "{lit} of {} cases lit", rows.len());
}
