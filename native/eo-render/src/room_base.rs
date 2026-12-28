//! `--interior-light` (on in play and bench; `--no-interior-light`): one light for every interior, the walk-in
//! stucco home's. It brings each of the room's light rules (a rule's own `--no-` form still refuses
//! it), and it is the one way an interior is made: a `RoomSpec` of plain geometry and openings
//! becomes the volume, its flags, its probe box and so its camera meter share, and the lamps that
//! stand in such a room shine their candela on the daylight's lux scale. Nothing is set per house.
//! With the switch off each interior keeps its own volume and lamps, byte for byte.
//! How to add an interior: Docs/INTERIORS.md.

use crate::enterable::Interior;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::RwLock;

use crate::facade::{given_switch, last_switch};
use crate::interior_volumes::{
    IV_MICRO_AO, IV_PARALLAX_PROBE, IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT,
    IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume, MAX_INTERIOR_VOLUMES,
};
use crate::shop_lights::{GpuShopLight, INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, in_true_lux, interior_practical};

pub const SWITCHES: [&str; 2] = ["--interior-light", "--no-interior-light"];

/// A volume the base made (a bit the shaders do not read): its lamps go on the lux scale.
pub const IV_ROOM_BASE: u32 = 1 << 6;
/// A volume of the base with no opening at all: nothing of the sky reaches in (the shaders read it).
pub const IV_ROOM_CLOSED: u32 = 1 << 7;
/// The side fade, the engine's least: how far inside a wall's face a volume starts.
pub const FADE_M: f64 = 0.05;
/// The fixed light on faces no ray reached, and on people, props and panes (the traced rays take
/// none of it): the stucco home's where daylight comes in, and the least the engine authors where
/// none does (station platforms).
pub const FILL_DAYLIT: f32 = 0.04;
pub const FILL_CLOSED: f32 = 0.01;
/// A held room counts as this much nearer, so two rooms at the table's edge do not swap.
const HELD_SHARE: f32 = 0.85;
const HELD_M: f32 = 1.0;
/// A wall thickness for a house whose plan gives none here (m).
const WALL_M: f64 = 0.15;
/// The parts of one house's floor lie over each other by this much.
const LAP_M: f64 = 0.12;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether `args` ask for the base.
pub fn requested(args: &[String]) -> bool {
    last_switch(args, SWITCHES[0], SWITCHES[1])
}

/// Whether `args` ask for one of the rules the base brings: its own switch decides where given,
/// else the base does.
pub fn part(args: &[String], on: &str, off: &str) -> bool {
    given_switch(args, on, off).unwrap_or_else(|| requested(args))
}

/// What each member of the base needs before its switch does anything: `(its file in this crate,
/// its switch, what it needs)`, every word a switch without its `--`. A member added with
/// `room_base::part` and no row here fails the test below. The rays among these needs run only
/// where the machine traces them (`no_rays`).
pub const MEMBERS: &[(&str, &str, &[&str])] = &[
    ("rooms_traced_light.rs", "rooms-by-traced-light", CELLS),
    ("room_bounce_mean.rs", "room-bounce-mean", CELLS),
    ("room_cell_memory.rs", "room-cell-memory", CELLS),
    ("room_sun_patch.rs", "room-sun-patch", CELLS),
    ("room_light_frames.rs", "room-light-frames", &["interior-volumes", "rt-gi", "lumen", "physical-materials"]),
    ("room_shared_weights.rs", "room-shared-weights", &["interior-volumes", "rt-gi", "lumen", "probe-spatial-filter", "probe-even-classes"]),
    ("room_contact_shade.rs", "room-contact-shade", &["interior-volumes", "rt-gi", "light-field", "rt-contact"]),
    ("room_smooth.rs", "room-smooth", &["interior-volumes", "rt-gi", "lumen"]),
    ("room_edge_light.rs", "room-edge-light", &["interior-volumes", "rt-gi"]),
    ("room_lamp_limit.rs", "room-lamp-limit", &["interior-volumes", "rt-gi"]),
    ("lamps_once.rs", "listed-lamps-once", &["rt-gi", "lumen", "rt-local-lights"]),
    ("room_light_frames.rs", "still-settle", &["room-light-frames", "interior-volumes", "rt-gi", "lumen"]),
    ("lamps_once.rs", "lamps-once-mirrors", &["rt-gi", "rt-reflect"]),
    ("room_lamp_body.rs", "room-lamp-body", &["interior-volumes", "rt-gi"]),
    ("room_cell_blend.rs", "room-cell-blend", CELLS),
    ("room_window_rays.rs", "room-window-rays", &["interior-volumes", "rt-gi", "lumen", "probe-spatial-filter"]),
    ("thin_cloth.rs", "thin-cloth-light", &["rt-gi", "lumen", "lumen-isolated-gather", "physical-materials"]),
    ("ray_true_albedo.rs", "ray-true-albedo", &["rt-gi"]),
    ("ray_turf.rs", "ray-turf-tone", &["interior-volumes", "rt-gi", "one-lawn"]),
    ("coat_ledger.rs", "coat-ledger", &["interior-volumes", "rt-gi"]),
    ("bulb_light.rs", "bulb-light", &["source-lighting", "rt-local-lights"]),
    ("room_air.rs", "room-air", &["interior-volumes"]),
    ("indoor_finish.rs", "indoor-finish", &["interior-volumes", "prop-room-light"]),
    ("indoor_meter.rs", "indoor-meter", CAMERA),
    ("indoor_meter.rs", "indoor-reach", CAMERA),
    ("indoor_white.rs", "indoor-white", CAMERA),
    ("natural_sky.rs", "room-exposure", CAMERA),
    ("natural_sky.rs", "room-local-exposure", CAMERA),
];
/// The hit cells in rooms.
const CELLS: &[&str] = &["interior-volumes", "rt-gi", "lumen", "light-field", "bounce-by-ray", "lumen-hit-cache"];
/// A camera that meters and balances: play's cinematic one (`--quality high` and `hyper`).
const CAMERA: &[&str] = &["interior-volumes", "hyper-tonemap", "cine-camera"];
/// What the base's own volumes and lamps need.
const OWN: &[&str] = &["interior-volumes", "source-lighting", "rt-local-lights"];

/// The words naming the base adds to a command line `raw`, so that its members have what they
/// stand on, and what to say of those it cannot: a need refused by name, or a tier with no
/// cinematic camera. Nothing where the line does not ask for the base.
pub fn completion(raw: &[String]) -> (Vec<String>, Vec<String>) {
    let (mut words, mut refused) = (Vec::new(), Vec::new());
    if !requested(raw) {
        return (words, refused);
    }
    // the members not refused by name, and who stands on each need
    let mut needs: BTreeMap<&str, Vec<&str>> = OWN.iter().map(|&n| (n, vec!["the volumes and lamps"])).collect();
    for &(_, switch, of) in MEMBERS {
        if part(raw, &format!("--{switch}"), &format!("--no-{switch}")) {
            of.iter().for_each(|&n| needs.entry(n).or_default().push(switch));
        }
    }
    for (need, by) in &needs {
        match given_switch(raw, &format!("--{need}"), &format!("--no-{need}")) {
            None => words.push(format!("--{need}")),
            Some(true) => {}
            Some(false) => refused.push(format!("--interior-light: --no-{need} is given, so these do nothing: {}", by.join(", "))),
        }
    }
    let tier = raw.iter().rposition(|a| a == "--quality").and_then(|i| raw.get(i + 1));
    if let Some(tier) = tier.filter(|q| *q == "low" || *q == "medium") {
        if let Some(by) = needs.get("cine-camera") {
            refused.push(format!("--interior-light: --quality {tier} has no cinematic camera, so these do nothing: {}", by.join(", ")));
        }
    }
    (words, refused)
}

/// Whether the launcher names the base for a line that does not: play and its captures
/// (`play`) and `--bench`. Not where the line refuses or names it, not under
/// `--no-measured-defaults` or `--connect`, and not at `--quality low` or `medium`, which trace
/// no rays unless asked.
pub fn by_default(raw: &[String], play: bool) -> bool {
    let has = |s: &str| raw.iter().any(|a| a == s);
    let tier = raw.iter().rposition(|a| a == "--quality").and_then(|i| raw.get(i + 1));
    (play || has("--bench"))
        && given_switch(raw, SWITCHES[0], SWITCHES[1]).is_none()
        && !has("--no-measured-defaults")
        && !has("--connect")
        && !tier.is_some_and(|q| q == "low" || q == "medium")
}

/// What to say where the machine traces no rays.
pub fn no_rays() -> String {
    let lost: Vec<&str> = MEMBERS.iter().filter(|m| m.2.contains(&"rt-gi")).map(|m| m.1).collect();
    format!("--interior-light: this machine traces no rays, so these do nothing: {}", lost.join(", "))
}

/// (`--true-sources`) A room's volume without its floor of light. The irradiance stays a
/// hair over zero, since the shaders make one up where it is zero; the colour is black, so
/// what they multiply is exactly nothing.
pub(crate) fn sources_only(mut v: InteriorVolume) -> InteriorVolume {
    v.ambient_floor = [0.0, 0.0, 0.0, 1e-9];
    v
}

/// The run's rooms respect the daylight that cannot reach them (`ENCLOSED_LIGHT`): as
/// `--enclosed-light` or its `--no-` says, else on with the base. Without it a ray that left a
/// station by a seam, or by its open end under the street, found the whole sky.
pub fn enclosed_light(named: Option<bool>) -> bool {
    named.unwrap_or_else(asked)
}

/// Radiance units to a cd/m2 (and irradiance units to a lux) of a room lamp in lux's scale:
/// one for a lamp, its face and a sign.
pub fn units_per_nit() -> f32 {
    (1.0 / eo_look::phys::lux_per_unit()) as f32
}

/// Whether this run asked for the base.
pub fn asked() -> bool {
    #[cfg(test)]
    if FORCED.get() {
        return true;
    }
    requested(crate::rt_gi::process_args())
}

#[cfg(test)]
thread_local! {
    /// (tests) The base for this thread alone.
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Where the station's vertices have their baked light.
const STATION_BAKE: &str = "            s = st_s;\n            n_light = n;\n            st_unified = true;\n";
/// Where the fragment's light is gathered.
const LIT: &str = "    let lit = look_light(s, m, v, in.world, n_light, in.object);";

/// What a build without the rooms' finish answers.
const NO_ROOM: &str = "fn ivf_room() -> bool { return false; }\n";

/// The Ferry Building's authored pendant bounce and evening radiosity (landmarks_surface.wgsl):
/// light added to the surface itself. By day it drew the crossing's soffit at some 890 cd/m2
/// from nothing, beside a floor its lamps could not light to a tenth of that; in a room of the
/// base the lamps and the rays are the light.
const FERRY_GLOW: &str = "fn lm_ferry_interior_warm(s: ptr<function, Surface>, m: Material, world: vec3<f32>, n: vec3<f32>) {\n";

/// The landmarks' surfaces (landmarks.rs `city_wgsl`: their own text, beside draw.wgsl's) with
/// the base `on`: the Ferry Building's baked glow goes.
pub(crate) fn landmarks(body: String, on: bool) -> String {
    if !on {
        return body;
    }
    assert!(body.contains(FERRY_GLOW), "--interior-light: landmarks_surface.wgsl has no Ferry glow");
    body.replacen(FERRY_GLOW, &format!("{FERRY_GLOW}    if (true) {{ return; }} // (`--interior-light`)\n"), 1)
}

/// Where a surface is lit as the inside of a road tunnel. The tunnels' bit in an object's kind
/// (structures.rs `BORE_BIT`) is the house models' `FLOOR_SCAN_BIT`: the Beaver Street house's
/// boards were lit by a tunnel's lamps and never reached the room's light, its rays or its shade.
const BORE: &str = "        if (!st_unified && sx_in_bore(in.object)) {\n";

/// Where the Beaver Street house's floor takes its measured light.
const FLOOR_LIGHT: &str = "    if (house_bit(objects[in.object].kind, DINING_FLOOR_LIGHT_BIT) && n.y > .7) {\n";

/// Where the kit's glazing starts.
const GLAZING: &str = "    if ((m.flags & F_GLASS) != 0u && room != 0u && kit_object && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {\n        let ng_out";
/// One rule for every pane seen from a room: it is clear glass. A kit window that is no part of a
/// Tier A opening or a lined hole is a painted one, drawn solid with a picture of a room behind
/// it: seen from the room that was a flat sky-lit card by day and the painted room by night,
/// beside an open sash that showed the street. The face is left out where the eye's side of it is
/// in a room, both faces of the pane alike.
const PANE_FROM_ROOM: &str = "    if ((m.flags & F_GLASS) != 0u && (m.flags & F_BLEND) == 0u && kit_object && (objects[in.object].kind & 256u) == 0u) { // (`--interior-light`)
        let pane_n = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
        let pane_in = select(-pane_n, pane_n, dot(pane_n, v) > 0.0);
        // (a bay's panes stand up to a metre and more out from the room's box)
        if (ivf_look(in.world, pane_in) || ivf_look(in.world + pane_in * 0.45, pane_in) || ivf_look(in.world + pane_in * 0.9, pane_in)) { discard; }
    }
";

/// The bounce off the grass and the sky that landmarks' faces take outdoors (draw.wgsl): 4 to 5
/// percent of the sun on the ground, with no look at whether the face is in a room. It was the
/// Ferry hall's ceiling and walls at 400 to 900 cd/m2 over a black floor.
const OUTDOOR_BOUNCE: &str = "            if (!TRUE_SOURCES && dp_tag != -2 && (m.flags & F_GLASS) == 0u) {\n                let day_f";
const OUTDOOR_BOUNCE_OUT: &str = "            if (!TRUE_SOURCES && dp_tag != -2 && (m.flags & F_GLASS) == 0u && !ivf_room()) { // (`--interior-light`)\n                let day_f";

/// draw.wgsl with the base's switch `on`: the station's baked light and the Beaver Street house's
/// baked window, lamp, wall and porch light give way to the lamps and the rays.
pub(crate) fn draw(body: String, on: bool) -> String {
    if !on {
        return body;
    }
    let mut s = body;
    // (only a build with the landmarks' look has the bounce at all)
    s = s.replacen(OUTDOOR_BOUNCE, OUTDOOR_BOUNCE_OUT, 1);
    // (a build without the station or the rooms' rule has neither line's use)
    if s.contains(STATION_BAKE) {
        s = s.replacen(STATION_BAKE, &format!("            iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)\n{STATION_BAKE}"), 1);
    }
    // (only a build with the rooms' finish has the test for a room's side)
    if s.contains("fn ivf_look(") {
        assert!(s.contains(GLAZING), "--interior-light: draw.wgsl has no kit glazing");
        s = s.replacen(GLAZING, &format!("{PANE_FROM_ROOM}{GLAZING}"), 1);
        // (a shader without the rooms' finish, such as the lawn's blades, has no room to ask for)
        assert!(s.contains(NO_ROOM) || !s.contains("// sf:INDOOR_FINISH"), "--interior-light: draw.wgsl has no stand-in for a build without rooms");
        s = s.replacen(NO_ROOM, &format!("{NO_ROOM}fn ivf_look(world: vec3<f32>, n: vec3<f32>) -> bool {{ return false; }}\n"), 1);
    }
    // a house floor in a room reads no measured light: not the floor's own survey either
    if s.contains(FLOOR_LIGHT) && s.contains("fn ivf_room(") {
        s = s.replacen(FLOOR_LIGHT, &FLOOR_LIGHT.replace("&& n.y > .7) {", "&& n.y > .7 && !ivf_room()) {"), 1);
    }
    assert!(s.contains(BORE), "--interior-light: draw.wgsl has no tunnel test");
    s = s.replacen(BORE, &BORE.replace("sx_in_bore(in.object)", "sx_in_bore(in.object) && (objects[in.object].kind & 255u) != 4u"), 1);
    assert!(s.contains(LIT), "--interior-light: draw.wgsl has no light call");
    s.replacen(LIT, &format!("    if (ivf_room()) {{ // (`--interior-light`) no baked light in a room
        measured_room = false;
        room_enclosure = 0.0;
        room_daylight = 0.0;
        room_diffuse = vec3<f32>(0.0);
        surface_fixture = vec3<f32>(0.0);
        measured_wall = 0.0;
        measured_front = 0.0;
        porch_measured = 0.0;
        // no captured picture of a room either: a waxed board or an enamel door is an ordinary
        // surface, lit and mirrored like every other
        if (s.env == ENV_INTERIOR_FLOOR || s.env == ENV_LOCAL_PROBE) {{
            s.env = 0;
            room_radiance = vec3<f32>(0.0);
        }}
    }}
{LIT}"), 1)
}

/// The same rule's other half: a pane that is left out from a room must write no depth before
/// its colour, or the street behind it fails the depth test and nothing is drawn there. What a
/// depth-only or face-picking draw adds to the materials that can have holes: every solid pane
/// (`F_GLASS` without `F_BLEND`). Those draws do not ask where the eye is; the colour draw, which
/// does, writes the pane's depth where it keeps it.
pub(crate) fn pane_holes() -> &'static str {
    if asked() { " || (materials[in.material].flags & 12u) == 8u" } else { "" }
}

/// Under the base no interior has a meter of its own: the camera's `--room-exposure` and its
/// doorway rule expose every one. Where those cannot act (another camera, or one of them refused)
/// the old meters stay, so nothing is left unexposed.
pub fn one_meter() -> bool {
    asked() && crate::natural_sky::room_exposure() > 0.0 && crate::indoor_meter::on() && crate::look::shader_features().hyper_tonemap
}

/// The traced scene's text with the base `on`: a ray that left a closed room finds nothing
/// (a gap in its walls showed the sky, which with lamps in lux outshone them). `rb_from` is where
/// the ray last traced began.
pub(crate) fn rays(scene: &mut String, on: bool) {
    const HIT: &str = "fn rt_hit_ex(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, stop_on_bf: bool, distance_only_before: f32) -> RtHit {\n";
    const SKY: [&str; 3] = [
        "    return rt_hemi_radiance(d) + max(e, vec3<f32>(0.0)) * env_i / LK_PI;\n",
        "    return rt_hemi_radiance(d) + rt_sh(d) * env_i / LK_PI;\n",
        "    return select(look.hemi_ground.xyz, look.hemi_sky.xyz, d.y >= 0.0) / LK_PI;\n",
    ];
    if !on || !scene.contains("fn rt_fetch_interior(") || !scene.contains(HIT) {
        return;
    }
    *scene = scene.replacen(HIT, &format!("{HIT}    rb_from = o;\n"), 1);
    for at in SKY {
        if scene.contains(at) {
            *scene = scene.replacen(at, &at.replacen(";\n", " * rb_sky();\n", 1).replacen("return ", "return (", 1).replacen(" * rb_sky()", ") * rb_sky()", 1), 1);
        }
    }
    scene.push_str(&format!("
// (`--interior-light`; room_base.rs)
var<private> rb_from: vec3<f32>;
fn rb_sky() -> f32 {{
    let n = min(u32(look.lx[20].w + .5), 32u);
    for (var i = 0u; i < n; i++) {{
        let v = rt_fetch_interior(i);
        if ((u32(v.y_bounds_flags.z + .5) & {IV_ROOM_CLOSED}u) == 0u) {{ continue; }}
        if (rb_from.y < v.y_bounds_flags.x - .1 || rb_from.y > v.y_bounds_flags.y + .1) {{ continue; }}
        let dp = rb_from.xz - v.origin_extent.xy;
        let at = vec2<f32>(dot(dp, v.inv_basis.xy), dot(dp, v.inv_basis.zw));
        if (all(at >= vec2<f32>(-.05)) && all(at <= v.origin_extent.zw + .05)) {{ return 0.0; }}
    }}
    return 1.0;
}}
"));
}

/// Window glass lets rays through, whatever it is drawn as: as a `fixed` plan's panes (left off
/// the building's ray range, kit.rs) and every blended pane (rt_scene.rs takes no blended model
/// object; a prop's glass has a slot of its own). `ranges` of objects to trace, without those
/// `glass` names: a model's pane drawn as solid.
pub fn without_glass(ranges: Vec<Range<usize>>, glass: impl Fn(usize) -> bool) -> Vec<Range<usize>> {
    let mut out = vec![];
    for r in ranges {
        let mut from = r.start;
        for i in r.clone().filter(|&i| glass(i)) {
            out.extend((from < i).then_some(from..i));
            from = i + 1;
        }
        out.extend((from < r.end).then_some(from..r.end));
    }
    out
}

/// One box of a room, as plain data. A room of several boxes or storeys is several specs
/// (`volumes`). Local frame: `x` along `across` from `origin`, `z` along `back`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RoomSpec {
    pub origin: [f64; 2],
    pub across: [f64; 2],
    pub back: [f64; 2],
    pub size: [f64; 2],
    pub floor: f64,
    pub top: f64,
    /// The sides with windows or open doors (`IV_PORTAL_*`).
    pub open: u32,
    /// The span of the front's opening along `across` (m).
    pub doorway: [f64; 2],
    /// The tallest head of an opening above the floor (m).
    pub reach: f64,
    /// No daylight at all: under the ground. The sun is sealed out too.
    pub closed: bool,
    /// The share of the roof that is glass (0: a solid roof).
    pub glass_roof: f64,
    /// Its lamps are tubes (their highlight is a line).
    pub tubes: bool,
    /// Each side's glazed or open span (front, back, left, right; along the side, from the local
    /// origin; none where empty) and the lowest sill and highest head (world y), as `with_openings`
    /// took them from the openings. `--room-sun-patch` samples these.
    pub spans: [[f64; 2]; 4],
    pub heights: [f64; 2],
}

/// A hall under its own ceiling with more of the building over it: a volume's top is the
/// ceiling over it, and its glass roof's share is only for where nothing solid lies between.
/// The rule gave the Ferry Building's crossing, under its plaster soffit, the sky of the glass
/// 15 m over that soffit: its ceiling read 890 cd/m2 and its floor was black beside it.
/// `[under the ceiling at `ceiling`, over `upper`]`: the lower one has the doors, the upper
/// one the glass.
pub fn under_ceiling(hall: RoomSpec, ceiling: f64, upper: f64) -> [RoomSpec; 2] {
    let heights = [hall.heights[0], hall.heights[1].min(ceiling - 0.05)];
    [
        RoomSpec { top: ceiling + 0.05, glass_roof: 0.0, heights, ..hall },
        RoomSpec { floor: upper, open: 0, doorway: [0.0; 2], spans: [[0.0; 2]; 4], reach: 0.0, heights: [0.0; 2], ..hall },
    ]
}

/// The sides in the order of `IV_PORTAL_*`'s bits.
const SIDE_BITS: [u32; 4] = [IV_PORTAL_FRONT, IV_PORTAL_BACK, IV_PORTAL_LEFT, IV_PORTAL_RIGHT];
const SIDE_BITS_ALL: u32 = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;
/// interior_volumes.rs `IV_ROOF_SIDES`, here without its glass roof's bit.
const EXPLICIT_SIDES: f32 = 32.0;
/// An opening farther than this from every side of a box is not one of its walls' (m).
const OF_THE_WALL_M: f64 = 1.2;

/// A span of 0..1 as two twelve-bit numbers in one float (0: none): what a volume carries for
/// room_sun_patch.rs `rsp_rect`.
fn pack([a, b]: [f64; 2]) -> f32 {
    let lo = (a.clamp(0.0, 1.0) * 4095.0).floor();
    let hi = (b.clamp(0.0, 1.0) * 4095.0).ceil();
    if hi > lo { (lo * 4096.0 + hi) as f32 } else { 0.0 }
}

fn unpack(c: f32) -> Option<[f32; 2]> {
    let n = c.max(0.0).round() as u32;
    (n > 0).then(|| [(n >> 12) as f32 / 4095.0, (n & 4095) as f32 / 4095.0])
}

/// Where `--room-sun-patch` takes its places on side `k` of a volume of the base: along from, to,
/// up from, to (world y). The processor's form of the shader's `rsp_rect`.
pub fn sample_rect(v: &InteriorVolume, k: usize) -> [f32; 4] {
    let along = v.origin_extent[if k < 2 { 2 } else { 3 }];
    let [floor, top, ..] = v.y_bounds_flags;
    let [a, b] = unpack(v.haze_params[k]).map_or([0.0, along], |s| s.map(|x| x * along));
    let high = (floor + 2.4).min(top);
    let [low, high] = unpack(v.probe_box_max[3]).map_or([(floor + 0.4).min(high - 0.2), high], |s| s.map(|x| floor + x * (top - floor)));
    [a, b, low, high]
}

impl RoomSpec {
    /// The room with `windows` in its walls, each the world points of one window, door or pane
    /// (the very geometry the wall is cut with): the sides they stand on are open, each side's
    /// span and the heights are theirs. A window nearest no side within `OF_THE_WALL_M`, or
    /// outside the storey, is not this box's.
    pub fn with_openings(mut self, windows: &[Vec<[f64; 3]>]) -> Self {
        let det = self.across[0] * self.back[1] - self.across[1] * self.back[0];
        let [w, d] = self.size;
        let (mut spans, mut heights) = ([[f64::MAX, f64::MIN]; 4], [f64::MAX, f64::MIN]);
        for window in windows.iter().filter(|p| !p.is_empty()) {
            let local: Vec<[f64; 3]> = window
                .iter()
                .map(|p| {
                    let (dx, dz) = (p[0] - self.origin[0], p[2] - self.origin[1]);
                    [(dx * self.back[1] - dz * self.back[0]) / det, p[1], (dz * self.across[0] - dx * self.across[1]) / det]
                })
                .collect();
            let [x, y, z]: [f64; 3] = std::array::from_fn(|i| local.iter().map(|p| p[i]).sum::<f64>() / local.len() as f64);
            let inside = |v: f64, size: f64| v > -OF_THE_WALL_M && v < size + OF_THE_WALL_M;
            if y < self.floor || y > self.top || !inside(x, w) || !inside(z, d) {
                continue;
            }
            let Some((k, away)) = [z, d - z, x, w - x].map(f64::abs).into_iter().enumerate().min_by(|a, b| a.1.total_cmp(&b.1)) else { continue };
            if away > OF_THE_WALL_M {
                continue;
            }
            let (axis, side) = if k < 2 { (0, w) } else { (2, d) };
            for p in &local {
                spans[k] = [spans[k][0].min(p[axis].clamp(0.0, side)), spans[k][1].max(p[axis].clamp(0.0, side))];
                heights = [heights[0].min(p[1].max(self.floor)), heights[1].max(p[1].min(self.top))];
            }
        }
        for (k, s) in spans.into_iter().enumerate() {
            if s[1] > s[0] {
                self.spans[k] = s;
                self.open |= SIDE_BITS[k];
            }
        }
        if heights[1] > heights[0] {
            self.heights = heights;
            self.reach = heights[1] - self.floor;
        }
        if self.spans[0][1] > self.spans[0][0] {
            self.doorway = self.spans[0];
        }
        self
    }
}

impl RoomSpec {
    /// The box's volume; `probe` is the reflection box its parts share (none: its own bounds).
    pub fn volume(&self, probe: Option<([f32; 3], [f32; 3])>) -> Option<InteriorVolume> {
        self.marked(probe, asked())
    }

    /// The spec is the room up to the inner faces of its walls and ceiling; the volume starts
    /// `FADE_M` behind them. A face on the volume's own side had no weight (the weight rises from
    /// the side inward), so where a plan gave its faces exactly, the whole wall counted as
    /// outdoors: no rule of a room touched it (Beaver Street's plaster).
    fn behind_the_faces(&self) -> RoomSpec {
        let pad = FADE_M;
        let along = |v: f64| v + pad;
        RoomSpec {
            origin: std::array::from_fn(|i| self.origin[i] - (self.across[i] + self.back[i]) * pad),
            size: self.size.map(|d| d + 2.0 * pad),
            top: self.top + pad,
            doorway: self.doorway.map(along),
            spans: self.spans.map(|s| s.map(along)),
            ..*self
        }
    }

    fn marked(&self, probe: Option<([f32; 3], [f32; 3])>, mark: bool) -> Option<InteriorVolume> {
        if mark { self.behind_the_faces().boxed(probe, mark) } else { self.boxed(probe, mark) }
    }

    fn boxed(&self, probe: Option<([f32; 3], [f32; 3])>, mark: bool) -> Option<InteriorVolume> {
        let mut flags = IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE;
        let shut = mark && self.closed && self.open == 0;
        for (on, bit) in [(self.closed, IV_SEAL_SUN), (self.tubes, IV_TUBE_SPEC), (mark, IV_ROOM_BASE), (shut, IV_ROOM_CLOSED)] {
            if on {
                flags |= bit;
            }
        }
        let glazed = self.glass_roof > 0.0;
        // all glass: its light is what comes through, and no fixed one
        let fill = if self.closed { FILL_CLOSED } else if self.glass_roof >= 1.0 { 0.0 } else { FILL_DAYLIT };
        let mut v = InteriorVolume::from_basis(self.origin, self.across, self.back, self.size, self.floor, self.top, flags)?
            .with_portal(self.doorway[0] as f32, self.doorway[1] as f32, self.open, self.reach as f32)
            .with_portal_fade(FADE_M as f32)
            .with_ambient_floor([1.0; 3], fill);
        if glazed {
            let seal = (1.0 - self.glass_roof) as f32;
            // the sun comes through the glass by its shadows: a sealed hit would see no patch
            v = v.with_roof_sides(seal, 0.0, self.open);
        }
        if mark {
            // A room of the base has no band of outdoor sky before its openings: daylight comes by
            // the rays. The stand-in (a seal falling to 0.35 within an opening's reach, so the drawn
            // sky lit the floor there and the room rules, which ask for more than half, stopped) is
            // off where the volume says its sides are explicit (interior_volumes.rs `weight_for`).
            if !glazed && v.portal_rect[2] as u32 & SIDE_BITS_ALL != 0 {
                v.portal_rect[2] += EXPLICIT_SIDES;
            }
            for (k, s) in self.spans.into_iter().enumerate() {
                let side = self.size[usize::from(k >= 2)];
                v.haze_params[k] = pack([s[0] / side, s[1] / side]);
            }
            v.probe_box_max[3] = pack(self.heights.map(|y| (y - self.floor) / (self.top - self.floor)));
        }
        let (lo, hi) = probe.unwrap_or_else(|| bounds(&v));
        let slot = v.probe_box_min[3];
        Some(v.with_probe_box(lo, hi, slot))
    }
}

fn bounds(v: &InteriorVolume) -> ([f32; 3], [f32; 3]) {
    let [a, b] = [v.probe_box_min, v.probe_box_max];
    ([a[0], a[1], a[2]], [b[0], b[1], b[2]])
}

/// The volumes of one room's boxes, which mirror one reflection box so no edge shows between them.
pub fn volumes(parts: &[RoomSpec]) -> Vec<InteriorVolume> {
    let own: Vec<_> = parts.iter().filter_map(|p| p.volume(None)).collect();
    let all = own.iter().map(bounds).reduce(|a, b| {
        (std::array::from_fn(|i| a.0[i].min(b.0[i])), std::array::from_fn(|i| a.1[i].max(b.1[i])))
    });
    let Some((lo, hi)) = all else { return own };
    own.into_iter().map(|v| v.with_probe_box(lo, hi, v.probe_box_min[3])).collect()
}

/// A lamp in a room, the one way: its candela on the daylight's lux scale, its colour at unit
/// luminance so a warm lamp keeps its lumens. One already made so is left as it is.
pub fn lamp(l: GpuShopLight) -> GpuShopLight {
    let bright = l.colour[0] * 0.2126 + l.colour[1] * 0.7152 + l.colour[2] * 0.0722;
    if l.security > 1.5 || bright <= 0.0 {
        return far_enough(l);
    }
    let l = far_enough(l);
    in_true_lux(GpuShopLight { colour: l.colour.map(|c| c / bright), ..l })
}

/// A lamp reaches at least to where it gives 1 % of a lit room's light (about 1 lx of 100), with
/// room for the shader's fade toward its end: a shorter range drew the sphere's edge on the floor.
pub fn far_enough(l: GpuShopLight) -> GpuShopLight {
    GpuShopLight { range: l.range.max(1.5 * l.candela.max(0.0).sqrt()).min(MOST_REACH_M), ..l }
}
const MOST_REACH_M: f32 = 30.0;

/// Every lamp that stands in a room of the base made `lamp`'s way; the others are not touched.
pub fn relight(lamps: &mut [GpuShopLight], rooms: &[InteriorVolume]) {
    let rooms: Vec<_> = rooms.iter().filter(|v| v.flags() & IV_ROOM_BASE != 0).collect();
    for l in lamps {
        // a lamp set into a ceiling stands a little over its room's top
        if rooms.iter().any(|v| v.contains(l.pos) || v.contains([l.pos[0], l.pos[1] - 0.3, l.pos[2]])) {
            *l = lamp(*l);
        }
    }
}

/// How far `eye` is from a volume (m; 0 in it).
fn away(v: &InteriorVolume, eye: [f32; 3]) -> f32 {
    let [x, z] = v.world_to_local([eye[0], eye[2]]);
    let past = |p: f32, lo: f32, hi: f32| (lo - p).max(p - hi).max(0.0);
    let [.., w, d] = v.origin_extent;
    past(x, 0.0, w).hypot(past(z, 0.0, d)).hypot(past(eye[1], v.y_bounds_flags[0], v.y_bounds_flags[1]))
}

/// The table where more rooms stand than it holds: whole rooms (`groups`), the ones `eye` is in
/// and then the nearest, one that is `held` now a little favoured. Only where the eye stands
/// decides, never where it looks, so turning changes no light. The rooms keep their given order.
pub fn nearest(groups: &[Vec<InteriorVolume>], eye: [f32; 3], held: &[InteriorVolume]) -> Vec<InteriorVolume> {
    if groups.iter().map(Vec::len).sum::<usize>() <= MAX_INTERIOR_VOLUMES {
        return groups.concat();
    }
    let score = |g: &Vec<InteriorVolume>| {
        let d = g.iter().map(|v| away(v, eye)).fold(f32::MAX, f32::min);
        if d > 0.0 && g.iter().any(|v| held.contains(v)) { d * HELD_SHARE - HELD_M } else if d > 0.0 { d } else { -2.0 * HELD_M }
    };
    let mut order: Vec<(f32, usize)> = groups.iter().map(score).zip(0..).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; groups.len()];
    let mut n = 0;
    for (_, i) in order {
        if n + groups[i].len() <= MAX_INTERIOR_VOLUMES {
            (taken[i], n) = (true, n + groups[i].len());
        }
    }
    groups.iter().zip(taken).filter(|(_, t)| *t).flat_map(|(g, _)| g.iter().copied()).collect()
}

/// Volumes that follow each other with one reflection box are one room.
pub fn rooms_of(volumes: &[InteriorVolume]) -> Vec<Vec<InteriorVolume>> {
    // (the fourth numbers are each box's own)
    let same = |a: &InteriorVolume, b: &InteriorVolume| a.probe_box_min[..3] == b.probe_box_min[..3] && a.probe_box_max[..3] == b.probe_box_max[..3];
    volumes.chunk_by(same).map(<[_]>::to_vec).collect()
}

/// An open house with no fixed plan, in its front's frame: `s` along `u`, `w` out along `n`.
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    pub origin: [f64; 2],
    pub u: [f64; 2],
    pub n: [f64; 2],
    /// Its walls' outline in the world's plan.
    pub ring: Vec<[f64; 2]>,
    /// The entry recess: its span along the front and the leaf's `w`.
    pub recess: Option<[f64; 3]>,
    /// Each storey's floor and ceiling.
    pub storeys: Vec<[f64; 2]>,
    /// Each storey's floor outlines in the world's plan (empty: the walls' outline alone). Where one
    /// stands out past the front wall (a projecting bay) the room goes with it.
    pub floors: Vec<Vec<[f64; 2]>>,
    /// The plan's rooms: each one's storey and `[s0, s1, w0, w1]` in the front's frame. A room the
    /// boxes over the outline miss (one over the entry recess, a bay) gets a box of its own.
    pub rooms: Vec<(usize, [f64; 4])>,
    /// The front door's sill (world y): under it, what stands in the recess is the open entry.
    pub sill: f64,
    /// Each window: its middle in the world, and its half width and half height.
    pub panes: Vec<([f64; 3], [f64; 2])>,
}

/// A window's corner points: in the wall it faces, `half_w` each way along it.
fn pane_points(c: [f64; 3], half_w: f64, half_h: f64, f: &Footprint) -> Vec<[f64; 3]> {
    // along the front's wall or the side wall, whichever the window is nearer
    let (dx, dz) = (c[0] - f.origin[0], c[2] - f.origin[1]);
    let s = dx * f.u[0] + dz * f.u[1];
    let across = f.ring.iter().map(|p| (p[0] - f.origin[0]) * f.u[0] + (p[1] - f.origin[1]) * f.u[1]);
    let (lo, hi) = across.fold((f64::MAX, f64::MIN), |a, s| (a.0.min(s), a.1.max(s)));
    let t = if (s - lo).min(hi - s) < 0.4 { f.n } else { f.u };
    [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .map(|(a, b)| [c[0] + t[0] * half_w * a, c[1] + half_h * b, c[2] + t[1] * half_w * a])
        .to_vec()
}

/// Its rooms' volumes: a box a storey over the outline, three where an entry recess is left
/// outdoors, open on each side that has a window on that storey.
pub fn footprint(f: &Footprint) -> Vec<InteriorVolume> {
    let along = |p: [f64; 2]| {
        let (dx, dz) = (p[0] - f.origin[0], p[1] - f.origin[1]);
        [dx * f.u[0] + dz * f.u[1], dx * f.n[0] + dz * f.n[1]]
    };
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in f.ring.iter().map(|&p| along(p)) {
        lo = std::array::from_fn(|i| lo[i].min(p[i]));
        hi = std::array::from_fn(|i| hi[i].max(p[i]));
    }
    let ([s0, w0], [s1, w1]) = ([lo[0] + WALL_M, lo[1] + WALL_M], [hi[0] - WALL_M, hi[1] - WALL_M]);
    if f.ring.len() < 3 || s1 - s0 < 2.0 || w1 - w0 < 2.0 {
        return vec![];
    }
    // (s from, s to, front w)
    let boxes: Vec<[f64; 3]> = match f.recess.filter(|r| r[2] < w1 - LAP_M && r[2] > w0 + 2.0) {
        None => vec![[s0, s1, w1]],
        Some([r0, r1, leaf]) => {
            let mut out = vec![[s0, s1, leaf]];
            out.extend((r0 - s0 > 0.6).then_some([s0, r0, w1]));
            out.extend((s1 - r1 > 0.6).then_some([r1, s1, w1]));
            out
        }
    };
    let mut parts = vec![];
    for (k, &[floor, top]) in f.storeys.iter().enumerate() {
        let (mut open, mut head, mut front) = (0, 0.0f64, [f64::MAX, f64::MIN]);
        for &([x, y, z], [half_w, half_h]) in &f.panes {
            if !(floor..top).contains(&y) {
                continue;
            }
            let [s, w] = along([x, z]);
            let side = [(w1 - w, IV_PORTAL_FRONT), (w - w0, IV_PORTAL_BACK), (s - s0, IV_PORTAL_LEFT), (s1 - s, IV_PORTAL_RIGHT)]
                .into_iter()
                .min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
                .map_or(0, |a| a.1);
            open |= side;
            head = head.max(y + half_h - floor);
            if side == IV_PORTAL_FRONT {
                front = [front[0].min(s - half_w), front[1].max(s + half_w)];
            }
        }
        // the bay of this storey: what of its floor lies out past the front wall
        let bay = f.floors.get(k).into_iter().flatten().map(|&p| along(p)).filter(|p| p[1] > w1 + 2.0 * WALL_M).fold(None, |b: Option<[f64; 3]>, [s, w]| {
            Some(b.map_or([s, s, w], |[a, z, f]| [a.min(s), z.max(s), f.max(w)]))
        });
        let mut all = boxes.clone();
        all.extend(bay.filter(|b| b[1] - b[0] > 0.6));
        // the plan's rooms this storey that no box holds whole
        for &(_, [r0, r1, r2, r3]) in f.rooms.iter().filter(|r| r.0 == k) {
            let entry = f.recess.is_some_and(|[a, b, leaf]| floor < f.sill - 1.0 && r0 >= a - 0.1 && r1 <= b + 0.1 && r2 >= leaf - 0.1);
            let held = all.iter().any(|&[a, b, w]| r0 >= a - WALL_M && r1 <= b + WALL_M && r2 >= w0 - WALL_M && r3 <= w + 0.05);
            if !entry && !held {
                all.push([r0 - LAP_M, r1 + LAP_M, r3 + LAP_M]);
            }
        }
        for &[a, b, w] in &all {
            let (u0, u1) = ((front[0] - a).max(0.0), (front[1] - a).min(b - a));
            let spec = RoomSpec {
                origin: [f.origin[0] + f.u[0] * a + f.n[0] * w, f.origin[1] + f.u[1] * a + f.n[1] * w],
                across: f.u,
                back: [-f.n[0], -f.n[1]],
                size: [b - a, w - w0],
                floor,
                top,
                open,
                doorway: if u1 > u0 { [u0, u1] } else { [0.0, 0.0] },
                reach: head,
                ..RoomSpec::default()
            };
            // the spans from the same windows; the sides and the front's portal stay as found
            let of_wall: Vec<_> = f.panes.iter().map(|&(c, [half_w, half_h])| pane_points(c, half_w, half_h, f)).collect();
            let cut = spec.with_openings(&of_wall);
            parts.push(RoomSpec { spans: cut.spans, heights: cut.heights, ..spec });
        }
    }
    volumes(&parts)
}

/// The one seed every house's switches are drawn from.
const CITY_SEED: u64 = 0x5f_1856;

/// A number in 0..1 for switch `a`, `b` of the city (SplitMix64).
fn chance(a: u32, b: u32) -> f64 {
    let mut z = CITY_SEED.wrapping_add((u64::from(a) << 32 | u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// The share of the city's rooms of `kind` with the light on at `hour` (0..24). `windowed`: the
/// room has its own window, so by day it needs none. INFERRED: no measured switching record was
/// used; the shape is the evening peak of household lighting.
pub fn lit_share(kind: &str, windowed: bool, hour: f64) -> f64 {
    let h = hour.rem_euclid(24.0);
    if kind == "porch" {
        return if (6.0..18.0).contains(&h) { 0.0 } else { 0.7 };
    }
    // bedrooms fill up late and go dark first
    let bed = kind == "bedroom";
    match h {
        h if h < 0.5 => 0.3,
        h if h < 5.5 => 0.05,
        h if h < 7.0 => 0.3,
        h if h < 9.0 => if windowed { 0.15 } else { 0.4 },
        h if h < 17.0 => if windowed { 0.04 } else { 0.35 },
        h if h < 18.5 => if windowed { 0.35 } else { 0.55 },
        h if h < 23.0 => if bed { 0.5 } else { 0.8 },
        _ => 0.35,
    }
}

// The lumens of each kind of fitting, from makers' and programme figures (ENERGY STAR and DOE
// lamp equivalents; a 4 ft two-lamp T8 luminaire about 5,000 lm; LED troffers about 100 lm/W,
// the gas shop's are 24 to 36 W). The old numbers were on the indoor scale and mean nothing in lux.
/// A linear fluorescent row, per metre of its length (two 4 ft lamps: 5,000 lm in 1.22 m).
pub const ROW_LM_PER_M: f64 = 4100.0;
/// A ceiling troffer (2 x 4 ft).
pub const TROFFER_LM: f64 = 4000.0;
/// An opal globe pendant in a tall hall.
pub const GLOBE_LM: f64 = 3000.0;
/// A refrigerated case's LED light.
pub const CASE_LM: f64 = 2000.0;
/// A home's kitchen or garage fitting.
pub const KITCHEN_LM: f64 = 1600.0;
/// A home lamp (a 60 W incandescent's equivalent), and a light under a shelf.
pub const HOME_LM: f64 = 800.0;
/// A porch lantern.
pub const PORCH_LM: f64 = 450.0;

/// What leaves a metal pendant shade of its bulb's lumens. INFERRED: a white-lined shade sends
/// three quarters out of its mouth.
pub const SHADE_OUT: f64 = 0.75;

/// The solid angle a lamp's candela fills (sr): the shader's cone for its shape (sky_lights.wgsl
/// `lt_interior_shop`: full inside the inner cosine, a smooth step out to the outer one).
fn solid_angle(l: &GpuShopLight) -> f64 {
    let (outer, inner) = match l.kind & 0xffff {
        INTERIOR_TUBE_Y_KIND => (-1.10, -0.40),
        INTERIOR_TUBE_X_KIND => (-0.33, 0.45),
        crate::shop_lights::INTERIOR_SHADE_KIND => (-0.01, 0.60),
        _ => (-0.30, 0.45),
    };
    let n = 400;
    (0..n)
        .map(|i| {
            let c = -1.0 + 2.0 * (f64::from(i) + 0.5) / f64::from(n);
            let t = ((c - outer) / (inner - outer)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .sum::<f64>()
        * 2.0
        / f64::from(n)
        * std::f64::consts::TAU
}

/// `l` giving `lumens`: its candela from its own shape.
pub fn fitting(l: GpuShopLight, lumens: f64) -> GpuShopLight {
    far_enough(GpuShopLight { candela: (lumens / solid_angle(&l)) as f32, ..l })
}

/// A warm lamp's colour as the engine's records have it: the stucco home's 3,000 K lamp,
/// [1, 0.76, 0.5] (indoor_white.rs: partly balanced already), moved to `kelvin` by the black
/// body's ratio. The black body itself (`rooms::kelvin_to_linear`, red over green 2.6 at 2,700 K)
/// on a warm ceiling read 3.1.
pub fn lamp_colour(kelvin: f64) -> [f32; 3] {
    const RECORD: [f64; 3] = [1.0, 0.76, 0.5];
    let [at, of] = [kelvin, 3000.0].map(crate::rooms::kelvin_to_linear);
    std::array::from_fn(|i| (RECORD[i] * at[i] / of[i]) as f32)
}

/// A ceiling fixture's lumens and colour (K) by its room.
fn bulbs(kind: &str, can: bool, u: f64) -> (f64, f64) {
    match kind {
        "porch" => (450.0, 2800.0),
        "kitchen" => (1600.0, 3000.0 + 500.0 * u),
        "bath" | "laundry" => (800.0, 3000.0 + 500.0 * u),
        "garage" | "utility" | "storage" => (1600.0, 3500.0),
        // one of several recessed cans
        _ if can => (800.0, 2700.0 + 300.0 * u),
        _ => (800.0 + 800.0 * u, 2700.0 + 300.0 * u),
    }
}

/// How far a ceiling lamp stands from any wall of its room (m).
const OFF_THE_WALL_M: f64 = 0.8;

/// A lamp `at` (s, w) in the room `rect` [s0, s1, w0, w1], and its lumens: at least
/// `OFF_THE_WALL_M` from every wall; a room too narrow for that has it in the middle, dimmed so
/// its walls take no more light than from that far.
fn off_walls(at: [f64; 2], rect: [f64; 4], lumens: f64) -> ([f64; 2], f64) {
    let mut near = OFF_THE_WALL_M;
    let p = std::array::from_fn(|k| {
        let [lo, hi] = [rect[2 * k], rect[2 * k + 1]];
        let pad = OFF_THE_WALL_M.min((hi - lo) / 2.0);
        near = near.min(pad);
        at[k].clamp(lo + pad, (hi - pad).max(lo + pad))
    });
    (p, lumens * (near / OFF_THE_WALL_M).powi(2))
}

/// The lamps of an open house with no fixed plan: its ceiling fixtures (kit.rs draws them), each
/// lit by its room's one switch at `hour`, its porch lamp by the porch's.
pub fn house_lamps(building: u32, inner: &Interior, hour: f64) -> Vec<GpuShopLight> {
    let Some(bs) = inner.walls.first().map(|w| w.basis) else { return vec![] };
    let in_frame = |x: f64, z: f64| {
        let (dx, dz) = (x - bs.origin[0], z - bs.origin[1]);
        [dx * bs.u[0] + dz * bs.u[1], dx * bs.n[0] + dz * bs.n[1]]
    };
    let windows: Vec<([f64; 2], f64)> = inner
        .windows
        .iter()
        .map(|p| {
            let (x, z) = p.basis.at((p.s0 + p.s1) / 2.0, (p.w0 + p.w1) / 2.0);
            (in_frame(x, z), (p.y0 + p.y1) / 2.0)
        })
        .collect();
    let near = |r: [f64; 4], [s, w]: [f64; 2], pad: f64| s >= r[0] - pad && s <= r[1] + pad && w >= r[2] - pad && w <= r[3] + pad;
    inner
        .fixtures
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let at = in_frame(f.pos[0], f.pos[2]);
            let room = (f.kind != 3).then(|| inner.rooms.iter().position(|r| (r.ceiling_y - f.pos[1]).abs() < 0.05 && near(r.rect, at, 0.0))).flatten();
            let (kind, windowed, switch) = match room.map(|k| (k, &inner.rooms[k])) {
                Some((k, r)) => (r.kind.as_str(), windows.iter().any(|&(p, y)| (r.floor_y..r.ceiling_y).contains(&y) && near(r.rect, p, 0.45)), k as u32),
                None if f.kind == 3 => ("porch", false, u32::MAX),
                None => ("hall", false, i as u32 | 1 << 16),
            };
            if chance(building, switch) >= lit_share(kind, windowed, hour) {
                return None;
            }
            let (lumens, kelvin) = bulbs(kind, f.radius < 0.12, chance(building, switch ^ 1 << 31));
            let (at, lumens) = match room {
                Some(k) => off_walls(at, inner.rooms[k].rect, lumens),
                None => (at, lumens),
            };
            let (x, z) = bs.at(at[0], at[1]);
            let pos = [x as f32, (f.pos[1] - 0.12) as f32, z as f32];
            let colour = lamp_colour(kelvin);
            // a flush fitting sends its lumens into the half below it
            let candela = (lumens / std::f64::consts::TAU) as f32;
            Some(lamp(interior_practical(pos, [0.0, -1.0, 0.0], colour, candela, 8.0, f.radius as f32, INTERIOR_TUBE_Y_KIND, false)))
        })
        .collect()
}

/// Rooms that move, by who moves them, each written again every frame.
static MOVING: RwLock<BTreeMap<&'static str, Vec<InteriorVolume>>> = RwLock::new(BTreeMap::new());

/// `who`'s rooms this frame (the boats' cabins, the lifts' cars).
pub fn set_moving(who: &'static str, rooms: Vec<InteriorVolume>) {
    MOVING.write().unwrap_or_else(|e| e.into_inner()).insert(who, rooms);
}

/// Every moving room, each on its own.
pub fn moving() -> Vec<Vec<InteriorVolume>> {
    MOVING.read().unwrap_or_else(|e| e.into_inner()).values().flatten().map(|v| vec![*v]).collect()
}

/// Lamps of things that move (boats' cabins, rail cars), published each frame as their rooms
/// are and put with the houses' lamps (eo-app models.rs).
static MOVING_LAMPS: RwLock<BTreeMap<&'static str, Vec<GpuShopLight>>> = RwLock::new(BTreeMap::new());

pub fn set_moving_lamps(who: &'static str, lamps: Vec<GpuShopLight>) {
    MOVING_LAMPS.write().unwrap_or_else(|e| e.into_inner()).insert(who, lamps);
}

pub fn moving_lamps() -> Vec<GpuShopLight> {
    MOVING_LAMPS.read().unwrap_or_else(|e| e.into_inner()).values().flatten().copied().collect()
}

/// A small flush lamp in a cabin or a car, of `lumens` into the half below, in lux's scale. Its
/// reach stays short: it is inside a shell, and the far reach of a room's lamp would cross it.
fn inside_lamp(at: [f64; 3], lumens: f64, kelvin: f64, reach: f32) -> GpuShopLight {
    let colour = lamp_colour(kelvin);
    let bright = colour[0] * 0.2126 + colour[1] * 0.7152 + colour[2] * 0.0722;
    let candela = (lumens / std::f64::consts::TAU) as f32;
    in_true_lux(interior_practical(at.map(|v| v as f32), [0.0, -1.0, 0.0], colour.map(|c| c / bright), candela, reach, 0.06, INTERIOR_TUBE_Y_KIND, false))
}

/// The cabin lamps of each boat in its own frame (x, height over the waterline, z) and lumens.
/// The motor yacht's three are the recessed reading lamps modelled in its hull; the others' hulls
/// have none, and their one dome lamp is inferred.
fn cabin_fittings(body: &str) -> &'static [([f64; 3], f64)] {
    match body.split('-').next().unwrap_or("") {
        "motorYacht" => &[([-0.72, 2.69, -2.42], 200.0), ([0.77, 2.69, -1.69], 200.0), ([-0.74, 2.69, 0.01], 200.0)],
        "fishingBoat" => &[([0.0, 2.85, 1.83], 300.0)],
        "sailYacht" => &[([0.0, 1.45, 1.44], 250.0)],
        _ => &[],
    }
}

/// The lamps of the boat `body` at `at` heading `yaw`, on in the dark hours.
pub fn boat_lamps(body: &str, at: [f64; 3], yaw: f64, hour: f64) -> Vec<GpuShopLight> {
    if !(17.0..24.0).contains(&hour) && !(0.0..7.5).contains(&hour) {
        return vec![];
    }
    let (sin, cos) = yaw.sin_cos();
    cabin_fittings(body)
        .iter()
        .map(|&([x, y, z], lumens)| inside_lamp([at[0] + cos * x + sin * z, at[1] + y, at[2] - sin * x + cos * z], lumens, 2700.0, 4.0))
        .collect()
}

/// The light rail car (eo-agents `rail::lrv4`, +Z to its A cab, the railhead at y 0): its saloon
/// and cabs from the floor to the lining's crown, in three lengths, so that a slope or a curve
/// bends it little. `world` takes a point of the car's frame to the world.
pub fn rail_car_rooms(world: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<InteriorVolume> {
    const THIRD: f64 = RAIL_HALF * 2.0 / 3.0;
    (-1..=1)
        .filter_map(|k| {
            let middle = f64::from(k) * THIRD;
            let (at, ahead) = (world([0.0, 0.0, middle]), world([0.0, 0.0, middle + 1.0]));
            let yaw = (ahead[0] - at[0]).atan2(ahead[2] - at[2]);
            let room = carried(at, yaw, [[-RAIL_WIDE, RAIL_WIDE], [RAIL_FLOOR - 0.05, 3.25], [-THIRD / 2.0, THIRD / 2.0]]);
            let [w, d] = room.size;
            let all = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;
            // its windows, from the sill to the head
            let heights = [room.floor + 0.95, room.floor + 2.15];
            RoomSpec { open: all, doorway: [0.0, w], reach: 1.3, spans: [[0.0, w], [0.0, w], [0.0, d], [0.0, d]], heights, ..room }.volume(None)
        })
        .collect()
}
const RAIL_HALF: f64 = 10.65;
const RAIL_WIDE: f64 = 1.27;
const RAIL_FLOOR: f64 = 0.864;

/// The car's ceiling strips as twelve lamps, always on as they are in service. Inferred: 1,800 lm
/// each, some 250 lx on its floor; the model draws the strips and names no lamp.
pub fn rail_car_lamps(world: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<GpuShopLight> {
    [-8.25, -4.95, -1.65, 1.65, 4.95, 8.25]
        .into_iter()
        .flat_map(|z| [-0.9, 0.9].map(|x| [x, 2.75, z]))
        .map(|p| inside_lamp(world(p), 1800.0, 4000.0, 4.5))
        .collect()
}

/// A city bus's saloon, from its body's box (`min`, `max` in its own frame, +Z ahead, the road
/// at y 0): from the low floor to under the roof units, windows and doors all round, in two
/// lengths so a slope bends it little. `world` takes a point of the bus's frame to the world.
pub fn bus_rooms(min: [f64; 3], max: [f64; 3], world: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<InteriorVolume> {
    let (floor, head) = (min[1].max(0.0) + 0.36, max[1] - 0.25);
    let (back, front) = (min[2] + 0.15, max[2] - 0.15);
    let half = (front - back) / 2.0;
    [0.0, 1.0]
        .into_iter()
        .filter_map(|k| {
            let middle = back + half * (k + 0.5);
            let (at, ahead) = (world([(min[0] + max[0]) / 2.0, 0.0, middle]), world([(min[0] + max[0]) / 2.0, 0.0, middle + 1.0]));
            let yaw = (ahead[0] - at[0]).atan2(ahead[2] - at[2]);
            let wide = (max[0] - min[0]) / 2.0 - 0.04;
            let room = carried(at, yaw, [[-wide, wide], [floor - 0.05, head], [-half / 2.0, half / 2.0]]);
            let [w, d] = room.size;
            let all = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;
            let heights = [room.floor + 0.75, room.floor + 2.05];
            RoomSpec { open: all, doorway: [0.0, w], reach: 1.3, spans: [[0.0, w], [0.0, w], [0.0, d], [0.0, d]], heights, ..room }.volume(None)
        })
        .collect()
}

/// The saloon's ceiling lamps, on in service in the dark hours. Inferred: six of 1,600 lm, some
/// 200 lx on the floor; the model draws no strip.
pub fn bus_lamps(min: [f64; 3], max: [f64; 3], hour: f64, world: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<GpuShopLight> {
    if !(17.0..24.0).contains(&hour) && !(0.0..7.5).contains(&hour) {
        return vec![];
    }
    let length = max[2] - min[2];
    (0..3)
        .flat_map(|k| [-0.6, 0.6].map(|x| [x, max[1] - 0.45, min[2] + length * (f64::from(k) + 0.5) / 3.0]))
        .map(|p| inside_lamp(world(p), 1600.0, 4000.0, 4.0))
        .collect()
}

/// A box in something that stands at `at` turned `yaw` (its +z toward (sin, cos), +x to the left
/// of that): `x`, `y`, `z` its bounds there.
fn carried(at: [f64; 3], yaw: f64, [x, y, z]: [[f64; 2]; 3]) -> RoomSpec {
    let (sin, cos) = yaw.sin_cos();
    let (across, back) = ([cos, -sin], [sin, cos]);
    RoomSpec {
        origin: [at[0] + across[0] * x[0] + back[0] * z[0], at[2] + across[1] * x[0] + back[1] * z[0]],
        across,
        back,
        size: [x[1] - x[0], z[1] - z[0]],
        floor: at[1] + y[0],
        top: at[1] + y[1],
        ..RoomSpec::default()
    }
}

/// A lift car's room: `floor` its floor's middle, `yaw` out of its doors, `open` how far they are.
/// Shut, no daylight comes in.
pub fn lift_room(floor: [f64; 3], yaw: f64, open: f64) -> Option<InteriorVolume> {
    use eo_landmarks::access::{CAR_DEPTH_M, CAR_DOOR_H_M, CAR_DOOR_M, CAR_HEIGHT_M, CAR_WIDTH_M};
    let [w, d] = [CAR_WIDTH_M * 0.5, CAR_DEPTH_M * 0.5];
    // local z runs from the doors in, against the way out
    let car = carried(floor, yaw + std::f64::consts::PI, [[-w, w], [0.0, CAR_HEIGHT_M], [-d, d]]);
    let shut = open <= 0.02;
    RoomSpec {
        open: if shut { 0 } else { IV_PORTAL_FRONT },
        doorway: if shut { [0.0; 2] } else { [0.0, CAR_WIDTH_M] },
        reach: if shut { 0.0 } else { CAR_HEIGHT_M },
        closed: shut,
        spans: if shut { [[0.0; 2]; 4] } else { [[w - CAR_DOOR_M * 0.5, w + CAR_DOOR_M * 0.5], [0.0; 2], [0.0; 2], [0.0; 2]] },
        heights: if shut { [0.0; 2] } else { [floor[1], floor[1] + CAR_DOOR_H_M] },
        ..car
    }
    .volume(None)
}

/// The walk-in cabins in the hull's own frame (+x port, +y up from the waterline, +z the bow), as
/// scripts/assets/boat_interiors_{workboats,yachts}.py build them: the fishing boat's wheelhouse,
/// the motor yacht's saloon, the sailing yacht's cabin. A jet ski has none.
fn cabin(body: &str) -> Option<[[f64; 2]; 3]> {
    Some(match body.split('-').next()? {
        "fishingBoat" => [[-1.27, 1.27], [0.98, 2.95], [0.16, 3.50]],
        "motorYacht" => [[-1.15, 1.60], [0.83, 2.74], [-3.06, 1.96]],
        "sailYacht" => [[-0.88, 0.88], [-0.32, 1.57], [-0.28, 3.15]],
        _ => return None,
    })
}

/// The hit cells' key (hit_cache.wgsl `lh_key`) of something that moves inside a room (a boat's
/// hull, a lift's car, a train): taken in its own frame, so the light a face has gathered stays
/// with the face while it rocks, and in cells no larger than a room's.
pub(crate) fn cells(s: &mut String, on: bool) {
    const KEY: &str = "fn lh_key(p: vec3f, n: vec3f, size: f32, what: u32, owner: u32) -> vec2u {\n";
    const FACE: &str = "    let face = lh_face(at);\n";
    if !on || !s.contains(KEY) || !s.contains("fn rt_iv_eval(") {
        return;
    }
    crate::rt_waves::swap(s, KEY, "var<private> lh_own: mat4x3f;
var<private> lh_own_on: bool;
fn lh_key(p0: vec3f, n0: vec3f, size0: f32, what: u32, owner: u32) -> vec2u {
    var p = p0;
    var n = n0;
    var size = size0;
    if (lh_own_on) { // (`--interior-light`) a moving thing in a room: its own frame
        p = lh_own * vec4f(p0, 1.);
        n = normalize(lh_own * vec4f(n0, 0.));
        size = min(size0, max(.25, distance(p0, lh_eye()) * LH_EYE));
    }
");
    crate::rt_waves::swap(s, FACE, "    let face = lh_face(at);
    lh_own_on = (lh_ids(at).x & RT_DYN_BIT) != 0u && rt_iv_eval(o + d * t).weight > 0.;
    if (lh_own_on) { lh_own = lh_kept(at).world_to_object; }
");
}

/// The cabin of the boat `body` at `at` heading `yaw`: a room as any other, with openings all
/// round. Its daylight comes in by the rays, through the windows of the hull they trace
/// (props_lib.rs `cabin_mesh`).
pub fn boat_room(body: &str, at: [f64; 3], yaw: f64) -> Option<InteriorVolume> {
    let bounds = cabin(body)?;
    let room = carried(at, yaw, bounds);
    let all = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;
    let [w, d] = room.size;
    let heights = [room.floor, room.top];
    RoomSpec { open: all, doorway: [0.0, w], reach: bounds[1][1] - bounds[1][0], spans: [[0.0, w], [0.0, w], [0.0, d], [0.0, d]], heights, ..room }.volume(None)
}

/// How an interior of the game takes its light.
pub enum Kind {
    /// On the base; `lamps` is the line of its file that brings its lamps ("" where the rule that
    /// relights the lamps standing in a room takes them).
    Base { lamps: &'static str },
    /// Not a sealed room, and why.
    Open(&'static str),
}

/// Every place that makes an interior: the file (from `native/`), how many volumes or volume
/// specs its code writes out by hand, and what it is. The test below reads the sources, so one
/// written anywhere else, or one more here, fails until it is listed.
pub const INTERIORS: &[(&str, usize, &str, Kind)] = &[
    ("eo-app/src/house.rs", 1, "21 Beaver Street", Kind::Base { lamps: "pub fn lamps(" }),
    ("eo-app/src/house_light.rs", 0, "walk-in house plans: the stucco home, the cafe", Kind::Base { lamps: "room_base::footprint" }),
    ("eo-app/src/house_furnishings.rs", 1, "the furnished stucco house", Kind::Base { lamps: "lights[i] = fitting(" }),
    ("eo-app/src/gas_station.rs", 1, "the gas station shop", Kind::Base { lamps: "" }),
    ("eo-app/src/station.rs", 1, "Embarcadero station, three levels", Kind::Base { lamps: "pub fn shop_lights(" }),
    ("eo-app/src/models.rs", 4, "the Bay Market, and the landmark rooms below", Kind::Base { lamps: "room_base::relight" }),
    ("eo-landmarks/src/ferry_interior.rs", 1, "the Ferry Building's hall", Kind::Base { lamps: "pub fn interior_day_lights(" }),
    ("eo-landmarks/src/ferry_building.rs", 1, "the Ferry Building's arcades", Kind::Open("colonnades open to the street")),
    ("eo-landmarks/src/golden_gate/toll_plaza.rs", 1, "toll plaza canopy", Kind::Open("a roof on posts")),
    ("eo-landmarks/src/bay_bridge.rs", 1, "Bay Bridge lower deck", Kind::Open("a road deck open at its sides")),
    ("eo-landmarks/src/conservatory_interior.rs", 1, "Conservatory of Flowers, a glasshouse", Kind::Base { lamps: "" }),
    ("eo-app/src/boats.rs", 0, "the boats' cabins", Kind::Base { lamps: "" }),
    ("eo-app/src/lifts.rs", 0, "the lift cars (their own lamps are lift_car.wgsl's)", Kind::Base { lamps: "" }),
    ("eo-landmarks/src/dolores_park.rs", 1, "Dolores Park pavilion", Kind::Open("open eaves")),
];

#[cfg(test)]
mod face_tests {
    use super::*;

    /// The Ferry Building's glow is in the landmarks' text, not in draw.wgsl: it goes out there.
    #[test]
    fn the_ferry_halls_baked_glow_goes_out_with_the_base() {
        let text = crate::wgsl!("landmarks_surface.wgsl").to_string();
        let on = landmarks(text.clone(), true);
        let from = on.find(FERRY_GLOW).expect("the function") + FERRY_GLOW.len();
        assert!(on[from..].starts_with("    if (true) { return; }"));
        assert_eq!(landmarks(text.clone(), false), text);
    }

    #[test]
    fn a_rooms_floor_reads_no_measured_floor_light() {
        let body = crate::shader_src::live_wgsl!("draw.wgsl").to_string();
        let on = draw(body.clone(), true);
        assert!(on.contains("DINING_FLOOR_LIGHT_BIT) && n.y > .7 && !ivf_room()) {"));
        assert!(draw(body.clone(), false) == body);
    }

    /// The two meanings of the kind's bit 9: a model is never a tunnel.
    #[test]
    fn a_house_floor_is_not_lit_as_a_tunnel() {
        use crate::scene::{FLOOR_SCAN_BIT, ObjectKind};
        assert_eq!(FLOOR_SCAN_BIT, crate::structures::BORE_BIT, "one bit, two meanings");
        assert_eq!(ObjectKind::Model as u32, 4);
        let body = crate::shader_src::live_wgsl!("draw.wgsl").to_string();
        assert!(draw(body.clone(), true).contains("sx_in_bore(in.object) && (objects[in.object].kind & 255u) != 4u) {"));
        assert!(draw(body.clone(), false) == body);
    }

    #[test]
    fn no_outdoor_bounce_falls_on_a_face_in_a_room() {
        let text = crate::wgsl!("draw.wgsl").to_string();
        assert_eq!(text.matches(OUTDOOR_BOUNCE).count(), 1, "the block this takes out");
        assert!(text.replacen(OUTDOOR_BOUNCE, OUTDOOR_BOUNCE_OUT, 1).contains("&& !ivf_room()) { // (`--interior-light`)"));
    }

    /// Before the one light call, a surface in a room loses both captured-picture classes.
    #[test]
    fn a_room_surface_keeps_no_captured_room() {
        let body = crate::shader_src::live_wgsl!("draw.wgsl").to_string();
        let on = draw(body.clone(), true);
        let at = on.find("if (s.env == ENV_INTERIOR_FLOOR || s.env == ENV_LOCAL_PROBE)").expect("the rule");
        let call = on.find("let lit = look_light(s, m, v, in.world").expect("the light call");
        assert!(at < call && on[at..call].contains("s.env = 0;"));
        assert!(!draw(body, false).contains("s.env == ENV_INTERIOR_FLOOR ||"));
    }

    /// Points on the four walls, the ceiling and the floor a spec declares, and the share of them
    /// its volume counts as outside (under half weight), with the box as the spec gives it
    /// (`before`) and as the base makes it. Beaver Street's box, 6.72 x 12.36 m, turned as its lot.
    #[test]
    fn a_rooms_own_walls_floor_and_ceiling_are_in_the_room() {
        let (a, b) = (0.6_f64.cos(), 0.6_f64.sin());
        for (open, closed) in [(IV_PORTAL_FRONT | IV_PORTAL_BACK, false), (0, true), (IV_PORTAL_FRONT | IV_PORTAL_LEFT, false)] {
            let spec = RoomSpec { origin: [100.0, -40.0], across: [a, b], back: [-b, a], size: [6.72, 12.36], floor: 20.0, top: 29.8, open, closed, doorway: [0.0, 6.72], reach: 3.5, ..Default::default() };
            let now = spec.marked(None, true).unwrap();
            let was = spec.boxed(None, true).unwrap();
            for enclosed in [false, true] {
                let out = |v: &InteriorVolume| {
                    let (mut outside, mut all) = (0usize, 0usize);
                    let n = 40;
                    for i in 0..=n {
                        for j in 0..=n {
                            let (s, t) = (f64::from(i) / f64::from(n), f64::from(j) / f64::from(n));
                            let (x, z, y) = (s * spec.size[0], s * spec.size[1], spec.floor + t * (spec.top - spec.floor));
                            let faces = [(0.0, z, y), (spec.size[0], z, y), (x, 0.0, y), (x, spec.size[1], y),
                                (x, t * spec.size[1], spec.top), (x, t * spec.size[1], spec.floor)];
                            for (x, z, y) in faces {
                                let at = [(spec.origin[0] + a * x - b * z) as f32, y as f32, (spec.origin[1] + b * x + a * z) as f32];
                                outside += usize::from(v.weight_for(at, enclosed) < 0.5);
                                all += 1;
                            }
                        }
                    }
                    100.0 * outside as f64 / all as f64
                };
                let (before, after) = (out(&was), out(&now));
                println!("open {open:#x} closed {closed} enclosed {enclosed}: faces outside the room {before:.1} % before, {after:.1} % after");
                assert_eq!(after, 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interior_volumes::IV_PORTAL_TRANSLUCENT_ROOF;
    use std::path::Path;

    fn room(x: f64) -> RoomSpec {
        RoomSpec {
            origin: [x, 0.0],
            across: [1.0, 0.0],
            back: [0.0, 1.0],
            size: [6.0, 8.0],
            floor: 0.0,
            top: 3.0,
            open: IV_PORTAL_FRONT,
            doorway: [1.0, 3.0],
            reach: 2.2,
            ..RoomSpec::default()
        }
    }

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_base_brings_each_rule_and_each_rule_can_be_refused() {
        let p = |a: &[&str]| part(&args(a), "--room-air", "--no-room-air");
        assert!(!p(&[]) && p(&["--interior-light"]) && p(&["--room-air"]));
        assert!(!p(&["--interior-light", "--no-room-air"]) && !p(&["--no-room-air", "--interior-light"]));
        assert!(!p(&["--interior-light", "--no-interior-light"]));
    }

    /// The stucco home's volume, byte for byte: what `house_light` made before the base.
    #[test]
    fn a_spec_makes_the_stucco_homes_volume() {
        let was = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [6.0, 8.0], 0.0, 3.0, IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE)
            .unwrap()
            .with_portal(1.0, 3.0, IV_PORTAL_FRONT, 2.2)
            .with_portal_fade(0.05)
            .with_ambient_floor([1.0; 3], 0.04);
        let (off, on) = (room(0.0).marked(None, false).unwrap(), room(0.0).marked(None, true).unwrap());
        assert_eq!(bytemuck::bytes_of(&off), bytemuck::bytes_of(&was));
        assert_eq!(on.flags(), was.flags() | IV_ROOM_BASE);
        assert!(on.meter_share([3.0, 1.5, 4.0]) > 0.99 && on.meter_share([3.0, 1.5, -1.0]) == 0.0);
    }

    #[test]
    fn a_closed_room_seals_the_sun_and_a_glass_roof_lets_its_share_in() {
        let closed = RoomSpec { open: 0, closed: true, ..room(0.0) }.marked(None, true).unwrap();
        assert!(closed.flags() & (IV_SEAL_SUN | IV_SEAL_SKY) == IV_SEAL_SUN | IV_SEAL_SKY);
        assert_eq!(closed.ambient_floor[3], FILL_CLOSED);
        let hall = RoomSpec { glass_roof: 0.25, ..room(0.0) }.marked(None, true).unwrap();
        // the sky's share is filtered, the sun is not: it comes by its shadows
        assert_eq!([hall.portal_rect[0], hall.portal_rect[1]], [0.75, 0.0]);
        assert_eq!(hall.flags() & IV_SEAL_SUN, 0);
        assert!(hall.portal_rect[2] as u32 & IV_PORTAL_FRONT != 0);
    }

    #[test]
    fn a_rooms_boxes_share_one_reflection_box() {
        let v = volumes(&[room(0.0), room(6.0)]);
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].probe_box_min, v[0].probe_box_max), (v[1].probe_box_min, v[1].probe_box_max));
        assert_eq!(rooms_of(&v).len(), 1);
    }

    #[test]
    fn a_lamp_in_a_room_shines_in_lux_and_one_outside_is_not_touched() {
        let at = |pos| GpuShopLight { pos, colour: [1.0, 0.425, 0.089], candela: 100.0, security: 1.0, ..bytemuck::Zeroable::zeroed() };
        let room = room(0.0).marked(None, true).unwrap();
        let mut lamps = [at([3.0, 3.1, 4.0]), at([30.0, 2.0, 4.0])];
        let outside = lamps[1];
        relight(&mut lamps, &[room]);
        assert_eq!((lamps[0].security, lamps[0].candela), (2.0, 100.0));
        let c = lamps[0].colour;
        assert!((c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722 - 1.0).abs() < 1e-5);
        assert_eq!(bytemuck::bytes_of(&lamps[1]), bytemuck::bytes_of(&outside));
        assert_eq!(bytemuck::bytes_of(&lamp(lamps[0])), bytemuck::bytes_of(&lamps[0]));
    }

    #[test]
    fn past_the_tables_size_the_near_rooms_stay_and_do_not_swap_on_a_step() {
        let groups: Vec<_> = (0..40).map(|i| vec![room(10.0 * f64::from(i)).marked(None, true).unwrap()]).collect();
        let at = |x: f32| [x, 1.5, 4.0];
        let first = nearest(&groups, at(0.0), &[]);
        assert_eq!(first.len(), MAX_INTERIOR_VOLUMES);
        assert_eq!(first[0], groups[0][0]);
        // half way between keeping the 32nd and taking the 33rd: what is held stays
        let held = nearest(&groups, at(1.0), &first);
        let back = nearest(&groups, at(0.0), &held);
        assert_eq!(held, first);
        assert_eq!(back, held);
        assert!(nearest(&groups, at(395.0), &first).contains(&groups[39][0]));
        assert_eq!(nearest(&groups[..3], at(0.0), &[]).len(), 3);
    }

    #[test]
    fn an_open_house_gets_a_room_a_storey_and_its_entry_stays_outdoors() {
        let f = Footprint {
            origin: [0.0, 0.0],
            u: [1.0, 0.0],
            n: [0.0, 1.0],
            rooms: vec![],
            sill: 0.0,
            ring: vec![[0.0, 0.0], [8.0, 0.0], [8.0, -12.0], [0.0, -12.0]],
            recess: Some([1.0, 2.5, -3.0]),
            storeys: vec![[0.0, 2.7], [3.0, 5.7]],
            floors: vec![vec![], vec![[4.0, 0.0], [4.0, 0.8], [6.0, 0.8], [6.0, 0.0]]],
            panes: vec![([5.0, 4.0, 0.0], [1.0, 0.7]), ([4.0, 1.5, -12.0], [1.0, 0.7])],
        };
        let v = footprint(&f);
        // three boxes a storey, and the upper storey's bay
        assert_eq!(v.len(), 7);
        assert!(v.iter().any(|v| v.contains([5.0, 4.0, 0.5])) && !v.iter().any(|v| v.contains([5.0, 1.0, 0.5])));
        assert_eq!(rooms_of(&v).len(), 1);
        let inside = |p| v.iter().any(|v| v.contains(p));
        assert!(!inside([1.8, 1.0, -1.0]), "the steps");
        assert!(inside([5.0, 1.0, -1.0]) && inside([1.8, 1.0, -5.0]));
        // the upper storey opens to the front, the lower to the back
        assert_eq!(v[0].portal_rect[2] as u32 & SIDE_BITS_ALL, IV_PORTAL_BACK);
        assert_eq!(v[3].portal_rect[2] as u32 & SIDE_BITS_ALL, IV_PORTAL_FRONT);
        assert_eq!(v[6].portal_rect[2] as u32 & SIDE_BITS_ALL, IV_PORTAL_FRONT);
    }

    #[test]
    fn the_shader_is_the_old_text_without_the_switch() {
        let body = crate::wgsl!("draw.wgsl").to_string();
        assert_eq!(draw(body.clone(), false), body);
        let on = draw(body.clone(), true);
        assert!(on.contains("iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)") && on.contains("if (ivf_room()) { // (`--interior-light`)"));
    }

    #[test]
    fn the_shader_with_the_base_on_is_valid() {
        use crate::look::{AAA_ALL, ShaderFeatures, city_shader_source, with_shader_features};
        // the rooms' finish as in play: its test for a room's side is what clears a pane
        crate::indoor_finish::FORCED.with(|s| s.set(Some(true)));
        for house in [false, true] {
            let f = ShaderFeatures { interior_volumes: true, station: true, escalators: true, station_patina: true, house, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL };
            // the two edits the game makes, each on its own text
            let src = landmarks(draw(with_shader_features(f, city_shader_source), true), true);
            assert!(src.contains("iv_baked_irr = vec3<f32>(0.0); // (`--interior-light`)"), "the station's bake");
            assert!(!src.contains(OUTDOOR_BOUNCE), "the outdoor bounce stays out of rooms");
            assert!(src.contains("fn ivf_look(") && src.contains("let pane_n"), "a pane from a room is clear");
            // as far as a bay's glass stands out: the last step, and ivf_look's own reveal past it
            assert!(src.contains("in.world + pane_in * 0.9") && src.contains("const IVF_REVEAL_M: f32 = 0.35;"));
            assert!(src.contains("if (true) { return; } // (`--interior-light`)"), "the Ferry hall's authored glow is off");
            use wgpu::naga;
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
        crate::indoor_finish::FORCED.with(|s| s.set(None));
    }

    /// The lawn's blades and the other shaders cut from the city's text leave out the rooms'
    /// finish, and with the base on each of them must still build.
    #[test]
    fn every_shader_cut_from_the_citys_text_is_valid_with_the_base_on() {
        use crate::look::{self, AAA_ALL, ShaderFeatures, with_shader_features};
        use wgpu::naga;
        crate::indoor_finish::FORCED.with(|s| s.set(Some(true)));
        FORCED.set(true);
        let f = ShaderFeatures { interior_volumes: true, house: true, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL };
        let sources = with_shader_features(f, || {
            let mut v: Vec<(String, String)> = (look::CITY_GENERAL..=look::CITY_GLASS).map(|c| (format!("city class {c}"), look::city_shader_source_class(c))).collect();
            v.push(("lawn blades".into(), crate::lawn_blades::draw_wgsl()));
            v
        });
        crate::indoor_finish::FORCED.with(|s| s.set(None));
        FORCED.set(false);
        assert!(sources.last().unwrap().1.contains("bool { return false; }"), "the blades have no rooms' finish");
        for (name, src) in sources {
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
        }
    }

    /// 21 Beaver Street's room (eo-app house.rs `interior_volume`; its footprint from sf-city, its
    /// floor from the walk-in clip's eye): on the walk up to the open door the doorway rule acts
    /// from 3 m before the leaf, and inside the room is the eye's own.
    #[test]
    fn the_doorway_rule_reaches_beaver_streets_porch() {
        let room = RoomSpec {
            origin: [-1296.1002, 1449.7034],
            across: [0.996639, -0.081916],
            back: [0.103912, 0.994586],
            size: [7.0316, 12.8097],
            floor: 49.62,
            top: 59.6,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK,
            doorway: [0.0, 7.0316],
            reach: 3.5,
            ..RoomSpec::default()
        }
        .marked(None, true)
        .unwrap();
        // the clip's eyes 3 m and 0.75 m before the leaf, looking where it looks
        for (eye, at, least) in [
            ([-1290.40f32, 51.14, 1445.75], [-1290.02f32, 50.94, 1449.33], 0.7),
            ([-1290.16, 51.28, 1448.06], [-1289.82, 51.08, 1452.12], 0.99),
        ] {
            let to: [f32; 3] = std::array::from_fn(|i| at[i] - eye[i]);
            let len = to.iter().map(|v| v * v).sum::<f32>().sqrt();
            let weight = room.doorway_weight(eye, to.map(|v| v / len));
            assert!(weight > least && room.meter_share(eye) == 0.0, "{eye:?} {weight}");
        }
        let inside = [-1290.80, 51.28, 1451.04];
        assert_eq!((room.meter_share(inside), room.doorway_weight(inside, [0.0, 0.0, 1.0])), (1.0, 0.0));
    }

    #[test]
    fn a_houses_lights_follow_the_hour_and_the_days_light_from_one_seed() {
        for kind in ["living", "bedroom", "hall", "kitchen"] {
            for windowed in [false, true] {
                let at = |h| lit_share(kind, windowed, h);
                assert!(at(20.0) > at(13.0) && at(20.0) > at(3.0) && at(3.0) <= 0.05);
            }
        }
        assert!(lit_share("hall", false, 13.0) > 5.0 * lit_share("living", true, 13.0));
        assert_eq!((lit_share("porch", false, 12.0), lit_share("porch", false, 22.0)), (0.0, 0.7));
        let many = (0..4000).filter(|&b| chance(b, 3) < 0.8).count();
        assert!((3100..3300).contains(&many) && chance(7, 3) == chance(7, 3), "{many}");
    }

    #[test]
    fn a_ceiling_fitting_becomes_a_lamp_under_it_when_its_switch_is_on() {
        use crate::enterable::{BasisBox, CeilingFixture, PlanRoom};
        let basis = eo_kit::frame::Basis { origin: [0.0; 2], u: [1.0, 0.0], n: [0.0, 1.0] };
        let inner = Interior {
            walls: vec![BasisBox { basis, s0: 0.0, s1: 4.0, y0: 0.0, y1: 2.7, w0: -0.1, w1: 0.0 }],
            rooms: vec![PlanRoom {
                storey: 0,
                id: "living".into(),
                kind: "living".into(),
                rect: [0.0, 4.0, -5.0, 0.0],
                floor_y: 0.0,
                ceiling_y: 2.7,
                floor_mat: Default::default(),
                wall_rgb: 0,
                ceiling_rgb: 0,
                trim_rgb: 0,
                trim_height_m: 0.0,
            }],
            fixtures: vec![CeilingFixture { pos: [2.0, 2.7, -2.5], radius: 0.22, kind: 0 }],
            ..Interior::default()
        };
        // over the city most living rooms are lit in the evening and few at three in the night
        let on = |h| (0..1000).filter(|&b| !house_lamps(b, &inner, h).is_empty()).count();
        assert!((750..850).contains(&on(20.0)) && on(3.0) < 80, "{} {}", on(20.0), on(3.0));
        let l = (0..50).flat_map(|b| house_lamps(b, &inner, 20.0)).next().expect("a lit room");
        assert_eq!((l.pos, l.security), ([2.0, 2.58, -2.5], 2.0));
        let lumens = f64::from(l.candela) * std::f64::consts::TAU;
        assert!((799.0..1601.0).contains(&lumens), "{lumens}");
    }

    /// Every `room_base::part` in this crate has its row, with what it needs.
    #[test]
    fn every_member_of_the_base_declares_its_needs() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![src.clone()];
        let mut found: BTreeMap<String, usize> = BTreeMap::new();
        while let Some(p) = files.pop() {
            if p.is_dir() {
                files.extend(std::fs::read_dir(p).unwrap().map(|e| e.unwrap().path()));
            } else if p.extension().is_some_and(|e| e == "rs") && !p.ends_with("room_base.rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                let n = text.matches("room_base::part(").count();
                if n > 0 {
                    let name = p.file_name().unwrap().to_string_lossy().into_owned();
                    for m in MEMBERS.iter().filter(|m| m.0 == name) {
                        assert!(!m.2.is_empty() && text.contains(&format!("\"--{}\"", m.1)), "{name}: {}", m.1);
                    }
                    found.insert(name, n);
                }
            }
        }
        let mut declared: BTreeMap<String, usize> = BTreeMap::new();
        MEMBERS.iter().for_each(|m| *declared.entry(m.0.into()).or_default() += 1);
        assert_eq!(found, declared, "a member of the base with its needs not declared in MEMBERS");
    }

    #[test]
    fn naming_the_base_brings_its_needs_and_says_what_it_cannot() {
        assert_eq!(completion(&args(&["--play"])), (vec![], vec![]));
        assert_eq!(completion(&args(&["--interior-light", "--no-interior-light"])), (vec![], vec![]));
        let (words, refused) = completion(&args(&["--bench", "--interior-light"]));
        assert!(["--bounce-by-ray", "--rt-gi", "--lumen", "--interior-volumes", "--one-lawn"].iter().all(|w| words.contains(&w.to_string())), "{words:?}");
        assert!(refused.is_empty());
        // the completed line asks for nothing more
        let mut line = args(&["--bench", "--interior-light"]);
        line.extend(words);
        assert_eq!(completion(&line), (vec![], vec![]));
        let (words, refused) = completion(&args(&["--interior-light", "--no-bounce-by-ray", "--quality", "medium"]));
        assert!(!words.contains(&"--bounce-by-ray".to_string()) && words.contains(&"--rt-gi".to_string()));
        assert!(refused[0].contains("room-sun-patch") && refused[1].contains("room-exposure"), "{refused:?}");
        // a member refused by name needs nothing
        let (words, _) = completion(&args(&["--interior-light", "--no-room-contact-shade"]));
        assert!(!words.contains(&"--rt-contact".to_string()));
        assert!(no_rays().contains("room-sun-patch") && !no_rays().contains("room-air"));
    }

    /// Every draw of the city that writes a face's depth or picks it for a pixel before the
    /// colour: with the base on, a solid pane is left out of each.
    #[test]
    fn a_pane_writes_no_depth_before_its_colour() {
        use crate::look::{self, AAA_ALL, ShaderFeatures, with_shader_features};
        use wgpu::naga;
        const PANE: &str = "materials[in.material].emissive.w < 0.0 || (materials[in.material].flags & 12u) == 8u;";
        assert_eq!((crate::authored::F_GLASS, crate::authored::F_BLEND), (8, 4));
        let f = ShaderFeatures { interior_volumes: true, house: true, aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL };
        for base in [false, true] {
            FORCED.set(base);
            let glass = with_shader_features(f, || look::city_shader_source_class(look::CITY_GLASS));
            let draws = [
                ("the depth draw", crate::city_solid::source(glass.clone(), false), 1),
                ("the bins' faces", crate::city_bins::faces_source(glass.clone(), false), 2),
            ];
            FORCED.set(false);
            for (what, src, holes) in draws {
                assert_eq!(src.matches(PANE).count(), if base { holes } else { 0 }, "{what}");
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(&src)));
            }
        }
    }

    /// Among more rooms than the table holds, the one the camera stands in is always chosen: a
    /// garage deck, the gas shop, the Ferry hall, a station level, the market and a kiosk, each
    /// at its known camera, listed last behind forty others.
    #[test]
    fn the_cameras_own_room_is_in_the_table() {
        let cameras: [(&str, [f32; 3], [f64; 2], f64); 6] = [
            ("garage deck", [1257.99, 12.83, -593.30], [40.0, 60.0], 3.0),
            ("gas shop", [-5056.21, 68.21, 1424.58], [10.0, 7.0], 3.2),
            ("ferry hall", [2278.29, 3.73, -1944.90], [31.0, 50.0], 5.0),
            ("station", [1900.0, -6.0, -1700.0], [20.0, 120.0], 4.5),
            ("supermarket", [-200.0, 9.0, 300.0], [30.0, 40.0], 4.0),
            ("kiosk", [700.0, 2.5, -900.0], [2.5, 2.5], 2.6),
        ];
        let at = |eye: [f32; 3], [w, d]: [f64; 2], h: f64| {
            let origin = [f64::from(eye[0]) - w / 2.0, f64::from(eye[2]) - d / 2.0];
            let floor = f64::from(eye[1]) - 1.65;
            RoomSpec { origin, size: [w, d], floor, top: floor + h, ..room(0.0) }.marked(None, true).unwrap()
        };
        let others: Vec<Vec<InteriorVolume>> = (0..40).map(|i| vec![at([f32::from(i as u8) * 30.0, 3.0, 5000.0], [6.0, 8.0], 3.0)]).collect();
        for (what, eye, size, height) in cameras {
            let mut rooms = others.clone();
            rooms.push(vec![at(eye, size, height)]);
            let table = nearest(&rooms, eye, &[]);
            assert!(table.len() == MAX_INTERIOR_VOLUMES && table.iter().any(|v| v.contains(eye)), "{what}");
        }
    }

    /// Every moving room keeps out more than half of the sky, which is what the rooms' rules ask.
    #[test]
    fn a_boats_cabin_and_a_lifts_car_are_rooms_to_the_rules() {
        let at = [10.0, 0.0, 20.0];
        let boats = ["fishingBoat-a", "motorYacht-b", "sailYacht-a"].map(|b| boat_room(b, at, 0.7).unwrap());
        for v in boats {
            // no sky but by the rays: no glass share
            assert!(v.flags() & IV_SEAL_SKY != 0 && v.portal_rect[2] as u32 & IV_PORTAL_TRANSLUCENT_ROOF == 0);
        }
        assert!(lift_room(at, 0.3, 0.0).unwrap().flags() & IV_SEAL_SKY != 0);
    }

    /// From the middle of each cabin, in the hull the rays trace: most ways end on a wall, the
    /// ways out lead through a pane or the open door, and there is a way out by the panes. A sail
    /// boat's cabin lies under the deck: nearly every way from its middle is wall, and only some
    /// of its panes are seen from there.
    #[test]
    fn a_boats_cabin_is_walled_but_for_its_windows() {
        let root = eo_kit::repo_root().expect("repo root");
        for (body, stopped, aimed) in [("fishingBoat-a", 0.80..0.92, 0.9), ("motorYacht-b", 0.80..0.92, 0.25), ("sailYacht-a", 0.95..1.0, 0.03)] {
            let bytes = std::fs::read(root.join(format!("public/assets/boats/{body}-walkable.glb"))).unwrap();
            let model = eo_assets::glb::cook_glb(&bytes).unwrap();
            let (mut walls, mut panes) = (vec![], vec![]);
            for part in &model.parts {
                let glass = model.materials[part.material as usize].name == "Marine glazing";
                let first = part.first_index as usize;
                for t in model.indices[first..first + part.index_count as usize].chunks_exact(3) {
                    let tri = [0, 1, 2].map(|k| model.positions[t[k] as usize].map(f64::from));
                    if glass { panes.push(tri) } else { walls.push(tri) }
                }
            }
            let [x, y, z] = cabin(body).unwrap();
            let middle = [(x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0, (z[0] + z[1]) / 2.0];
            let n = 500;
            let ways = (0..n).map(|i| {
                let h = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(n);
                let (r, a) = ((1.0 - h * h).sqrt(), f64::from(i) * 2.399_963_229_728_653);
                [r * a.cos(), h, r * a.sin()]
            });
            let (mut met, mut stray, mut by_pane) = (0, 0, 0);
            for d in ways {
                if nearest_hit(&walls, middle, d).is_some() {
                    met += 1;
                } else if nearest_hit(&panes, middle, d).is_some() {
                    by_pane += 1;
                } else {
                    stray += 1;
                }
            }
            let share = f64::from(met) / f64::from(n);
            assert!(stopped.contains(&share), "{body}: {share} of the ways end on a wall");
            // what is neither wall nor pane is the doorway: a small part
            assert!(f64::from(stray) / f64::from(n) < 0.06, "{body}: {stray} stray ways");
            let out = panes
                .iter()
                .filter(|t| {
                    let c: [f64; 3] = std::array::from_fn(|i| (t[0][i] + t[1][i] + t[2][i]) / 3.0);
                    let d: [f64; 3] = std::array::from_fn(|i| c[i] - middle[i]);
                    let len = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                    nearest_hit(&walls, middle, d.map(|v| v / len)).is_none()
                })
                .count();
            assert!(out as f64 >= aimed * panes.len() as f64 && (body.starts_with("sail") || by_pane > 25), "{body}: {out} of {} panes seen out, {by_pane} ways", panes.len());
        }
    }

    /// The nearest of `tris` along the unit way `d` from `o` (m).
    fn nearest_hit(tris: &[[[f64; 3]; 3]], o: [f64; 3], d: [f64; 3]) -> Option<f64> {
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        tris.iter()
            .filter_map(|t| {
                let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
                let p = cross(d, e2);
                let det = dot(e1, p);
                if det.abs() < 1e-12 {
                    return None;
                }
                let s = sub(o, t[0]);
                let u = dot(s, p) / det;
                let q = cross(s, e1);
                let v = dot(d, q) / det;
                let at = dot(e2, q) / det;
                (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && at > 0.02).then_some(at)
            })
            .min_by(f64::total_cmp)
    }

    #[test]
    fn a_cabin_and_a_rail_car_have_their_lamps_inside_their_rooms() {
        let at = [10.0, -0.5, 20.0];
        for body in ["fishingBoat-a", "motorYacht-b", "sailYacht-a"] {
            let room = boat_room(body, at, 0.7).unwrap();
            let lamps = boat_lamps(body, at, 0.7, 20.0);
            assert!(!lamps.is_empty() && lamps.iter().all(|l| room.contains(l.pos) && l.security > 1.5 && l.range <= 4.0), "{body}");
            assert!(boat_lamps(body, at, 0.7, 13.0).is_empty());
        }
        // a car climbing 6 % toward +x
        let world = |[x, y, z]: [f64; 3]| [100.0 + z, 5.0 + y + 0.06 * z, -40.0 - x];
        let rooms = rail_car_rooms(world);
        assert_eq!(rooms.len(), 3);
        for l in rail_car_lamps(world) {
            assert!(rooms.iter().any(|v| v.contains(l.pos)), "{:?}", l.pos);
        }
        // a rider's eye anywhere along the aisle is in the car
        for z in [-9.0, -5.3, 0.0, 3.0, 9.0] {
            let eye = world([0.0, 2.5, z]).map(|v| v as f32);
            assert!(rooms.iter().any(|v| v.contains(eye)), "{z}");
        }
    }

    /// A wall point of a box that rocks, heaves and yaws: its cell in the box's own frame is one
    /// cell through it all, and in the world's it is many.
    #[test]
    fn a_rocking_boxs_light_stays_with_its_wall() {
        let cell = |p: [f64; 3]| p.map(|v| (v / 0.25).floor() as i64);
        let wall = [1.1, 0.62, 0.37];
        let (mut own, mut world) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for k in 0..120 {
            let t = f64::from(k) / 30.0;
            let (roll, yaw, heave) = (0.08 * (2.1 * t).sin(), 0.03 * (0.9 * t).sin(), 0.12 * (1.7 * t).sin());
            let (sr, cr, sy, cy) = (roll.sin(), roll.cos(), yaw.sin(), yaw.cos());
            // roll about z, then yaw about y, then the berth and the heave
            let turn = |[x, y, z]: [f64; 3]| [cr * x - sr * y, sr * x + cr * y, z];
            let head = |[x, y, z]: [f64; 3]| [cy * x + sy * z, y, -sy * x + cy * z];
            let [x, y, z] = head(turn(wall));
            let at = [x - 97.5, y + heave, z - 3512.7];
            let [x, y, z] = [at[0] + 97.5, at[1] - heave, at[2] + 3512.7];
            let [x, y, z] = [cy * x - sy * z, y, sy * x + cy * z];
            let back = [cr * x + sr * y, -sr * x + cr * y, z];
            own.insert(cell(back));
            world.insert(cell(at));
        }
        assert!(own.len() == 1 && world.len() > 1, "own {} world {}", own.len(), world.len());
    }

    #[test]
    fn play_and_bench_have_the_base_unless_the_line_says_otherwise() {
        let d = |a: &[&str], play| by_default(&args(a), play);
        assert!(d(&["--play"], true) && d(&["--bench"], false) && d(&["--play", "--quality", "hyper"], true));
        assert!(!d(&["--shots", "x.json"], false) && !d(&["--play", "--no-interior-light"], true) && !d(&["--play", "--interior-light"], true));
        for no in [&["--quality", "medium"][..], &["--quality", "low"], &["--no-measured-defaults"], &["--connect", "h"]] {
            assert!(!by_default(&args(&[&["--bench"], no].concat()), false), "{no:?}");
        }
    }

    #[test]
    fn a_ceiling_lamp_stands_off_its_walls() {
        let wide = [0.0, 4.0, -5.0, 0.0];
        assert_eq!(off_walls([2.0, -2.5], wide, 800.0), ([2.0, -2.5], 800.0));
        assert_eq!(off_walls([3.7, -0.1], wide, 800.0), ([3.2, -0.8], 800.0));
        // a kitchen 1.12 m deep: the middle, 0.56 m from two walls
        let (p, lm) = off_walls([1.5, 0.56], [0.0, 3.0, 0.0, 1.12], 1600.0);
        assert!(p == [1.5, 0.56] && (lm - 1600.0 * 0.49).abs() < 1.0, "{p:?} {lm}");
    }

    #[test]
    fn a_ray_out_of_a_closed_room_finds_no_sky() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::naga;
        let closed = RoomSpec { open: 0, closed: true, ..room(0.0) }.marked(None, true).unwrap();
        assert!(closed.flags() & IV_ROOM_CLOSED != 0);
        assert_eq!(room(0.0).marked(None, true).unwrap().flags() & IV_ROOM_CLOSED, 0);
        for light_field in [false, true] {
            let features = ShaderFeatures {
                rt_gi: true, rt_refine: true, surface_lighting: true, interior_pbr: true, interior_volumes: true,
                radiance_cache: true, light_field, ..ShaderFeatures::NONE
            };
            with_shader_features(features, || {
                let mut source = crate::rt_gi::shader_source();
                let was = source.clone();
                rays(&mut source, false);
                assert_eq!(source, was);
                rays(&mut source, true);
                assert!(source.contains("rb_from = o;") && source.contains(") * rb_sky();"));
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            });
        }
    }

    #[test]
    fn a_crossing_under_a_ceiling_has_no_sky_overhead() {
        let hall = RoomSpec { top: 19.4, glass_roof: 0.4, open: IV_PORTAL_FRONT | IV_PORTAL_BACK, ..room(0.0) };
        let [low, high] = under_ceiling(hall, 4.92, 5.2).map(|s| s.marked(None, true).unwrap());
        // no sky but through the doors below the soffit, the glass's share above it
        assert!(low.flags() & IV_SEAL_SKY != 0);
        assert_eq!(low.portal_rect[2] as u32 & IV_PORTAL_TRANSLUCENT_ROOF, 0);
        assert!(high.portal_rect[2] as u32 & IV_PORTAL_TRANSLUCENT_ROOF != 0);
        assert!(low.contains([3.0, 4.92, 4.0]) && low.contains([3.0, 4.35, 4.0]) && !low.contains([3.0, 10.0, 4.0]));
        assert!(high.contains([3.0, 10.2, 4.0]) && !high.contains([3.0, 4.35, 4.0]));
    }

    /// The crossing's globe at 4.35 m over its floor, by the shader's own distance rule.
    #[test]
    fn a_globe_over_a_floor_lights_it_by_the_inverse_square() {
        let was = interior_practical([0.0, 4.35, 0.0], [0.0, -1.0, 0.0], lamp_colour(2700.0), 1.0, 20.0, 0.35, crate::shop_lights::INTERIOR_TUBE_Z_KIND, false);
        let l = lamp(fitting(was, GLOBE_LM));
        let d = f64::from(4.35_f32 - 0.02);
        let rule = "max(distance_squared, 0.04) + 0.45 * clamp(size, 0.25, 1.2) + 0.22";
        assert!(include_str!("look_common.wgsl").contains(rule));
        let d2 = (d * d).max(0.04) + 0.45 * f64::from(l.area).clamp(0.25, 1.2) + 0.22;
        let window = (1.0 - (d / f64::from(l.range)).powi(4)).powi(2);
        let (lux, law) = (f64::from(l.candela) * window / d2, f64::from(l.candela) / (d * d));
        assert!((lux / law - 1.0).abs() < 0.1, "{lux} lux for {law}");
        assert!(lux > 15.0 && l.security > 1.5, "{lux} lux, in lux");
    }

    /// A metal shade's lamp: nothing goes up or level behind it, three quarters of the bulb's
    /// lumens leave below, so the table takes over twice what a bare bulb gave it.
    #[test]
    fn a_shaded_pendant_throws_its_light_down() {
        let shade = fitting(interior_practical([0.0; 3], [0.0, -1.0, 0.0], [1.0; 3], 0.0, 8.0, 0.08, crate::shop_lights::INTERIOR_SHADE_KIND, true), 800.0 * SHADE_OUT);
        let bare = 800.0 / (4.0 * std::f64::consts::PI);
        let ratio = f64::from(shade.candela) / bare;
        assert!((2.0..2.4).contains(&ratio), "{ratio}");
        assert!((f64::from(shade.candela) * solid_angle(&shade) - 600.0).abs() < 1.0);
        assert!(crate::wgsl!("sky_lights.wgsl").contains("l.cos_outer = -0.01;"));
    }

    #[test]
    fn a_fitting_gives_its_lumens_over_its_cone() {
        let l = |kind| interior_practical([0.0; 3], [0.0, -1.0, 0.0], [1.0; 3], 1.0, 8.0, 1.5, kind, false);
        // the integral of the shader's smooth step: 5.8 sr for a row, 10.9 for an upright tube
        for (kind, sr) in [(crate::shop_lights::INTERIOR_TUBE_Z_KIND, 5.81), (INTERIOR_TUBE_Y_KIND, 10.93)] {
            let c = fitting(l(kind), 1000.0).candela;
            assert!((f64::from(c) - 1000.0 / sr).abs() < 0.5, "{kind}: {c}");
        }
        // an opal globe is some hundreds of candela, not thousands
        assert!(fitting(l(crate::shop_lights::INTERIOR_TUBE_Z_KIND), GLOBE_LM).candela < 600.0);
    }

    /// From the room's middle through a window's middle the sampler's rectangle is met, and
    /// through the wall beside it it is not.
    fn declared_where_cut(v: &InteriorVolume, side: usize, window: &[[f64; 3]]) {
        let [w, d] = [v.origin_extent[2], v.origin_extent[3]];
        let [floor, top, ..] = v.y_bounds_flags;
        let to = |p: [f64; 3]| {
            let [x, z] = v.world_to_local([p[0] as f32, p[2] as f32]);
            [x, p[1] as f32, z]
        };
        let pts: Vec<_> = window.iter().map(|&p| to(p)).collect();
        let mid: [f32; 3] = std::array::from_fn(|i| pts.iter().map(|p| p[i]).sum::<f32>() / pts.len() as f32);
        let centre = [w / 2.0, (floor + top) / 2.0, d / 2.0];
        // where the ray from the centre through `q` leaves the box by this side
        let [axis, along] = if side < 2 { [2, 0] } else { [0, 2] };
        let face = [0.0, d, 0.0, w][side];
        let on = |q: [f32; 3]| {
            let t = (face - centre[axis]) / (q[axis] - centre[axis]);
            std::array::from_fn::<f32, 3, _>(|i| centre[i] + (q[i] - centre[i]) * t)
        };
        let [a, b, lo, hi] = sample_rect(v, side);
        let hit = |p: [f32; 3]| (a - 0.01..=b + 0.01).contains(&p[along]) && (lo - 0.01..=hi + 0.01).contains(&p[1]);
        // (the window's middle set onto the wall's face, as a pane set back in its reveal stands)
        let mut q = mid;
        q[axis] = face;
        assert!(hit(on(q)), "side {side}: {:?} outside {:?}", on(q), [a, b, lo, hi]);
        let mut beside = q;
        beside[along] = if b + 0.3 < v.origin_extent[if side < 2 { 2 } else { 3 }] { b + 0.3 } else { a - 0.3 };
        assert!(!hit(on(beside)), "side {side}: the wall beside is declared {:?}", [a, b]);
    }

    fn pane(x: [f64; 2], y: [f64; 2], z: [f64; 2]) -> Vec<[f64; 3]> {
        vec![[x[0], y[0], z[0]], [x[1], y[0], z[1]], [x[0], y[1], z[0]], [x[1], y[1], z[1]]]
    }

    #[test]
    fn every_interiors_windows_are_declared_where_the_walls_are_cut() {
        // a house, the stucco home's and Beaver Street's way: points of the panes themselves
        let house = [pane([1.0, 2.6], [0.8, 2.2], [0.05, 0.05]), pane([3.0, 4.0], [0.9, 2.1], [7.9, 7.9]), pane([5.9, 5.9], [1.0, 2.0], [2.0, 3.0])];
        let v = room(0.0).with_openings(&house).marked(None, true).unwrap();
        assert_eq!(v.portal_rect[2] as u32 & SIDE_BITS_ALL, IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_RIGHT);
        for (side, w) in [(0, &house[0]), (1, &house[1]), (3, &house[2])] {
            declared_where_cut(&v, side, w);
        }
        // a window in another storey, or out in the yard, is not this room's
        let other = [pane([1.0, 2.0], [3.5, 4.5], [0.0, 0.0]), pane([1.0, 2.0], [1.0, 2.0], [-3.0, -3.0])];
        assert_eq!(RoomSpec { open: 0, ..room(0.0) }.with_openings(&other).open, 0);
        // an open house with no plan
        let f = Footprint {
            origin: [0.0, 0.0],
            u: [1.0, 0.0],
            n: [0.0, 1.0],
            ring: vec![[0.0, 0.0], [8.0, 0.0], [8.0, -12.0], [0.0, -12.0]],
            storeys: vec![[0.0, 2.7]],
            panes: vec![([5.0, 1.4, 0.0], [0.6, 0.7]), ([8.0, 1.4, -6.0], [0.5, 0.5])],
            ..Footprint::default()
        };
        let v = footprint(&f)[0];
        declared_where_cut(&v, 0, &pane([4.4, 5.6], [0.7, 2.1], [0.0, 0.0]));
        declared_where_cut(&v, 3, &pane([8.0, 8.0], [0.9, 1.9], [-6.5, -5.5]));
        // a lift car's door, open
        let car = lift_room([0.0, 10.0, 0.0], 0.0, 1.0).unwrap();
        let front = eo_landmarks::access::CAR_DEPTH_M * 0.5;
        declared_where_cut(&car, 0, &pane([-0.5, 0.5], [10.1, 12.0], [front, front]));
        // the Ferry Building's end fanlight
        let [z0, z1, y0, y1] = eo_landmarks::ferry_interior::end_fanlight();
        let hall = RoomSpec { size: [30.0, 22.8], top: 19.4, glass_roof: 0.26, ..room(0.0) };
        let fan = pane([0.0, 0.0], [y0, y1], [z0, z1]);
        declared_where_cut(&hall.with_openings(&[fan.clone()]).marked(None, true).unwrap(), 2, &fan);
    }

    /// The shader reads the same numbers as `sample_rect`.
    #[test]
    fn the_sun_patchs_kernel_reads_the_bases_spans() {
        let text = include_str!("room_sun_patch.rs");
        for part in ["& 64u", "v.haze_params[k]", "v.probe_box_max.w", "n >> 12u", "n & 4095u", "/ 4095."] {
            assert!(text.contains(part), "{part}");
        }
        assert_eq!(IV_ROOM_BASE, 64);
    }

    /// The five points of the violet patch's edge on the stucco living room's floor (view
    /// 07_living_room_window, cast to the floor): the stand-in's band gave them over half the
    /// open sky; a room of the base gives none.
    #[test]
    fn the_stucco_living_rooms_floor_takes_no_outdoor_sky() {
        let floor = 42.922;
        let (u, n) = ([-0.076_696_5, -0.997_054_5], [0.997_054_5, -0.076_696_5]);
        // house_light.rs's box of that storey: from s 2.165, its front 0.23 m in from the plan's
        let at = |s: f64, w: f64| [-6660.6 + u[0] * s + n[0] * w, 4000.5 + u[1] * s + n[1] * w];
        let spec = RoomSpec {
            origin: at(2.165, -0.23),
            across: u,
            back: [-n[0], -n[1]],
            size: [5.055, 13.84],
            floor,
            top: floor + 2.77,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK,
            doorway: [0.635, 4.335],
            reach: 2.55,
            ..RoomSpec::default()
        };
        let (was, now) = (spec.marked(None, false).unwrap(), spec.marked(None, true).unwrap());
        let edge = [[-6662.112, 3993.958], [-6661.919, 3994.402], [-6661.931, 3995.385], [-6661.499, 3995.423]];
        for [x, z] in edge {
            let p = [x as f32, floor as f32 + 0.001, z as f32];
            assert!(was.weight_for(p, true) < 0.6, "{x} {z}: {}", was.weight_for(p, true));
            assert!(now.weight_for(p, true) > 0.99 && now.weight_for(p, false) > 0.99, "{x} {z}: {}", now.weight_for(p, true));
        }
        // the fifth stands 1 cm before the box's face, inside the wall's own thickness
        assert!(now.weight_for([-6661.249, floor as f32 + 0.001, 3995.216], true) > 0.05);
    }

    /// Every floor point of every room of a plan with no fixed place lies wholly in a volume, the
    /// room over the entry recess and the bay with them (the Doelger home's `living_wing_1`).
    #[test]
    fn every_floor_point_of_an_open_houses_rooms_is_in_a_room() {
        let rooms = vec![(1, [0.29, 5.77, -4.48, -0.28]), (1, [5.77, 7.54, -2.15, -0.28]), (1, [0.98, 4.85, -0.28, 0.64]), (0, [5.89, 7.54, -2.15, -0.28])];
        let f = Footprint {
            origin: [0.0, 0.0],
            u: [1.0, 0.0],
            n: [0.0, 1.0],
            ring: vec![[0.0, 0.0], [7.8, 0.0], [7.8, -14.0], [0.0, -14.0]],
            recess: Some([5.89, 7.54, -5.75]),
            storeys: vec![[39.8, 42.4], [42.55, 45.5]],
            rooms: rooms.clone(),
            sill: 42.55,
            panes: vec![([3.0, 44.0, 0.6], [1.5, 0.7])],
            ..Footprint::default()
        };
        FORCED.set(true);
        let v = footprint(&f);
        FORCED.set(false);
        for &(k, [s0, s1, w0, w1]) in &rooms {
            for i in 0..=10 {
                for j in 0..=10 {
                    let (s, w) = (s0 + 0.06 + (s1 - s0 - 0.12) * f64::from(i) / 10.0, w0 + 0.06 + (w1 - w0 - 0.12) * f64::from(j) / 10.0);
                    let p = [s as f32, (f.storeys[k][0] + 0.01) as f32, w as f32];
                    let most = v.iter().map(|v| v.weight_for(p, true)).fold(0.0, f32::max);
                    // under the door's sill the recess is the open entry
                    assert_eq!(most > 0.99, k == 1, "storey {k} at {s:.2} {w:.2}: {most}");
                }
            }
        }
    }

    #[test]
    fn a_lamp_reaches_as_far_as_it_lights() {
        let l = |candela| GpuShopLight { colour: [1.0; 3], candela, range: 6.0, security: 2.0, ..bytemuck::Zeroable::zeroed() };
        assert_eq!(lamp(l(9.0)).range, 6.0);
        assert!((lamp(l(64.0)).range - 12.0).abs() < 1e-4 && lamp(l(2000.0)).range == 30.0);
    }

    #[test]
    fn the_ray_ranges_leave_out_the_panes_and_nothing_else() {
        let got = without_glass(vec![0..5, 7..9, 9..10], |i| [0, 3, 9].contains(&i));
        assert_eq!(got, [1..3, 4..5, 7..9]);
    }

    /// What a white ceiling takes from one lamp has the lamp record's own ratios, and a warm
    /// lamp's are the engine's records', not the bare black body's.
    #[test]
    fn a_warm_lamp_is_as_orange_as_the_engines_records() {
        assert!(lamp_colour(3000.0).iter().zip([1.0, 0.76, 0.5]).all(|(a, b)| (a - b).abs() < 1e-6));
        for k in [2700.0, 2850.0, 3000.0] {
            let [r, g, b] = lamp_colour(k);
            assert!((1.3..1.6).contains(&(r / g)) && (0.45..0.68).contains(&(b / g)), "{k}: {} {}", r / g, b / g);
        }
        let l = lamp(interior_practical([0.0; 3], [0.0, -1.0, 0.0], lamp_colour(2700.0), 100.0, 8.0, 0.2, INTERIOR_TUBE_Y_KIND, false));
        let [r, g, b] = l.colour;
        let [wr, wg, wb] = lamp_colour(2700.0);
        assert!(((r / g) / (wr / wg) - 1.0).abs() < 1e-5 && ((b / g) / (wb / wg) - 1.0).abs() < 1e-5);
    }

    /// Rooms that get no lamp, each with why: a closet or passage under the kit's least for a
    /// ceiling fitting, or a `fixed` plan's room whose own measured list has none.
    const UNLIT: &[&str] = &[
        // too small for the kit's ceiling fitting
        "sunset-classic/short_hall",
        "sunset-front-bedroom/front_hall",
        "sunset-front-bedroom/passage",
        "sunset-front-bedroom/bath_entry",
        "sunset-open-remodel/short_hall",
        "sunset-open-remodel/linen",
        "sunset-three-storey/linen",
        "sunset-three-storey/bath_store",
        "sunset-center-entry/service_closet",
        "edwardian-stacked/under_core",
        "edwardian-stacked/front_closet",
        "victorian-parlors/under_core",
        "victorian-parlors/front_closet",
        "victorian-dining/under_core",
        "victorian-dining/front_closet",
        "midcentury-garden/front_storage",
        "bay-six-apartments/common_front_store",
        "sunset-doelger-master/coat",
        "sunset-doelger-master/bath_wc",
        "sunset-doelger-master/pantry",
        "sunset-terrazzo-open/bath_wc",
        "sunset-terrazzo-open/pantry",
        // the stucco home's own measured list lights these from the rooms beside them
        "walk-in-stucco-home/stair_bottom",
        "walk-in-stucco-home/entry",
        "walk-in-stucco-home/closet",
        "walk-in-stucco-home/stair_top",
        "walk-in-stucco-home-tunnel/stair_bottom",
        "walk-in-stucco-home-tunnel/entry",
        "walk-in-stucco-home-tunnel/closet",
        "walk-in-stucco-home-tunnel/stair_top",
    ];

    /// A plan added to `--house-plans` fails here until each room of it lies in a room of the
    /// base and has a lamp, or is listed in `UNLIT`. Stairs and voids have no fitting.
    #[test]
    fn every_plans_rooms_are_on_the_base_and_lit() {
        let mut unlit = vec![];
        for plan in eo_kit::house_plans::all() {
            let [w, d] = [plan.front_width_m, plan.depth_m];
            let mut floor = 0.0;
            let storeys: Vec<[f64; 2]> = plan.levels.iter().map(|l| (floor, floor += l.height_m).0).zip(&plan.levels).map(|(f, l)| [f, f + l.height_m]).collect();
            let rooms = footprint(&Footprint {
                origin: [0.0, 0.0],
                u: [1.0, 0.0],
                n: [0.0, 1.0],
                ring: vec![[0.0, 0.0], [w, 0.0], [w, -d], [0.0, -d]],
                storeys: storeys.clone(),
                ..Footprint::default()
            });
            for (k, level) in plan.levels.iter().enumerate() {
                for room in level.rooms.iter().filter(|r| !r.is_void() && !r.open_to_sky && r.kind != "stair") {
                    let [x0, y0, x1, y1] = room.rect;
                    let at = [((x0 + x1) / 2.0) as f32, (storeys[k][0] + 1.0) as f32, (-(y0 + y1) / 2.0) as f32];
                    assert!(rooms.iter().any(|v| v.contains(at)), "{}/{}: outside every room of the base", plan.id, room.id);
                    let lit = if plan.fixed {
                        plan.lamps.iter().any(|l| l.level == k && room.all_rects().any(|r| (r[0]..=r[2]).contains(&l.at[0]) && (r[1]..=r[3]).contains(&l.at[1])))
                    } else {
                        room.all_rects().any(|r| crate::enterable_plans::ceiling_light(&room.kind, (r[2] - r[0]) * (r[3] - r[1]), level.height_m))
                    };
                    if !lit {
                        unlit.push(format!("{}/{}", plan.id, room.id));
                    }
                }
            }
        }
        unlit.retain(|r| !UNLIT.contains(&r.as_str()));
        assert!(unlit.is_empty(), "rooms with no lamp: {unlit:#?}");
    }

    /// (`--true-sources`) Which lamp lights what, for one 4 x 4 x 2.6 m room with a door
    /// (front, x 1.0-1.9, to 2.1 m) and, in the second, a window (front, x 1.5-2.5, 0.9-2.1 m).
    #[test]
    fn a_lamp_passes_a_wall_only_by_its_openings() {
        use crate::interior_volumes::lamp_shares_space;
        let rect = |x0: f64, x1: f64, y0: f64, y1: f64| vec![[x0, y0, 0.0], [x1, y0, 0.0], [x0, y1, 0.0], [x1, y1, 0.0]];
        let base = RoomSpec { across: [1.0, 0.0], back: [0.0, 1.0], size: [4.0, 4.0], floor: 0.0, top: 2.6, ..RoomSpec::default() };
        let make = |holes: &[Vec<[f64; 3]>]| vec![base.with_openings(holes).marked(None, true).unwrap()];
        let sealed = make(&[]);
        let door = make(&[rect(1.0, 1.9, 0.0, 2.1)]);
        let window = make(&[rect(1.5, 2.5, 0.9, 2.1)]);
        let own = [2.0, 2.4, 2.0];
        let porch = [1.45, 2.0, -0.5];
        let street = [2.0, 1.5, -2.0];
        let (hall, side, mid, step, far_step) = ([1.45, 0.0, 0.8], [3.5, 0.0, 0.8], [2.0, 1.5, 2.0], [1.45, 0.0, -0.8], [3.8, 0.0, -0.3]);
        // (room, surface, lamp, a room's fitting, lit)
        let table: [(&str, &[InteriorVolume], [f32; 3], [f32; 3], bool, bool); 12] = [
            ("sealed, street lamp on the floor", &sealed, hall, street, false, false),
            ("sealed, room lamp on the doorstep", &sealed, step, own, true, false),
            ("door, porch lamp on the hall floor", &door, hall, porch, true, true),
            ("door, porch lamp past the jamb", &door, side, porch, true, false),
            ("door, room lamp on the doorstep", &door, step, own, true, true),
            ("door, room lamp beside the door", &door, far_step, own, true, false),
            ("window, street lamp at sill height", &window, mid, street, false, true),
            ("window, street lamp under the sill", &window, [2.0, 0.0, 0.3], street, false, false),
            ("window, room lamp on the far pavement", &window, [2.0, 0.0, -8.0], own, true, true),
            ("window, room lamp under the sill", &window, [2.0, 0.0, -0.4], own, true, false),
            ("its own lamp", &sealed, side, own, true, true),
            ("next room in the same volume (not told apart)", &sealed, [0.3, 1.0, 3.7], [3.7, 2.4, 0.3], true, true),
        ];
        for (name, room, p, lamp, fitting, lit) in table {
            assert_eq!(lamp_shares_space(room, p, lamp, fitting), lit, "{name}");
        }
        // two boxes of one room share its reflection box and its lamps
        let probe = Some(([0.0; 3], [8.0, 2.6, 4.0]));
        let east = RoomSpec { origin: [4.0, 0.0], ..base };
        let two = [base.marked(probe, true).unwrap(), east.marked(probe, true).unwrap()];
        assert!(lamp_shares_space(&two, [1.0, 0.0, 2.0], [6.0, 2.4, 2.0], true));
        let apart = [base.marked(None, true).unwrap(), east.marked(None, true).unwrap()];
        assert!(!lamp_shares_space(&apart, [1.0, 0.0, 2.0], [6.0, 2.4, 2.0], true), "the neighbour's");
    }

    #[test]
    fn moving_rooms_stand_where_their_carriers_do() {
        // a fishing boat heading east (+x): the bow that way, the wheelhouse forward of the middle
        let v = boat_room("fishingBoat-a", [100.0, 2.0, 50.0], std::f64::consts::FRAC_PI_2).unwrap();
        assert!(v.contains([102.0, 4.0, 50.0]) && !v.contains([98.0, 4.0, 50.0]) && !v.contains([102.0, 2.5, 50.0]));
        assert!(boat_room("jetSki-a", [0.0; 3], 0.0).is_none());
        // a lift car with its doors out to +z
        let shut = lift_room([0.0, 10.0, 0.0], 0.0, 0.0).unwrap();
        assert!(shut.contains([0.0, 11.0, 0.0]) && shut.meter_share([0.0, 11.0, 0.0]) == 1.0);
        let open = lift_room([0.0, 10.0, 0.0], 0.0, 1.0).unwrap();
        let front = eo_landmarks::access::CAR_DEPTH_M as f32 * 0.5;
        assert!(open.meter_share([0.0, 11.0, front - 0.05]) < 0.1 && open.meter_share([0.0, 11.0, -front + 0.1]) == 1.0);
        let glass = RoomSpec { glass_roof: 1.0, ..room(0.0) }.marked(None, true).unwrap();
        assert_eq!((glass.ambient_floor[3], glass.portal_rect[0], glass.portal_rect[1]), (0.0, 0.0, 0.0));
    }

    /// The code of a file without its tests and comments.
    fn code(path: &Path) -> String {
        let s = std::fs::read_to_string(path).unwrap_or_default();
        let s = s.split("#[cfg(test)]\nmod ").next().unwrap_or_default();
        s.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
    }

    fn written_out(code: &str) -> usize {
        ["InteriorVolume::from_basis(", ".to_interior_volume()", "InteriorVolumeSpec {"]
            .iter()
            .map(|p| {
                code.match_indices(p)
                    .filter(|(at, _)| {
                        let line = code[..*at].rsplit('\n').next().unwrap_or_default();
                        !(line.contains("struct ") || line.contains("impl ") || line.contains("->"))
                    })
                    .count()
            })
            .sum()
    }

    fn sources(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).expect("sources").flatten() {
            let p = e.path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("tests.rs") {
                out.push(p);
            }
        }
    }

    /// A new interior fails here until it is in `INTERIORS`, and a sealed one until it goes
    /// through the base.
    #[test]
    fn every_interior_is_listed_and_goes_through_the_base() {
        let native = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("native");
        let mut files = vec![];
        for krate in ["eo-app/src", "eo-landmarks/src"] {
            sources(&native.join(krate), &mut files);
        }
        for f in &files {
            let name = f.strip_prefix(native).expect("in native").to_string_lossy().replace('\\', "/");
            let n = written_out(&code(f));
            let listed = INTERIORS.iter().find(|i| i.0 == name).map_or(0, |i| i.1);
            assert_eq!(n, listed, "{name}: an interior made outside room_base.rs `INTERIORS` (Docs/INTERIORS.md)");
        }
        for (file, _, what, kind) in INTERIORS {
            let code = code(&native.join(file));
            assert!(!code.is_empty(), "{file} is gone");
            let Kind::Base { lamps } = kind else { continue };
            assert!(code.contains(lamps), "{what}: {file} has no `{lamps}` for its lamps");
            // the landmarks hand their rooms to eo-app, which makes them with the base
            if file.starts_with("eo-app") {
                let [spec, made] = [["room_base::RoomSpec", "room_base::footprint"], ["room_base::boat_room", "room_base::lift_room"]].map(|p| p.iter().any(|p| code.contains(p)));
                assert!(spec || made, "{what}: {file} makes its volume without the base");
                assert!(made || code.contains("open:") || code.contains("closed:"), "{what}: {file} declares no openings");
            }
        }
    }
}

#[cfg(test)]
mod bus_tests {
    /// A 12 m bus heading east: its lamps are inside its rooms, the rooms have windows, and by
    /// day the lamps are off.
    #[test]
    fn a_bus_is_a_room_with_its_lamps_inside() {
        let (min, max) = ([-1.28, 0.0, -6.0], [1.28, 3.1, 6.0]);
        let world = |p: [f64; 3]| [100.0 + p[2], 5.0 + p[1], 40.0 - p[0]];
        let rooms = super::bus_rooms(min, max, world);
        let lamps = super::bus_lamps(min, max, 20.0, world);
        assert_eq!((rooms.len(), lamps.len()), (2, 6));
        assert!(lamps.iter().all(|l| rooms.iter().any(|r| r.contains(l.pos))));
        // the roof is over the saloon: a street lamp above it is in no room
        assert!(!rooms.iter().any(|r| r.contains([100.0, 9.0, 40.0])));
        assert!(super::bus_lamps(min, max, 13.0, world).is_empty());
    }
}

#[cfg(test)]
mod dark_hall_tests {
    /// What kept a station hall lit with every source out: rays that left it found the sky
    /// (no enclosed light with the base), the sky worked out in the shader did not go out,
    /// signs lit from their own table did not either, and a sign stood at thousands of cd/m2.
    #[test]
    fn a_hall_under_the_street_has_no_light_of_its_own() {
        super::FORCED.set(true);
        assert!(super::enclosed_light(None) && !super::enclosed_light(Some(false)));
        super::FORCED.set(false);
        let sky = crate::wgsl!("look_common.wgsl");
        assert!(sky.contains("let sky = lk_sky_upper(d) * (1.0 - look.sources.x);"));
        assert!(sky.contains("lk_smooth(0.0, 0.0157074, -d.y)) * (1.0 - look.sources.x);"));
        assert!(crate::wgsl!("draw.wgsl").contains("emit_c = emit_c * (1.0 - look.sources.x);"));
        use crate::station::{SignKind, sign_nits};
        for kind in [SignKind::Poster, SignKind::Wayfinding, SignKind::Led] {
            assert!((100.0..=600.0).contains(&sign_nits(kind)));
        }
        assert_eq!(sign_nits(SignKind::Plaque), 0.0);
        // the blue hall: the gates' screens stood at 2.35 units, tens of thousands of cd/m2,
        // in the picture and in the rays; one table now, and the rays' read goes out too
        let gate = crate::authored::at_face_level("faregate_emit", [2.35; 3]);
        assert!((300.0..=500.0).contains(&(gate[0] / super::units_per_nit())), "{gate:?}");
        for name in ["tvm_screen", "sign_face", "sign_led_muni", "elevator_emit"] {
            assert!((100.0..=600.0).contains(&crate::authored::lit_face_nits(name).unwrap()));
        }
        let rays = crate::wgsl!("rt_scene.wgsl");
        assert!(rays.contains("rt_own_light(m_hit) * (1.0 - look.sources.x);") && rays.contains("is_tex_em) * (1.0 - look.sources.x);"));
        // the black steel fronts in the lit hall: their light was the painted environment alone
        let lit = crate::wgsl!("look_light.wgsl");
        assert!(lit.contains("indirect_response += fss * lk_gathered_metal") && lit.contains("indirect_response += fss * lk_gathered_metal(s.metal, rough, lk_room_seal);"));
        assert!(lit.contains("return metal * smoothstep(0.12, 0.24, rough) * smoothstep(0.5, 0.85, seal);"));
        // the white text at 1,300 cd/m2 with every source out: the signs' baked vertex light
        assert!(crate::wgsl!("draw.wgsl").contains("let baked = light * select(1.0, 0.0, TRUE_SOURCES);"));
    }

    /// One unit for a lamp and for a lit face, in every table: the train's faces stood at 451
    /// times their lamps because the shader's number and the rail's record were their own.
    #[test]
    fn a_trains_lit_faces_use_the_lamps_unit() {
        let want = super::units_per_nit();
        let shader = crate::wgsl!("agents_draw.wgsl");
        let v = shader.lines().find_map(|l| l.strip_prefix("const AG_UNITS_PER_CD: f32 = ")).unwrap();
        let v: f32 = v.split(';').next().unwrap().parse().unwrap();
        assert!((v / want - 1.0).abs() < 0.01, "shader {v}, lamps {want}");
        let record = include_str!("../../eo-agents/data/rail-levels.json");
        let r = record.split("\"units_per_cd\": {\"value\": ").nth(1).unwrap().split(',').next().unwrap();
        assert_eq!(r.parse::<f32>().unwrap(), v, "the record is what the game draws with");
    }
}
