//! `--lumen-hit-cache`: the light that leaves the hits of the two Lumen ray
//! passes, held in cells of the world (hit_cache.wgsl). In place of the waves'
//! one shade kernel (waves.rs) it runs five, cut from the same text: find each
//! stored hit's cell, pick the rays to be lit in full, light those hits and
//! those misses, and finish every ray with its own light or its cell's. A hit
//! that is lit is lit as before, and the gather after it is the same. The
//! picture changes a little, because a ray takes its cell's mean for the light
//! at its own hit.
use super::speed::Experiment;
use super::waves::{self, Shared, block_end, buffer, layout, once};
use super::wide;
use crate::rt_waves::{Counts, split_query, swap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

const SLOTS: u32 = 28;
const LIST: u32 = 29;
const GROUPS: u32 = 30;
const CELLS: u32 = 31;
const TAGS: u32 = 32;
const CLAIMS: u32 = 33;
const USED: u32 = 34;
const REGIONS: u32 = 39;
/// `LR_COUNT`, `LR_HEAD` and `LR_WORDS`.
const REGION_COUNT: u32 = 32768;
const REGION_HEAD: u64 = 16;
const REGION_WORDS: u64 = 8;
/// `LH_CELLS` and `LH_SWEEPS`.
const CELL_COUNT: u32 = 2_097_152;
const SWEEPS: u32 = 16;

// ---- the kernels' text ----

/// A kernel's name, layout, entry and source.
pub(crate) type Kernel = (&'static str, usize, &'static str, String);
/// The layout of the kernels that place rays, and that of the kernels that
/// light and finish them, which may not bind the arguments of their own
/// dispatch.
pub(crate) const PLACE: usize = 0;
pub(crate) const SHADE: usize = 1;

/// Where a shade kernel begins to gather a ray's light.
const LIGHT: &str = "    var l = vec3<f32>(0.0);\n";
/// Its stored screen answer (waves.rs), where the launch has one.
const SCREEN: &str = "    if (lp_r.rec.hit.x == RT_REC_SCREEN) {\n";
/// Its block for a ray that walked the structure.
const LIT: &str = "    if (need_hw) {\n        let h = ";
/// The hit's whole light is in `l` before this. With `--enclosed-light` the
/// rays that leave a room follow in an `else`.
const HIT_LIT: &str = "            open = 0.0;\n        }";
/// What the world cache sends to a hit, and the sky that a hit takes where it
/// sends nothing. The cells hold the first with its coverage already in it, so
/// they do without the second, which play's launch does not have either.
const BOUNCE: &str = "let rc_mb = rc_sample_irradiance(rc_hit_p, h.n, -d);";
/// The world probes' tap on a ray's own light (`radiance_host.rs` `RESOLVE_TAP`). A ray that
/// taught its cell takes the cell's mean (`lh_keep`), taught before the tap: what the tap would
/// give it is never read, so it is not asked for.
const TAP: &str = "let directional = lrc_gather(world,o,d,h);";
const TAP_UNTAUGHT: &str = "var directional = vec4f(0.);\n            if (!lh_learned) { directional = lrc_gather(world,o,d,h); }";
const NO_SKY: &str = "let hit_sky_eff = 0.0;";

/// (`--light-by-cause`) The find and pick kernels with the cubes' stamps: who is due, and the
/// count of the full cells that are lit again.
fn by_cause(s: &mut String) {
    swap(s, "if (lh_wants(state)) { atomicMax", "if (lb_wants(slot, p, state)) { atomicMax");
    swap(s, "lh_slots[at] = slot | LH_WRITES;", "lh_slots[at] = slot | LH_WRITES;\n        lb_count(slot & LH_SLOT);");
    s.push_str(part("cause"));
}

/// A part of the cells' text from `from` up to `to`.
fn cut(text: &'static str, from: &str, to: &str) -> &'static str {
    let text = &text[text.find(from).expect("cell cut")..];
    &text[..text.find(to).expect("cell cut")]
}

/// The cells' names, a hit's face and the read-only lookup (cell_lookup.wgsl), with `eye` for
/// the eye's place. The module has the cells and `LH_` constants already (`cell_tables`).
fn cell_lookup(s: &mut String, eye: &str) {
    s.push_str(cut(part("place"), "fn lh_mix(", "// The cell of `key`, made"));
    let mut face = cut(part("place"), "struct LhFace", "fn lh_wants(").to_string();
    swap(&mut face, "fn lh_face(at: u32) -> LhFace {\n    let id = lh_ids(at);", "fn br_face(id: vec4u, kept: RayIntersection) -> LhFace {");
    swap(&mut face, "let h = lh_kept(at);", "let h = kept;");
    s.push_str(&face);
    let one_light = if crate::one_light_cache::launched() { "true" } else { "false" };
    s.push_str(&crate::wgsl!("cell_lookup.wgsl").replace("BR_EYE)", &format!("{eye})")).replace("BR_LAUNCHED;", &format!("{one_light};")));
}

/// The cells and their constants for a module outside the gather's kernels.
fn cell_tables(s: &mut String) {
    s.push_str(cut(part(""), "struct LhCell", "// The rays to light in full"));
    s.push_str(cut(part(""), "const LH_CELLS", "@group(2) @binding(28)"));
    s.push_str("@group(2) @binding(31) var<storage, read_write> lh_cells: array<LhCell>;\n");
}

/// A module that traces with `rt_hit_ex`: each hit keeps which triangle it was, and the
/// lookup of its cell (cell_hit.wgsl `br_hit`) is added.
pub(crate) fn hits_read_cells(s: &mut String, eye: &str) {
    swap(s, "    // lc:owner", "    br_ids = vec4u(h.instance_custom_data, h.instance_index, h.geometry_index, h.primitive_index);\n    br_o2w = h.object_to_world;\n    br_w2o = h.world_to_object;\n    // lc:owner");
    cell_tables(s);
    cell_lookup(s, eye);
    s.push_str(crate::wgsl!("cell_hit.wgsl"));
}

/// (`--bounce-by-ray`) What the light kernel of the hits takes: the lookup, the sea's plane
/// and bounce_by_ray.wgsl.
fn by_ray(s: &mut String) {
    s.push_str(cut(part("place"), "// Whether the sea's plane", "struct LhFace"));
    cell_lookup(s, "rt.cam.xyz");
    // A ray that leaves a room finds it as the gather's own rays do (`rt_escape`).
    let sky = if s.contains("fn rt_escape(") {
        "let escape = rt_escape(o);\n    return escape.rgb + rt_sky_radiance(d) * escape.a;"
    } else {
        "return rt_sky_radiance(d);"
    };
    s.push_str(&format!("fn br_sky(o: vec3f, d: vec3f) -> vec3f {{\n    {sky}\n}}\n"));
    s.push_str(&crate::look::sf_select(crate::wgsl!("bounce_by_ray.wgsl")));
    crate::ray_turf::bounce(s);
}

/// The bounce's share of a lit hit, as the gather's own text adds it.
const BOUNCE_ADD: &str = "l = l + rc_mb.rgb * (rc_albedo / LK_PI) * (0.85 * rc_w);\n            }";

/// A part of hit_cache.wgsl. The unnamed one is in every module.
pub(crate) fn part(name: &str) -> &'static str {
    let text = crate::wgsl!("hit_cache.wgsl");
    let from = if name.is_empty() {
        text
    } else {
        text.split_once(&format!("// hit:{name}\n")).expect("hit cache part").1
    };
    from.split_once("// hit:").map_or(from, |(part, _)| part)
}

/// A read-write storage entry of the cells' buffers, for a layout outside the gather.
pub(crate) fn lookup_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    waves::storage(binding)
}

/// A set of stored rays, as its kernels name them.
pub(crate) struct Rays {
    name: &'static str,
    /// The ray's index under the headers below.
    at: &'static str,
    /// The kernel with its stored hit under a header, and the module after it.
    stored: fn(&str, &str) -> (String, String),
    /// The waves' shade kernel and its entry.
    shade: (fn(&str) -> String, &'static str),
    /// The header of `lh_find_rays`, over every ray of the set.
    each: &'static str,
    /// The names a kernel over `lh_list` takes from the ray `lh_at`.
    listed: &'static str,
    /// What closes the blocks round the light, besides the function's.
    close: &'static str,
    /// More declarations, and the part that picks the rays.
    declarations: fn() -> &'static str,
    pick: &'static str,
    /// Whether this set, the first of a frame, also sweeps the cells.
    sweeps: bool,
    /// Whether `--hit-cache-regions` may speak for these rays.
    regions: bool,
}

pub(crate) static PROBES: Rays = Rays {
    name: "lumen-probe",
    at: "lp_ray_index(gid.xy)",
    stored: waves::stored_probe,
    shade: (waves::probe_shade, "rt_wave_shade"),
    each: "@compute @workgroup_size(8, 8)
fn lh_find_rays(@builtin(workgroup_id) lp_group: vec3<u32>, @builtin(local_invocation_id) lp_local_id: vec3<u32>) {
    let listed = lp_probes.items[lp_group.x];
    let tile = vec2u(listed & 0xffffu, listed >> 16u);
    let gid = vec3u(tile * 8u + lp_local_id.xy, 0u);
",
    listed: "    let lh_wide = lp_grid(rt.size.zw).x * 8u;
    let gid = vec3u(lh_at % lh_wide, lh_at / lh_wide, 0u);
    let tile = gid.xy / 8u;
",
    close: "",
    declarations: waves::probe_declarations,
    pick: "probe-pick",
    sweeps: true,
    regions: true,
};

/// (`--lumen-adaptive-probes`) the probes' kernels again, under their own name.
/// The uniform probes already swept the cells this frame.
/// Their stage has no place left for the regions' table: these rays ask as without it.
pub(crate) static ADAPTIVE_PROBES: Rays = Rays { name: "lumen-adaptive", sweeps: false, regions: false, ..PROBES };

pub(crate) static RECEIVERS: Rays = Rays {
    name: "lumen-list",
    at: "lp_item",
    stored: waves::stored_proposal,
    shade: (waves::fallback_shade, "rt_wave_shade_rays"),
    each: "@compute @workgroup_size(64)
fn lh_find_rays(@builtin(global_invocation_id) item: vec3<u32>) {
    let lp_item = item.x;
    if (lp_item >= 8u * atomicLoad(&lp_list.count)) { return; }
    let listed = lp_list.items[lp_item / 8u];
    let lp_k = lp_item % 8u;
",
    listed: "    let lp_item = lh_at;
    let listed = lp_list.items[lp_item / 8u];
    let lp_k = lp_item % 8u;
",
    close: "    }\n",
    declarations: || "",
    pick: "list-pick",
    sweeps: false,
    regions: true,
};

fn observe_cells(name: &str) -> bool {
    (cfg!(test) || crate::rt_scene::lumen_evidence::enabled()) && (name == PROBES.name || name == RECEIVERS.name)
}

impl Rays {
    fn module(&self, mut s: String, tail: &str, parts: &[&str]) -> String {
        for text in [tail, waves::ray_declarations(), (self.declarations)()] { s.push_str(text); }
        for name in parts { s.push_str(part(name)); }
        split_query(s)
    }

    /// Entries `lh_find_rays`, `lh_pick_rays` and `lh_sweep`.
    fn find(&self, source: &str, regions: bool) -> String {
        let (mut s, tail) = (self.stored)(source, self.each);
        let header = once(&s, self.each);
        s.truncate(header + s[header..].find(LIGHT).expect("a ray's light"));
        s.push_str(&format!("    lh_find({0}, o, lp_rays[{0}].dir.xyz);\n}}\n", self.at));
        #[allow(unused_mut)]
        let parts: &[&str] = if regions {
            &["", "gather", "place", "find", self.pick, "regions", "resolve"]
        } else {
            &["", "gather", "place", "find", self.pick]
        };
        let mut s = self.module(s, &tail, parts);
        if !regions && crate::light_by_cause::launched() {
            by_cause(&mut s);
        }
        if regions {
            swap(&mut s, "if (lh_wants(state)) { atomicMax", "if (lr_wants(state, p)) { atomicMax");
        } else {
            crate::room_bounce_mean::find(&mut s);
        }
        // the blend writes the line anew that the turf adds its key to
        crate::room_cell_blend::find(&mut s);
        crate::ray_turf::find(&mut s);
        crate::room_base::cells(&mut s, crate::room_base::asked()); // (`--interior-light`)
        #[cfg(test)]
        if test_mode() == Some(TestMode::AllInFull) {
            swap(&mut s, "    // lh:all-in-full\n", "    if (true) { return; }\n");
        }
        s
    }

    /// Entry `lh_light_rays`: the listed hits, or the listed misses.
    fn light(&self, source: &str, misses: bool, regions: bool) -> String {
        let (count, at) = if misses {
            ("misses", "arrayLength(&lh_list.items) - 1u - lh_item.x")
        } else {
            ("hits", "lh_item.x")
        };
        let header = format!(
            "@compute @workgroup_size(64)
fn lh_light_rays(@builtin(global_invocation_id) lh_item: vec3<u32>) {{
    if (lh_item.x >= atomicLoad(&lh_list.{count})) {{ return; }}
    let lh_at = lh_list.items[{at}];
{}",
            self.listed
        );
        let (mut s, tail) = (self.stored)(source, &header);
        let end = block_end(&s, once(&s, LIT));
        s.truncate(end);
        // (`--one-light-cache`) the misses' kernel may keep its rays from the world probes
        let mut ol_misses = false;
        if misses {
            if crate::one_light_cache::launched() && s.contains(NO_SKY) && s.contains(TAP) {
                swap(&mut s, TAP, "var directional = vec4f(0.);\n            if (ol_asks()) { directional = lrc_gather(world,o,d,h); ol_count(l, directional); }");
                ol_misses = true;
            }
            const QUERY: &str = "let h = rt_hit_shade(";
            let from = once(&s, QUERY);
            let to = from + s[from..].find(";\n").expect("query end");
            s.replace_range(from..to, "let h = lh_missed(rt.fwd.w)");
        } else {
            let note = if regions { format!("            lr_note({0}, o + lp_rays[{0}].dir.xyz * h.t, l);\n", self.at) } else { String::new() };
            swap(&mut s, HIT_LIT, &format!("{note}            lh_learn({}, h, l);\n{HIT_LIT}", self.at));
            #[cfg(test)]
            let skip = !TAP_ALWAYS.with(std::cell::Cell::get);
            #[cfg(not(test))]
            let skip = true;
            if skip && s.contains(TAP) {
                swap(&mut s, TAP, TAP_UNTAUGHT);
            }
            if s.contains(NO_SKY) {
                if crate::bounce_by_ray::launched() {
                    swap(&mut s, BOUNCE, &format!("let br_how = br_mode();
            var rc_mb = vec4f(0.);
            if (br_how != 1u) {{ rc_mb = lh_bounce({}, rc_hit_p + h.n * select(0., .02, br_how == 2u), h.n, -d); }}", self.at));
                    // (`--one-light-cache` bit 16) with the probes and cards stopped, the
                    // hits ask neither
                    if crate::one_light_cache::launched() {
                        const CARD: &str = "let lr_sample = lc_surface(h,o+d*h.t,0.,2.*rt.fwd.w);";
                        if s.contains(CARD) {
                            swap(&mut s, CARD, "var lr_sample = vec4f(0.);\n            if ((br_bits() & 16u) == 0u) { lr_sample = lc_surface(h,o+d*h.t,0.,2.*rt.fwd.w); }");
                        }
                        if s.contains(TAP_UNTAUGHT) {
                            swap(&mut s, TAP_UNTAUGHT, "var directional = vec4f(0.);\n            if (!lh_learned && (br_bits() & 16u) == 0u) { directional = lrc_gather(world,o,d,h); }");
                        }
                    }
                    swap(&mut s, BOUNCE_ADD, &format!("{BOUNCE_ADD}
            if (br_how == 1u && (h.flags & RT_HF_WATER) == 0u) {{
                l = l + clamp(h.albedo, vec3f(0.), vec3f(.92)) * br_incoming({}, rc_hit_p, h.n, h.t);
            }}", self.at));
                } else {
                    swap(&mut s, BOUNCE, &format!("let rc_mb = lh_bounce({}, rc_hit_p, h.n, -d);", self.at));
                }
            }
        }
        s.push_str(&format!("    lh_keep({}, l, open, lf_hit);\n{}}}\n", self.at, self.close));
        let by_ray_named = s.contains("br_incoming(");
        if !regions {
            let mut s = self.module(s, &tail, &["", "gather", "light"]);
            if by_ray_named {
                by_ray(&mut s);
            }
            if ol_misses {
                s.push_str(crate::wgsl!("one_light_cache.wgsl"));
            }
            if !misses {
                crate::room_bounce_mean::light(&mut s, self.at);
                crate::room_sun_patch::light(&mut s);
            }
            return s;
        }
        let mut s = self.module(s, &tail, &["", "gather", "light", "regions"]);
        const KEEP: &str = "select(LH_KEEP, LH_KEEP_METAL, toward)";
        swap(&mut s, KEEP, &format!("lr_keep({KEEP})"));
        if by_ray_named {
            by_ray(&mut s);
        }
        if !misses {
            crate::room_sun_patch::light(&mut s);
        }
        if ol_misses {
            s.push_str(crate::wgsl!("one_light_cache.wgsl"));
        }
        s
    }

    /// The waves' shade kernel with each ray's light looked up.
    fn finish(&self, source: &str) -> String {
        let mut s = (self.shade.0)(source);
        let lit = once(&s, LIT);
        let from = if s.contains(SCREEN) { once(&s, SCREEN) } else { lit };
        let end = block_end(&s, lit);
        s.replace_range(
            from..end,
            &format!(
                "    let lh = lh_answer({});
    l = lh.light;
    open = lh.open;
    lf_hit = lh.hit;
",
                self.at
            ),
        );
        for name in ["", "finish"] { s.push_str(part(name)); }
        if observe_cells(self.name) {
            swap(&mut s, "        // lh:observe", part("observe"));
        }
        // (`--probe-spatial-filter`) the hit's distance is in the ray's record
        if s.contains("var<private> lp_hit_t: f32;") && s.contains("let lp_r = ") {
            crate::rt_waves::swap(&mut s, "    lf_hit = lh.hit;\n", "    lf_hit = lh.hit;\n    lp_hit_t = select(select(0., bitcast<f32>(lp_r.rec.hit.y), lh.hit), lp_r.dir.w, lp_r.rec.hit.x == RT_REC_SCREEN);\n");
        }
        s
    }

    /// In the order they run, but for the sweep, which is last.
    pub(crate) fn kernels(&self, source: &str, regions: bool) -> Vec<Kernel> {
        let find = self.find(source, regions);
        let mut all = vec![
            ("find", PLACE, "lh_find_rays", find.clone()),
            ("pick", PLACE, "lh_pick_rays", find.clone()),
            ("light", SHADE, "lh_light_rays", self.light(source, false, regions)),
            ("miss", SHADE, "lh_light_rays", self.light(source, true, regions)),
            ("finish", SHADE, self.shade.1, self.finish(source)),
        ];
        if self.sweeps {
            all.push(("sweep", PLACE, "lh_sweep", find.clone()));
            if regions {
                all.push(("regions-begin", PLACE, "lr_begin", find.clone()));
                all.push(("regions", PLACE, "lr_resolve", find));
            }
        }
        all
    }
}

// ---- pipelines and buffers ----

pub(crate) type EditorSources = Option<Arc<[crate::sky::GpuLight]>>;

#[derive(Clone, Default)]
pub(crate) struct LocalSources {
    pub(crate) editor: EditorSources,
    pub(crate) room: u64,
}

/// Only city lamps enabled on secondary rays can contribute to these caches.
pub(crate) fn local_sources(look: &crate::look::LookGpu, regional: bool) -> LocalSources {
    if regional || !look.options.rt_local_lights { return LocalSources::default(); }
    let (editor, room) = look.sky.local_sources();
    LocalSources { editor, room }
}

/// The two view passes share one frame snapshot. Even without local lights
/// on secondary rays, the previous lit image can contain their direct light.
/// Fetch that metadata only if a live pass can sample the previous image.
/// World caches keep the original, ray-only snapshot.
pub(crate) struct ViewSources {
    rays: LocalSources,
    image: std::cell::OnceCell<LocalSources>,
}

impl ViewSources {
    pub(crate) fn new(rays: LocalSources) -> Self {
        Self { rays, image: Default::default() }
    }

    pub(crate) fn for_pass(&self, look: &crate::look::LookGpu, regional: bool, previous_color: bool) -> LocalSources {
        self.resolve(regional, look.options.rt_local_lights, previous_color, || look.sky.local_sources())
    }

    fn resolve(
        &self, regional: bool, ray_lights: bool, previous_color: bool,
        read: impl FnOnce() -> (EditorSources, u64),
    ) -> LocalSources {
        if regional { return LocalSources::default(); }
        if ray_lights { return self.rays.clone(); }
        if !previous_color { return LocalSources::default(); }
        self.image.get_or_init(|| {
            let (editor, room) = read();
            LocalSources { editor, room }
        }).clone()
    }
}

/// Each cache remembers its last update independently. A skipped update must
/// not consume another cache's edit. Ignore revisions, traffic and DI samples.
#[derive(Default)]
pub(crate) struct EditorHistory(EditorSources);

impl EditorHistory {
    pub(crate) fn change(&mut self, next: EditorSources) -> bool {
        if let (Some(a), Some(b)) = (&self.0, &next) && Arc::ptr_eq(a, b) { return false; }
        let changed = self.0 != next;
        self.0 = next;
        changed
    }
}

/// Each screen pass observes the sources present on its own last draw.
/// An edit must veto both color and sampling history, even with a still
/// camera. Consume both revisions together so a simultaneous room switch
/// and lamp edit retire only one frame.
#[derive(Default)]
pub(crate) struct ViewLightHistory {
    editor: EditorHistory,
    room: u64,
}

impl ViewLightHistory {
    pub(crate) fn previous<T>(
        &mut self, sources: LocalSources, previous: Option<T>, continuous: impl FnOnce(&T) -> bool,
    ) -> Result<T, &'static str> {
        let edited = self.editor.change(sources.editor);
        let switched = std::mem::replace(&mut self.room, sources.room) != sources.room;
        let prior = previous.ok_or("dropped")?;
        if edited { return Err("editor lights changed"); }
        if switched { return Err("room lights changed"); }
        if !continuous(&prior) { return Err("camera jump"); }
        Ok(prior)
    }
}

#[derive(Default)]
struct World {
    owner: Option<u64>,
    editor: EditorHistory,
    room_revision: u64,
    room_cleared: bool,
    editor_cleared: bool,
    editor_resets: u64,
    last_editor_reset: Option<WorldFrame>,
    reset: Option<&'static str>,
    written: bool,
    cold: u64,
    warm: u64,
    // Each ray set owns one readback. Their completion times may differ.
    reads: [Option<CellReads>; 2],
    current: WorldFrame,
}

/// The GI frame restarts at one on a cut. GPU copies may outlive that cut
/// even when the same camera and static scene are kept.
#[derive(Clone, Copy, Default)]
struct WorldFrame {
    generation: u64,
    frame: u32,
}

#[derive(Clone, Copy)]
struct CellReads {
    frame: u32,
    hits: u32,
    misses: u32,
    writers: u32,
    shared: u32,
    retained: u32,
}

impl CellReads {
    fn json(self) -> serde_json::Value {
        serde_json::json!({"frame":self.frame,"hits":self.hits,"misses":self.misses,
            "writers":self.writers,"shared":self.shared,"retained":self.retained})
    }
}

impl World {
    fn cleared(&self) -> bool {
        self.editor_cleared || self.room_cleared
    }

    fn change_lights(&mut self, next: LocalSources) -> bool {
        let edited = self.editor.change(next.editor);
        let switched = std::mem::replace(&mut self.room_revision, next.room) != next.room;
        if !(edited || switched) || self.current.generation == 0 { return false; }
        let cleared = self.cleared();
        self.editor_cleared |= edited;
        self.room_cleared |= switched;
        self.written = false;
        self.reads = [None; 2];
        !cleared
    }

    fn begin(&mut self, previous: u32, frame: u32, owner: Option<u64>) -> Option<&'static str> {
        let edited = std::mem::take(&mut self.editor_cleared);
        let switched = std::mem::take(&mut self.room_cleared);
        self.reset = if frame == 1 { Some("first frame") }
            else if edited { Some("editor lights changed") }
            else if switched { Some("room lights changed") }
            else if previous.wrapping_add(1) != frame { Some("frame gap") }
            else if owner != self.owner { Some("static scene changed") }
            else { None };
        self.owner = owner;
        if self.reset.is_some() { self.current.generation = self.current.generation.wrapping_add(1); }
        self.current.frame = frame;
        if edited {
            self.editor_resets = self.editor_resets.saturating_add(1);
            self.last_editor_reset = Some(self.current);
        }
        self.reads = [None; 2];
        self.written = false;
        self.reset
    }

    fn observe(&mut self, index: usize, source: WorldFrame, words: [u32; 6]) -> Option<[u32; 2]> {
        if self.cleared() || source.generation != self.current.generation || self.current.frame.wrapping_sub(source.frame) > 4 {
            return None;
        }
        let [hits, misses, stamp, writers, shared, retained] = words;
        if writers != 0 || shared != 0 || retained != 0 {
            // RtGi sends only 23 bits in rt.cam.w. Check that witness against
            // the full frame of the copy, never reconstruct the age from it.
            if stamp != source.frame % (1 << 23) + 1 || writers > hits { return None; }
            self.reads[index] = Some(CellReads {
                frame: source.frame, hits, misses, writers, shared, retained,
            });
        } else if stamp != 0 {
            return None;
        }
        Some([hits, misses])
    }

    fn available(&self, enabled: bool, probes: Option<(u32, bool)>, last: u32) -> bool {
        enabled && self.written && self.current.frame == last && probes == Some((last, true))
    }

    fn submitted(&mut self) {
        if self.written { return; }
        self.written = true;
        if self.reset.is_some() { self.cold += 1; } else { self.warm += 1; }
    }
}

/// Late sky and haze readers need a completed gather for this view. The
/// reflection pass owns the single-use begin flag independently.
pub(crate) fn grid_lookup(gi: &super::super::RtGi) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
    let cells = gi.hit_cells()?;
    let probes = {
        let st = gi.state.lock().unwrap();
        st.last_probes.map(|p| (st.frame, p.waves))
    };
    cells.for_grid(probes)
}

/// Table continuity and actual probe kernel dispatch, separate from a
/// hit rate. A retained table may contain no matching cells for this view.
pub fn lumen_world_cache_status(gi: Option<&super::super::RtGi>, current_view: bool) -> serde_json::Value {
    let cells = gi.and_then(|g| g.hit_cells());
    let requested = cells.map_or_else(|| Experiment::hit_cache().active(), |c| c.active());
    let record = gi.filter(|_| current_view).and_then(|g| {
        let st = g.state.lock().unwrap();
        let last = st.last_probes?;
        Some((st.frame, last.waves, st.stats.lit_rays))
    });
    let state = cells.map(|c| c.world.lock().unwrap());
    let written = cells.zip(state.as_ref()).is_some_and(|(c, w)| {
        w.available(requested, record.map(|(frame, waves, _)| (frame, waves)), c.last.load(Ordering::Relaxed))
    });
    let reason = if !requested { Some("not requested") }
        else if gi.is_some_and(|g| g.lumen_lite_active()) { Some("Lumen Lite owns diffuse GI") }
        else if !gi.is_some_and(|g| g.lumen_screen_probes_active()) { Some("screen probes unavailable") }
        else if cells.is_none() { Some("requires the radiance cache, light field and storable ray waves") }
        else if record.is_none() { Some("no probe gather for this view") }
        else if !record.is_some_and(|(_, waves, _)| waves) { Some("ray waves unavailable") }
        else if !written { Some("probe hit lighting skipped") }
        else { None };
    serde_json::json!({
        "requested":requested, "compiled":cells.is_some(), "active":written, "reason":reason,
        "static_generation":state.as_ref().and_then(|w| w.owner),
        "observation_epoch":state.as_ref().filter(|_| written).map(|w| w.current.generation),
        "observation_frame":state.as_ref().filter(|_| written).map(|w| w.current.frame),
        "reset":state.as_ref().filter(|_| written).and_then(|w| w.reset),
        // A later status poll often sees a warm frame. The reset that invalidated
        // old lighting has its own GI clock, independent of static scene changes.
        "editor_light_resets":state.as_ref().map(|w| w.editor_resets),
        "last_editor_light_reset":state.as_ref().and_then(|w| w.last_editor_reset)
            .map(|s| serde_json::json!({"epoch":s.generation, "gi_frame":s.frame})),
        "cold_frames":state.as_ref().map(|w| w.cold),
        "warm_frames":state.as_ref().map(|w| w.warm),
        "full_lighting":record.filter(|_| written).map(|(_,_,lit)|lit),
        "cell_answers":state.as_ref().filter(|_| written).map(|w| serde_json::json!({
            "probes":w.reads[0].map(CellReads::json), "listed":w.reads[1].map(CellReads::json),
            "scope":"Recent GI frame for each set, with Lumen GPU evidence enabled. Writers consumed their own update. Shared reads took another ray's update in that frame. Retained reads used older light. Null means no recent sample."
        })),
        "scope":"Uniform hit-cell dispatches over the pass lifetime. The epoch changes on a table reset. Observation and answer frames use the GI frame at hit-cache dispatch. Presentation uses a separate counter. Warm means retained table. Recent full lighting counts are [hits, misses] for probes then listed receivers."
    })
}

/// The cells, which every set of rays fills and reads.
pub(crate) struct Cells {
    experiment: Experiment,
    tags: wgpu::Buffer,
    claims: wgpu::Buffer,
    used: wgpu::Buffer,
    cells: wgpu::Buffer,
    regions: Option<Regions>,
    /// The last frame that used them.
    last: AtomicU32,
    world: std::sync::Mutex<World>,
    /// Whether `begin` is encoded and no later pass asked yet.
    begun: AtomicBool,
}

impl Cells {
    /// None where the launch does not name the cache or its passes lack what it
    /// is cut from: the waves and the light field's sky.
    pub(crate) fn new(d: &wgpu::Device) -> Option<Arc<Self>> {
        let experiment = Experiment::hit_cache();
        if !(experiment.build() && crate::rt_waves::build() && crate::look::shader_features().light_field) {
            return None;
        }
        let words = |label, each: u64| {
            buffer(d, label, each * u64::from(CELL_COUNT), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC)
        };
        Some(Arc::new(Self {
            experiment,
            // (`--bounce-by-ray`) its mode and counts lie behind the tags
            tags: buffer(d, "Lumen hit cell tags", 4 * crate::bounce_by_ray::words(CELL_COUNT),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC),
            claims: words("Lumen hit cell claims", 4),
            // (`--light-by-cause`) its cubes, masks and counts lie behind the use frames
            used: if crate::light_by_cause::launched() {
                buffer(d, "Lumen hit cell use", 4 * crate::light_by_cause::words(CELL_COUNT),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC)
            } else {
                words("Lumen hit cell use", 4)
            },
            cells: words("Lumen hit cells", 32),
            regions: Some(Experiment::hit_regions()).filter(|e| e.build()).map(|e| Regions::new(d, e)),
            last: AtomicU32::new(0),
            world: Default::default(),
            begun: AtomicBool::new(false),
        }))
    }

    pub(crate) fn active(&self) -> bool { self.experiment.active() }

    pub(super) fn for_grid(&self, probes: Option<(u32, bool)>) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        let enabled = self.active();
        let world = self.world.lock().unwrap();
        world.available(enabled, probes, self.last.load(Ordering::Relaxed)).then(|| self.lookup())
    }

    /// The cells and their tags, for who reads them outside the gather.
    pub(crate) fn lookup(&self) -> (&wgpu::Buffer, &wgpu::Buffer) { (&self.cells, &self.tags) }

    /// (`--bounce-by-ray`) After `begin`: the mode, and the counts of the last frame.
    pub(crate) fn bounce(&self, d: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if crate::bounce_by_ray::launched() {
            crate::bounce_by_ray::frame(d, queue, enc, &self.tags, CELL_COUNT);
        }
    }

    /// (`--light-by-cause`) After `begin`: this frame's stamps, and the counts of the last.
    pub(crate) fn causes(&self, d: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, sun: glam::Vec3) {
        if crate::light_by_cause::launched() && self.regions.is_none() {
            crate::light_by_cause::frame(d, queue, enc, &self.used, CELL_COUNT, sun);
        }
    }

    /// Encode once a frame, before the first pass that uses the cells. They
    /// start empty after a cut or a frame without them.
    #[cfg(test)]
    pub(crate) fn begin(&self, enc: &mut wgpu::CommandEncoder, frame: u32) {
        self.begin_world(enc, frame, None);
    }

    fn clear_answers(&self, enc: &mut wgpu::CommandEncoder) {
        // The tag buffer also contains unrelated bounce controls. A cell's
        // radiance, retained irradiance and both ages must change together.
        enc.clear_buffer(&self.tags, 0, Some(4 * u64::from(CELL_COUNT)));
        enc.clear_buffer(&self.cells, 0, None);
    }

    #[cfg(test)]
    pub(crate) fn editor_sources(&self, enc: &mut wgpu::CommandEncoder, editor: EditorSources) {
        self.local_sources(enc, LocalSources { editor, room: 0 });
    }

    pub(crate) fn local_sources(&self, enc: &mut wgpu::CommandEncoder, next: LocalSources) {
        if self.world.lock().unwrap().change_lights(next) {
            self.begun.store(false, Ordering::Relaxed);
            self.clear_answers(enc);
        }
    }

    pub(crate) fn begin_world(&self, enc: &mut wgpu::CommandEncoder, frame: u32, owner: Option<u64>) {
        enc.clear_buffer(&self.claims, 0, None);
        let previous = self.last.swap(frame, Ordering::Relaxed);
        let mut world = self.world.lock().unwrap();
        let cleared = world.cleared();
        let reset = world.begin(previous, frame, owner);
        drop(world);
        if let Some(reason) = reset {
            if !cleared { self.clear_answers(enc); }
            crate::cache_log::note("hit_cells", reason, u64::from(CELL_COUNT));
        }
        if let Some(regions) = &self.regions {
            regions.begin(enc, reset.is_some());
        }
        self.begun.store(true, Ordering::Relaxed);
    }

    /// Everything the cells hold may be out of date (a lamp switched, a jump):
    /// the next frame wakes every cube. Nothing without the regions.
    pub(crate) fn wake(&self) {
        if let Some(regions) = &self.regions {
            regions.wake.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn regions(&self) -> bool { self.regions.is_some() }

    /// The frame that `begin` was encoded for, once: a pass after the gather
    /// that also uses the cells asks here.
    pub(crate) fn begun(&self) -> Option<u32> {
        self.begun.swap(false, Ordering::Relaxed).then(|| self.last.load(Ordering::Relaxed))
    }
}

/// (`--hit-cache-regions`) the cubes' table and what the processor tells it.
struct Regions {
    experiment: Experiment,
    table: wgpu::Buffer,
    /// A word of 0 and a word of 1, to copy into the header.
    words: wgpu::Buffer,
    wake: AtomicBool,
    /// The header's counters (`LR_AWAKE_COUNT` to `LR_UNJUDGED`).
    seen: Counts<13>,
    last: std::sync::Mutex<[u32; 13]>,
}

impl Regions {
    fn new(d: &wgpu::Device, experiment: Experiment) -> Self {
        let table = buffer(d, "Lumen hit regions", 4 * (REGION_HEAD + REGION_WORDS * u64::from(REGION_COUNT)),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let words = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen hit regions words"),
            contents: bytemuck::cast_slice(&[0u32, 1]),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        Self { experiment, table, words, wake: AtomicBool::new(false), seen: Counts::new(d), last: Default::default() }
    }

    fn begin(&self, enc: &mut wgpu::CommandEncoder, emptied: bool) {
        // header words `LR_REQUEST` and `LR_OFF`
        const REQUEST: u64 = 4 * 5;
        const OFF: u64 = 4 * 11;
        if emptied {
            enc.clear_buffer(&self.table, 0, None);
        }
        enc.copy_buffer_to_buffer(&self.words, 4 * u64::from(!self.experiment.active()), &self.table, OFF, 4);
        if self.wake.swap(false, Ordering::Relaxed) {
            enc.copy_buffer_to_buffer(&self.words, 4, &self.table, REQUEST, 4);
        }
        // the lab's status shows them with the other caches' events
        if let Some(now) = self.seen.read(enc, &self.table, |_| {}) {
            let mut last = self.last.lock().unwrap();
            const COUNTERS: [(usize, &str); 6] = [(0, "awake now"), (1, "samples judged"), (2, "woken by samples"),
                (3, "woken by geometry"), (4, "all woken"), (12, "samples unjudged")];
            for (i, name) in COUNTERS {
                let new = if i == 0 { now[0] } else { now[i].saturating_sub(last[i]) };
                if new > 0 {
                    crate::cache_log::note("hit_regions", name, u64::from(new));
                }
            }
            *last = now;
        }
    }
}

/// The kernels between a set's stored rays and its gather.
pub(crate) struct Kernels {
    name: &'static str,
    cells: Arc<Cells>,
    layouts: [wgpu::BindGroupLayout; 2],
    /// Of a pipeline over each of them, for `widened`.
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    /// Each with its layout.
    pipelines: Vec<(usize, wgpu::ComputePipeline)>,
    /// Whether these kernels bind the cubes' table.
    regions: bool,
    /// (`--bounce-by-ray`) the stage that lights and finishes binds the tags.
    lit_tags: bool,
    /// (tests) the mode these texts were built in, for `widened`, which
    /// builds after that scope has ended.
    #[cfg(test)]
    mode: Option<TestMode>,
}

/// A set's own buffers.
pub(crate) struct Targets {
    rays: u64,
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    /// Per parity of the outputs, of both layouts.
    bind: Vec<[wgpu::BindGroup; 2]>,
    lit: Counts<6, Option<WorldFrame>>,
}

impl Targets {
    /// The groups over the listed hits, and 12 bytes on over the misses.
    pub(crate) fn groups(&self) -> &wgpu::Buffer { &self.groups }

    /// Encode before the pass of `Kernels::dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.reset, 0, &self.groups, 0, 24);
        enc.clear_buffer(&self.list, 0, Some(24));
    }
}

impl Kernels {
    /// `own` are the buffers of the set's rays, which every kernel binds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, cells: &Arc<Cells>, name: &'static str,
        outputs: &[wgpu::BindGroupLayoutEntry], own: &[u32], kernels: Vec<Kernel>) -> Self {
        // Only texts that name the table bind it: the stages have few places.
        let regions: &[u32] = if kernels.iter().any(|k| k.3.contains("lr_regions")) { &[REGIONS] } else { &[] };
        // (`--bounce-by-ray`) the hits' kernel also reads the tags
        let lit_tags = kernels.iter().any(|k| k.1 == SHADE && k.3.contains("br_incoming("));
        let lit: &[u32] = if lit_tags { &[SLOTS, LIST, CELLS, TAGS] } else { &[SLOTS, LIST, CELLS] };
        let layouts = [&[SLOTS, LIST, GROUPS, CELLS, TAGS, CLAIMS, USED][..], lit]
            .map(|more| layout(d, outputs, &[own, more, regions].concat()));
        let pipeline_layouts = std::array::from_fn(|i| shared.pipeline_layout(d, &layouts[i], name));
        let pipelines = kernels.into_iter()
            .map(|(kernel, stage, entry, source)| {
                (stage, waves::pipeline_of(d, &pipeline_layouts[stage], &format!("{name}-hit-{kernel}"), entry, &source))
            })
            .collect();
        let regions = !regions.is_empty();
        Self { name, cells: cells.clone(), layouts, pipeline_layouts, pipelines, regions, lit_tags, #[cfg(test)] mode: test_mode() }
    }

    /// These kernels from `source`, `width` groups to a row (wide.rs). They run
    /// over the same buffers and bind groups.
    pub(crate) fn widened(&self, d: &wgpu::Device, rays: &Rays, source: &str, width: u32) -> Self {
        let texts = || rays.kernels(source, self.regions);
        #[cfg(not(test))]
        let texts = texts();
        #[cfg(test)]
        let texts = match self.mode {
            Some(mode) => with_test_mode(mode, texts),
            None => texts(),
        };
        let pipelines = texts.into_iter()
            .map(|(kernel, stage, entry, text)| {
                (stage, waves::pipeline_of(d, &self.pipeline_layouts[stage], &format!("{}-hit-{kernel}", self.name),
                    entry, &wide::source(&text, width)))
            })
            .collect();
        Self { name: self.name, cells: self.cells.clone(), layouts: self.layouts.clone(),
            pipeline_layouts: self.pipeline_layouts.clone(), pipelines, regions: self.regions, lit_tags: self.lit_tags, #[cfg(test)] mode: self.mode }
    }

    /// One of the gather's two sets of rays.
    pub(crate) fn of(d: &wgpu::Device, shared: &Shared<'_>, cells: &Arc<Cells>, rays: &Rays,
        outputs: &[wgpu::BindGroupLayoutEntry], own: &[u32], source: &str) -> Self {
        Self::new(d, shared, cells, rays.name, outputs, own, rays.kernels(source, cells.regions() && rays.regions))
    }

    pub(crate) fn active(&self) -> bool { self.cells.active() }

    pub(crate) fn cells(&self) -> &Cells { &self.cells }

    /// Room to list every one of `rays`. `own` are the outputs and the rays'
    /// buffers per parity.
    pub(crate) fn targets(&self, d: &wgpu::Device, rays: u64, own: &[Vec<wgpu::BindGroupEntry<'_>>]) -> Targets {
        use wgpu::BufferUsages as U;
        let slots = buffer(d, "Lumen hit slots", 4 * rays, U::STORAGE | U::COPY_SRC);
        let list = buffer(d, "Lumen lit rays", 24 + 4 * rays, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let groups = buffer(d, "Lumen lit groups", 24, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen lit groups reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1, 0, 1, 1]),
            usage: U::COPY_SRC,
        });
        let c = &self.cells;
        let light = [(SLOTS, &slots), (LIST, &list), (CELLS, &c.cells)];
        let place = [(GROUPS, &groups), (TAGS, &c.tags), (CLAIMS, &c.claims), (USED, &c.used)];
        let bind = own.iter().map(|own| {
            [0, 1].map(|stage: usize| {
                let mut entries = own.clone();
                let tags = Some((TAGS, &c.tags)).filter(|_| stage != 0 && self.lit_tags);
                entries.extend(light.iter().chain(place.iter().filter(|_| stage == 0)).copied().chain(tags).map(|(binding, buffer)| {
                    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
                }));
                if let Some(r) = c.regions.as_ref().filter(|_| self.regions) {
                    entries.push(wgpu::BindGroupEntry { binding: REGIONS, resource: r.table.as_entire_binding() });
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen hit cache"),
                    layout: &self.layouts[stage],
                    entries: &entries,
                })
            })
        }).collect();
        Targets { rays, list, groups, reset, bind, lit: Counts::new(d) }
    }

    /// Every kernel after the one that traced the rays, with groups 0, 1 and 3
    /// already set. `rays` holds the groups that the set's rays take.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, rays: &wgpu::Buffer) {
        if self.name == PROBES.name {
            self.cells.world.lock().unwrap().submitted();
        }
        const SWEEP: usize = 5;
        if self.pipelines.len() > SWEEP + 2 {
            // the verdicts on the last frames, before this frame's rays ask
            self.set(pass, t, parity, SWEEP + 1);
            pass.dispatch_workgroups(1, 1, 1);
            self.set(pass, t, parity, SWEEP + 2);
            pass.dispatch_workgroups(REGION_COUNT / 64, 1, 1);
        }
        if self.pipelines.len() > SWEEP {
            self.set(pass, t, parity, SWEEP);
            pass.dispatch_workgroups(CELL_COUNT / SWEEPS / 64, 1, 1);
        }
        self.run(pass, t, parity, [(rays, 0), (rays, 0), (&t.groups, 0), (&t.groups, 12), (rays, 0)]);
    }

    fn set(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, kernel: usize) {
        let (stage, pipeline) = &self.pipelines[kernel];
        pass.set_bind_group(2, &t.bind[parity][*stage], &[]);
        pass.set_pipeline(pipeline);
    }

    /// The first `N` kernels, each over the groups that a buffer holds at a place.
    pub(crate) fn run<const N: usize>(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize,
        groups: [(&wgpu::Buffer, u64); N]) {
        for (kernel, (groups, offset)) in groups.into_iter().enumerate() {
            self.set(pass, t, parity, kernel);
            pass.dispatch_workgroups_indirect(groups, offset);
        }
    }

    /// The hits and misses of a recent frame that were lit in full, read back
    /// without waiting and logged now and then.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<[u32; 2]> {
        let world = observe_cells(self.name).then(|| self.cells.world.lock().unwrap());
        let tag = world.as_ref().map(|w| w.current);
        let mut log = false;
        let (source, words) = t.lit.read_tagged(enc, &t.list, tag, |_| log = true)?;
        let [hits, misses] = match world {
            Some(mut w) => w.observe(usize::from(self.name == RECEIVERS.name), source?, words)?,
            None => [words[0], words[1]],
        };
        if log {
            eprintln!("{} hit cache: {hits} hits and {misses} misses lit in full, room for {} rays", self.name, t.rays);
        }
        Some([hits, misses])
    }
}

#[cfg(test)]
impl Targets {
    /// How many hits and misses are to be lit in full, and their rays.
    pub(crate) fn list(&self) -> &wgpu::Buffer { &self.list }
}

#[cfg(test)]
impl Cells {
    pub(crate) fn reads(&self) -> [Option<[u32; 4]>; 2] {
        self.world.lock().unwrap().reads.map(|set| set.map(|s| [s.frame, s.writers, s.shared, s.retained]))
    }

    /// The tags and the cells.
    pub(crate) fn table(&self) -> [&wgpu::Buffer; 2] { [&self.tags, &self.cells] }
}

/// (tests) What the cache does inside a test's body.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TestMode {
    Cells,
    /// Every hit is lit in full, so the result is the waves'.
    AllInFull,
}

#[cfg(test)]
thread_local! {
    static MODE: std::cell::Cell<Option<TestMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// The text before: every lit ray asks the tap, for the test that compares the bits.
    pub(crate) static TAP_ALWAYS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn test_mode() -> Option<TestMode> { MODE.with(std::cell::Cell::get) }

#[cfg(test)]
pub(crate) fn with_test_mode<R>(mode: TestMode, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<TestMode>);
    impl Drop for Restore {
        fn drop(&mut self) { MODE.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(MODE.with(|s| s.replace(Some(mode))));
    body()
}

#[test]
fn view_sources_previous_image_shares_edits_but_not_history_clocks() {
    use crate::sky::GpuLight;
    let lamp = GpuLight {
        pos: [1., 3., 1.], intensity: 200., color: [1., 0.6, 0.25], range: 8.,
        ..Default::default()
    };
    let moved = GpuLight { pos: [4., 3., 1.], ..lamp };
    let mut gi = ViewLightHistory::default();
    let mut reflection = ViewLightHistory::default();
    let mut world = World::default();
    let mut draw = |lights, room, reflect: bool| {
        let view = ViewSources::new(LocalSources::default());
        let gi_sources = view.resolve(false, false, true, || (GpuLight::editor_sources(lights), room));
        let gi_result = gi.previous(gi_sources, Some(1), |_| true);
        let reflection_result = reflect.then(|| {
            let sources = view.resolve(false, false, true, || panic!("read the sky twice"));
            reflection.previous(sources, Some(2), |_| true)
        });
        // Neither the ray cache nor a pass with no previous image can see
        // a primary-only edit, even after a screen consumer read the sky.
        assert!(!world.change_lights(view.rays.clone()));
        let unlit = view.resolve(false, false, false, || unreachable!());
        assert!(unlit.editor.is_none() && unlit.room == 0);
        (gi_result, reflection_result)
    };
    let edit = Err("editor lights changed");
    let switched = Err("room lights changed");
    assert_eq!(draw(vec![], 0, true), (Ok(1), Some(Ok(2))));
    assert_eq!(draw(vec![lamp], 0, true), (edit, Some(edit)));
    assert_eq!(draw(vec![lamp], 0, true), (Ok(1), Some(Ok(2))));
    assert_eq!(draw(vec![moved], 0, false), (edit, None));
    assert_eq!(draw(vec![moved], 0, true), (Ok(1), Some(edit)));
    assert_eq!(draw(vec![moved], 1, true), (switched, Some(switched)));
    assert_eq!(draw(vec![], 2, true), (edit, Some(edit)));
    assert_eq!(draw(vec![], 2, true), (Ok(1), Some(Ok(2))));
}

#[test]
fn view_sources_previous_image_skips_ineligible_and_already_observed_reads() {
    let view = ViewSources::new(LocalSources { editor: None, room: 8 });
    for (regional, rays, previous, expected) in [
        (true, true, true, 0), (true, false, true, 0), (false, false, false, 0),
        (false, true, false, 8), (false, true, true, 8),
    ] {
        let source = view.resolve(regional, rays, previous, || panic!("unexpected sky read"));
        assert_eq!(source.room, expected);
    }
    assert!(view.image.get().is_none());
}

#[test]
fn lumen_world_cache_room_switch_rejects_held_hits_before_gather() {
    let mut world = World::default();
    let room = |revision| LocalSources { room: revision, editor: None };
    assert!(!world.change_lights(room(3)));
    assert_eq!(world.begin(0, 1, Some(7)), Some("first frame"));
    world.submitted();
    let old = world.current;
    let answer = [2, 4, 2, 1, 0, 1];
    assert_eq!(world.observe(0, old, answer), Some([2, 4]));
    assert!(world.change_lights(room(4)));
    assert!(!world.written && world.reads.iter().all(Option::is_none));
    assert_eq!(world.observe(0, old, answer), None);
    // A skipped gather and another switch need only one physical clear.
    assert!(!world.change_lights(room(5)));
    assert_eq!(world.begin(1, 2, Some(7)), Some("room lights changed"));
    assert_eq!(world.current.generation, old.generation + 1);
    assert_eq!(world.observe(0, old, answer), None);
    assert_eq!(world.editor_resets, 0);
    assert!(world.last_editor_reset.is_none());
    assert!(!world.change_lights(room(5)));
    assert_eq!(world.begin(2, 3, Some(7)), None);
}

#[test]
fn lumen_world_cache_tracks_effective_editor_lights_and_rejects_late_answers() {
    use crate::sky::GpuLight;
    let source = GpuLight {
        pos: [1., 3., 1.], intensity: 200., color: [1., 0.6, 0.25], range: 8.,
        ..Default::default()
    };
    let off = GpuLight { intensity: 0., ..source };
    let moved = GpuLight { pos: [1., 3., 2.], ..source };
    let dimmed = GpuLight { intensity: 100., ..moved };
    let tinted = GpuLight { color: [0.3, 0.5, 1.], ..dimmed };
    let ranged = GpuLight { range: 4., ..tinted };
    let mut world = World::default();
    let edit = |world: &mut World, lights| world.change_lights(LocalSources {
        editor: GpuLight::editor_sources(lights), room: 0,
    });
    assert!(!edit(&mut world, vec![off]));
    assert!(!edit(&mut world, vec![source]));
    assert_eq!(world.begin(0, 1, Some(7)), Some("first frame"));
    world.submitted();
    let first = world.current;
    // Re-uploaded equal values and an unpowered neighbour keep the same history.
    assert!(!edit(&mut world, vec![off, source]));
    assert!(!edit(&mut world, vec![source]));
    assert_eq!(world.begin(1, 2, Some(7)), None);
    world.submitted();
    assert_eq!(world.observe(0, first, [3, 4, 2, 1, 2, 0]), Some([3, 4]));
    assert_eq!(world.editor_resets, 0);
    assert!(world.last_editor_reset.is_none());
    for lights in [vec![moved], vec![dimmed], vec![tinted], vec![ranged], vec![], vec![ranged], vec![off]] {
        let old = world.current;
        let answer = [2, 4, old.frame + 1, 1, 0, 1];
        assert!(edit(&mut world, lights.clone()));
        assert!(!world.written && world.reads.iter().all(Option::is_none));
        assert_eq!(world.observe(0, old, answer), None);
        assert!(!edit(&mut world, lights));
        assert_eq!(world.begin(old.frame, old.frame + 1, Some(7)), Some("editor lights changed"));
        assert_eq!(world.observe(0, old, answer), None);
        assert_eq!(world.current.generation, old.generation + 1);
        world.submitted();
    }
    assert_eq!((world.cold, world.warm), (8, 1));
    let last = world.current;
    assert_eq!(world.begin(last.frame, last.frame + 1, Some(7)), None);
    assert_eq!(world.begin(last.frame + 1, last.frame + 2, Some(8)), Some("static scene changed"));
    assert_eq!(world.editor_resets, 7);
    let entry = world.last_editor_reset.unwrap();
    assert_eq!((entry.generation, entry.frame), (last.generation, last.frame));
}

#[test]
fn lumen_world_cache_reads_do_not_cross_cuts_or_scene_edits() {
    let mut world = World::default();
    world.begin(0, 1, Some(7));
    let first = world.current;
    let packet = [3, 4, 2, 1, 2, 0];
    world.begin(1, 2, Some(7));
    assert_eq!(world.observe(0, first, packet), Some([3, 4]));
    assert_eq!(world.reads[0].unwrap().frame, 1);
    world.begin(2, 3, Some(8));
    let edited = world.current;
    assert_eq!(world.observe(0, first, packet), None);
    assert!(world.reads[0].is_none());
    world.begin(3, 1, Some(8));
    assert_eq!(world.observe(1, edited, [3, 4, 4, 1, 2, 0]), None);
    assert!(world.reads[1].is_none());
}

#[test]
fn lumen_world_cache_repeated_frame_numbers_do_not_revive_old_copies() {
    let mut world = World::default();
    let packet = [7, 6, 2, 4, 8, 0];
    world.begin(0, 1, Some(7));
    let old = world.current;
    world.begin(1, 1, Some(7));
    let fresh = world.current;
    assert_eq!(world.observe(0, old, packet), None);
    assert_eq!(world.observe(1, fresh, packet), Some([7, 6]));
    assert!(world.reads[0].is_none());
    assert_eq!(world.reads[1].unwrap().frame, 1);
    world.begin(1, 2, Some(7));
    // A callback for the earlier frame one could also arrive after the cut.
    assert_eq!(world.observe(1, old, packet), None);
    assert!(world.reads[1].is_none());
    assert_eq!(world.observe(0, fresh, packet), Some([7, 6]));
    assert_eq!(world.reads[0].unwrap().frame, 1);
    world.begin(2, 4, Some(7));
    assert_eq!(world.observe(0, fresh, packet), None);
}

#[test]
fn lumen_world_cache_checks_full_source_age_and_wrapped_shader_stamp() {
    let mut world = World::default();
    let wrap = 1 << 23;
    world.begin(0, wrap - 1, None);
    let before = world.current;
    world.begin(wrap - 1, wrap, None);
    let after = world.current;
    assert_eq!(world.observe(0, before, [1, 0, wrap, 1, 0, 0]), Some([1, 0]));
    for frame in wrap + 1..=wrap + 4 {
        world.begin(frame - 1, frame, None);
    }
    for bad in [[1, 0, wrap + 1, 1, 0, 0], [1, 0, 0, 0, 0, 4], [1, 0, 1, 2, 0, 0], [1, 0, 1, 0, 0, 0]] {
        assert_eq!(world.observe(0, after, bad), None);
    }
    assert_eq!(world.observe(0, after, [3, 5, 0, 0, 0, 0]), Some([3, 5]));
    assert!(world.reads[0].is_none());
    let retained = [0, 3, 1, 0, 0, 5];
    assert_eq!(world.observe(0, after, retained), Some([0, 3]));
    assert_eq!(world.reads[0].unwrap().frame, wrap);
    world.begin(wrap + 4, wrap + 5, None);
    assert_eq!(world.observe(0, after, retained), None);
    assert!(world.reads[0].is_none());
}

#[test]
fn lumen_world_cache_absent_pass_has_no_observation_clock() {
    let report = lumen_world_cache_status(None, false);
    assert_eq!(report["active"], false);
    for key in ["observation_epoch", "observation_frame", "cell_answers"] {
        assert_eq!(report.get(key), Some(&serde_json::Value::Null));
    }
}

#[test]
fn lumen_world_cache_grid_requires_a_current_probe_submission() {
    let mut world = World::default();
    let probes = Some((1, true));
    world.begin(0, 1, Some(10));
    assert!(!world.available(true, probes, 1));
    world.submitted();
    assert!(world.available(true, probes, 1));
    assert!(!world.available(false, probes, 1));
    assert!(!world.available(true, None, 1));
    assert!(!world.available(true, Some((1, false)), 1));
    assert!(!world.available(true, Some((2, true)), 1));
    assert!(!world.available(true, Some((2, true)), 2));
    // A cut can repeat frame one. The old dispatch cannot serve the new view.
    world.begin(1, 1, Some(10));
    assert!(!world.available(true, probes, 1));
    world.submitted();
    assert!(world.change_lights(LocalSources { room: 3, ..Default::default() }));
    assert!(!world.available(true, probes, 1));
}

#[test]
fn lumen_world_cache_counts_only_dispatched_frames() {
    let mut world = World::default();
    assert!(world.begin(0, 1, Some(10)).is_some());
    world.submitted();
    world.submitted();
    assert!(world.begin(1, 2, Some(10)).is_none());
    world.submitted();
    assert!(world.begin(2, 3, Some(11)).is_some());
    world.submitted();
    assert!(world.begin(3, 5, Some(11)).is_some());
    assert!(!world.written);
    assert_eq!((world.cold, world.warm), (2, 1));
}
