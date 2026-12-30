//! (`--mirrored-windows`, on with `--surface-optics`, `--real-windows`, `--window-habits` and `--window-joinery`;
//! `--no-mirrored-windows`; lab toggle `mirrored_windows`) A window mirrored in another window is the
//! window that stands there: its frame, its blind or curtain, the room behind it and its lamps.
//!
//! A mirror ray that met a window across the street got one flat tone of dark glass for it, so in every
//! pane the houses opposite had grey boards where the street has sashes, blinds and rooms. The ray knew
//! the wall's material and nothing of the window. Now each building's entry in the traced scene's table
//! names the building ([`Rows`]), the glass's own bytes say which window it is, and mirrored_windows.wgsl
//! asks the functions the street's windows are drawn with (window_identity.wgsl, window_habits.wgsl,
//! window_joinery.wgsl, the glass table of rooms.wgsl) for that window. The light on it is the hit's own:
//! the window gives the share of it that its frame, its cloth and its room send back, so nothing is lit
//! that the street does not light. A window's light is worked out at the hit (one ray to the sun, and
//! the probes) and not read from the light cache, whose cells hold the light of plain glass.
//!
//! Both kinds of mirror have it: the opaque panes' pass ([`opaque`], rt_reflect.wgsl) and the see-through
//! panes' trace ([`see_through`], pane_mirror.rs).
//!
//! Not the same as in the street: an office's blinds are drawn by the same published share but not blind
//! for blind, a shop is a lit room without its goods, and a room is plain walls.

use std::collections::HashMap;

use crate::look::{ShaderFeatures, sf_select};
use crate::rt_scene::RtKey;

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--mirrored-windows", "--no-mirrored-windows"];

/// The reflectance of a room's ceiling, walls and floor: 80, 50 and 20 %, the values lighting plans use
/// where a room is not known (IES Lighting Handbook, "80/50/20").
const SURFACES: [f32; 3] = [0.8, 0.5, 0.2];
/// estimate: a window's sill over its room's floor, metres; 0.5 m are left over its head (rooms.wgsl
/// `rw_room_light` has the same 1.4 m of wall round it).
const SILL_M: f32 = 0.9;

/// A separate window request takes precedence over the surface preset.
pub fn asked(args: &[String]) -> bool {
    let last = |names: [&str; 2]| args.iter().rev().find(|a| names.contains(&a.as_str())).map(|a| a == names[0]);
    last(SWITCHES).unwrap_or_else(|| last(crate::surface_optics::SWITCHES).unwrap_or(false))
}

/// The switch, or the lab's toggle. It needs the windows it mirrors.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = HERE.get() {
        return on;
    }
    let on = *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("mirrored_windows", on)
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds.
    static HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when the traced pass can draw the reflected window layers.
pub fn applies(f: &ShaderFeatures) -> bool {
    let windows = crate::rooms::real_windows() && crate::window_joinery::on();
    #[cfg(test)]
    let windows = windows || HERE.get().is_some(); // (a test process has no such switches)
    on() && windows && f.source_lighting && f.hybrid_rooms && f.window_glass && crate::window_habits::on()
}

// ---- which building a hit is of ----

/// What a building's entry of the traced scene's table says besides: its group (facade ages, window
/// draws), its foot, and whether its frames and bars are geometry (the kit's near rung).
pub(crate) type Row = [u32; 4];
const NONE: Row = [u32::MAX, 0, 0, 0];

pub(crate) fn row(group: u32, base_y: f32, near: bool) -> Row {
    [group, base_y.to_bits(), u32::from(near), 0]
}

/// The buildings of the traced tiles, by the first vertex and index of their geometry.
#[derive(Default)]
pub(crate) struct Rows(HashMap<RtKey, HashMap<(u32, u32), Row>>);

impl Rows {
    pub fn set(&mut self, key: RtKey, rows: Vec<((u32, u32), Row)>) {
        self.0.insert(key, rows.into_iter().collect());
    }

    pub fn forget(&mut self, key: RtKey) {
        self.0.remove(&key);
    }

    /// A tile's entries of the table with their buildings after them, and how far on in the bits of
    /// `kind` above the object's own (reflected_city.rs `entries` has the far boxes' facades so).
    pub fn entries(&self, key: RtKey, mut geos: Vec<[u32; 4]>) -> Vec<[u32; 4]> {
        if let Some(rows) = self.0.get(&key) {
            let n = geos.len() as u32;
            let own: Vec<Row> = geos.iter().map(|g| rows.get(&(g[0], g[1])).copied().unwrap_or(NONE)).collect();
            geos.iter_mut().for_each(|g| g[3] |= n << 8);
            geos.extend(own);
        }
        geos
    }
}

// ---- the shaders ----

fn swap(text: &mut String, at: &str, to: &str) {
    assert_eq!(text.matches(at).count(), 1, "the mirrored windows: {at}");
    *text = text.replace(at, to);
}

/// The traced scene's hit keeps which triangle it was.
fn keep_the_hit(scene: &mut String) {
    const MATERIAL: &str = "    let m_hit = rt_fetch_mat(mi);\n";
    swap(scene, MATERIAL, &format!("{MATERIAL}    mw_tri = vec3u(h.instance_custom_data + h.geometry_index, at, mi);\n    mw_bary = h.barycentrics;\n"));
}

/// The module's code with its numbers.
fn code() -> String {
    format!(
        "\n// generated by mirrored_windows.rs\nconst MW_CEILING: f32 = {:?};\nconst MW_WALL: f32 = {:?};\nconst MW_FLOOR: f32 = {:?};\nconst MW_SILL: f32 = {SILL_M:?};\n\
         const MW_ROOM_R: f32 = {:?};\nconst MW_DAY_UNITS: f32 = {:.6e};\n{}",
        SURFACES[0], SURFACES[1], SURFACES[2], crate::rooms::RW_ROOM_R, 1.0 / eo_look::phys::lux_per_unit(),
        crate::shader_src::live_wgsl!("mirrored_windows.wgsl"),
    )
}

/// The opaque panes' pass, all of it (rt_reflect.rs `composed`).
pub(crate) fn opaque(mut text: String) -> String {
    let f = crate::look::shader_features();
    if !(applies(&f) && f.traced_windows && f.dynamic_lighting) {
        return text;
    }
    keep_the_hit(&mut text);
    const KIND: &str = "        let spec_hit = (hit.flags & (RT_F_GLASS | RT_HF_FACADE)) != (RT_F_GLASS | RT_HF_FACADE);\n";
    let bend = if text.contains("var<private> fc_spread") { " + hit.t * fc_spread" } else { "" };
    swap(&mut text, KIND, &format!("{KIND}        mw_now = mw_window(hit, o, l, (vd + hit.t) * mw_pixel(){bend});\n"));
    swap(&mut text, "rad = rr_bounced_hit(hit, o, l, spec_hit);", "rad = rr_bounced_hit(mw_lit(hit), o, l, spec_hit);");
    swap(
        &mut text,
        "    return refl * fr + rad_rig * (1.0 - fr);\n",
        "    return select(refl * fr + rad_rig * (1.0 - fr), refl * mw_now.mirror + rad_rig + mw_now.light, mw_now.found);\n",
    );
    text += &needs(&text);
    text += &code();
    text += "\n// a pixel's width a metre from the eye\nfn mw_pixel() -> f32 {\n    return 2.0 * length(look.inv_view_proj[1].xyz) / f32(rr.size.w);\n}\n";
    text
}

/// (`--one-light-cache`) The pass once it reads the light cache's cells at a hit: a window's own light is
/// worked out there, as the cell has plain glass's. Its bounced light is the world probes'; where those
/// are stopped (one_light_cache.rs `STOP`) it has the sky, as any hit without a cell.
pub(crate) fn past_the_cells(text: &mut String) {
    if text.contains("var<private> mw_now") {
        swap(text, "    if ((br_bits() & 4u) != 0u) {\n        let br_slot", "    if (mw_now.found && (br_bits() & 16u) != 0u) {\n        bounce = vec4f(0.);\n    } else if (!mw_now.found && (br_bits() & 4u) != 0u) {\n        let br_slot");
    }
}

/// The see-through panes' trace (pane_mirror.rs): `scene` the traced scene it compiles, `more` its own
/// functions. The city's shader round it has the windows' functions already.
pub(crate) fn see_through(scene: &mut String, more: &mut String) {
    if !applies(&crate::look::shader_features()) {
        return;
    }
    keep_the_hit(scene);
    const PANE: &str = "        let pane = k == 0u && (h.flags & (RT_F_GLASS | RT_HF_FACADE)) == (RT_F_GLASS | RT_HF_FACADE);\n";
    swap(more, PANE, &format!("{PANE}        if (pane) {{ mw_now = mw_window(h, from_p, dir, pm_cone.x + pm_cone.y * h.t); }}\n        let seen = pane && mw_now.found;\n        if (seen) {{ h = mw_lit(h); }}\n"));
    swap(more, "        sum += rad * (1.0 - share);\n", "        share = select(share, mw_now.mirror, seen);\n        sum += select(rad * (1.0 - share), rad + mw_now.light, seen);\n");
    *more += &code();
}

/// What mirrored_windows.wgsl calls, as the city's shader has it, for a pass that has none of it.
fn needs(text: &str) -> String {
    let habits = sf_select(&crate::window_habits::wgsl());
    let hours = sf_select(crate::building_hours::wgsl());
    let joinery = crate::window_joinery::wgsl();
    let rooms = sf_select(crate::wgsl!("rooms.wgsl"));
    let sources: [(&str, &[&str]); 6] = [
        (&hours, &["bh_key", "bh_r", "bh_hour"]),
        (crate::wgsl!("shop_rooms.wgsl"), &["SrFront"]),
        (crate::wgsl!("window_identity.wgsl"), &["WiWin", "WI_DEPTH", "wi_u", "wi_key2", "wi_along", "wi_address", "WiPane", "wi_decode", "wi_find", "wi_painted"]),
        (&habits, &[
            "WH_BARE", "WH_KINDS", "WH_BY_DAY", "WH_BY_NIGHT", "WH_SHADES", "WH_THROUGH", "WH_LUX", "WH_HOURS",
            "WhCover", "wh_cover", "wh_home_kelvin", "wh_kelvin", "wh_now", "wh_by_day",
        ]),
        (&joinery, &[
            "JN_HOME", "JN_OFFICE", "JN_SHOP", "JN_BOTTOM_MORE", "JN_PUTTY", "JN_SASH_LIP", "JN_KIT_FRAME", "JN_KIT_BAR", "JN_KIT_LAP", "JN_MULLION",
            "JN_STOREFRONT", "JN_MODULE", "JN_CAP_LIP", "JN_GASKET_M", "JN_REACH", "JN_RABBET_LIGHT", "JN_LIP_LOSS", "JN_LEAST", "JN_RAIL_AT",
            "JN_RAIL_FROM", "JN_HOME_BARS", "JN_PAINT", "JN_ALUMINIUM", "JN_GASKET",
            "JnWin", "jn_bars_below", "jn_open", "jn_lights", "jn_window", "jn_true_size",
        ]),
        (&rooms, &[
            "FG_NIGHT_WHITE_K", "FG_SOLAR_SCREENS", "FG_SCREEN_COL", "FG_SCREEN_OPEN", "fg_srgb", "fg_kelvin", "fg_lamp", "rm_ss", "rm_filtered",
            "RW_GT_ROW", "RW_GT_HOME", "RW_GT_SHOP", "RW_GT_MARKET", "RW_GT_OFFICE", "RW_GT_TINTED", "RW_GT_MIRROR",
            "RW_TA", "RW_RA", "RW_TE", "RW_RE", "RW_TF", "RW_RF", "RW_TH", "RW_RH", "RW_TI", "RW_RI",
            "RwGlass", "rw_glass_kind", "rw_glass", "rw_glass_at", "rw_angle", "rw_local", "rw_blind_drop", "rw_pleat",
        ]),
    ];
    let mut out = format!(
        "\n// (`--mirrored-windows`) the windows as the city's shader has them\nconst RM_PANE_TV_SHIFT: u32 = {}u;\nconst RW_GLASS_SETS: u32 = 0u;\n\
         // (the table of the buildings' own glass is not bound here: every building has its kind's)\n\
         fn rw_glass_set(group: u32) -> u32 {{\n    return 0u;\n}}\n",
        crate::rooms::PANE_TV_SHIFT,
    );
    for (from, names) in sources {
        for name in names {
            if item(text, name).is_none() {
                out += item(from, name).unwrap_or_else(|| panic!("the mirrored windows' {name}"));
                out.push('\n');
            }
        }
    }
    // (their own building's glass is read from a table this pass has not)
    let own = out.find("    if (glass_set != 0u) {\n").expect("rooms.wgsl `rw_glass`");
    let end = own + out[own..].find("    }\n").unwrap() + 6;
    out.replace_range(own..end, "");
    out
}

/// A constant, structure or function of `text` by its name.
fn item<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let line = |at: usize| at == 0 || text.as_bytes()[at - 1] == b'\n';
    for (head, tail) in [(format!("const {name}:"), ";\n"), (format!("const {name} ="), ";\n"), (format!("struct {name} {{"), "\n}"), (format!("fn {name}("), "\n}")] {
        if let Some((at, _)) = text.match_indices(&head).find(|(at, _)| line(*at)) {
            let len = text[at..].find(tail)? + tail.len();
            return Some(&text[at..at + len]);
        }
    }
    None
}

#[cfg(test)]
#[path = "mirrored_windows_tests.rs"]
mod tests;
