//! (BU7 / IN7, `--shop-depth`, off by default) The room behind an authored
//! storefront: the skyline towers' ground arcades (skyline.rs
//! `emit_ground_arcade`) draw their shop glass as clear float glass over a lit
//! sales floor, seen through the pane by the ray into the room
//! (landmarks_surface.wgsl `lm_shopfront`). Without the switch the glass is
//! the dark tinted wall it was.
//!
//! Every number here is a published standard, a physical constant or a
//! catalogue dimension, named per constant; the two marked INFERRED are
//! design-practice choices inside a published range.

/// The surface tag of a storefront pane (eo-render landmarks.rs `detail_surface_tag`).
pub const SURFACE: &str = "lm-shopfront";

/// Maintained horizontal illuminance on a shop's sales floor (lux): EN 12464-1
/// (lighting of indoor work places), the retail premises table, "sales area": Em = 300 lx.
pub const SALES_FLOOR_LUX: f64 = 300.0;

/// Maintained illuminance of an entrance hall (lux): EN 12464-1, the general
/// areas inside buildings table, "entrance halls": Em = 100 lx. An office,
/// hotel or residential tower's arcade lobby is lit to this, not to a shop's 300.
pub const LOBBY_LUX: f64 = 100.0;

/// Reflectances of the room's surfaces, the middle of EN 12464-1's useful
/// ranges (EN 12464-1:2011 section 4.2.2: ceiling 0.7-0.9, walls 0.5-0.8, floor 0.2-0.4).
pub const CEILING_RHO: f64 = 0.8;
pub const WALL_RHO: f64 = 0.65;
pub const FLOOR_RHO: f64 = 0.3;

/// The ceiling's illuminance as the floor's first bounce: two large parallel
/// planes exchange all their flux, so E_ceiling = rho_floor x E_floor.
pub fn ceiling_lux() -> f64 {
    FLOOR_RHO * SALES_FLOOR_LUX
}

/// Vertical illuminance on shelf faces and walls under a large uniform
/// luminous ceiling: a vertical plane sees half of it (view factor 1/2), so
/// E_v = E_h / 2.
pub fn vertical_lux() -> f64 {
    SALES_FLOOR_LUX * 0.5
}

/// The suspended ceiling's module: 2 x 2 ft lay-in tiles (ASTM C635 / E580 grid, 24 in = 0.6096 m).
pub const CEILING_TILE_M: f64 = 0.6096;
/// Recessed 2 x 4 ft troffers (0.6096 x 1.2192 m) on an 8 x 8 ft layout (2.4384 m):
/// the common US lay-in luminaire and the spacing that keeps its spacing
/// criterion near 1.2 at a 2.7-3 m ceiling. INFERRED (design practice).
pub const TROFFER_W_M: f64 = 0.6096;
pub const TROFFER_L_M: f64 = 1.2192;
pub const TROFFER_PITCH_M: f64 = 2.4384;
/// Utilisation factor of a lay-in troffer layout in a shop of these
/// reflectances (CIBSE / IES lumen-method tables: 0.5-0.7 for room index 1.5-3).
/// INFERRED (middle of the published range).
pub const UTILISATION: f64 = 0.6;

/// A troffer's lens luminance (cd/m2) that gives the sales floor its
/// illuminance by the lumen method: E = UF x pi L x (lens area / ceiling area).
pub fn troffer_luminance() -> f64 {
    let share = TROFFER_W_M * TROFFER_L_M / (TROFFER_PITCH_M * TROFFER_PITCH_M);
    SALES_FLOOR_LUX / (UTILISATION * std::f64::consts::PI * share)
}

/// Gondola shelving (retail fixture catalogues, e.g. the 4 ft section, 54 in
/// island and 84 in wall heights, a 4-6 in base deck): section width, the
/// island and wall heights, the base deck and the shelf pitch (12-16 in; 14 in here).
pub const SECTION_M: f64 = 1.2192;
pub const ISLAND_H_M: f64 = 1.3716;
pub const WALL_H_M: f64 = 2.1336;
pub const BASE_DECK_M: f64 = 0.1524;
pub const SHELF_PITCH_M: f64 = 0.3556;
/// Sections a run, and the cross aisle between runs: 5 ft (1.524 m), above
/// the 36 in accessible route (2010 ADA Standards 403.5.1).
pub const RUN_SECTIONS: f64 = 4.0;
pub const AISLE_M: f64 = 1.524;

/// Clear soda-lime float glass: n = 1.52 gives a normal-incidence reflectance
/// ((n-1)/(n+1))^2 = 0.0426; visible transmittance of 6 mm clear float 0.88
/// (glass makers' data sheets for 6 mm clear float, LT 88 %).
pub const GLASS_N: f64 = 1.52;
pub const GLASS_TV: f64 = 0.88;

pub fn glass_f0() -> f64 {
    let r = (GLASS_N - 1.0) / (GLASS_N + 1.0);
    r * r
}

/// The stock's colours: the 24 patches of the ColorChecker Classic chart
/// (the published sRGB values of its measured reflectances, BabelColor
/// averages), a measured set of everyday surface colours from skin and foliage
/// to saturated inks. sRGB bytes (`linear` decodes them).
pub const STOCK_SRGB: [[u8; 3]; 24] = [
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
];

/// Painted steel shelving (light grey enamel): the chart's neutral 6.5 patch.
pub const SHELF_SRGB: [u8; 3] = [160, 160, 160];

fn lin(c: u8) -> f64 {
    let s = c as f64 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

pub fn linear(c: [u8; 3]) -> [f64; 3] {
    [lin(c[0]), lin(c[1]), lin(c[2])]
}

/// The room behind one tower's arcade glass: its floor (the street at the
/// building's base, world y), its ceiling (the lintel's soffit) and its depth
/// (2 x area / perimeter of the lobby plan: the half width of a long
/// rectangle, so the back wall stands about at the core).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    pub floor_y: f64,
    pub ceiling_y: f64,
    pub depth_m: f64,
    /// The share of the front that is shops (the rest a lobby), and the
    /// length of one tenancy along it (`split`; 0: one kind for the whole front).
    pub shop_share: f64,
    pub segment_m: f64,
}

/// What the building record says stands behind the arcade: its ground-floor
/// lobby (office, hotel, residential), its ground-floor units and frontage,
/// its use. The front is split evenly among the lobby and the units (INFERRED:
/// the record counts them, not their widths); a front with no lobby and no
/// units is a shop if the building's use is retail, else a lobby.
pub fn split(lobby: Option<&str>, units: u32, frontage_m: Option<f64>, use_: Option<&str>) -> (f64, f64) {
    let has_lobby = lobby.is_some();
    let (shops, parts) = match (has_lobby, units) {
        (true, 0) => (0.0, 1.0),
        (true, u) => (u as f64, u as f64 + 1.0),
        (false, 0) => (if use_ == Some("retail") { 1.0 } else { 0.0 }, 1.0),
        (false, u) => (u as f64, u as f64),
    };
    let seg = frontage_m.filter(|f| *f > 0.0 && parts > 1.0).map(|f| f / parts).unwrap_or(0.0);
    (shops / parts, seg)
}

pub fn room_depth(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    let (mut a, mut p) = (0.0, 0.0);
    for i in 0..n {
        let (u, v) = (ring[i], ring[(i + 1) % n]);
        a += u[0] * v[1] - v[0] * u[1];
        p += (v[0] - u[0]).hypot(v[1] - u[1]);
    }
    if p <= 0.0 {
        return 0.0;
    }
    (a * 0.5).abs() * 2.0 / p
}

/// One arcade's glazing as the tower drew it (skyline.rs `emit_ground_arcade`):
/// the room, the glass's sill and head, and each edge of the lobby ring with
/// the number of mullion bays it was divided into.
#[derive(Clone, Debug, PartialEq)]
pub struct Front {
    pub room: Room,
    pub sill_y: f64,
    pub head_y: f64,
    pub edges: Vec<([f64; 2], [f64; 2], usize)>,
}

/// How a front was divided (the counter the log prints).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layout {
    pub bays: usize,
    pub tenancies: usize,
    pub lobbies: usize,
    /// Demising walls: one at each end of every walled tenancy.
    pub walls: usize,
    /// Bays of open edges (no demising walls: `meshes`).
    pub open_bays: usize,
}

/// The largest tenancy, in bays, the pane's code carries (`b` byte: 16 x (bays - 1) + start + 1).
pub const MAX_TENANCY_BAYS: usize = 15;

/// Divide the front into tenancies and write its glass, a quad a mullion bay.
///
/// Tenancies stand bay by bay inside each edge (a demising wall meets the
/// glass on a mullion line, as tenant partitions meet a storefront on its
/// mullions): an edge holds `round(len / segment)` of them (one when
/// `segment_m` is 0), never more than its bays. Lobbies take the share of
/// tenancies the record's split leaves (`1 - shop_share`), evenly along the
/// front, at least one when there is a lobby and a shop; the rest are shops.
///
/// Each vertex's colour is the pane's code, not a colour (the shader
/// `lm_shopfront` reads it and draws the glass clear): red runs 0 to 1 across
/// the bay, green is the bay's width in decimetres, blue is
/// `16 x (tenancy bays - 1) + bays before this one in the tenancy + 1` (0 on an open edge), each
/// a linear value whose sRGB byte (eo-render `pack_colour`) is the number.
/// Returns the shop glass, the lobby glass and the layout.
pub fn meshes(name: &str, f: &Front, shop_share: f64, segment_m: f64) -> (crate::geometry::MeshArrays, crate::geometry::MeshArrays, Layout) {
    use crate::geometry::MeshArrays;
    let mut shop = MeshArrays::new(&format!("{name}:shop-glass"));
    let mut lobby = MeshArrays::new(&format!("{name}:lobby-glass"));
    // An edge too short to hold a tenancy of its own (under half the record's tenancy length; with
    // no record split, any edge of a plan of more than 8 edges, the arcade's faceted or curved
    // plans) is open: its glass shows the room with no demising walls, in its neighbour's kind.
    let rectilinear = f.edges.len() <= 8;
    let per_edge: Vec<usize> = f
        .edges
        .iter()
        .map(|&(p, q, bays)| {
            let len = (q[0] - p[0]).hypot(q[1] - p[1]);
            let n = if segment_m > 0.5 {
                if len < 0.5 * segment_m { 0 } else { (len / segment_m).round() as usize }
            } else {
                usize::from(rectilinear)
            };
            if n == 0 { 0 } else { n.clamp(1, bays.max(1)).max(bays.max(1).div_ceil(MAX_TENANCY_BAYS)) }
        })
        .collect();
    let total: usize = per_edge.iter().sum::<usize>().max(1);
    let lobbies = if shop_share >= 1.0 {
        0
    } else if shop_share <= 0.0 {
        total
    } else if total == 1 {
        usize::from(shop_share < 0.5)
    } else {
        (((1.0 - shop_share) * total as f64).round() as usize).clamp(1, total - 1)
    };
    let is_lobby = |i: usize| (0..lobbies).any(|k| ((k as f64 + 0.5) * total as f64 / lobbies as f64).floor() as usize == i);
    let walled: usize = per_edge.iter().sum();
    let mut lay = Layout { tenancies: total, lobbies, walls: 2 * walled, ..Default::default() };
    let mut ti = 0usize;
    for (&(p, q, bays), &nt) in f.edges.iter().zip(&per_edge) {
        let bays = bays.max(1);
        let (dx, dz) = (q[0] - p[0], q[1] - p[1]);
        let bay_w = dx.hypot(dz) / bays as f64;
        let g = lin((bay_w * 10.0).round().clamp(1.0, 255.0) as u8);
        // an open edge: one run of bays, code 0, in the last tenancy's kind
        let runs: Vec<(usize, usize, usize)> = if nt == 0 {
            vec![(0, bays, ti.saturating_sub(1))]
        } else {
            (0..nt).map(|k| (k * bays / nt, (k + 1) * bays / nt, ti + k)).collect()
        };
        for (b0, b1, t) in runs {
            let mesh = if is_lobby(t) { &mut lobby } else { &mut shop };
            for j in b0..b1 {
                let b = if nt == 0 { 0.0 } else { lin((16 * (b1 - b0 - 1) + (j - b0) + 1) as u8) };
                let (u0, u1) = (j as f64 / bays as f64, (j + 1) as f64 / bays as f64);
                let a = [p[0] + dx * u0, p[1] + dz * u0];
                let c = [p[0] + dx * u1, p[1] + dz * u1];
                // a-b-c-d counter-clockwise from outside, as `MeshArrays::prism` winds an oriented ring;
                // the bay's far side (b, c) carries red 1
                let v0 = mesh.vertex_count() as usize;
                mesh.quad([a[0], f.sill_y, a[1]], [c[0], f.sill_y, c[1]], [c[0], f.head_y, c[1]], [a[0], f.head_y, a[1]], [0.0, g, b]);
                for v in [v0 + 1, v0 + 2] {
                    mesh.colors[3 * v] = 1.0;
                }
                lay.bays += 1;
                lay.open_bays += usize::from(nt == 0);
            }
        }
        ti += nt;
    }
    (shop, lobby, lay)
}

/// The chromaticity of a lamp of correlated colour temperature `t` (K), in
/// linear sRGB at luminance 1: the Planckian locus by Kim et al.'s cubic
/// spline (2002; x for 1667-4000 K, y for 2222-4000 K), XYZ at Y = 1, and
/// IEC 61966-2-1's XYZ to linear sRGB matrix.
pub fn cct_rgb(t: f64) -> [f64; 3] {
    let t = t.clamp(2222.0, 4000.0);
    let x = -0.266_123_9e9 / (t * t * t) - 0.234_358_9e6 / (t * t) + 0.877_695_6e3 / t + 0.179_910;
    let y = -0.954_947_6 * x * x * x - 1.374_185_93 * x * x + 2.091_370_15 * x - 0.167_488_67;
    let (cx, cy, cz) = (x / y, 1.0, (1.0 - x - y) / y);
    [
        3.240_454_2 * cx - 1.537_138_5 * cy - 0.498_531_4 * cz,
        -0.969_266_0 * cx + 1.876_010_8 * cy + 0.041_556_0 * cz,
        0.055_643_4 * cx - 0.204_025_9 * cy + 1.057_225_2 * cz,
    ]
}

/// The tenancies' lamps: ANSI C78.377's nominal CCTs of 3000, 3500 and 4000 K,
/// in EN 12464-1's warm and intermediate colour-appearance groups.
pub const LAMP_CCT_K: [f64; 3] = [3000.0, 3500.0, 4000.0];

/// The tenancies' floors: EN 12464-1's useful floor reflectance range (0.2-0.4), its ends and middle.
pub const FLOOR_RHO_SET: [f64; 3] = [0.2, 0.3, 0.4];

/// The pane's material: clear glass over the room (`floorY`, `ceilingY`, `depthM`).
pub fn material(room: Room) -> crate::data::Material {
    crate::data::Material {
        roughness: 0.02,
        metalness: 0.0,
        env_class: "facade-glass".into(),
        surface: Some(SURFACE.into()),
        draw: None,
        wire: false,
        surface_options: Some(serde_json::json!({ "floorY": room.floor_y, "ceilingY": room.ceiling_y, "depthM": room.depth_m, "shopShare": room.shop_share, "segmentM": room.segment_m })),
    }
}

/// The shader's constants (eo-render landmarks.rs appends them).
pub fn wgsl() -> String {
    let stock: Vec<String> = STOCK_SRGB.iter().map(|&c| {
        let l = linear(c);
        format!("vec3<f32>({:.5}, {:.5}, {:.5})", l[0], l[1], l[2])
    }).collect();
    let shelf = linear(SHELF_SRGB);
    let mean = STOCK_SRGB.iter().map(|&c| linear(c)).fold([0.0; 3], |a, l| [a[0] + l[0] / 24.0, a[1] + l[1] / 24.0, a[2] + l[2] / 24.0]);
    format!(
        "\n// generated by eo-landmarks shopfront.rs (`--shop-depth`)\nconst LM_SHOP_ON: bool = {};\nconst LM_SHOP_E_FLOOR: f32 = {:.3};\nconst LM_SHOP_E_LOBBY: f32 = {:.3};\nconst LM_SHOP_E_CEIL: f32 = {:.3};\nconst LM_SHOP_E_VERT: f32 = {:.3};\nconst LM_SHOP_RHO_C: f32 = {:.3};\nconst LM_SHOP_RHO_W: f32 = {:.3};\nconst LM_SHOP_RHO_F: f32 = {:.3};\nconst LM_SHOP_TILE_M: f32 = {:.4};\nconst LM_SHOP_TROFFER: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\nconst LM_SHOP_TROFFER_CD: f32 = {:.1};\nconst LM_SHOP_SECTION_M: f32 = {:.4};\nconst LM_SHOP_ISLAND_M: f32 = {:.4};\nconst LM_SHOP_WALL_M: f32 = {:.4};\nconst LM_SHOP_DECK_M: f32 = {:.4};\nconst LM_SHOP_PITCH_M: f32 = {:.4};\nconst LM_SHOP_RUN: f32 = {:.1};\nconst LM_SHOP_AISLE_M: f32 = {:.4};\nconst LM_SHOP_F0: f32 = {:.5};\nconst LM_SHOP_TV: f32 = {:.3};\nconst LM_SHOP_SHELF: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\nconst LM_SHOP_STOCK_MEAN: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\nconst LM_SHOP_STOCK: array<vec3<f32>, 24> = array<vec3<f32>, 24>({});\n",
        crate::features::shop_depth(),
        SALES_FLOOR_LUX, LOBBY_LUX, ceiling_lux(), vertical_lux(), CEILING_RHO, WALL_RHO, FLOOR_RHO, CEILING_TILE_M,
        TROFFER_W_M, TROFFER_L_M, TROFFER_PITCH_M, troffer_luminance(),
        SECTION_M, ISLAND_H_M, WALL_H_M, BASE_DECK_M, SHELF_PITCH_M, RUN_SECTIONS, AISLE_M,
        glass_f0(), GLASS_TV, shelf[0], shelf[1], shelf[2], mean[0], mean[1], mean[2], stock.join(", "),
    ) + &format!(
        "const LM_SHOP_CCT: array<vec3<f32>, 3> = array<vec3<f32>, 3>({});\nconst LM_SHOP_RHO_F_SET: vec3<f32> = vec3<f32>({:.3}, {:.3}, {:.3});\n",
        LAMP_CCT_K.iter().map(|&t| { let c = cct_rgb(t); format!("vec3<f32>({:.5}, {:.5}, {:.5})", c[0], c[1], c[2]) }).collect::<Vec<_>>().join(", "),
        FLOOR_RHO_SET[0], FLOOR_RHO_SET[1], FLOOR_RHO_SET[2],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shop_photometry_follows_its_sources() {
        // F0 of n = 1.52 glass
        assert!((glass_f0() - 0.0426).abs() < 1e-3);
        // the lumen method: 300 lx from troffers covering 1/8 of the ceiling at UF 0.6
        let l = troffer_luminance();
        assert!((l - 1273.0).abs() < 2.0, "troffer {l}");
        assert!((ceiling_lux() - 90.0).abs() < 1e-9 && (vertical_lux() - 150.0).abs() < 1e-9);
        // a 20 x 10 m lobby: 2A/P = 400/60
        let d = room_depth(&[[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]);
        assert!((d - 400.0 / 60.0).abs() < 1e-9);
        // the record's front: a hotel lobby and 9 units over 344 m; an office lobby alone; retail alone
        let (sh, seg) = split(Some("hotel"), 9, Some(344.3), Some("hotel"));
        assert!((sh - 0.9).abs() < 1e-9 && (seg - 34.43).abs() < 1e-9);
        assert_eq!(split(Some("office"), 0, Some(80.0), Some("office")), (0.0, 0.0));
        assert_eq!(split(None, 0, None, Some("retail")), (1.0, 0.0));
        // the Planckian locus: 3000 K is warm (red over blue), 4000 K less so, both at luminance 1
        let (w3, w4) = (cct_rgb(3000.0), cct_rgb(4000.0));
        let lum = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!((lum(w3) - 1.0).abs() < 1e-3 && (lum(w4) - 1.0).abs() < 1e-3);
        assert!(w3[0] / w3[2] > w4[0] / w4[2] && w4[0] / w4[2] > 1.2, "{w3:?} {w4:?}");
        let w = wgsl();
        assert!(w.contains("LM_SHOP_CCT: array<vec3<f32>, 3>"));
        assert!(w.contains("LM_SHOP_STOCK: array<vec3<f32>, 24>") && w.contains("const LM_SHOP_ON: bool"));
    }

    #[test]
    fn tenancies_meet_the_glass_on_mullions() {
        let room = Room { floor_y: 0.0, ceiling_y: 5.0, depth_m: 15.0, shop_share: 1.0, segment_m: 0.0 };
        // a 36 m front in 10 bays and a 12 m return in 4
        let f = Front { room, sill_y: 0.8, head_y: 5.0, edges: vec![([0.0, 0.0], [36.0, 0.0], 10), ([36.0, 0.0], [36.0, 12.0], 4)] };
        let byte = |v: f64| (if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 } * 255.0).round() as u32;
        // a front of shops 0.75 of it in 12 m tenancies
        let (shop, lobby, lay) = meshes("t", &f, 0.75, 12.0);
        assert_eq!((lay.bays, lay.tenancies, lay.lobbies, lay.walls, lay.open_bays), (14, 4, 1, 8, 0));
        assert_eq!(shop.vertex_count() + lobby.vertex_count(), 14 * 4);
        // every quad: red 0 then 1 across, the bay width in dm, its place in the tenancy
        let mut starts = 0;
        for m in [&shop, &lobby] {
            for q in m.colors.chunks_exact(12) {
                assert_eq!([q[0], q[3], q[6], q[9]], [0.0, 1.0, 1.0, 0.0]);
                let (g, b) = (byte(q[1]), byte(q[2]));
                assert!(g == 36 || g == 30, "bay {g} dm");
                let (bays, before) = ((b - 1) / 16 + 1, (b - 1) % 16);
                assert!(before < bays && bays <= 4);
                starts += usize::from(before == 0);
            }
        }
        assert_eq!(starts, lay.tenancies);
        // no record split: one tenancy an edge, all shops
        let (_, lobby, lay) = meshes("t", &f, 1.0, 0.0);
        assert_eq!((lay.tenancies, lay.lobbies, lobby.vertex_count()), (2, 0, 0));
        // a lobby alone
        let (shop, _, lay) = meshes("t", &f, 0.0, 0.0);
        assert_eq!((lay.lobbies, shop.vertex_count()), (2, 0));
        // 30 m tenancies: the 12 m return is under half of one, open, in the front's kind
        let (shop, lobby, lay) = meshes("t", &f, 1.0, 30.0);
        assert_eq!((lay.tenancies, lay.walls, lay.open_bays, lobby.vertex_count()), (1, 2, 4, 0));
        assert_eq!(shop.colors.chunks_exact(3).filter(|c| c[2] == 0.0).count(), 16);
    }
}
