//! Stockton Tunnel South Portal (`OSM 417099350`) and Sutter-Stockton Garage
//! Level 2 cantilevered exit ramp (`OSM 28843606`), San Francisco
//! (`--no-stockton-tunnel` disables all corridor overrides and restores
//! generic structure geometry bit-for-bit).
//!
//! Real-world survey facts (6-sheet `/street-cad` blueprint):
//! - `OSM 28843606` is the Sutter-Stockton Garage (`444 Stockton St`) one-way
//!   concrete exit ramp rising from Level 2 to Bush St. It **cantilevers
//!   directly out of the garage's structural piers (`x >= +11.3 m`)** over a
//!   completely **column-free 3.8 m east sidewalk** — never supported by
//!   highway round piers or caps on the sidewalk.
//! - `OSM 417099350` is the 1914 Stockton Street Tunnel beneath Bush St and
//!   Nob Hill: paired wall-mounted luminaires above both walkways, golden-ochre
//!   `UNION SQUARE 聯合廣場` south dado transitioning to vermilion-red
//!   `CHINATOWN 華埠` north dado, black 2-bar tubular walkway guardrails, and
//!   a 1914 Beaux-Arts triple-arch limestone south portal headwall.

use crate::mesh::{self, Builder, P, V3, p};
use crate::sweep::{Station, Sweep};
use crate::tunnel::{self, TunnelInfo, WALKWAY_M};
use crate::{Chain, ChainKind, StructureClass};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Kill switch restoring generic highway piers and plain tunnel headwall.
pub const SWITCH: &str = "--no-stockton-tunnel";
/// Explicit opt-in switch (corridor is active by default unless `SWITCH` is passed).
pub const ENABLE_SWITCH: &str = "--stockton-tunnel";

/// OSM way ID of the Sutter-Stockton Garage Level 2 cantilevered exit ramp.
pub const GARAGE_RAMP_WAY: &str = "28843606";
/// OSM way ID of the 1914 Stockton Street Tunnel bore.
pub const TUNNEL_BORE_WAY: &str = "417099350";

/// Golden-ochre south tunnel dado (`UNION SQUARE 聯合廣場`), sRGB.
pub const SOUTH_DADO_RGB: [u8; 3] = [216, 172, 46];
/// Vermilion-red north tunnel dado (`CHINATOWN 華埠`), sRGB.
pub const NORTH_DADO_RGB: [u8; 3] = [184, 54, 44];
/// Warm aged cream-grey cast limestone/concrete upper tunnel vault, sRGB.
pub const VAULT_LIMESTONE_RGB: [u8; 3] = [210, 204, 192];
/// Board-formed concrete tint for the cantilevered Sutter-Stockton Garage ramp.
pub const RAMP_CONCRETE_RGB: [u8; 3] = [164, 156, 144];
/// Dark charcoal painted steel for the cantilevered ramp rail & tunnel guardrails.
pub const RAIL_STEEL_RGB: [u8; 3] = [40, 44, 50];

/// Exact world-space anchor of the solved Stockton Tunnel South Portal face,
/// exported from `StructureWorld` so hero architecture and streetscape weld
/// with zero seam gap.
#[derive(Clone, Debug, PartialEq)]
pub struct StocktonPortalAnchor {
    /// Roadway centerline floor at the south portal headwall `[x, y, z]`.
    pub center: [f64; 3],
    /// Unit horizontal tangent pointing north INTO the tunnel bore `[tx, tz]`.
    pub north_tan: [f64; 2],
    /// Unit horizontal normal pointing east `[nx, nz]` (right of `north_tan`).
    pub east_right: [f64; 2],
    /// Roadway carriageway half-width (m).
    pub road_half_w: f64,
    /// East bore inner wall offset from centerline (m, positive).
    pub wall_east: f64,
    /// West bore inner wall offset from centerline (m, positive).
    pub wall_west: f64,
    /// Bore arch crown world elevation (m).
    pub crown_y: f64,
    /// Bush St overpass / portal headwall top world elevation (m).
    pub top_y: f64,
}

/// Solved centerline stations of the cantilevered Sutter-Stockton Garage exit ramp
/// (`OSM 28843606`), used by `eo-landmarks` to mount `L3` parapet bulkheads and
/// under-ramp soffit luminaires flush to the actual slab.
#[derive(Clone, Debug, PartialEq)]
pub struct StocktonRampAnchor {
    /// Centerline deck stations `[x, y, z, half_w, west_nx, west_nz]`.
    pub stations: Vec<[f64; 6]>,
}

// 0 = read CLI, 1 = force off, 2 = force on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override Stockton Tunnel corridor state (for deterministic unit tests).
pub fn set_enabled(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

pub fn enabled_in_args(args: impl Iterator<Item = impl AsRef<str>>) -> bool {
    let mut on = true;
    for arg in args {
        match arg.as_ref() {
            SWITCH => on = false,
            ENABLE_SWITCH => on = true,
            _ => {}
        }
    }
    on
}

/// Whether Stockton Tunnel corridor structure overrides are active
/// (default ON in `eo-app`; `--no-stockton-tunnel` disables bit-for-bit).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI: OnceLock<bool> = OnceLock::new();
            *CLI.get_or_init(|| enabled_in_args(std::env::args()))
        }
    }
}

/// True when chain `c` is the Sutter-Stockton Garage Level 2 cantilevered exit ramp (`OSM 28843606`).
pub fn is_garage_ramp(c: &Chain) -> bool {
    enabled() && c.kind == ChainKind::Deck && !c.pieces.is_empty() && c.pieces.iter().all(|p| p.way == GARAGE_RAMP_WAY)
}

/// True when chain `c` is the Stockton Street Tunnel bore (`OSM 417099350`).
pub fn is_stockton_bore(c: &Chain) -> bool {
    enabled() && c.kind == ChainKind::Tunnel && !c.pieces.is_empty() && c.pieces.iter().all(|p| p.way == TUNNEL_BORE_WAY)
}

/// True when a portal of `OSM 417099350` is the south portal facing Sutter St (`out.z > 0.5`).
pub(crate) fn is_south_portal(c: &Chain, out: V3) -> bool {
    is_stockton_bore(c) && out[2] > 0.5
}

/// Slim cantilevered board-formed concrete section for the Sutter-Stockton
/// Garage exit ramp (`OSM 28843606`):
/// - West/street side: crisp 0.24 m concrete parapet (`H = 0.72 m`), thin 0.42 m
///   cantilevered edge slab.
/// - East/garage side: haunched 0.78 m cantilever root anchoring into `444 Stockton`
///   garage piers at `x >= +11.3 m`, leaving the 3.8 m east sidewalk below 100% column-free.
pub(crate) fn cantilever_outline(sw: &Sweep, st: &Station, lod: u8) -> Vec<P> {
    let h = st.half;
    let bw_west = 0.24;
    let bw_east = 0.34;
    let hb_west = 0.72;
    let hb_east = 0.58;
    let slab_west = 0.42;
    let slab_east = 0.78;

    let mut half_side: Vec<P> = vec![];
    for (side, sgn) in [(0usize, 1.0_f64), (1, -1.0_f64)] {
        // Determine whether this side faces east (into 444 Stockton Garage piers) or west (Stockton St).
        let is_east = (sgn * st.nx) >= 0.0;
        let bw = if is_east { bw_east } else { bw_west };
        let hb = if st.barrier[side] {
            if is_east { hb_east } else { hb_west }
        } else {
            0.0
        };
        let slab_d = if is_east { slab_east } else { slab_west };
        let fascia = h + bw;
        let ye = sw.top(st, sw.clamp_u(st, sgn * h));
        let y_bot = ye - slab_d;
        let streak = 0.25 * st.streak[side];

        let mut pts: Vec<P> = match lod {
            0 | 1 => vec![
                p(h, ye, 0.38),
                p(h + 0.04, ye + hb, 0.16),
                p(fascia, ye + hb, 0.18),
            ],
            _ => vec![p(fascia, ye + hb * 0.5, 0.20)],
        };
        if st.fill {
            let ground_side = (st.ground[if side == 0 { 2 } else { 0 }] - mesh::EMBED_M).min(y_bot);
            pts.push(p(fascia, ground_side, 0.50));
            pts.push(p(h * 0.2, ground_side, 0.45));
        } else {
            match lod {
                0 => {
                    pts.push(p(fascia, y_bot, 0.42 + streak));
                    // Subtle chamfer/haunch transition across the underside soffit.
                    let haunch_u = if is_east { h * 0.35 } else { h * 0.65 };
                    let haunch_y = if is_east { ye - 0.66 } else { ye - 0.48 };
                    pts.push(p(haunch_u, haunch_y, 0.35));
                }
                _ => {
                    pts.push(p(fascia, y_bot, 0.40));
                }
            }
        }
        for q in &mut pts {
            q.u *= sgn;
        }
        if side == 0 {
            half_side = pts;
        } else {
            pts.reverse();
            half_side.extend(pts);
        }
    }
    half_side
}

/// Emit the dark charcoal-steel tubular handrail atop the west parapet of the
/// cantilevered Sutter-Stockton Garage exit ramp (`OSM 28843606`).
pub(crate) fn cantilever_top_rail(b: &mut Builder, sw: &Sweep, idx: &[usize], lod: u8) {
    if lod > 0 || idx.len() < 2 {
        return;
    }
    let west_sgn = west_side(sw, idx);
    let rail_u = |st: &Station| west_sgn * (st.half + 0.12);
    let rail_base_y = |st: &Station| sw.top(st, sw.clamp_u(st, west_sgn * st.half)) + 0.72;

    // Two horizontal steel bars (mid bar + top handrail) swept along the west parapet.
    for bar_h in [0.22_f64, 0.44_f64] {
        let r = 0.026;
        mesh::strip(b, sw, idx, StructureClass::Metal, RAIL_STEEL_RGB, &|st| {
            let u = rail_u(st);
            let y = rail_base_y(st) + bar_h;
            vec![
                p(u - r, y - r, 0.25),
                p(u - r, y + r, 0.15),
                p(u + r, y + r, 0.15),
                p(u + r, y - r, 0.25),
                p(u - r, y - r, 0.25),
            ]
        });
    }

    // Vertical stanchion posts every 2.4 m along the parapet top.
    let s_lo = sw.st[idx[0]].s;
    let s_hi = sw.st[*idx.last().unwrap()].s;
    let pitch = 2.4;
    let first_k = (s_lo / pitch).ceil() as i64;
    let last_k = (s_hi / pitch).floor() as i64;
    for k in first_k..=last_k {
        let s = k as f64 * pitch;
        if s < s_lo + 0.2 || s > s_hi - 0.2 {
            continue;
        }
        let st = sw.lerp(s);
        let u = rail_u(&st);
        let y0 = rail_base_y(&st) - 0.02;
        let y1 = y0 + 0.48;
        let c = st.at(u, y0);
        emit_post(b, [c[0], c[2]], y0, y1, 0.024, RAIL_STEEL_RGB);
    }

    // North Bush St tie-in deck, parapet, top handrail & concrete corner abutment wall:
    // bridges the exact north termination of OSM 28843606 cleanly into the Bush St overpass
    // deck & Sutter-Stockton Garage NW retaining abutment (eliminates mid-air floating ramp nose!).
    let NorthEnd { st: st_n, origin, dir: dir_n, west: west_n } = north_end(sw, idx);
    let (h, y_deck) = (st_n.half, origin[1]);
    let boxes = ramp_boxes(sw, idx);

    // The slab running on into the Bush St abutment, and its parapet.
    for q in &boxes[..2] {
        q.draw(b);
    }
    // Matching 2-bar charcoal tubular steel top rail & posts continuing smoothly into Bush St!
    for bar_h in [0.22_f64, 0.44_f64] {
        emit_oriented_box(
            b, origin, dir_n, west_n,
            -0.35, 8.8, 0.72 + bar_h - 0.026, 0.72 + bar_h + 0.026, h + 0.094, h + 0.146,
            RAIL_STEEL_RGB, 0.20, StructureClass::Metal,
        );
    }
    for k in 0..4 {
        let s_p = 1.0 + (k as f64) * 2.4;
        let px = st_n.x + dir_n[0] * s_p + west_n[0] * (h + 0.12);
        let pz = st_n.z + dir_n[1] * s_p + west_n[1] * (h + 0.12);
        emit_post(b, [px, pz], y_deck + 0.70, y_deck + 1.18, 0.024, RAIL_STEEL_RGB);
    }
    // The end wall and the brackets under the slab.
    for q in &boxes[2..] {
        q.draw(b);
    }
}

/// The north end of a stretch of the garage ramp: its station, the deck top at its west edge, and the plan
/// directions on to Bush St and to the west.
struct NorthEnd {
    st: Station,
    origin: V3,
    dir: [f64; 2],
    west: [f64; 2],
}

/// +1 or -1: the side of the stretch's sections that faces west.
fn west_side(sw: &Sweep, idx: &[usize]) -> f64 {
    if sw.st[idx[0]].nx >= 0.0 { -1.0 } else { 1.0 }
}

fn unit(v: [f64; 2]) -> [f64; 2] {
    let l = v[0].hypot(v[1]).max(1e-6);
    [v[0] / l, v[1] / l]
}

fn north_end(sw: &Sweep, idx: &[usize]) -> NorthEnd {
    let west_sgn = west_side(sw, idx);
    let st_a = &sw.st[idx[0]];
    let st_b = &sw.st[*idx.last().unwrap()];
    let st_n = if st_a.z < st_b.z { st_a } else { st_b };
    let is_end = st_n.z == st_b.z && st_n.x == st_b.x;
    let dir_sgn = if (is_end && st_n.tz < 0.0) || (!is_end && st_n.tz > 0.0) { 1.0 } else { -1.0 };
    let mut dir = [st_n.tx * dir_sgn, st_n.tz * dir_sgn];
    if dir[1] > 0.0 {
        dir = [-dir[0], -dir[1]];
    }
    NorthEnd {
        origin: [st_n.x, sw.top(st_n, sw.clamp_u(st_n, west_sgn * st_n.half)), st_n.z],
        dir: unit(dir),
        west: unit([st_n.nx * west_sgn, st_n.nz * west_sgn]),
        st: *st_n,
    }
}

/// One box of the ramp's own concrete beside its swept slab: `s` along `dir`, `y` up from the origin and
/// `v` along `side`, metres. `cantilever_top_rail` draws it, and `clear` keeps the props out of it.
pub(crate) struct RampBox {
    origin: V3,
    dir: [f64; 2],
    side: [f64; 2],
    s: [f64; 2],
    y: [f64; 2],
    v: [f64; 2],
    shade: f64,
}

impl RampBox {
    fn draw(&self, b: &mut Builder) {
        let ([s0, s1], [y0, y1], [v0, v1]) = (self.s, self.y, self.v);
        emit_oriented_box(b, self.origin, self.dir, self.side, s0, s1, y0, y1, v0, v1, RAMP_CONCRETE_RGB, self.shade, StructureClass::Concrete);
    }

    /// Its plan corners in order round it, its bottom and its top.
    pub(crate) fn solid(&self) -> ([[f64; 2]; 4], f64, f64) {
        let at = |s: f64, v: f64| [self.origin[0] + self.dir[0] * s + self.side[0] * v, self.origin[2] + self.dir[1] * s + self.side[1] * v];
        let ring = [at(self.s[0], self.v[0]), at(self.s[0], self.v[1]), at(self.s[1], self.v[1]), at(self.s[1], self.v[0])];
        (ring, self.origin[1] + self.y[0], self.origin[1] + self.y[1])
    }
}

/// The ramp's concrete beside its swept slab: the slab's run into the Bush St abutment and its west
/// parapet, then the end wall and the brackets under the slab at the garage's piers.
pub(crate) fn ramp_boxes(sw: &Sweep, idx: &[usize]) -> Vec<RampBox> {
    let west_sgn = west_side(sw, idx);
    let NorthEnd { st, origin, dir, west } = north_end(sw, idx);
    let h = st.half;
    let g_min = st.ground[0].min(st.ground[1]).min(st.ground[2]);
    let wall_foot = (g_min - origin[1] - 1.2).min(-4.8);
    let end = |s, y, v, shade| RampBox { origin, dir, side: west, s, y, v, shade };
    let mut out = vec![
        // the slab goes on 9.0 m, as thick as the ramp's edge
        end([-0.35, 9.0], [-0.44, 0.01], [-h - 0.34, h + 0.24], 0.24),
        // the west parapet (0.72 m high, 0.24 m wide)
        end([-0.35, 9.0], [0.0, 0.72], [h, h + 0.24], 0.20),
        // the wall into the Bush St headwall and the garage's corner, 2.0 m on: clear of the Stockton St walk
        end([2.0, 9.0], [wall_foot, -0.42], [-h - 0.42, h + 0.24], 0.34),
    ];
    // Brackets every 7.5 m along the east root, into the garage's piers; the walk below has no columns.
    let s_lo = sw.st[idx[0]].s;
    let s_hi = sw.st[*idx.last().unwrap()].s;
    let mut s_corb = s_lo + 4.5;
    while s_corb < s_hi - 3.0 {
        let st = sw.lerp(s_corb);
        let h = st.half;
        let origin = [st.x, sw.top(&st, sw.clamp_u(&st, west_sgn * h)), st.z];
        let (dir, side) = (unit([st.tx, st.tz]), unit([st.nx * west_sgn, st.nz * west_sgn]));
        out.push(RampBox { origin, dir, side, s: [-0.22, 0.22], y: [-0.78, -0.42], v: [-h - 0.55, h * 0.45], shade: 0.32 });
        // the deep part, on the garage's side only
        out.push(RampBox { origin, dir, side, s: [-0.24, 0.24], y: [-1.28, -0.76], v: [-h - 0.55, -h + 0.35], shade: 0.38 });
        s_corb += 7.5;
    }
    out
}

/// Stockton Tunnel (`OSM 417099350`) bilingual dado lining + warm limestone barrel vault
/// + black 2-bar tubular walkway guardrails.
pub(crate) fn bore_lining(
    b: &mut Builder,
    sw: &Sweep,
    c: &Chain,
    part: &[usize],
    info: &TunnelInfo,
    lod: u8,
) {
    if part.len() < 2 {
        return;
    }
    let total_len = c.length().max(1.0);
    let mid_s = 0.5 * (sw.st[part[0]].s + sw.st[*part.last().unwrap()].s);
    // Determine whether s=0 is the south end (higher Z, closer to Sutter St).
    let s0_is_south = sw.st.first().is_some_and(|a| sw.st.last().is_some_and(|z| a.z > z.z));
    let in_south_half = if s0_is_south { mid_s < 0.52 * total_len } else { mid_s > 0.48 * total_len };
    let dado_rgb = if in_south_half { SOUTH_DADO_RGB } else { NORTH_DADO_RGB };

    let section = |st: &Station| {
        let i = tunnel::station_index_pub(sw, st);
        tunnel::bore_outline_pub(sw, st, info, i, lod, false)
    };
    let dado_h = 2.25;

    // Lower +n wall dado (walkway to +2.25 m) and upper wall to spring line.
    mesh::strip(b, sw, part, StructureClass::Concrete, dado_rgb, &|st| {
        let s = section(st);
        let y_top = (s[0].y + dado_h).min(s[1].y);
        vec![s[0], p(s[0].u, y_top, 0.25)]
    });
    mesh::strip(b, sw, part, StructureClass::Concrete, VAULT_LIMESTONE_RGB, &|st| {
        let s = section(st);
        let y_bot = (s[0].y + dado_h).min(s[1].y);
        let mut pts = vec![p(s[0].u, y_bot, 0.22)];
        pts.extend_from_slice(&s[1..s.len() - 1]);
        let y_bot_n = (s[s.len() - 1].y + dado_h).min(s[s.len() - 2].y);
        pts.push(p(s[s.len() - 1].u, y_bot_n, 0.22));
        pts
    });
    // Lower -n wall dado (walkway to +2.25 m).
    mesh::strip(b, sw, part, StructureClass::Concrete, dado_rgb, &|st| {
        let s = section(st);
        let last = s.len() - 1;
        let y_top = (s[last].y + dado_h).min(s[last - 1].y);
        vec![p(s[last].u, y_top, 0.25), s[last]]
    });

    // Black 2-bar tubular steel pedestrian guardrails flanking both walkways inside the bore.
    if lod == 0 {
        for side in [1.0_f64, -1.0_f64] {
            for bar_h in [0.56_f64, 1.02_f64] {
                let r = 0.025;
                mesh::strip(b, sw, part, StructureClass::Metal, RAIL_STEEL_RGB, &|st| {
                    let u = side * (st.half + 0.09);
                    let wy = sw.top(st, sw.clamp_u(st, side * st.half)) + info.kerb;
                    let y = wy + bar_h;
                    vec![
                        p(u - r, y - r, 0.25),
                        p(u - r, y + r, 0.15),
                        p(u + r, y + r, 0.15),
                        p(u + r, y - r, 0.25),
                        p(u - r, y - r, 0.25),
                    ]
                });
            }
            let s_lo = sw.st[part[0]].s;
            let s_hi = sw.st[*part.last().unwrap()].s;
            let pitch = 3.0;
            let first_k = (s_lo / pitch).ceil() as i64;
            let last_k = (s_hi / pitch).floor() as i64;
            for k in first_k..=last_k {
                let s = k as f64 * pitch;
                if s < s_lo + 0.3 || s > s_hi - 0.3 {
                    continue;
                }
                let st = sw.lerp(s);
                let u = side * (st.half + 0.09);
                let wy = sw.top(&st, sw.clamp_u(&st, side * st.half)) + info.kerb;
                let c = st.at(u, wy);
                emit_post(b, [c[0], c[2]], wy - 0.04, wy + 1.05, 0.024, RAIL_STEEL_RGB);
            }
        }
    }
}

/// Extract the exact south portal world-space anchor of Stockton Tunnel (`OSM 417099350`).
pub(crate) fn extract_south_portal(chains: &[Chain], sweeps: &[Option<Sweep>]) -> Option<StocktonPortalAnchor> {
    for (c, sw) in chains.iter().zip(sweeps) {
        if c.kind != ChainKind::Tunnel || c.pieces.is_empty() || !c.pieces.iter().all(|p| p.way == TUNNEL_BORE_WAY) {
            continue;
        }
        let sw = sw.as_ref()?;
        let info = sw.tunnel.as_ref()?;
        // Find the portal transition whose outward normal points south (out.z > 0.5).
        for q in 0..sw.st.len().saturating_sub(1) {
            if info.covered[q] == info.covered[q + 1] {
                continue;
            }
            let (k, open_dir) = if info.covered[q + 1] { (q + 1, -1.0) } else { (q, 1.0) };
            let st = &sw.st[k];
            let t = mesh::norm([st.tx, 0.0, st.tz]);
            let out_z = t[2] * open_dir;
            if out_z <= 0.5 {
                continue;
            }
            // north_tan points INTO the tunnel bore (opposite `out`).
            let north_tan = [-t[0] * open_dir, -t[2] * open_dir];
            let east_right = [-north_tan[1], north_tan[0]];
            let roof = info.crown_y(st.y) + tunnel::ROOF_M;
            let top_y = info.beside[k][0].max(info.beside[k][1]).max(roof) + tunnel::PARAPET_M;
            // Map sweep (+n, -n) walls into (east, west).
            let dot_e = st.nx * east_right[0] + st.nz * east_right[1];
            let (wall_east, wall_west) = if dot_e >= 0.0 {
                (info.wall[k][0], info.wall[k][1])
            } else {
                (info.wall[k][1], info.wall[k][0])
            };
            return Some(StocktonPortalAnchor {
                center: [st.x, st.y, st.z],
                north_tan,
                east_right,
                road_half_w: st.half,
                wall_east: wall_east.max(st.half + WALKWAY_M),
                wall_west: wall_west.max(st.half + WALKWAY_M),
                crown_y: info.crown_y(st.y),
                top_y,
            });
        }
    }
    None
}

/// Extract solved centerline stations of the Sutter-Stockton Garage exit ramp (`OSM 28843606`).
pub(crate) fn extract_garage_ramp(chains: &[Chain], sweeps: &[Option<Sweep>]) -> Option<StocktonRampAnchor> {
    for (c, sw) in chains.iter().zip(sweeps) {
        if c.kind != ChainKind::Deck || c.pieces.is_empty() || !c.pieces.iter().all(|p| p.way == GARAGE_RAMP_WAY) {
            continue;
        }
        let sw = sw.as_ref()?;
        let stations = sw
            .st
            .iter()
            .map(|st| {
                let west_sgn = if st.nx >= 0.0 { -1.0 } else { 1.0 };
                [st.x, st.y, st.z, st.half, st.nx * west_sgn, st.nz * west_sgn]
            })
            .collect();
        return Some(StocktonRampAnchor { stations });
    }
    None
}

/// Oriented 3D box helper for structural ramp tie-in decks, parapets, abutments & corbels.
#[allow(clippy::too_many_arguments)]
fn emit_oriented_box(
    b: &mut Builder,
    origin: V3,
    dir: [f64; 2],
    side: [f64; 2],
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    v0: f64,
    v1: f64,
    rgb: [u8; 3],
    shade: f64,
    class: StructureClass,
) {
    let pt = |s: f64, y: f64, v: f64| -> V3 {
        [
            origin[0] + dir[0] * s + side[0] * v,
            origin[1] + y,
            origin[2] + dir[1] * s + side[1] * v,
        ]
    };
    let mut face = |pts: [V3; 4], n: V3, sh: f64| {
        let mut idx = [0u32; 4];
        for (i, p) in pts.iter().enumerate() {
            let uv = if n[1].abs() > 0.7 { [p[0], p[2]] } else { [p[0] + p[2], p[1]] };
            idx[i] = b.v(*p, n, rgb, sh, uv, class);
        }
        b.quad(idx, n);
    };
    let p000 = pt(s0, y0, v0);
    let p100 = pt(s1, y0, v0);
    let p101 = pt(s1, y0, v1);
    let p001 = pt(s0, y0, v1);
    let p010 = pt(s0, y1, v0);
    let p110 = pt(s1, y1, v0);
    let p111 = pt(s1, y1, v1);
    let p011 = pt(s0, y1, v1);
    let n_pos_s = [dir[0], 0.0, dir[1]];
    let n_neg_s = [-dir[0], 0.0, -dir[1]];
    let n_pos_v = [side[0], 0.0, side[1]];
    let n_neg_v = [-side[0], 0.0, -side[1]];
    face([p010, p011, p111, p110], [0.0, 1.0, 0.0], (shade * 0.75).max(0.10));
    face([p000, p100, p101, p001], [0.0, -1.0, 0.0], (shade + 0.16).min(0.65));
    face([p100, p110, p111, p101], n_pos_s, shade);
    face([p001, p011, p010, p000], n_neg_s, shade);
    face([p001, p101, p111, p011], n_pos_v, shade);
    face([p100, p000, p010, p110], n_neg_v, shade);
}

/// Small 6-sided vertical steel post helper.
fn emit_post(b: &mut Builder, c: [f64; 2], y0: f64, y1: f64, r: f64, rgb: [u8; 3]) {
    if y1 - y0 < 0.04 {
        return;
    }
    const SIDES: usize = 6;
    let mut ring0 = [0u32; SIDES];
    let mut ring1 = [0u32; SIDES];
    for k in 0..SIDES {
        let ang = std::f64::consts::TAU * (k as f64) / (SIDES as f64);
        let (dx, dz) = (ang.cos(), ang.sin());
        let n = [dx, 0.0, dz];
        ring0[k] = b.v([c[0] + dx * r, y0, c[1] + dz * r], n, rgb, 0.30, [0.0, y0], StructureClass::Metal);
        ring1[k] = b.v([c[0] + dx * r, y1, c[1] + dz * r], n, rgb, 0.20, [0.0, y1], StructureClass::Metal);
    }
    for k in 0..SIDES {
        let j = (k + 1) % SIDES;
        let ang = std::f64::consts::TAU * (k as f64 + 0.5) / (SIDES as f64);
        b.quad([ring0[k], ring0[j], ring1[j], ring1[k]], [ang.cos(), 0.0, ang.sin()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_on_and_kill_switch_turns_off() {
        assert!(enabled_in_args(std::iter::empty::<&str>()));
        assert!(!enabled_in_args([SWITCH].into_iter()));
        assert!(enabled_in_args([SWITCH, ENABLE_SWITCH].into_iter()));
        assert!(!enabled_in_args([ENABLE_SWITCH, SWITCH].into_iter()));
        assert_ne!(
            crate::cache::switch_values(&[SWITCH.into()]),
            crate::cache::switch_values(&[]),
            "--no-stockton-tunnel must rekey the structures cache"
        );
    }
}
