//! (`--one-window-rule`, off) The one rule for "is this window lit", on the CPU as
//! rooms.wgsl `ow_lit` has it for every layer (near kit, landmark towers, far
//! cells, far boxes): keyed on the building's LOD group, the facing's octant, the
//! storey (`y / 3.6 m`), the bay along the wall, its use and the hour. The shares
//! by use and hour are read from rooms.wgsl itself (`OW_OFFICE`, `OW_HOME`), so
//! there is one table. A window's light on a street (LIGHT) asks `window_lit`.

/// rooms.wgsl, where the tables and the rule are written.
const RULE: &str = include_str!("rooms.wgsl");
/// rooms.wgsl `WL_STOREY_M`.
pub const STOREY_M: f64 = 3.6;

/// rooms.wgsl `wl_u`.
fn mix(x: u32) -> u32 {
    let s = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// rooms.wgsl `wl_h`: 0..1.
fn draw(a: u32, b: i32, c: u32) -> f32 {
    (mix(a ^ mix(b as u32 ^ mix(c))) >> 8) as f32 / 16_777_216.0
}

/// rooms.wgsl `wl_face`: the facing's octant of an outward normal (x, z).
pub fn face(nx: f64, nz: f64) -> u32 {
    ((nz.atan2(nx) * 1.273_239_54 + 0.5).floor() as i32 & 7) as u32
}

/// The building's bay pitch (m): rooms.wgsl `wl_front` with `--city-lights`.
pub fn bay_m(group: u32) -> f64 {
    let h = draw(group, 0, 621);
    f64::from(1.8 + (3.2 - 1.8) * h)
}

/// The storey and bay of the wall point `p` with outward normal (nx, nz).
pub fn window_at(group: u32, p: [f64; 3], nx: f64, nz: f64) -> (i32, i32) {
    let l = nx.hypot(nz).max(1e-9);
    let along = p[0] * (-nz / l) + p[2] * (nx / l);
    ((p[1] / STOREY_M).floor() as i32, (along / bay_m(group)).floor() as i32)
}

fn table(name: &str) -> [f32; 24] {
    let key = format!("const {name}: array<f32, 24> = array<f32, 24>(");
    let at = RULE.find(&key).expect("rooms.wgsl holds the window shares") + key.len();
    let end = at + RULE[at..].find(')').expect("the table closes");
    let mut out = [0.0; 24];
    for (o, v) in out.iter_mut().zip(RULE[at..end].split(',')) {
        *o = v.trim().parse().expect("a share");
    }
    out
}

/// The share of windows lit at `hour` (0..24), offices or homes.
pub fn share(office: bool, hour: f64) -> f32 {
    let t = table(if office { "OW_OFFICE" } else { "OW_HOME" });
    let q = hour.rem_euclid(24.0);
    let (i, f) = (q as usize % 24, q.fract() as f32);
    t[i] + (t[(i + 1) % 24] - t[i]) * f
}

/// The share of this storey's windows lit (an office's storeys differ).
pub fn floor_share(group: u32, floor: i32, office: bool, hour: f64) -> f32 {
    let s = share(office, hour);
    if !office {
        return s;
    }
    let side = if draw(group & 0x00ff_ffff, floor, 910) < 0.5 { 1.0 } else { -1.0 };
    s + side * 0.6 * s.min(1.0 - s)
}

/// Is the window lit: rooms.wgsl `ow_lit`.
pub fn window_lit(group: u32, face: u32, floor: i32, bay: i32, office: bool, hour: f64) -> bool {
    let gf = group ^ (face << 24);
    let key = floor.wrapping_mul(977).wrapping_add(bay);
    if office {
        return draw(gf, key, 912) < floor_share(group, floor, true, hour);
    }
    // a home's room is two bays: a living room or kitchen, else a bedroom
    let room = floor.wrapping_mul(977).wrapping_add(bay >> 1);
    let living = draw(gf, room, 911) < 0.55;
    draw(gf, room, 912) < share(false, hour) * if living { 1.5 } else { 0.39 }
}

/// (`--porch-lamps`) About a third of households leave the lamp by the door on
/// (rooms.wgsl's porch sconce draws the same; INFERRED share).
pub fn porch_lamp_on(group: u32) -> bool {
    draw(group, 0, 920) < 0.34
}

/// `--porch-lamps` (off by default): a third of the porch sconces lit, each a lamp on its steps.
pub fn porch_lamps() -> bool {
    let args: Vec<String> = std::env::args().collect();
    args.iter().rev().find(|a| *a == "--porch-lamps" || *a == "--no-porch-lamps").is_some_and(|a| a == "--porch-lamps")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's lines are the ones mirrored here (not executed: no GPU).
    #[test]
    fn the_shader_has_the_same_rule() {
        for line in [
            "let s = ow_share(office, hour);",
            "let side = select(-1.0, 1.0, wl_h(gf & 0x00ffffffu, fl, 910u) < 0.5);",
            "return s + side * 0.6 * min(s, 1.0 - s);",
            "return wl_h(gf, fl * 977 + bay, 912u) < ow_floor_share(gf, fl, true, hour);",
            "let room = fl * 977 + (bay >> 1u);",
            "let living = wl_h(gf, room, 911u) < 0.55;",
            "return wl_h(gf, room, 912u) < ow_share(false, hour) * select(0.39, 1.5, living);",
            "let s = x * 747796405u + 2891336453u;",
            "let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;",
        ] {
            assert!(RULE.contains(line), "rooms.wgsl: {line}");
        }
    }

    /// Over 1,000 windows of many buildings, what is lit near (each window) and
    /// the storey's share the far layers draw agree, for both uses and four hours.
    #[test]
    fn a_thousand_windows_match_their_storeys_share() {
        for office in [true, false] {
            for hour in [18.0, 20.0, 22.0, 2.0] {
                let (mut lit, mut want) = (0u32, 0.0f32);
                for i in 0..4000u32 {
                    let (group, floor, bay) = (7 + i / 40, (i % 40) as i32 / 4, (i % 4) as i32 * 2);
                    lit += u32::from(window_lit(group, i % 8, floor, bay, office, hour));
                    want += floor_share(group, floor, office, hour);
                }
                let (got, want) = (lit as f32 / 4000.0, want / 4000.0);
                assert!((got - want).abs() < 0.03, "office {office} at {hour}: {got} of {want}");
            }
        }
    }

    #[test]
    fn homes_follow_the_published_hours() {
        for h in 0..24 {
            let awake = crate::building_hours::awake_at_home(f64::from(h));
            assert!((f64::from(share(false, f64::from(h))) - (0.56 * awake).max(0.05)).abs() < 1e-3, "{h}");
        }
    }
}
