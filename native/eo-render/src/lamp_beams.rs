//! (`--car-lights`) The cars' headlamp beams from their lamp records
//! (eo-agents `data/car-lamps.json`, `car/lamp/low-beam` and `car/lamp/high-beam`): a
//! low beam with its cut-off and the step up on the kerb side, a high beam's hot spot,
//! both shaped to the candela FMVSS 108 asks at its test points (the tests below), and
//! the lights a driver turns off.
//!
//! The shaders' sections are `// sf:CAR_BEAMS+` (sky_light.wgsl `car_beam`,
//! sky_lights.wgsl `lights_agents`); without the switch they are stripped. The records'
//! numbers reach them through [`consts_wgsl`] (look.rs, at the `// car-beam-consts` line).
//! The flags are eo-player `car_lights`'.

use std::sync::OnceLock;

/// eo-player `car_lights`' bits (GpuAgent flags 20 to 23).
pub const DRIVEN: u32 = 1 << 20;
pub const LOW: u32 = 1 << 21;
pub const HIGH: u32 = 1 << 22;
pub const SIDE: u32 = 1 << 23;
/// Bits 24 to 27: a broken lamp, front left, front right, rear left, rear right.
pub const BROKEN_SHIFT: u32 = 24;
pub const AUTO: u32 = 1 << 28;
/// Inside this (m) a headlamp's inverse square is held (lamp_beam.wgsl and sky_light.wgsl):
/// a lamp some 0.1 m wide follows the far-field law from a couple of metres out; the old
/// 6.5 m hold dimmed the road and the car ahead to a third at 4 m.
pub const NEAR_HOLD_M: f32 = 2.5;
/// The reach (m) a car's beam is listed to; the low beam is gone by its far edge, the high
/// beam still lights a sign.
pub const LOW_REACH_M: f32 = 70.0;
pub const HIGH_REACH_M: f32 = 130.0;
/// Where the lamps sit for [`Beams::lux`]: half their spacing and their height (m).
const LAMP_HALF_M: f32 = 0.62;
const LAMP_HEIGHT_M: f32 = 0.65;
/// Dry asphalt's retroreflected luminance, cd/m^2 for each lux on a plane square to the
/// lamp's ray (EN 1436's R_L, which for bare asphalt is of the order of 0.010 to 0.020;
/// from memory, to be checked against the text), and the albedo that figure is for. A
/// rough road sends far more back toward a lamp than a Lambert surface does: at 10 m a
/// driver got a tenth of it, and the road stayed black in front of lit cars.
pub const ROAD_RL: f32 = 0.012;
pub const ROAD_RL_ALBEDO: f32 = 0.07;
/// The angle between the ray to the lamp and the ray to the eye (degrees) up to which the
/// road returns it whole, and from which it is a Lambert surface again.
const RETRO_FULL_DEG: f32 = 6.0;
const RETRO_END_DEG: f32 = 20.0;

/// `car_road_retro` (lamp_beam.wgsl): the cosine a headlamp's light takes on the road,
/// `nl` the geometric one and `cos_vl` that of the angle between eye and lamp.
pub fn road_cos(nl: f32, cos_vl: f32) -> f32 {
    let (a, b) = (RETRO_END_DEG.to_radians().cos(), RETRO_FULL_DEG.to_radians().cos());
    let t = ((cos_vl - a) / (b - a)).clamp(0.0, 1.0);
    let back = ROAD_RL * std::f32::consts::PI / ROAD_RL_ALBEDO;
    nl + (back - nl).max(0.0) * t * t * (3.0 - 2.0 * t)
}

/// Read the same lamp switch as the driver's controls.
pub fn on() -> bool {
    // (tests) `EO_CAR_LIGHTS=1` runs any shader test of the crate with the sections in
    #[cfg(test)]
    if std::env::var_os("EO_CAR_LIGHTS").is_some() {
        return true;
    }
    eo_data::drive_next::on("car-lights")
}

/// The two beams' numbers, as the records give them.
#[derive(Clone, Debug, PartialEq)]
pub struct Beams {
    pub low: [f32; 15],
    pub cut: [f32; 5],
    pub glare: [f32; 5],
    pub fore: [f32; 3],
    pub high: [f32; 15],
    /// The low beam's design peak (cd): the shaders' unit, the frame light's intensity.
    pub unit_cd: f32,
}

impl Beams {
    pub fn read() -> &'static Beams {
        static BEAMS: OnceLock<Beams> = OnceLock::new();
        BEAMS.get_or_init(|| {
            let lamps = eo_agents::car_lamps::current();
            fn of<const N: usize>(lamps: &eo_agents::car_lamps::Lamps, id: &str, name: &str) -> [f32; N] {
                let r = lamps.set.get(id).unwrap_or_else(|| panic!("car lamps: no record {id}"));
                let v = r.param(name).and_then(|p| p.value.components()).unwrap_or_else(|e| panic!("car lamps {id}.{name}: {e:#}"));
                assert_eq!(v.len(), N, "car lamps {id}.{name}");
                std::array::from_fn(|k| v[k] as f32)
            }
            Beams {
                low: of(lamps, "car/lamp/low-beam", "beam_lobes"),
                cut: of(lamps, "car/lamp/low-beam", "beam_cut"),
                glare: of(lamps, "car/lamp/low-beam", "beam_glare"),
                fore: of(lamps, "car/lamp/low-beam", "beam_fore"),
                high: of(lamps, "car/lamp/high-beam", "beam_lobes"),
                unit_cd: lamps.number(eo_agents::car_lamps::Kind::LowBeam, "design_cd") as f32,
            }
        })
    }

    /// The beam's candela `v` degrees up and `h` right of its axis: what `car_beam`
    /// (sky_light.wgsl) gives, times [`Beams::unit_cd`].
    pub fn candela(&self, h: f32, v: f32, high: bool) -> f32 {
        let smooth = |a: f32, b: f32, x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let gauss = |x: f32| (-x * x).exp();
        let lobes = |l: &[f32; 15]| l.chunks(5).map(|c| c[0] * gauss((h - c[1]) / c[2]) * gauss((v - c[3]) / c[4])).sum::<f32>();
        if high {
            return lobes(&self.high);
        }
        let [left, right, from, to, half] = self.cut;
        let cut = left + (right - left) * smooth(from, to, h);
        let under = 1.0 - smooth(cut - half, cut + half, v);
        let [fore_cd, knee, fore_h] = self.fore;
        let fore = fore_cd * (knee / (-v).max(knee)).powi(2) * smooth(2.0, 4.0, -v) * gauss(h / fore_h);
        let [g_left, g_right, decay, g_h, stray] = self.glare;
        let glare = (g_left + (g_right - g_left) * smooth(-0.5, 1.0, h)) * (-v.max(0.0) / decay).exp() * gauss(h / g_h) + stray;
        glare + (lobes(&self.low) + fore - glare) * under
    }
}

/// The text with the switch on: the beam and its numbers at `// car-beam-fns`, the lamps'
/// intensities at `// car-lamp-cd`, and each `// car-beam-site: ` line's code in force.
/// Off, those lines stay comments. Every module that lights with a headlamp passes here
/// (look.rs `sf_select`, lit_fog.rs, the hero people's headers).
pub fn splice(src: String) -> String {
    splice_for(src, on())
}

pub(crate) fn splice_for(src: String, enabled: bool) -> String {
    if !enabled || !src.contains("// car-") {
        return src;
    }
    let mut out = src.replace("// car-beam-site: ", "");
    if out.contains("// car-lamp-flags\n") {
        out = out.replace("// car-lamp-flags\n", crate::wgsl!("lamp_flags.wgsl"));
    }
    if out.contains("// car-beam-fns\n") {
        out = out.replace("// car-beam-fns\n", &format!("{}{}", consts_wgsl(), crate::wgsl!("lamp_beam.wgsl")));
    }
    out.replace("// car-lamp-cd\n", &lamp_cd_wgsl())
}

/// The signal lamps' design intensities (cd) from their records, for the light gather.
pub fn lamp_cd_wgsl() -> String {
    use eo_agents::car_lamps::Kind;
    let lamps = eo_agents::car_lamps::current();
    let cd = |k| lamps.number(k, "design_cd");
    format!(
        "const CAR_REVERSE_CD_R: f32 = {:?};\nconst CAR_TURN_FRONT_CD_R: f32 = {:?};\nconst CAR_TURN_REAR_CD_R: f32 = {:?};\n",
        cd(Kind::Reverse),
        cd(Kind::TurnFront),
        cd(Kind::TurnRear),
    )
}

impl Beams {
    /// Lux from a car's two lamps at the point `ahead` m in front of them, `side` m to the
    /// right of the car's middle and `up` m over the road: on the road (facing up), or on an
    /// upright wall facing the car. The shaders' own sum: both lamps, the near hold and the
    /// reach's window.
    pub fn lux(&self, ahead: f32, side: f32, up: f32, road: bool, high: bool) -> f32 {
        let reach = if high { HIGH_REACH_M } else { LOW_REACH_M };
        [-LAMP_HALF_M, LAMP_HALF_M]
            .iter()
            .map(|lamp| {
                let (x, y) = (side - lamp, up - LAMP_HEIGHT_M);
                let d = (x * x + y * y + ahead * ahead).sqrt();
                let level = (x * x + ahead * ahead).sqrt();
                let cd = self.candela(x.atan2(ahead).to_degrees(), y.atan2(level).to_degrees(), high);
                let cos = if road { (-y / d).max(0.0) } else { (ahead / d).max(0.0) };
                let near = (d.max(0.4) / NEAR_HOLD_M).min(1.0).powi(2);
                let window = (1.0 - (d / reach).powi(4)).clamp(0.0, 1.0).powi(2);
                cd * cos / (d * d) * near * window
            })
            .sum()
    }
}

/// The records' numbers as the constants `car_beam` reads.
pub fn consts_wgsl() -> String {
    let b = Beams::read();
    let list = |v: &[f32]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", ");
    let lobe = |name: &str, l: &[f32; 15]| {
        l.chunks(5)
            .enumerate()
            .map(|(k, c)| format!("const {name}_{k}: vec4<f32> = vec4<f32>({});\nconst {name}_{k}_SV: f32 = {:?};\n", list(&c[..4]), c[4]))
            .collect::<String>()
    };
    format!(
        "// generated by eo-render lamp_beams.rs from data/car-lamps.json\n{}{}const CAR_BEAM_CUT: vec4<f32> = vec4<f32>({});\nconst CAR_BEAM_CUT_HALF: f32 = {:?};\nconst CAR_BEAM_GLARE: vec4<f32> = vec4<f32>({});\nconst CAR_BEAM_STRAY: f32 = {:?};\nconst CAR_BEAM_FORE: vec3<f32> = vec3<f32>({});\nconst CAR_BEAM_UNIT_CD: f32 = {:?};\nconst CAR_BEAM_NEAR_M: f32 = {:?};\nconst CAR_ROAD_BACK: f32 = {:?};\nconst CAR_RETRO_COS: vec2<f32> = vec2<f32>({:?}, {:?});\n",
        lobe("CAR_BEAM_LOW", &b.low),
        lobe("CAR_BEAM_HIGH", &b.high),
        list(&b.cut[..4]),
        b.cut[4],
        list(&b.glare[..4]),
        b.glare[4],
        list(&b.fore),
        b.unit_cd,
        NEAR_HOLD_M,
        ROAD_RL * std::f32::consts::PI / ROAD_RL_ALBEDO,
        RETRO_END_DEG.to_radians().cos(),
        RETRO_FULL_DEG.to_radians().cos(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controlled_vehicle_bore_lamp_inputs_and_fade_gpu() {
        let mut cases = Vec::new();
        for mode in [0, SIDE, LOW | SIDE, HIGH | SIDE, AUTO, LOW, HIGH] {
            for broken in 0..16 {
                for d in [0., 0.25, 12., f64::INFINITY] {
                    let flags = eo_agents::AGENT_PLAYER | DRIVEN | mode | (broken << BROKEN_SHIFT)
                        | eo_agents::AGENT_BLINK_ON | 0x271d;
                    let mut a = eo_agents::GpuAgent { flags, color: 0xff123456, ..Default::default() };
                    eo_agents::feed::vehicle_bore(&mut a, Some(d));
                    cases.push([a.flags, a.color, flags | eo_agents::AGENT_IN_BORE, 255u32]);
                }
            }
        }
        for q in 0..=eo_agents::BORE_DEPTH_MAX_Q {
            cases.push([eo_agents::AGENT_IN_BORE | (q << 20), 0xab123456, eo_agents::AGENT_IN_BORE, 171]);
        }
        let common = crate::wgsl!("agents_common.wgsl");
        let fade = &common[common.find("fn ag_fade_byte(").unwrap()..];
        let fade = &fade[..fade.find("\n}").unwrap() + 2];
        let sky = crate::wgsl!("sky_lights.wgsl");
        let rear = &sky[sky.find("fn lt_working_rear(").unwrap()..];
        let rear = &rear[..rear.find("\n}").unwrap() + 2];
        let constants = &sky[sky.find("const LT_CAR_DRIVEN:").unwrap()..sky.find("// car-lamp-flags").unwrap()];
        let probe = format!(r#"
{}
{constants}
{rear}
const AG_VEHICLE = 0u;
struct AgAgent {{ model: u32, flags: u32, color: u32 }}
struct Model {{ model_class: u32 }}
const ag_models = array(Model(0u), Model(1u));
{fade}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@group(0) @binding(1) var<storage, read> cases: array<vec4u>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid: vec3u) {{
    let i = gid.x;
    let v = cases[i];
    let f = vehicle_lamp_flags(v.x, v.y);
    let vehicle = ag_fade_byte(AgAgent(0u, v.x, v.y));
    let person = ag_fade_byte(AgAgent(1u, v.x, v.y));
    results[2u*i] = vec4f(f32(f & 65535u), f32(f >> 16u), f32(vehicle), f32(person));
    results[2u*i+1u] = vec4f(f32(lt_working_rear(f)), f32(lt_working_rear(f & ~1u)), 0., 0.);
}}
"#, crate::wgsl!("lamp_flags.wgsl"));
        let Some(rows) = crate::metal_energy_tests::read_grid_with_input(
            probe, cases.len() as u32, 1, Some((1, bytemuck::cast_slice(&cases)))
        ) else { return };
        for (row, [word, color, expected, fade]) in rows.iter().zip(cases) {
            assert_eq!(row[0] as u32 | ((row[1] as u32) << 16), expected, "{word:#x} / {color:#x}");
            assert_eq!(row[2] as u32, fade);
            assert_eq!(row[3] as u32, color >> 24);
            let rear = (!(expected >> 26)) & 3;
            let side = expected & DRIVEN == 0 || expected & (AUTO | SIDE) != 0;
            assert_eq!(row[4] as u32, if side || expected & 1 != 0 { rear } else { 0 });
            assert_eq!(row[5] as u32, if side { rear } else { 0 });
        }
        eprintln!("{} checked bore lamp payloads and opaque / fading draws", rows.len());
    }

    /// Every FMVSS 108 test point of both records, on the design beam (the zones written
    /// as their end points; a test point's minimum or maximum of 0 is none).
    /// The gather's reaches in sky_lights.wgsl are this file's.
    #[test]
    fn lamp_beams_reach_as_the_gather_lists_them() {
        let text = crate::wgsl!("sky_lights.wgsl");
        assert!(text.contains(&format!("l.range = select({LOW_REACH_M:?}, {HIGH_REACH_M:?}, high > 0.5);")));
    }

    #[test]
    fn lamp_beams_meet_the_regulations_test_points() {
        let (b, lamps) = (Beams::read(), eo_agents::car_lamps::current());
        let mut bad = vec![];
        for (kind, high) in [(eo_agents::car_lamps::Kind::LowBeam, false), (eo_agents::car_lamps::Kind::HighBeam, true)] {
            for p in &lamps.get(kind).points {
                let cd = f64::from(b.candela(p.h_deg as f32, p.v_deg as f32, high));
                let (min, max) = (p.min_cd.unwrap_or(0.0), p.max_cd.unwrap_or(0.0));
                if (min > 0.0 && cd < min) || (max > 0.0 && cd > max) {
                    bad.push(format!("{kind:?} ({}, {}) = {cd:.0} cd, asked {min}..{max}", p.h_deg, p.v_deg));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// One low and one high beam at UN ECE Regulation 112 (01 series, OJ L 250, 22.8.2014)
    /// class B test points for right hand traffic, paragraphs 6.2.4 and 6.3.3: (name,
    /// degrees right, degrees up, least cd, most cd), 0 where the table gives none.
    #[test]
    fn lamp_beams_meet_ece_r112_class_b() {
        let b = Beams::read();
        let low = [
            ("B50L", -3.43, 0.57, 0.0, 350.0),
            ("BR", 2.5, 1.0, 0.0, 1750.0),
            ("75R", 1.15, -0.57, 10_100.0, 0.0),
            ("75L", -3.43, -0.57, 0.0, 10_600.0),
            ("50L", -3.43, -0.86, 0.0, 13_200.0),
            ("50R", 1.72, -0.86, 10_100.0, 0.0),
            ("50V", 0.0, -0.86, 5_100.0, 0.0),
            ("25L", -9.0, -1.72, 1_700.0, 0.0),
            ("25R", 9.0, -1.72, 1_700.0, 0.0),
        ];
        let high = [("HV", 0.0, 0.0, 40_500.0, 215_000.0), ("H-5L", -5.0, 0.0, 5_100.0, 0.0), ("H-2.5L", -2.5, 0.0, 20_300.0, 0.0), ("H-2.5R", 2.5, 0.0, 20_300.0, 0.0), ("H-5R", 5.0, 0.0, 5_100.0, 0.0)];
        let mut bad = vec![];
        for (points, far) in [(&low[..], false), (&high[..], true)] {
            for &(name, h, v, least, most) in points {
                let cd = b.candela(h, v, far);
                println!("{name}: {cd:.0} cd (least {least}, most {most})");
                if (least > 0.0 && cd < least) || (most > 0.0 && cd > most) {
                    bad.push(format!("{name} = {cd:.0} cd, asked {least}..{most}"));
                }
            }
        }
        // zone IV (0.86 to 1.72 down, 5.15 either side) at least 2 500 cd
        for h in [-5.15, 0.0, 5.15] {
            for v in [-0.86, -1.72] {
                assert!(b.candela(h, v, false) >= 2_500.0, "zone IV ({h}, {v})");
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// The light where a driver looks, in lux, from the FMVSS 108 design beams (49 CFR
    /// 571.108 Tables XIX-a LB2M and XVIII UB2, the records' test points above). On a screen
    /// 25 m off the table's candela over 625 is lux: its 1.5D 2R asks 24 lux of one low beam.
    #[test]
    fn lamp_beams_light_the_road_and_the_car_ahead() {
        let b = Beams::read();
        let mut table = String::from("lux, two lamps: low | high\n");
        for d in [5.0, 10.0, 25.0, 50.0] {
            table += &format!("road {d} m: {:.1} | {:.1}\n", b.lux(d, 0.0, 0.0, true, false), b.lux(d, 0.0, 0.0, true, true));
        }
        for d in [5.0, 10.0] {
            for up in [0.3, 0.6, 1.0] {
                table += &format!("wall {d} m at {up} m: {:.0} | {:.0}\n", b.lux(d, 0.0, up, false, false), b.lux(d, 0.0, up, false, true));
            }
        }
        println!("{table}");
        let low = |d, up| b.lux(d, 0.0, up, false, false);
        // under the cut-off strong, well over it next to nothing
        assert!(low(5.0, 0.3) > 200.0, "{table}");
        assert!(low(10.0, 0.3) > 40.0, "{table}");
        assert!(low(10.0, 1.6) < 0.1 * low(10.0, 0.3), "{table}");
        // the road: no less than a lit street's 10 lux near the car, and still some at 25 m
        assert!(b.lux(5.0, 0.0, 0.0, true, false) > 10.0, "{table}");
        assert!(b.lux(10.0, 0.0, 0.0, true, false) > 5.0, "{table}");
        assert!(b.lux(25.0, 0.0, 0.0, true, false) > 0.5, "{table}");
        // the high beam reaches a wall far past the low one
        assert!(b.lux(50.0, 0.0, 1.0, false, true) > 10.0 * b.lux(50.0, 0.0, 1.0, false, false), "{table}");
    }

    /// The road a driver sees by the low beam, and an upright plate at the same places
    /// (asphalt of albedo 0.07; the eye 1.2 m up, 2 m behind the lamps).
    #[test]
    fn lamp_beams_show_the_driver_the_road() {
        let b = Beams::read();
        let mut table = String::from("m | road lx | cos | Lambert cd/m2 | with the road's return | plate lx | plate cd/m2\n");
        let mut shown = vec![];
        for d in [5.0f32, 10.0, 20.0, 40.0] {
            let road = b.lux(d, 0.0, 0.0, true, false);
            let plate = b.lux(d, 0.0, 0.5, false, false);
            let nl = LAMP_HEIGHT_M / (d * d + LAMP_HEIGHT_M * LAMP_HEIGHT_M).sqrt();
            // the angle between the rays from the road to the lamp and to the eye
            let l = (LAMP_HEIGHT_M / d).atan();
            let v = (1.2 / (d + 2.0)).atan();
            let lambert = road * ROAD_RL_ALBEDO / std::f32::consts::PI;
            let back = lambert * road_cos(nl, (v - l).cos()) / nl;
            table += &format!("{d} | {road:.1} | {nl:.3} | {lambert:.3} | {back:.2} | {plate:.0} | {:.2}\n", plate * ROAD_RL_ALBEDO / std::f32::consts::PI);
            shown.push((d, back, lambert));
        }
        println!("{table}");
        for (d, back, lambert) in shown {
            assert!(back > 3.0 * lambert || d < 6.0, "{table}");
        }
        assert!(road_cos(0.065, (30.0f32).to_radians().cos()) == 0.065, "from the side it is a Lambert road");
    }

    #[test]
    fn lamp_beams_low_cuts_off_and_high_reaches() {
        let b = Beams::read();
        assert!(b.candela(1.8, -1.4, false) > 15_000.0);
        assert!(b.candela(-3.0, 1.0, false) < 700.0, "the oncoming eye");
        assert!(b.candela(0.0, 0.0, true) > 40_000.0);
    }
}
