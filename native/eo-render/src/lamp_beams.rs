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

pub const SWITCHES: [&str; 2] = ["--car-lights", "--no-car-lights"];

/// eo-player `car_lights`' bits (GpuAgent flags 20 to 23).
pub const DRIVEN: u32 = 1 << 20;
pub const LOW: u32 = 1 << 21;
pub const HIGH: u32 = 1 << 22;
pub const SIDE: u32 = 1 << 23;
/// Bits 24 to 27: a broken lamp, front left, front right, rear left, rear right.
pub const BROKEN_SHIFT: u32 = 24;
pub const AUTO: u32 = 1 << 28;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // (tests) `EO_CAR_LIGHTS=1` runs any shader test of the crate with the sections in
    #[cfg(test)]
    if std::env::var_os("EO_CAR_LIGHTS").is_some() {
        return true;
    }
    *ON.get_or_init(|| {
        let (mut own, mut umbrella) = (None, false);
        for a in std::env::args() {
            umbrella |= a == "--drive-next";
            if accepts(&a) {
                own = Some(a == SWITCHES[0]);
            }
        }
        own.unwrap_or(umbrella)
    })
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
    if !on() || !src.contains("// car-") {
        return src;
    }
    let mut out = src.replace("// car-beam-site: ", "");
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
        "// generated by eo-render lamp_beams.rs from data/car-lamps.json\n{}{}const CAR_BEAM_CUT: vec4<f32> = vec4<f32>({});\nconst CAR_BEAM_CUT_HALF: f32 = {:?};\nconst CAR_BEAM_GLARE: vec4<f32> = vec4<f32>({});\nconst CAR_BEAM_STRAY: f32 = {:?};\nconst CAR_BEAM_FORE: vec3<f32> = vec3<f32>({});\nconst CAR_BEAM_UNIT_CD: f32 = {:?};\n",
        lobe("CAR_BEAM_LOW", &b.low),
        lobe("CAR_BEAM_HIGH", &b.high),
        list(&b.cut[..4]),
        b.cut[4],
        list(&b.glare[..4]),
        b.glare[4],
        list(&b.fore),
        b.unit_cd,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every FMVSS 108 test point of both records, on the design beam (the zones written
    /// as their end points; a test point's minimum or maximum of 0 is none).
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

    #[test]
    fn lamp_beams_low_cuts_off_and_high_reaches() {
        let b = Beams::read();
        assert!(b.candela(1.8, -1.4, false) > 15_000.0);
        assert!(b.candela(-3.0, 1.0, false) < 700.0, "the oncoming eye");
        assert!(b.candela(0.0, 0.0, true) > 40_000.0);
    }
}
