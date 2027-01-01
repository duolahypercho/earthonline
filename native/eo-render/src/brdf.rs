//! (`--ms-ggx` / `--one-brdf`, SU1) Canonical shared PBR BRDF library.
//!
//! Consolidates isotropic GGX, height-correlated Smith visibility, Schlick Fresnel,
//! Turquin (2019) multiple-scattering energy compensation, Heitz (2014) anisotropic GGX,
//! Estevez & Kulla (2017) Charlie sheen, and Belcour & Barla (2017) spectral thin-film
//! interference into one generated WGSL module shared across shaders.
//!
//! When both `SF_MS_GGX` and `SF_ONE_BRDF` are `false`, `lk_ms_comp` returns `1.0`
//! and isotropic GGX matches the baseline lobe identically.

/// The optional material lobes. A disabled group is removed at shader assembly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PbrFeatures(pub u16);

impl PbrFeatures {
    pub const SPECULAR: u16 = 1;
    pub const ANISOTROPY: u16 = 2;
    pub const COAT: u16 = 4;
    pub const SHEEN: u16 = 8;
    pub const TRANSMISSION: u16 = 16;
    pub const DISPERSION: u16 = 32;
    pub const IRIDESCENCE: u16 = 64;
    pub const DIFFUSE_TRANSMISSION: u16 = 128;
    pub const ROUGH_DIFFUSE: u16 = 256;
    /// Shader specialization set only by a draw group that has a map atlas.
    pub const MAPS: u16 = 512;
    /// Compare imported factors alone against their mapped counterparts.
    pub const SKIP_MAPS: u16 = 1024;
    /// The draw group's glass has no optical path inside a solid.
    pub const THIN_ONLY: u16 = 2048;
    pub const SPECULAR_AA: u16 = 4096;
    pub const SUBSURFACE: u16 = 8192;
    pub const SKIP_COMPRESSION: u16 = 16384;
    pub const LIGHTING: u16 = 32768;
    pub const GLTF: u16 = Self::SPECULAR | Self::ANISOTROPY | Self::COAT | Self::SHEEN
        | Self::TRANSMISSION | Self::DISPERSION | Self::IRIDESCENCE | Self::DIFFUSE_TRANSMISSION | Self::SUBSURFACE;
    pub const ALL: u16 = Self::GLTF | Self::ROUGH_DIFFUSE | Self::SPECULAR_AA;

    pub fn has(self, bits: u16) -> bool { self.0 & bits != 0 }
    pub fn materials(self) -> bool { self.has(Self::GLTF) }
    pub fn maps(self) -> bool { self.materials() && !self.has(Self::SKIP_MAPS) }

    /// Specialize once at pipeline creation. The city and fleet can have
    /// different finishes. Texture samples multiply factors, so a zero
    /// factor cannot activate an absent lobe later in the frame.
    pub(crate) fn for_table(self, table: &[crate::authored::GpuMaterial]) -> Self {
        if !self.materials() { return self; }
        let mut lobes = 0;
        let mut volume = false;
        for (index, m) in table.iter().enumerate() {
            // A native slab can be the only refractor in the scene. It needs
            // the dielectric math but no glTF volume record or extension map.
            if self.has(Self::TRANSMISSION)
                && m.flags == (crate::authored::F_VERTEX_COLOUR | crate::authored::F_GLASS | crate::authored::F_BLEND)
                && m.rough_flatten.is_finite() && m.rough_flatten > 0.
            {
                lobes |= Self::TRANSMISSION;
            }
            let link = -m.emissive[3];
            if !(link >= 1. && link < index as f32 && link.fract() == 0.) { continue; }
            let i = link as usize;
            let a = &table[i - 1];
            let b = &table[i];
            // A rotation can also be negative. Only count parent records,
            // whose two factor rows and optional descriptors precede them.
            if b.layer >= 0 || i + b.layer.unsigned_abs() as usize != index { continue; }
            lobes |= Self::SPECULAR;
            if b.layer < -1 && table[index - 1].emissive[3] == 21. {
                lobes |= Self::SUBSURFACE;
            }
            if a.emissive[0] > 0. { lobes |= Self::COAT; }
            if a.emissive[2] > 0. { lobes |= Self::ANISOTROPY; }
            if a.params[..3].iter().any(|c| *c > 0.) { lobes |= Self::SHEEN; }
            if b.params[0] > 0. { lobes |= Self::IRIDESCENCE; }
            if b.thin_absorption > 0. { lobes |= Self::DIFFUSE_TRANSMISSION; }
            if b.emissive[1] > 0. {
                lobes |= Self::TRANSMISSION;
                if b.emissive[2] > 0. {
                    volume = true;
                    if b.emissive[3] > 0. { lobes |= Self::DISPERSION; }
                }
            }
        }
        let mut features = Self(self.0 & (!Self::GLTF | lobes));
        if lobes != 0 && !features.materials() {
            // Keep the parent link decoder even if only inactive lobes were requested.
            features = self;
        }
        if !volume && features.has(Self::TRANSMISSION) { features.0 |= Self::THIN_ONLY; }
        features
    }
}

/// `E(mu, r)` coefficients: `sum_i sum_j C[i][j] x^i y^j`, `x = 2r - 1`, `y = 2 sqrt(mu) - 1`.
pub const ESS_COEF: [[f32; 5]; 6] = [
    [0.844746446, -0.031876894, 0.183953389, -0.038857360, -0.047754887],
    [-0.182910507, -0.611508751, 0.202396998, 0.667888088, -0.444119831],
    [0.041361749, -0.173141548, -0.755406974, 0.182824159, 0.277973566],
    [-0.125070646, 0.995352786, -0.029235074, -2.079142128, 1.213354451],
    [-0.095249091, -0.028171145, 0.719007534, -0.104806360, -0.318913017],
    [0.116101109, -0.592955068, -0.180530630, 1.491832252, -0.786535437],
];

/// The lowest `E` the shaders divide by (the fit's floor; the integral's own minimum on the grid is 0.31).
pub const ESS_FLOOR: f32 = 0.05;

/// The fitted single-scattering directional albedo (F = 1), as the shader evaluates it.
pub fn ess(nv: f32, rough: f32) -> f32 {
    let x = 2.0 * rough.clamp(0.02, 1.0) - 1.0;
    let y = 2.0 * nv.clamp(0.02, 1.0).sqrt() - 1.0;
    let mut e = 0.0f32;
    for row in ESS_COEF.iter().rev() {
        let r = row.iter().rev().fold(0.0f32, |acc, c| acc * y + c);
        e = e * x + r;
    }
    e.clamp(ESS_FLOOR, 1.0)
}

/// Turquin's multiplier for one channel's F0.
pub fn ms_comp(f0: f32, nv: f32, rough: f32) -> f32 {
    1.0 + f0 * (1.0 / ess(nv, rough) - 1.0)
}

/// Analytic spectral thin-film Fresnel (Belcour & Barla 2017 approximation):
/// `vh` = cos(theta_i), `f0` = substrate F0 RGB, `opd_nm` = optical path difference in nm
/// (`2 * ior_film * thickness_nm * cos(theta_t)`), `ior_film` = film refractive index (e.g. 1.48 oil).
pub fn thin_film_fresnel(vh: f32, f0: [f32; 3], opd_nm: f32, ior_film: f32) -> [f32; 3] {
    let cos_i = vh.clamp(0.0, 1.0);
    let sin2_t = ((1.0 - cos_i * cos_i) / (ior_film * ior_film)).clamp(0.0, 0.999);
    let cos_t = (1.0 - sin2_t).sqrt();
    let opd = opd_nm * cos_t;
    let schlick_air = {
        let r0 = ((ior_film - 1.0) / (ior_film + 1.0)).powi(2);
        r0 + (1.0 - r0) * (1.0 - cos_i).powi(5)
    };
    // 3 spectral center wavelengths (R=615nm, G=540nm, B=460nm), coherent phase shift pi on denser interface.
    let lambdas = [615.0_f32, 540.0, 460.0];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let f_sub = f0[c] + (1.0 - f0[c]) * (1.0 - cos_t).powi(5);
        let phase = std::f32::consts::TAU * opd / lambdas[c] + std::f32::consts::PI;
        // Thin-film Airy interference damped smoothly with OPD coherence length (~1400 nm).
        let coh = (-opd / 1400.0).exp();
        let r_air = schlick_air.sqrt();
        let r_sub = f_sub.sqrt();
        let num = schlick_air + f_sub + 2.0 * r_air * r_sub * phase.cos() * coh;
        let den = 1.0 + schlick_air * f_sub + 2.0 * r_air * r_sub * phase.cos() * coh;
        out[c] = (num / den.max(1e-4)).clamp(0.0, 1.0);
    }
    out
}

/// Estevez & Kulla (2017) Charlie sheen NDF.
pub fn charlie_d(nh: f32, rough: f32) -> f32 {
    let r = rough.clamp(0.08, 1.0);
    let inv_r = 1.0 / (r * r);
    let sin2 = (1.0 - nh * nh).max(1e-6);
    (2.0 + inv_r) * sin2.powf(inv_r * 0.5) / std::f32::consts::TAU
}

/// The WGSL of the canonical PBR BRDF library (`lk_ess`, `lk_ms_comp`, isotropic &
/// anisotropic GGX, Charlie sheen, and Belcour-Barla thin-film iridescence).
pub fn wgsl() -> String {
    let rows: Vec<String> = ESS_COEF
        .iter()
        .map(|r| {
            let mut s = format!("{:.9}", r[4]);
            for c in r[..4].iter().rev() {
                s = format!("{c:.9} + y * ({s})");
            }
            s
        })
        .collect();
    let mut poly = rows[5].clone();
    for r in rows[..5].iter().rev() {
        poly = format!("{r} + x * ({poly})");
    }
    format!(
        "\n// generated by brdf.rs (`--ms-ggx` / `--one-brdf`, SU1): canonical unified PBR BRDF library\n\
const BRDF_PI: f32 = 3.14159265359;\n\
fn lk_ess(nv: f32, rough: f32) -> f32 {{\n    let x = 2.0 * clamp(rough, 0.02, 1.0) - 1.0;\n    let y = 2.0 * sqrt(clamp(nv, 0.02, 1.0)) - 1.0;\n    return clamp({poly}, {ESS_FLOOR:.3}, 1.0);\n}}\n\
fn lk_ms_comp(f0: vec3<f32>, nv: f32, rough: f32) -> vec3<f32> {{\n    if (!SF_MS_GGX) {{\n        if (!SF_ONE_BRDF) {{\n            return vec3<f32>(1.0);\n        }}\n    }}\n    return vec3<f32>(1.0) + f0 * (1.0 / lk_ess(nv, rough) - 1.0);\n}}\n\
fn brdf_d_ggx(nh: f32, rough: f32) -> f32 {{\n    let a = rough * rough;\n    let a2 = a * a;\n    let dd = nh * nh * (a2 - 1.0) + 1.0;\n    return a2 / max(BRDF_PI * dd * dd, 1e-6);\n}}\n\
fn brdf_v_smith_ggx(nv: f32, nl: f32, rough: f32) -> f32 {{\n    let a = rough * rough;\n    let a2 = a * a;\n    let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv);\n    let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);\n    return 0.5 / max(gv + gl, 1e-6);\n}}\n\
fn brdf_f_schlick(vh: f32, f0: vec3<f32>) -> vec3<f32> {{\n    let om = clamp(1.0 - vh, 0.0, 1.0);\n    let om2 = om * om;\n    return f0 + (vec3<f32>(1.0) - f0) * (om2 * om2 * om);\n}}\n\
fn brdf_d_ggx_aniso(nh: f32, th: f32, bh: f32, at: f32, ab: f32) -> f32 {{\n    let x = th / max(at, 1e-3);\n    let y = bh / max(ab, 1e-3);\n    let dd = x * x + y * y + nh * nh;\n    return 1.0 / max(BRDF_PI * max(at, 1e-3) * max(ab, 1e-3) * dd * dd, 1e-6);\n}}\n\
fn brdf_v_smith_aniso(nv: f32, nl: f32, tv: f32, bv: f32, tl: f32, bl: f32, at: f32, ab: f32) -> f32 {{\n    let gv = nl * length(vec3<f32>(at * tv, ab * bv, nv));\n    let gl = nv * length(vec3<f32>(at * tl, ab * bl, nl));\n    return 0.5 / max(gv + gl, 1e-6);\n}}\n\
fn brdf_ggx_aniso(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, t_in: vec3<f32>, f0: vec3<f32>, at: f32, ab: f32, rough: f32) -> vec3<f32> {{\n    let nl = max(dot(n, l), 0.0);\n    if (nl <= 0.0) {{ return vec3<f32>(0.0); }}\n    let nv = max(dot(n, v), 1e-4);\n    let h = normalize(l + v);\n    let b = normalize(cross(n, t_in));\n    let t = normalize(cross(b, n));\n    let nh = max(dot(n, h), 0.0);\n    let vh = max(dot(v, h), 0.0);\n    let d = brdf_d_ggx_aniso(nh, dot(t, h), dot(b, h), at, ab);\n    let vis = brdf_v_smith_aniso(nv, nl, dot(t, v), dot(b, v), dot(t, l), dot(b, l), at, ab);\n    let f = brdf_f_schlick(vh, f0);\n    return f * (d * vis) * lk_ms_comp(f0, nv, rough);\n}}\n\
fn brdf_d_charlie(nh: f32, rough: f32) -> f32 {{\n    let r = clamp(rough, 0.08, 1.0);\n    let inv_r = 1.0 / (r * r);\n    let sin2 = max(1.0 - nh * nh, 1e-5);\n    return (2.0 + inv_r) * pow(sin2, inv_r * 0.5) / (2.0 * BRDF_PI);\n}}\n\
fn brdf_sheen(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, sheen_col: vec3<f32>, rough: f32) -> vec3<f32> {{\n    let nl = max(dot(n, l), 0.0);\n    if (nl <= 0.0) {{ return vec3<f32>(0.0); }}\n    let nv = max(dot(n, v), 1e-4);\n    let h = normalize(l + v);\n    let nh = max(dot(n, h), 0.0);\n    let d = brdf_d_charlie(nh, rough);\n    let vis = 1.0 / max(4.0 * (nl + nv - nl * nv), 0.12);\n    return sheen_col * (d * vis);\n}}\n\
fn brdf_thin_film_fresnel(vh: f32, f0: vec3<f32>, opd_nm: f32, ior_film: f32) -> vec3<f32> {{\n    let cos_i = clamp(vh, 0.0, 1.0);\n    let sin2_t = clamp((1.0 - cos_i * cos_i) / (ior_film * ior_film), 0.0, 0.999);\n    let cos_t = sqrt(1.0 - sin2_t);\n    let opd = opd_nm * cos_t;\n    let r0a = (ior_film - 1.0) / (ior_film + 1.0);\n    let om_i = 1.0 - cos_i;\n    let f_air = r0a * r0a + (1.0 - r0a * r0a) * (om_i * om_i * om_i * om_i * om_i);\n    let om_t = 1.0 - cos_t;\n    let f_sub = f0 + (vec3<f32>(1.0) - f0) * (om_t * om_t * om_t * om_t * om_t);\n    let phase = vec3<f32>(6.2831853 * opd) / vec3<f32>(615.0, 540.0, 460.0) + vec3<f32>(BRDF_PI);\n    let coh = exp(-opd / 1400.0);\n    let ra = sqrt(max(f_air, 0.0));\n    let rs = sqrt(max(f_sub, vec3<f32>(0.0)));\n    let term = 2.0 * ra * rs * cos(phase) * coh;\n    return clamp((vec3<f32>(f_air) + f_sub + term) / max(vec3<f32>(1.0) + f_air * f_sub + term, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));\n}}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The directional albedo (F = 1) of the shaders' lobe (`lk_ggx`: GGX D, height-correlated
    /// Smith V), integrated by importance-sampling the half vector on an n x n stratified grid.
    fn e_true(nv: f64, rough: f64, n: usize) -> f64 {
        let a = (rough * rough).max(1e-4);
        let a2 = a * a;
        let (vx, vz) = ((1.0 - nv * nv).sqrt(), nv);
        let mut s = 0.0;
        for i in 0..n {
            let u1 = (i as f64 + 0.5) / n as f64;
            let ct = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).sqrt();
            let st = (1.0 - ct * ct).sqrt();
            for j in 0..n {
                let ph = std::f64::consts::TAU * (j as f64 + 0.5) / n as f64;
                let (hx, hz) = (st * ph.cos(), ct);
                let vh = vx * hx + vz * hz;
                let nl = 2.0 * vh * hz - vz;
                if nl <= 0.0 || vh <= 0.0 {
                    continue;
                }
                let gv = nl * (a2 + (1.0 - a2) * nv * nv).sqrt();
                let gl = nv * (a2 + (1.0 - a2) * nl * nl).sqrt();
                let vis = 0.5 / (gv + gl);
                s += vis * nl * 4.0 * vh / hz; // f cos / pdf, pdf = D nh / (4 vh)
            }
        }
        s / (n * n) as f64
    }

    /// The white furnace: a white (F0 = 1) rough surface under a uniform sky returns all of it.
    /// Single scattering alone loses up to two thirds; with the term, every roughness and
    /// every view from 0.1 to 1 (n.v) comes back within 2.5 %.
    #[test]
    fn furnace() {
        let mut worst: f64 = 0.0;
        let mut lost: f64 = 0.0;
        for ri in 1..=10 {
            let r = ri as f64 / 10.0;
            for vi in 1..=10 {
                let nv = vi as f64 / 10.0;
                let e = e_true(nv, r, 64);
                lost = lost.max(1.0 - e);
                let out = e * ms_comp(1.0, nv as f32, r as f32) as f64;
                worst = worst.max((out - 1.0).abs());
            }
        }
        assert!(lost > 0.5, "single scattering should lose over half at rough 1, lost {lost:.3}");
        assert!(worst < 0.025, "furnace error {worst:.4} > 2.5%");
    }

    /// The analytic split-sum fit (`lk_dfg`, Karis 2014) is not the lobe's directional albedo:
    /// its scale + bias stays flat in view angle and misses the integral by > 0.3 at rough 1.
    #[test]
    fn split_sum_fit_is_not_the_albedo() {
        let dfg_sum = |nv: f64, r: f64| {
            let c0 = [-1.0, -0.0275, -0.572, 0.022];
            let c1 = [1.0, 0.0425, 1.04, -0.04];
            let rx = r * c0[0] + c1[0];
            let ry = r * c0[1] + c1[1];
            let rz = r * c0[2] + c1[2];
            let rw = r * c0[3] + c1[3];
            let a004 = rx.min((-9.28 * nv).exp2()) * rx + ry;
            (-1.04 * a004 + rz) + (1.04 * a004 + rw)
        };
        assert!((dfg_sum(0.1, 1.0) - dfg_sum(1.0, 1.0)).abs() < 1e-6);
        assert!((e_true(0.1, 1.0, 64) - e_true(1.0, 1.0, 64)).abs() > 0.3);
    }

    #[test]
    fn wgsl_is_generated_and_gated() {
        let w = wgsl();
        assert!(w.contains("fn lk_ess(nv: f32, rough: f32) -> f32"));
        assert!(w.contains("if (!SF_MS_GGX)"));
        assert!(w.contains("if (!SF_ONE_BRDF)"));
        assert!(w.contains(&format!("{:.9}", ESS_COEF[3][4])));
        assert_eq!(ms_comp(0.0, 0.5, 0.8), 1.0);
        assert!(ms_comp(0.04, 1.0, 0.9) < 1.07, "a dielectric gains little");
        assert!(ms_comp(0.95, 1.0, 0.9) > 1.6, "a rough metal gains most");
        assert!(w.contains("fn brdf_ggx_aniso("));
        assert!(w.contains("fn brdf_sheen("));
        assert!(w.contains("fn brdf_thin_film_fresnel("));
    }

    #[test]
    fn thin_film_and_charlie_are_physical() {
        // Zero optical path difference degenerates smoothly and stays bounded in [0, 1].
        let f_oil = thin_film_fresnel(0.6, [0.04, 0.04, 0.04], 520.0, 1.48);
        assert!(f_oil.iter().all(|&c| (0.0..=1.0).contains(&c)));
        // Spectral dispersion: RGB channels should separate meaningfully for an oil slick (~520 nm OPD).
        let spread = f_oil.iter().copied().fold(0.0_f32, f32::max) - f_oil.iter().copied().fold(1.0_f32, f32::min);
        assert!(spread > 0.02, "expected spectral separation on 520 nm oil film, got {f_oil:?}");
        // Charlie sheen peaks at grazing angles (nh -> 0) and vanishes at normal incidence (nh = 1).
        assert!(charlie_d(0.15, 0.5) > charlie_d(0.95, 0.5));
        assert!(charlie_d(0.9999, 0.5) < 0.05);
    }
}
