//! (`--canopy-shade`) One cover number a street-tree species and form, so the window and far forms
//! pass the sun as the near form does: a shade that stepped where a tree changed form read as a
//! second shadow. The number acts in the sun's cut alone, on a fixed pattern of 64 x 64 places of
//! the atlas (a leaf or a few across): above zero that share of them is shut, below zero that share
//! is opened. The pattern lies on the card, so it holds still as the camera moves. It is worked out
//! at cook time from rays through the crown's own leaf cards and rides in the form's leaf material
//! (`rough_flatten` = 0.49 x cover, which no leaf shader reads), read by props_shadow.wgsl
//! `prop_shadow_cut_fs` and by the traced twins' mask (rt_leaf.rs).
use eo_props::eztree::EzMesh;
use glam::Vec3;

/// The atlas's places a side: its fifth mip's texels.
pub(crate) const CELLS: usize = 64;
/// `rough_flatten` per unit of cover.
pub(crate) const STORE: f32 = 0.49;
/// The alpha a place is cut at (`PropLibrary::alpha_test`).
const TEST: f32 = 0.42;
/// Rays an azimuth, four azimuths, at the winter noon's altitude in San Francisco.
const RAYS: usize = 150;
const ALTITUDE_DEG: f32 = 29.0;

/// props_shadow.wgsl `pr_sprig_hash`: a number in [0, 1) for a place.
pub(crate) fn place(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263));
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h & 0x00ff_ffff) as f32 / 16777216.0
}

/// The sun's mask (`CELLS` a side, rows top first) under a form's cover.
pub(crate) fn covered(shut: &[u8], cover: f32) -> Vec<u8> {
    let mut out = shut.to_vec();
    if cover != 0.0 {
        for (i, a) in out.iter_mut().enumerate() {
            if place((i % CELLS) as u32, (i / CELLS) as u32) < cover.abs() {
                *a = if cover > 0.0 { 255 } else { 0 };
            }
        }
    }
    out
}

/// Whether the card stops the sun at `uv` (the atlas's, rows top first), as the cascades' cut does:
/// the mask's bilinear alpha, then the place's own cover.
pub(crate) fn stops(shut: &[u8], uv: [f32; 2], cover: f32) -> bool {
    let n = CELLS as i64;
    let at = |x: i64, y: i64| f32::from(shut[(y.rem_euclid(n) * n + x.rem_euclid(n)) as usize]) / 255.0;
    let cell = [(uv[0].rem_euclid(1.0) * n as f32) as u32, (uv[1].rem_euclid(1.0) * n as f32) as u32];
    if cover != 0.0 && place(cell[0], cell[1]) < cover.abs() {
        return cover > 0.0;
    }
    let t = [uv[0] * n as f32 - 0.5, uv[1] * n as f32 - 0.5];
    let i = [t[0].floor() as i64, t[1].floor() as i64];
    let f = [t[0] - t[0].floor(), t[1] - t[1].floor()];
    let top = at(i[0], i[1]) * (1.0 - f[0]) + at(i[0] + 1, i[1]) * f[0];
    let bottom = at(i[0], i[1] + 1) * (1.0 - f[0]) + at(i[0] + 1, i[1] + 1) * f[0];
    top * (1.0 - f[1]) + bottom * f[1] >= TEST
}

/// The leaf cards each ray under the crown meets (their atlas places); a ray that wood stops
/// holds none.
pub(crate) struct Crown(Vec<Option<Vec<[f32; 2]>>>);

impl Crown {
    /// Rays through the inner 70 % of the leaves' bounds toward the sun.
    pub(crate) fn of(m: &EzMesh) -> Crown {
        let leaf = |v: u32| m.part.get(v as usize).is_some_and(|&p| p != 0);
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for &v in m.indices.iter().filter(|&&v| leaf(v)) {
            let p = Vec3::from(m.positions[v as usize]);
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        let (centre, radius) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut draw = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        let mut rays = Vec::with_capacity(4 * RAYS);
        for azimuth in [0.3f32, 1.9, 3.5, 5.1] {
            let h = ALTITUDE_DEG.to_radians();
            let dir = Vec3::new(h.cos() * azimuth.cos(), h.sin(), h.cos() * azimuth.sin());
            // the triangles as this azimuth sees them: their bounds across the beam
            let across = dir.cross(Vec3::Y).normalize();
            let up = across.cross(dir);
            let flat = |p: Vec3| [p.dot(across), p.dot(up)];
            const BINS: usize = 48;
            let half = radius.length().max(1.0) * 1.5;
            let mid = flat(centre);
            let bin = |v: f32, m: f32| (((v - m + half) / (2.0 * half) * BINS as f32) as isize).clamp(0, BINS as isize - 1) as usize;
            let mut bins: Vec<Vec<u32>> = vec![Vec::new(); BINS * BINS];
            for (t, tri) in m.indices.chunks_exact(3).enumerate() {
                let q = [0, 1, 2].map(|k| flat(Vec3::from(m.positions[tri[k] as usize])));
                let range = |k: usize, mm: f32| bin(q[0][k].min(q[1][k]).min(q[2][k]), mm)..=bin(q[0][k].max(q[1][k]).max(q[2][k]), mm);
                for y in range(1, mid[1]) {
                    for x in range(0, mid[0]) {
                        bins[y * BINS + x].push(t as u32);
                    }
                }
            }
            let mut taken = 0;
            while taken < RAYS {
                let q = Vec3::new(draw(), draw(), draw()) * 2.0 - Vec3::ONE;
                if q.length_squared() > 1.0 {
                    continue;
                }
                taken += 1;
                let p = centre + radius * q * 0.7;
                let o = p - dir * 100.0;
                let at = flat(p);
                let mut cards = Vec::new();
                let mut wood = false;
                for &t in &bins[bin(at[1], mid[1]) * BINS + bin(at[0], mid[0])] {
                    let tri = &m.indices[3 * t as usize..3 * t as usize + 3];
                    let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.positions[tri[k] as usize]));
                    let (e1, e2) = (b - a, c - a);
                    let pv = dir.cross(e2);
                    let det = e1.dot(pv);
                    if det.abs() < 1e-9 {
                        continue;
                    }
                    let tv = o - a;
                    let u = tv.dot(pv) / det;
                    let qv = tv.cross(e1);
                    let v = dir.dot(qv) / det;
                    if u < 0.0 || v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    if !leaf(tri[0]) {
                        wood = true;
                        break;
                    }
                    let uv = |k: usize| m.uvs.get(tri[k] as usize).copied().unwrap_or([0.0; 2]);
                    let (a, b, c) = (uv(0), uv(1), uv(2));
                    let w = 1.0 - u - v;
                    // (the atlas's rows run top first: props_lib2.rs `tree_mesh_bark`)
                    cards.push([w * a[0] + u * b[0] + v * c[0], 1.0 - (w * a[1] + u * b[1] + v * c[1])]);
                }
                rays.push((!wood).then_some(cards));
            }
        }
        Crown(rays)
    }

    /// The share of the beam the crown passes under `cover`.
    pub(crate) fn share(&self, shut: &[u8], cover: f32) -> f32 {
        let through = self.0.iter().filter(|r| r.as_ref().is_some_and(|c| !c.iter().any(|&uv| stops(shut, uv, cover)))).count();
        through as f32 / self.0.len().max(1) as f32
    }

    /// The cover under which the crown passes `target`, within what its cards can do.
    pub(crate) fn cover_for(&self, shut: &[u8], target: f32) -> f32 {
        let (mut lo, mut hi) = (-1.0f32, 1.0f32);
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            if self.share(shut, mid) > target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let best = 0.5 * (lo + hi);
        // (nothing to do where the form already passes the target)
        if (self.share(shut, 0.0) - target).abs() <= (self.share(shut, best) - target).abs() { 0.0 } else { best }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The atlas's sun mask as the cook and the traced twins make it.
    fn shut_mask() -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/vegetation/ez-vegetation-atlas-v1.png");
        let (w, _, rgba) = crate::props_lib::read_vegetation_atlas(&path, |_| {}).expect("the atlas");
        let alpha = crate::rt_leaf::alpha_mip(&rgba, w, super::super::SPRIG_MIP, true, TEST);
        assert_eq!(alpha.len(), CELLS * CELLS);
        super::super::shut_mask(alpha, TEST)
    }

    /// Every street species' three forms, before and after the cover.
    #[test]
    fn sprig_cover_brings_the_far_forms_to_the_near_share() {
        use eo_props::eztree::{StreetTreeMode, build_street_tree_geometry, street_tree_silhouette_for, street_tree_variant_count};
        let shut = shut_mask();
        let mode = StreetTreeMode::default();
        let (mut met, mut all) = (0, 0);
        for si in 0..street_tree_variant_count(0, mode).unwrap() {
            let sil = street_tree_silhouette_for(si, mode).unwrap_or(0);
            let near = build_street_tree_geometry(si, false, false, mode).unwrap();
            let target = Crown::of(&near.mesh).share(&shut, 0.0);
            let mut row = format!("{si} {}: near {:.1} %", near.species, 100.0 * target);
            for (name, distant) in [("proxy", false), ("far", true)] {
                let form = build_street_tree_geometry(sil, true, distant, mode).unwrap();
                let crown = Crown::of(&form.mesh);
                let cover = crown.cover_for(&shut, target);
                let (before, after) = (crown.share(&shut, 0.0), crown.share(&shut, cover));
                // the traced twin reads the patterned mask bilinearly
                let traced = Crown(crown.0.clone()).share(&covered(&shut, cover), 0.0);
                row += &format!("; {name} {:.1} -> {:.1} % (traced {:.1}, cover {cover:+.2})", 100.0 * before, 100.0 * after, 100.0 * traced);
                all += 1;
                met += usize::from(after <= 1.2 * target + 0.005 && after >= target / 1.2 - 0.005);
            }
            println!("{row}");
        }
        println!("within 1.2x (or 0.5 point) of the near form: {met} of {all}");
        assert!(met * 4 >= all * 3, "{met} of {all}");
        let half = covered(&vec![0u8; CELLS * CELLS], 0.5);
        let share = half.iter().filter(|&&a| a == 255).count() as f32 / half.len() as f32;
        assert!((share - 0.5).abs() < 0.03, "{share}");
    }
}
