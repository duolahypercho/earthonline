//! Survey-supported crown extents and inferred habitat patches. The dry roots
//! and emergent stems are checked against the live street, trail and lake meshes.
use crate::park_canopy::Crown;
use crate::vegetation::{BankForm, Kind, Plant, PlantDetail, TIP_NONE, field, hash, sword_fern_scale};
use anyhow::{Result, ensure};
use flate2::read::GzDecoder;
use std::{fs::File, io::Read, path::Path};

/// Subform tag for deterministic woodland understory companions generated around
/// surveyed fern sites and woodland tree crowns.
#[derive(Clone, Copy)]
enum Understory {
    Base,
    SwordFern,
    WoodlandScrub,
    ToyonShrub,
    WoodlandSward,
}

pub struct Habitat {
    pub crowns: Vec<Crown>,
    pub plants: Vec<PlantSite>,
}

impl Habitat {
    pub fn load(root: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        GzDecoder::new(File::open(
            root.join("public/data/sf/golden-gate-park-habitat.bin.gz"),
        )?)
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
        let mut h = Self::decode(&bytes)?;
        h.enrich_woodland_understory();
        Ok(h)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 12 && &bytes[..4] == b"EOH1",
            "invalid habitat header"
        );
        let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
        let m = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        ensure!(
            (1..=100_000).contains(&n)
                && (1..=200_000).contains(&m)
                && bytes.len() == 12 + 13 * n + 5 * m,
            "invalid habitat record count"
        );
        let end = 12 + 13 * n;
        let crowns = Crown::records(&bytes[12..end])?;
        let mut plants = Vec::with_capacity(m);
        for p in bytes[end..].chunks_exact(5) {
            ensure!(p[4] <= 4, "invalid park plant form");
            let x = i16::from_le_bytes([p[0], p[1]]);
            let z = i16::from_le_bytes([p[2], p[3]]);
            let dx = ((hash(x as i64, z as i64, 402) - 0.5) * 1.3) as f32;
            let dz = ((hash(x as i64, z as i64, 403) - 0.5) * 1.3) as f32;
            plants.push(PlantSite {
                x,
                z,
                dx,
                dz,
                salt: 0,
                understory: Understory::Base,
                form: p[4],
            });
        }
        Ok(Self { crowns, plants })
    }

    /// Layer sword-fern colonies, evergreen woodland shrubs, and shade tufts
    /// beneath surveyed woodland crowns and around mapped fern sites so wooded
    /// hills (Strawberry Hill, Blue Heron Lake, North Lake) read as lush SF
    /// woodland instead of bare terrain with isolated bushes. Strictly adds only
    /// non-emergent forms (2 and 3) so emergent lake margins remain exact.
    fn enrich_woodland_understory(&mut self) {
        let inv_scale = 1.0 / eo_data::groundscale::scale().max(1e-6);
        let base_count = self.plants.len();
        let mut extra = Vec::with_capacity(base_count * 2 + self.crowns.len() * 4);

        // 1. Expand isolated fern sites (form == 2) into multi-frond sword-fern drifts.
        for idx in 0..base_count {
            let p = &self.plants[idx];
            if p.form != 2 {
                continue;
            }
            let (ix, iz) = (p.x as i64, p.z as i64);
            let cluster = field(f64::from(p.x), f64::from(p.z), 14.0, 441);
            let hill_boost = ((-5220.0..=-4780.0).contains(&f64::from(p.x)) && (930.0..=1230.0).contains(&f64::from(p.z)))
                || ((-7420.0..=-7150.0).contains(&f64::from(p.x)) && (810.0..=1045.0).contains(&f64::from(p.z)));
            let companions = if hill_boost {
                1 + usize::from(cluster > 0.42)
            } else {
                usize::from(cluster > 0.52)
            };
            for k in 0..companions {
                let salt = 500 + 37 * (k as u32 + 1);
                let ang = hash(ix, iz, salt) * std::f64::consts::TAU;
                let rad = 1.25 + 2.75 * hash(ix, iz, salt + 1).sqrt();
                let dx = p.dx + (ang.cos() * rad) as f32;
                let dz = p.dz + (ang.sin() * rad) as f32;
                let roll = hash(ix, iz, salt + 2);
                let (form, understory) = if roll < 0.78 {
                    (2, Understory::SwordFern)
                } else if roll < 0.90 {
                    (2, Understory::WoodlandSward)
                } else {
                    (3, Understory::WoodlandScrub)
                };
                extra.push(PlantSite {
                    x: p.x,
                    z: p.z,
                    dx,
                    dz,
                    salt,
                    understory,
                    form,
                });
            }
        }

        // 2. Carpet beneath surveyed woodland tree crowns (skipping small saplings/ornamentals).
        for (ci, crown) in self.crowns.iter().enumerate() {
            let major_m = f64::from(crown.major) * inv_scale;
            if major_m < 3.2 || crown.height < 6.5 {
                continue;
            }
            let sx = crown.x * inv_scale;
            let sz = crown.z * inv_scale;
            let (ix, iz) = (sx.round() as i64, sz.round() as i64);
            let (bx, bz) = (ix.clamp(-32760, 32760) as i16, iz.clamp(-32760, 32760) as i16);
            // Richer understory on Strawberry Hill / Blue Heron / North Lake woodland hillsides.
            let hill_boost = ((-5220.0..=-4780.0).contains(&sx) && (930.0..=1230.0).contains(&sz))
                || ((-7420.0..=-7150.0).contains(&sx) && (810.0..=1045.0).contains(&sz));
            // Keep the Polo Fields tea-tree hedge corridor low (ferns/tufts only) so trunks & vista stay open.
            let in_polo_corridor =
                (-6720.0..=-6220.0).contains(&sx) && (915.0..=1185.0).contains(&sz);
            let patch = field(sx, sz, 18.0, 611);
            let count = if hill_boost {
                3 + usize::from(major_m > 5.2) + usize::from(patch > 0.55)
            } else {
                usize::from(patch > 0.32) + usize::from(major_m > 5.8 && patch > 0.52)
            };
            for k in 0..count {
                let salt = 1200 + 53 * (k as u32 + 1) + (ci as u32 % 17) * 3;
                let ang = (k as f64 * 2.39996 + hash(ix, iz, salt) * 1.1) % std::f64::consts::TAU;
                let r_frac = 0.28 + 0.88 * hash(ix, iz, salt + 1).sqrt();
                let rad = (major_m * r_frac).min(7.5);
                let dx = (sx - f64::from(bx) + ang.cos() * rad) as f32;
                let dz = (sz - f64::from(bz) + ang.sin() * rad) as f32;
                let roll = hash(ix, iz, salt + 2);
                let (form, understory) = if in_polo_corridor {
                    if roll < 0.72 {
                        (2, Understory::SwordFern)
                    } else {
                        (2, Understory::WoodlandSward)
                    }
                } else if roll < 0.58 {
                    (2, Understory::SwordFern)
                } else if roll < 0.76 {
                    (3, Understory::WoodlandScrub)
                } else if roll < 0.88 {
                    (3, Understory::ToyonShrub)
                } else {
                    (2, Understory::WoodlandSward)
                };
                extra.push(PlantSite {
                    x: bx,
                    z: bz,
                    dx,
                    dz,
                    salt,
                    understory,
                    form,
                });
            }
        }

        // 3. Carpet sunlit and shaded woodland slopes of Strawberry Hill (island & surrounding
        // Blue Heron Lake woods) and North Lake banks with layered sword-fern banks and coastal
        // coffeeberry/toyon understory. eo-app clips all sites off mapped trails and lake water.
        for (zone_salt, x0, x1, z0, z1, step, base_p, gain_p) in [
            (2100u32, -5136i32, -4854i32, 950i32, 1152i32, 2i32, 0.58f64, 0.38f64), // Strawberry Hill slopes
            (2400u32, -7386i32, -7180i32, 834i32, 1018i32, 2i32, 0.50f64, 0.44f64), // North Lake wooded shores
        ] {
            let mut z = z0;
            while z <= z1 {
                let mut x = x0;
                while x <= x1 {
                    let (ix, iz) = (x as i64, z as i64);
                    let macro_drift = field(f64::from(x), f64::from(z), 15.0, zone_salt);
                    let micro_drift = field(f64::from(x), f64::from(z), 5.8, zone_salt + 1);
                    let prob = base_p + gain_p * macro_drift * (0.52 + 0.48 * micro_drift);
                    if hash(ix, iz, zone_salt + 2) < prob {
                        let dx = ((hash(ix, iz, zone_salt + 3) - 0.5) * f64::from(step) * 0.94) as f32;
                        let dz = ((hash(ix, iz, zone_salt + 4) - 0.5) * f64::from(step) * 0.94) as f32;
                        let roll = hash(ix, iz, zone_salt + 5);
                        let (form, understory) = if roll < 0.64 {
                            (2, Understory::SwordFern)
                        } else if roll < 0.82 {
                            (3, Understory::WoodlandScrub)
                        } else if roll < 0.91 {
                            (3, Understory::ToyonShrub)
                        } else {
                            (2, Understory::WoodlandSward)
                        };
                        extra.push(PlantSite {
                            x: x as i16,
                            z: z as i16,
                            dx,
                            dz,
                            salt: zone_salt + 17,
                            understory,
                            form,
                        });
                    }
                    x += step;
                }
                z += step;
            }
        }

        self.plants.extend(extra);
    }
}

/// The base understory fern's (form 2) scale at its noises' ends, per axis (`plant_with`:
/// size 0.78-1.50, width the size times 0.88-1.34, both times 1.15): its range for
/// [`sword_fern_scale`]. A test checks every fern falls inside and reaches both ends.
const BASE_FERN_SCALE_RANGE: [[f32; 2]; 3] = {
    let xz = [0.78 * 0.88 * 1.15, (0.78 + 0.72) * (0.88 + 0.46) * 1.15];
    [xz, [0.78 * 1.15, (0.78 + 0.72) * 1.15], xz]
};

/// The SwordFern understory's the same (size 0.94-1.66, width the size times 1.02-1.38,
/// times 1.18 across and the size times 1.12 up).
const SWORD_FERN_SCALE_RANGE: [[f32; 2]; 3] = {
    let xz = [0.94 * 1.02 * 1.18, (0.94 + 0.72) * (1.02 + 0.36) * 1.18];
    [xz, [0.94 * 1.12, (0.94 + 0.72) * 1.12], xz]
};

pub struct PlantSite {
    x: i16,
    z: i16,
    dx: f32,
    dz: f32,
    salt: u32,
    understory: Understory,
    pub form: u8,
}

impl PlantSite {
    fn noise(&self, seed: u32) -> f64 {
        hash(self.x as i64, self.z as i64, seed.wrapping_add(self.salt))
    }

    pub fn position(&self) -> (f64, f64) {
        let [x, z] = eo_data::groundscale::plan([
            f64::from(self.x) + f64::from(self.dx),
            f64::from(self.z) + f64::from(self.dz),
        ]);
        (x, z)
    }

    pub fn emergent(&self) -> bool {
        matches!(self.form, 0 | 4)
    }

    pub fn plant(&self, ground: f64) -> Plant {
        self.plant_with(ground, crate::vegetation::plant_detail())
    }

    /// [`Self::plant`] under the near-plant switches `detail` (with `fern_pinnae` the
    /// ferns' scale is mapped into the published leaf length, [`sword_fern_scale`]).
    pub fn plant_with(&self, ground: f64, detail: PlantDetail) -> Plant {
        let (x, z) = self.position();
        match self.understory {
            Understory::Base => {
                let size = (0.78 + 0.72 * self.noise(405)) as f32;
                let width = size * (0.88 + 0.46 * self.noise(406)) as f32;
                // Use coreless open-branch foliage (`BankForm::Willow`, solid_core = false)
                // for form == 3 evergreen woodland scrub so shaded understory never exposes
                // opaque grey icosphere cores.
                let (kind, scale_xz, scale_y, sink) = match self.form {
                    3 => (Kind::Bank(BankForm::Willow), width * 0.52, size * 0.44, 0.18),
                    0 => (Kind::Bank(BankForm::Cattail), width, size, 0.035),
                    1 => (Kind::Bank(BankForm::Willow), width, size, 0.08),
                    2 => (Kind::Bank(BankForm::Fern), width * 1.15, size * 1.15, 0.10),
                    _ => (Kind::Bank(BankForm::Rush), width, size, 0.035),
                };
                let shade = (0.74 + 0.38 * self.noise(407)) as f32;
                let lush = (0.94 + 0.14 * self.noise(408)) as f32;
                let tint = if self.form == 3 {
                    [shade * 0.78, shade * (lush * 0.94), shade * 0.72]
                } else {
                    [shade * 0.94, shade * lush, shade * 0.88]
                };
                let scale = [scale_xz, scale_y, scale_xz];
                Plant {
                    kind,
                    pos: [x, ground - sink, z],
                    yaw: self.noise(404) * std::f64::consts::TAU,
                    scale: if kind == Kind::Bank(BankForm::Fern) { sword_fern_scale(scale, BASE_FERN_SCALE_RANGE, detail) } else { scale },
                    rank: self.noise(409) as f32,
                    tint,
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                }
            }
            Understory::SwordFern => {
                let size = (0.94 + 0.72 * self.noise(405)) as f32;
                let width = size * (1.02 + 0.36 * self.noise(406)) as f32;
                let shade = (0.68 + 0.44 * self.noise(407)) as f32;
                let hue = (0.92 + 0.18 * self.noise(408)) as f32;
                Plant {
                    kind: Kind::Bank(BankForm::Fern),
                    pos: [x, ground - 0.06, z],
                    yaw: self.noise(404) * std::f64::consts::TAU,
                    scale: sword_fern_scale([width * 1.18, size * 1.12, width * 1.18], SWORD_FERN_SCALE_RANGE, detail),
                    rank: self.noise(409) as f32,
                    tint: [shade * 0.90, shade * hue, shade * 0.84],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                }
            }
            Understory::WoodlandScrub => {
                // Compact coreless coastal-evergreen shrub (BankForm::Willow, h=2.45m -> ~1.1..1.7m)
                // sunk cleanly into slope soil so zero bottom edges or grey cores ever show.
                let h = (0.44 + 0.28 * self.noise(405)) as f32;
                let w = (0.50 + 0.32 * self.noise(406)) as f32;
                let shade = (0.66 + 0.32 * self.noise(407)) as f32;
                let hue = (0.92 + 0.16 * self.noise(408)) as f32;
                Plant {
                    kind: Kind::Bank(BankForm::Willow),
                    pos: [x, ground - 0.18, z],
                    yaw: self.noise(404) * std::f64::consts::TAU,
                    scale: [w, h, w],
                    rank: self.noise(409) as f32,
                    tint: [shade * 0.78, shade * hue, shade * 0.72],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                }
            }
            Understory::ToyonShrub => {
                // Deeper olive-emerald coastal woodland shrub variant (coreless airy sprays).
                let h = (0.38 + 0.26 * self.noise(405)) as f32;
                let w = (0.46 + 0.30 * self.noise(406)) as f32;
                let shade = (0.62 + 0.30 * self.noise(407)) as f32;
                Plant {
                    kind: Kind::Bank(BankForm::Willow),
                    pos: [x, ground - 0.18, z],
                    yaw: self.noise(404) * std::f64::consts::TAU,
                    scale: [w, h, w],
                    rank: self.noise(409) as f32,
                    tint: [shade * 0.74, shade * 0.92, shade * 0.68],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                }
            }
            Understory::WoodlandSward => {
                let size = (0.78 + 0.54 * self.noise(405)) as f32;
                let width = size * (1.15 + 0.42 * self.noise(406)) as f32;
                let shade = (0.66 + 0.32 * self.noise(407)) as f32;
                Plant {
                    kind: Kind::Tuft,
                    pos: [x, ground - 0.10, z],
                    yaw: self.noise(404) * std::f64::consts::TAU,
                    scale: [width * 1.35, size * 1.15, width * 1.35],
                    rank: self.noise(409) as f32,
                    tint: [shade * 0.88, shade * 1.04, shade * 0.78],
                    grad: [0.0; 2],
                    tip: TIP_NONE,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn woodland_and_banks_are_readable_and_repeatable() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let h = Habitat::load(&root).unwrap();
        let base = Crown::load(&root).unwrap();
        assert!(h.crowns.len() > base.len());
        for form in [0, 1, 2, 3, 4] {
            let p = h.plants.iter().find(|p| p.form == form).unwrap();
            assert_eq!(p.plant(12.0).pos, p.plant(12.0).pos);
        }
        assert!(Habitat::decode(b"EOH1").is_err());
        let (_, water) = crate::plaza::load_areas(&root).unwrap();
        let radius = 7.0 * eo_data::groundscale::scale();
        let wet_sites: Vec<_> = h
            .plants
            .iter()
            .filter(|p| p.emergent())
            .map(PlantSite::position)
            .collect();
        for (id, wet) in [
            ("r12908", true),
            ("r1439751", true),
            ("r1439752", true),
            ("r1439753", true),
            ("r2165709", true),
            ("w100844313", true),
            ("w16750564", false),
            ("w24308365", false),
        ] {
            let lake = water
                .iter()
                .find(|a| a.id == format!("osm-water-{id}"))
                .unwrap();
            let bounds = crate::plaza::footprint_bounds(&lake.polygon);
            let at_bank = wet_sites.iter().any(|&(x, z)| {
                x >= bounds.min_x - radius
                    && x <= bounds.max_x + radius
                    && z >= bounds.min_z - radius
                    && z <= bounds.max_z + radius
                    && crate::waterfront::ring_distance(&lake.polygon, x, z) <= radius
            });
            assert_eq!(at_bank, wet, "emergent margin at {id}");
        }
    }

    /// The habitat's ferns summed (count, scale, place, tint, yaw and rank).
    fn fern_sums(plants: impl Iterator<Item = Plant>) -> [f64; 8] {
        let mut s = [0f64; 8];
        for pl in plants.filter(|p| p.kind == Kind::Bank(BankForm::Fern)) {
            s[0] += 1.0;
            for k in 0..3 {
                s[1 + k] += pl.scale[k] as f64;
            }
            s[4] += pl.pos[0] + pl.pos[1] + pl.pos[2];
            s[5] += (pl.tint[0] + 2.0 * pl.tint[1] + 3.0 * pl.tint[2]) as f64;
            s[6] += pl.yaw + pl.rank as f64;
            s[7] += (pl.scale[0] * pl.scale[0] + pl.scale[1] * pl.scale[1]) as f64;
        }
        s
    }

    #[test]
    fn habitat_ferns_hold_the_published_leaf_and_off_is_unchanged() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let h = Habitat::load(&root).unwrap();
        // `--no-fern-pinnae`: the ferns as placed at 10f07da5 (sums recorded there): the
        // count exact, the float sums to their rounding.
        let off = fern_sums(h.plants.iter().map(|p| p.plant_with(12.0, PlantDetail::NONE)));
        let before = [41884.0, 70495.36665958166, 58494.9574111104, 70495.36665958166, -198930134.0121568, 210513.3612859249, 152433.98183075828, 208916.7978836298];
        assert_eq!(off[0], before[0]);
        for (k, (a, b)) in off.iter().zip(before).enumerate().skip(1) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{k}: {a} vs {b}");
        }
        // on: each fern's scale is its off scale mapped from its own placement's range; every
        // other field, and every other plant, as off.
        let (mut sword, mut base) = (Vec::new(), Vec::new());
        for site in &h.plants {
            let (p, old) = (site.plant_with(12.0, PlantDetail::ALL), site.plant_with(12.0, PlantDetail::NONE));
            assert_eq!((p.kind, p.pos, p.yaw, p.rank, p.tint, p.grad, p.tip), (old.kind, old.pos, old.yaw, old.rank, old.tint, old.grad, old.tip));
            if p.kind != Kind::Bank(BankForm::Fern) {
                assert_eq!(p.scale, old.scale);
                continue;
            }
            let (ferns, range) = if matches!(site.understory, Understory::SwordFern) {
                (&mut sword, SWORD_FERN_SCALE_RANGE)
            } else {
                (&mut base, BASE_FERN_SCALE_RANGE)
            };
            assert_eq!(p.scale, sword_fern_scale(old.scale, range, PlantDetail::ALL));
            ferns.push((p.scale, old.scale));
        }
        assert_eq!(sword.len() + base.len(), 41884);
        for (what, ferns, range) in [("SwordFern", &sword, SWORD_FERN_SCALE_RANGE), ("base fern", &base, BASE_FERN_SCALE_RANGE)] {
            // each range is the placement's own: it holds every fern, and both its ends are
            // reached (within 5 % of it), so the mapping keeps the spread.
            for (k, [a, b]) in range.into_iter().enumerate() {
                let min = ferns.iter().map(|f| f.1[k]).fold(f32::MAX, f32::min);
                let max = ferns.iter().map(|f| f.1[k]).fold(0.0, f32::max);
                assert!(min >= a - 1e-5 && max <= b + 1e-5, "{what} axis {k}: {min}..{max} outside {range:?}");
                assert!(min - a <= 0.05 * (b - a) && b - max <= 0.05 * (b - a), "{what} axis {k}: {min}..{max} of {range:?}");
            }
            crate::vegetation::assert_sword_fern_sizes_vary(&ferns.iter().map(|f| f.0).collect::<Vec<_>>(), what);
        }
    }
}
