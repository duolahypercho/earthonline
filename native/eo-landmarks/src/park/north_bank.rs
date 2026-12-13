//! Inferred wet-bank colonies and layered woodland shore understory at the
//! North Lake restoration site. Positions follow the mapped shore and actual
//! floor, including natural breaks between stands.
use super::Park;
use crate::park_verge_life::Form as VergeForm;
use crate::vegetation::{BankForm, Kind, Plant, PlantDetail, TIP_NONE, field, hash, sword_fern_scale};

/// The bank ferns' scale at their noises' ends, per axis (`north_bank_plants_with`: across
/// 0.92-1.64, up 0.82-1.46): their range for [`sword_fern_scale`]. A test checks every fern
/// falls inside and reaches both ends.
const NORTH_BANK_FERN_SCALE_RANGE: [[f32; 2]; 3] = [[0.92, 0.92 + 0.72], [0.82, 0.82 + 0.64], [0.92, 0.92 + 0.72]];

impl Park {
    pub fn north_bank_plants(
        &self,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
    ) -> Vec<Plant> {
        self.north_bank_plants_with(ground, blocked, crate::vegetation::plant_detail())
    }

    /// [`Self::north_bank_plants`] under the near-plant switches `detail` (with
    /// `fern_pinnae` the ferns' scale is mapped into the published leaf length, [`sword_fern_scale`]).
    pub fn north_bank_plants_with(
        &self,
        ground: &dyn Fn(f64, f64) -> f64,
        blocked: &dyn Fn(f64, f64) -> bool,
        detail: PlantDetail,
    ) -> Vec<Plant> {
        let Some(lake) = self
            .lakes
            .iter()
            .find(|l| l.outline.area.id == "osm-water-r2165709")
        else {
            return vec![];
        };
        let ring = &lake.outline.area.polygon;
        let scale = eo_data::groundscale::scale();
        let wet_side = ring
            .iter()
            .zip(ring.iter().cycle().skip(1))
            .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
            .sum::<f64>()
            .signum();
        let mut plants = Vec::new();
        let mut station = 0i64;
        let step = 0.83 * scale;
        let mut next = 0.5 * step;
        for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let length = dx.hypot(dz);
            if length < f64::EPSILON {
                continue;
            }
            let (ux, uz) = (dx / length, dz / length);
            while next < length {
                let r = |k| hash(station, 27, k);
                let along = (next + (r(4) - 0.5) * 0.52 * step).clamp(0.0, length);
                let (sx, sz) = (a[0] + ux * along, a[1] + uz * along);
                let patch = field(sx / scale, sz / scale, 8.5, 832);
                let bank_drift = field(sx / scale, sz / scale, 6.2, 877);

                let make_plant =
                    |kind: Kind, x: f64, z: f64, scale_xyz: [f32; 3], yaw: f64, rank: f32, tint: [f32; 3], max_grad: f64| {
                        let y = ground(x, z);
                        Plant {
                            kind,
                            pos: [x, y - 0.012, z],
                            yaw,
                            scale: scale_xyz,
                            rank,
                            tint,
                            grad: [
                                ((ground(x + 0.12, z) - ground(x - 0.12, z)) / 0.24)
                                    .clamp(-max_grad, max_grad) as f32,
                                ((ground(x, z + 0.12) - ground(x, z - 0.12)) / 0.24)
                                    .clamp(-max_grad, max_grad) as f32,
                            ],
                            tip: TIP_NONE,
                        }
                    };

                // 1. Rush & cattail pockets in the shallow shelf, seep monkeyflower on damp bank soil.
                for rush in [true, false] {
                    let local = if rush {
                        patch
                    } else {
                        0.6 * patch + 0.4 * field(sx / scale, sz / scale, 3.8, 919)
                    };
                    let chance = if rush {
                        (local - 0.24) * 1.75
                    } else {
                        (local - 0.29) * 1.45
                    };
                    let salt = if rush { 20 } else { 40 };
                    if r(salt) >= chance {
                        continue;
                    }
                    let offset = if rush {
                        0.16 + 1.42 * r(salt + 1)
                    } else {
                        -0.12 - 1.12 * r(salt + 1)
                    };
                    let x = sx - uz * wet_side * offset * scale;
                    let z = sz + ux * wet_side * offset * scale;
                    if blocked(x, z) || self.blocks_planting(x, z) {
                        continue;
                    }
                    let y = ground(x, z);
                    let relative = y - lake.level;
                    if rush {
                        if !(-0.67..=0.22).contains(&relative) {
                            continue;
                        }
                    } else if !(-0.07..=0.91).contains(&relative) || lake.outline.contains(x, z) {
                        continue;
                    }
                    let kind = if rush {
                        if patch > 0.76 && relative < -0.05 && r(82) < 0.20 {
                            Kind::Bank(BankForm::Cattail)
                        } else {
                            Kind::Bank(BankForm::Rush)
                        }
                    } else {
                        Kind::SeepMonkeyflower((r(81) * 3.0) as u8)
                    };
                    let width = if rush {
                        0.85 + 0.62 * r(salt + 2)
                    } else {
                        0.78 + 0.44 * r(salt + 2)
                    };
                    let height = if rush {
                        1.15 + 0.58 * r(salt + 3)
                    } else {
                        0.74 + 0.45 * r(salt + 3)
                    };
                    let tint = (0.82 + 0.22 * r(salt + 4)) as f32;
                    plants.push(make_plant(
                        kind,
                        x,
                        z,
                        [width as f32, height as f32, width as f32],
                        r(salt + 5) * std::f64::consts::TAU,
                        r(salt + 6) as f32,
                        [tint * 0.96, tint, tint * 0.92],
                        1.1,
                    ));
                }

                // 2. Layered woodland sword ferns carpeting the rising shore slopes behind the water.
                let fern_chance = 0.42 + 0.56 * bank_drift;
                if r(120) < fern_chance {
                    let count = 1
                        + usize::from(bank_drift > 0.36)
                        + usize::from(bank_drift > 0.72);
                    for k in 0..count {
                        let s = 122 + 17 * k as u32;
                        let offset = -(0.50 + 7.2 * r(s));
                        let x = sx - uz * wet_side * offset * scale + ux * (r(s + 1) - 0.5) * 1.05;
                        let z = sz + ux * wet_side * offset * scale + uz * (r(s + 1) - 0.5) * 1.05;
                        if blocked(x, z) || self.blocks_planting(x, z) || lake.outline.contains(x, z)
                        {
                            continue;
                        }
                        let relative = ground(x, z) - lake.level;
                        if !(0.06..=5.2).contains(&relative) {
                            continue;
                        }
                        let w = 0.92 + 0.72 * r(s + 2);
                        let h = 0.82 + 0.64 * r(s + 3);
                        let shade = (0.72 + 0.34 * r(s + 4)) as f32;
                        plants.push(make_plant(
                            Kind::Bank(BankForm::Fern),
                            x,
                            z,
                            sword_fern_scale([w as f32, h as f32, w as f32], NORTH_BANK_FERN_SCALE_RANGE, detail),
                            r(s + 5) * std::f64::consts::TAU,
                            r(s + 6) as f32,
                            [shade * 0.90, shade * 1.05, shade * 0.84],
                            1.1,
                        ));
                    }
                }

                // 3. Coastal ivy groundcover patches, weathered fallen logs, and mossy root flares
                // carpeting the damp wooded bank behind the shore.
                if r(200) < 0.46 + 0.46 * bank_drift {
                    let offset = -(0.65 + 6.8 * r(201));
                    let x = sx - uz * wet_side * offset * scale;
                    let z = sz + ux * wet_side * offset * scale;
                    if !blocked(x, z) && !self.blocks_planting(x, z) && !lake.outline.contains(x, z)
                    {
                        let relative = ground(x, z) - lake.level;
                        if (0.10..=5.2).contains(&relative) {
                            let w = 1.02 + 0.66 * r(202);
                            let h = 0.82 + 0.44 * r(203);
                            let shade = (0.82 + 0.24 * r(204)) as f32;
                            plants.push(make_plant(
                                Kind::Verge(VergeForm::WoodlandIvy),
                                x,
                                z,
                                [w as f32, h as f32, w as f32],
                                r(205) * std::f64::consts::TAU,
                                r(206) as f32,
                                [shade * 0.94, shade * 1.04, shade * 0.92],
                                1.1,
                            ));
                        }
                    }
                }
                if station % 4 == 1 && r(240) < 0.34 {
                    let offset = -(0.60 + 4.2 * r(241));
                    let x = sx - uz * wet_side * offset * scale;
                    let z = sz + ux * wet_side * offset * scale;
                    if !blocked(x, z) && !self.blocks_planting(x, z) && !lake.outline.contains(x, z)
                    {
                        let relative = ground(x, z) - lake.level;
                        if (0.10..=3.4).contains(&relative) {
                            let girth = 0.84 + 0.40 * r(242);
                            let len = 0.90 + 0.50 * r(243);
                            let tone = (0.84 + 0.22 * r(244)) as f32;
                            let shore_yaw = ux.atan2(uz) + (r(245) - 0.5) * 0.7;
                            plants.push(make_plant(
                                Kind::Verge(VergeForm::FallenLog),
                                x,
                                z,
                                [girth as f32, girth as f32, len as f32],
                                shore_yaw,
                                r(246) as f32,
                                [tone; 3],
                                0.65,
                            ));
                        }
                    }
                }
                if station % 3 == 0 && r(252) < 0.40 {
                    let offset = -(0.55 + 4.8 * r(253));
                    let x = sx - uz * wet_side * offset * scale;
                    let z = sz + ux * wet_side * offset * scale;
                    if !blocked(x, z) && !self.blocks_planting(x, z) && !lake.outline.contains(x, z)
                    {
                        let relative = ground(x, z) - lake.level;
                        if (0.08..=3.8).contains(&relative) {
                            let spread = 0.85 + 0.45 * r(254);
                            let h = 0.82 + 0.36 * r(255);
                            let tone = (0.86 + 0.22 * r(256)) as f32;
                            plants.push(make_plant(
                                Kind::Verge(VergeForm::MossyRoots),
                                x,
                                z,
                                [spread as f32, h as f32, spread as f32],
                                r(257) * std::f64::consts::TAU,
                                r(258) as f32,
                                [tone; 3],
                                0.85,
                            ));
                        }
                    }
                }

                // 4. Low coreless coastal evergreen shrub clusters backing the fern bank
                // (compact BankForm::Willow avoids solid-core icosphere lumps at close range).
                if station % 3 == 1 && r(270) < 0.20 + 0.32 * patch {
                    let offset = -(2.4 + 4.0 * r(271));
                    let x = sx - uz * wet_side * offset * scale;
                    let z = sz + ux * wet_side * offset * scale;
                    if !blocked(x, z) && !self.blocks_planting(x, z) && !lake.outline.contains(x, z)
                    {
                        let relative = ground(x, z) - lake.level;
                        if (0.35..=4.2).contains(&relative) {
                            let w = 0.42 + 0.28 * r(272);
                            let h = 0.34 + 0.24 * r(273);
                            let shade = (0.68 + 0.28 * r(274)) as f32;
                            plants.push(make_plant(
                                Kind::Bank(BankForm::Willow),
                                x,
                                z,
                                [w as f32, h as f32, w as f32],
                                r(275) * std::f64::consts::TAU,
                                r(276) as f32,
                                [shade * 0.78, shade * 0.96, shade * 0.72],
                                0.0,
                            ));
                        }
                    }
                }

                station += 1;
                next += step;
            }
            next -= length;
        }
        plants
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn north_lake_colonies_follow_damp_soil_and_clear_blocked_ground() {
        let root = eo_data::DataPaths::discover().unwrap();
        let grid = eo_data::ElevationGrid::load(&root).unwrap();
        let park = Park::load(&root.repo_root, &grid, vec![], vec![]).unwrap();
        let margins = park.bank_margins();
        let ground = |x, z| {
            let y = park.ground_under_water(x, z, grid.ground(x, z));
            margins.bank_ground(x, z, y, || park.lake_level_at(x, z).is_some())
        };
        let all = park.north_bank_plants(&ground, &|_, _| false);
        let north = park
            .lakes
            .iter()
            .find(|l| l.outline.area.id == "osm-water-r2165709")
            .unwrap();
        let mut forms = [0; 3];
        for plant in &all {
            let [x, y, z] = plant.pos;
            assert!(
                (y + 0.012 - ground(x, z)).abs() < 1e-4 && plant.grad.iter().all(|v| v.is_finite())
            );
            if let Kind::SeepMonkeyflower(form) = plant.kind {
                assert!(
                    !north.outline.contains(x, z)
                        && (-0.071..=0.911).contains(&(ground(x, z) - north.level))
                );
                forms[form as usize] += 1;
            }
        }
        assert!(forms.into_iter().all(|n| n > 10));
        assert!(
            all.iter()
                .any(|p| matches!(p.kind, Kind::Bank(BankForm::Rush)))
        );
        assert!(
            all.iter()
                .any(|p| matches!(p.kind, Kind::Bank(BankForm::Fern)))
        );
        assert!(park.north_bank_plants(&ground, &|_, _| true).is_empty());

        // `--no-fern-pinnae`: the ferns as placed at 10f07da5 (sums recorded there: the
        // counts exact, the float sums to their rounding); on, the same plants, each fern's
        // scale its off one mapped from the bank's range, keeping their spread.
        let fern_sums = |plants: &[Plant]| {
            let mut s = [0f64; 8];
            for pl in plants.iter().filter(|p| p.kind == Kind::Bank(BankForm::Fern)) {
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
        };
        let off = park.north_bank_plants_with(&ground, &|_, _| false, PlantDetail::NONE);
        let before = [1533.0, 1966.2712942957878, 1750.7025328278542, 1966.2712942957878, -9760842.33171192, 7509.880282878876, 5617.915696710949, 4637.591380476952];
        assert_eq!(off.len(), 3507);
        let off_sums = fern_sums(&off);
        assert_eq!(off_sums[0], before[0]);
        for (k, (a, b)) in off_sums.iter().zip(before).enumerate().skip(1) {
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{k}: {a} vs {b}");
        }
        let on = park.north_bank_plants_with(&ground, &|_, _| false, PlantDetail::ALL);
        assert_eq!(on.len(), off.len());
        let mut ferns = Vec::new();
        for (p, old) in on.iter().zip(&off) {
            if p.kind == Kind::Bank(BankForm::Fern) {
                assert_eq!(p.scale, sword_fern_scale(old.scale, NORTH_BANK_FERN_SCALE_RANGE, PlantDetail::ALL));
                ferns.push(p.scale);
            } else {
                assert_eq!(p.scale, old.scale);
            }
            assert_eq!((p.kind, p.pos, p.yaw, p.rank, p.tint, p.grad, p.tip), (old.kind, old.pos, old.yaw, old.rank, old.tint, old.grad, old.tip));
        }
        // the range is the bank's own: it holds every fern and both its ends are reached
        // (within 5 % of it), so the mapping keeps the spread.
        for (k, [a, b]) in NORTH_BANK_FERN_SCALE_RANGE.into_iter().enumerate() {
            let olds = off.iter().filter(|p| p.kind == Kind::Bank(BankForm::Fern)).map(|p| p.scale[k]);
            let (min, max) = olds.fold((f32::MAX, 0.0f32), |(lo, hi), s| (lo.min(s), hi.max(s)));
            assert!(min >= a - 1e-5 && max <= b + 1e-5, "axis {k}: {min}..{max} outside {a}..{b}");
            assert!(min - a <= 0.05 * (b - a) && b - max <= 0.05 * (b - a), "axis {k}: {min}..{max} of {a}..{b}");
        }
        crate::vegetation::assert_sword_fern_sizes_vary(&ferns, "north bank ferns");
    }
}
