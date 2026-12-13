//! Light the sunlit ground bounces up onto what faces it (the ambient
//! volume's ground bounce, eo-render `ambient.wgsl` `amb_bounce`): the
//! underside of a deck, a cap beam's soffit, a girder web or a wall facing a
//! sunlit street. Pure functions of the look frame; the renderer takes the
//! open ground's share of the lower hemisphere round the normal from the
//! ambient bake and the cloud transmittance from the cloud shadow.
//!
//! The rig's flat ground lobe (`LookFrame::hemi_ground`) stands for the
//! street's bounce of sun and sky together (eo-sky `frame::apply`), as if
//! the whole lower hemisphere were sunlit street. Where the bake knows the
//! ground, the lobe's sun part (the lobe less its sky part, the ground's
//! albedo x the fill on it as the night lobe is built; never more than the
//! sunlit ground's own exitance) leaves the whole lower hemisphere, and the
//! sunlit ground's exitance from the sun comes back over the open ground's
//! share. So nothing is counted twice: over open ground a surface takes the
//! sunlit street's light, over covered ground (under a deck, in a closed
//! yard) only the lobe's sky part; facing up, with the sun down or in a
//! cloud's shadow nothing changes.
//!
//! That holds for the rig's lobe only. Under the physical daylight (`phys::apply`)
//! the rig's lobe is gone (`hemi_ground` 0) and the environment SH carries the
//! sunlit ground instead (`atmosphere::sky_light`: the ground Lambertian at the
//! daylight's albedo, lit by sun and sky), which the renderer keeps on the lower
//! hemisphere; `added_irradiance` and `added_irradiance_whole` then take nothing
//! out and add the open ground's sun exitance a second time (at `GROUND_ALBEDO`
//! where the SH's ground is the daylight's). `added_irradiance_balanced`
//! (`--light-balance`) counts it once: the SH's own lobe's sun part
//! (`sh_ground_sun`) leaves what of the lower hemisphere the renderer kept it on,
//! and comes back over the open ground's share.

use crate::LookFrame;
use crate::math::*;
use crate::rig::key_envelope;

/// The ground's average albedo under the sun for the bounce. INFERRED from
/// the reference sheet (2.1): aged asphalt 0.15 (LBNL East Bay
/// measurements; US EPA 2012 "15-20 %"), the carriageway the larger part of a
/// street, and concrete footways 0.25-0.40 (EPA 2012: new grey concrete
/// about 0.40, weathered lower), an area blend of about 0.20.
pub const GROUND_ALBEDO: f64 = 0.20;

/// The albedo the lobe's sky part is taken at: eo-sky's
/// `frame::NIGHT_GROUND_ALBEDO`, with which the night's lobe is built from the
/// fill (the same number; eo-render's tests check that they agree).
pub const LOBE_SKY_ALBEDO: f64 = 0.18;

/// The sunlit ground's exitance from the sun alone (irradiance units, as the
/// rig's lobes): the key's irradiance on a horizontal surface x
/// `GROUND_ALBEDO`. Zero with the sun down: the key's envelope on the sun's
/// own altitude (the moon, which keys the night, bounces nothing here).
pub fn sun_exitance(f: &LookFrame) -> Rgb {
    let up = f.key_dir[1].max(0.0);
    scale3(f.key, GROUND_ALBEDO * up * key_envelope(f.model.sun.altitude_deg))
}

/// The sun's part of the rig's ground lobe: the lobe less its sky part
/// (`LOBE_SKY_ALBEDO` x the sky lobe and the ambient), never below zero.
pub fn lobe_sun(f: &LookFrame) -> Rgb {
    [0, 1, 2].map(|i| (f.hemi_ground[i] - LOBE_SKY_ALBEDO * (f.hemi_sky[i] + f.ambient[i])).max(0.0))
}

/// The irradiance the bounce changes on a surface whose lower hemisphere
/// holds `share` of open ground and `lower` in all (each 0..1, the share of a
/// whole hemisphere's cosine weight: facing straight down over open ground 1
/// and 1, a wall 0.5 and 0.5, facing up 0 and 0), under a cloud transmittance
/// `cloud` (0..1): the CPU reference of the shader's `amb_bounce` inside the
/// volume's levels. Negative where little of the lower hemisphere is open
/// ground (the lobe's sun part leaves, little comes back).
pub fn added_irradiance(f: &LookFrame, share: f64, lower: f64, cloud: f64) -> Rgb {
    let e = sun_exitance(f);
    let l = lobe_sun(f);
    let lower = lower.clamp(0.0, 1.0);
    let s = share.clamp(0.0, lower);
    [0, 1, 2].map(|i| s * e[i] * cloud - lower * l[i].min(e[i] * cloud))
}

/// (`--occluder-light`) `added_irradiance` with the lobe's sun part leaving
/// whole: where the ground is known, the rig's flat lobe's sun part is taken
/// out entirely and the sunlit ground's exitance comes back over its open
/// share. `added_irradiance` takes out at most the sunlit ground's exitance a
/// channel; at a low sun that exitance is orange under a neutral lobe, and the
/// lobe's green and blue it leaves are a blue fill the ground does not give
/// (18.5 h: 0.02, 0.07, 0.10 left of a lobe sun part of 0.18, 0.16, 0.14).
/// The open share also reflects the whole sky (`LOBE_SKY_ALBEDO` x the sky's
/// fill: nothing is over it), where the occluder light keeps the lobe's sky
/// part at the street's own sky `vg` under the point (eo-look `occluder`).
pub fn added_irradiance_whole(f: &LookFrame, share: f64, lower: f64, cloud: f64, vg: f64) -> Rgb {
    let e = sun_exitance(f);
    let l = lobe_sun(f);
    let lower = lower.clamp(0.0, 1.0);
    let s = share.clamp(0.0, lower);
    let vg = vg.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| s * (e[i] * cloud + (LOBE_SKY_ALBEDO * (f.hemi_sky[i] + f.ambient[i])).min(f.hemi_ground[i]) * (1.0 - vg)) - lower * l[i])
}

/// (`--light-balance`) The sun's part of the physical daylight's ground lobe in
/// the environment SH (irradiance units, as `hemi_ground`): the SH's irradiance
/// facing straight down (`ground_down`, the sunlit ground below the horizon, at
/// the daylight's albedo and weight) x the sun's share of what lights that
/// ground, the key's beam on it (`key` x `sun_up`, the key direction's height)
/// over the beam and the sky facing up (`sky_up`). The ground's albedo cancels:
/// the part taken out and the exitance put back are the SH's own (eo-render
/// light_balance.rs `fill_lx`, the uniform's `lx[16,22,18].w`). Zero with the
/// daylight out (`weight` 0) or the sun down.
pub fn sh_ground_sun(ground_down: Rgb, sky_up: Rgb, key: Rgb, sun_up: f64, weight: f64) -> Rgb {
    let up = sun_up.max(0.0);
    [0, 1, 2].map(|c| {
        let beam = key[c].max(0.0) * up;
        let all = beam + sky_up[c].max(0.0);
        if weight <= 0.0 || all <= 1e-12 { 0.0 } else { ground_down[c].max(0.0) * beam / all }
    })
}

/// (`--light-balance`, the CPU reference of eo-render ambient.wgsl `amb_bounce`'s
/// switch block) The irradiance the bounce changes under a daylight of weight
/// `w` (0..1, the frame's `hemi_sky.w`) whose SH ground lobe's sun part is
/// `sh_sun` (`sh_ground_sun`), on a surface whose lower hemisphere holds `share`
/// of open ground and `lower` in all (as `added_irradiance`; `lower` already x
/// the levels' cover), where the renderer's environment term kept `keep` (0..1,
/// ambient.wgsl `amb_irradiance`'s factor on the SH: `vs + lower x vg` with the
/// occluder light, `1 - t + vs` without) of the SH on it, under a cloud
/// transmittance `cloud` and a street sky `vg` (the occluder light's), and as far as
/// the geometry itself faces down: `lower_geom` is the geometric normal's lower share
/// (`0.5 - 0.5 n_geom.y`); the change is taken at `lower_geom / lower` of its weight (at most
/// 1), so up-facing ground whose shading normal tilts (asphalt's relief) keeps today's light.
///
/// The rig's lobe (weight `1 - w`, in `hemi_ground`) is handled as before with
/// its own exitance at its share (`added_irradiance` / `_whole`, the open
/// ground's return x `1 - w`); the SH's lobe's sun part leaves the lower
/// hemisphere as far as it was kept and comes back over the open share. Over
/// an open field (`share = lower`, `keep` 1) the change is zero: the surface
/// takes the daylight's own ground (`phys::Daylight::face_split`). Over covered
/// ground (`share` 0) it keeps only the ground's sky-lit part. Zero facing up,
/// with the sun down and in a cloud's full shadow at full weight.
#[allow(clippy::too_many_arguments)]
pub fn added_irradiance_balanced(f: &LookFrame, sh_sun: Rgb, w: f64, share: f64, lower: f64, lower_geom: f64, keep: f64, cloud: f64, vg: f64, occluder_light: bool) -> Rgb {
    let w = w.clamp(0.0, 1.0);
    let today = if occluder_light { added_irradiance_whole(f, share, lower, cloud, vg) } else { added_irradiance(f, share, lower, cloud) };
    if w <= 0.0 {
        // the daylight out: the rig's bounce as it was (the shader's block is skipped).
        return today;
    }
    let t = (lower_geom.max(0.0) / lower.max(1e-4)).clamp(0.0, 1.0);
    let e = sun_exitance(f);
    let l = lobe_sun(f);
    let lower = lower.clamp(0.0, 1.0);
    let s = share.clamp(0.0, lower);
    let vg = vg.clamp(0.0, 1.0);
    let keep = keep.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| {
        let sun = e[i] * cloud;
        let sh = sh_sun[i] * cloud;
        let back = (1.0 - w) * sun + sh;
        let out = lower * keep * sh;
        let balanced = if occluder_light {
            s * (back + (LOBE_SKY_ALBEDO * (f.hemi_sky[i] + f.ambient[i])).min(f.hemi_ground[i]) * (1.0 - vg)) - lower * l[i] - out
        } else {
            s * back - lower * l[i].min((1.0 - w) * sun) - out
        };
        today[i] + (balanced - today[i]) * t
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bounce_follows_the_sun_and_stops_at_night() {
        let noon = LookFrame::new(12.0);
        let afternoon = LookFrame::new(15.0);
        let evening = LookFrame::new(18.0);
        let night = LookFrame::new(23.0);
        let lum = |c: Rgb| luminance(c);
        let (en, ea, ee) = (lum(sun_exitance(&noon)), lum(sun_exitance(&afternoon)), lum(sun_exitance(&evening)));
        println!(
            "sun exitance noon {en:.3} (lobe {:.3}, its sun part {:.3}), 15 h {ea:.3} (lobe {:.3}, sun part {:.3}), 18 h {ee:.3}; facing down at 15 h: open ground {:.3}, half open {:.3}, covered {:.3}",
            lum(noon.hemi_ground),
            lum(lobe_sun(&noon)),
            lum(afternoon.hemi_ground),
            lum(lobe_sun(&afternoon)),
            lum(added_irradiance(&afternoon, 1.0, 1.0, 1.0)),
            lum(added_irradiance(&afternoon, 0.5, 1.0, 1.0)),
            lum(added_irradiance(&afternoon, 0.0, 1.0, 1.0)),
        );
        assert!(en > ea && ea > ee && ee > 0.0, "the bounce falls with the sun: {en} {ea} {ee}");
        // by day the sunlit ground outshines the rig's flat lobe (the reason for the term).
        assert!(en > 2.0 * lum(noon.hemi_ground), "noon: {en} against the lobe {}", lum(noon.hemi_ground));
        // nothing at night, whatever the shares.
        assert_eq!(sun_exitance(&night), [0.0; 3]);
        for (s, l) in [(1.0, 1.0), (0.0, 1.0), (0.25, 0.5)] {
            assert_eq!(added_irradiance(&night, s, l, 1.0), [0.0; 3]);
        }
        // nothing facing up (no lower hemisphere) or under a cloud's full shadow.
        assert_eq!(added_irradiance(&noon, 0.0, 0.0, 1.0), [0.0; 3]);
        assert_eq!(added_irradiance(&noon, 1.0, 1.0, 0.0), [0.0; 3]);
        // over open ground: the sunlit ground's exitance less the lobe's sun part; over covered ground: the lobe's sun part taken.
        let (open, covered) = (added_irradiance(&noon, 1.0, 1.0, 1.0), added_irradiance(&noon, 0.0, 1.0, 1.0));
        for i in 0..3 {
            assert!((open[i] - (sun_exitance(&noon)[i] - lobe_sun(&noon)[i])).abs() < 1e-12);
            assert!((covered[i] + lobe_sun(&noon)[i]).abs() < 1e-12 && covered[i] <= 0.0);
            // never below the lobe's sky part: a surface keeps the lobe less its sun part.
            assert!(noon.hemi_ground[i] + covered[i] >= 0.0);
        }
        // linear in the open share.
        let (a, b, c) = (added_irradiance(&noon, 0.25, 1.0, 1.0), added_irradiance(&noon, 0.5, 1.0, 1.0), added_irradiance(&noon, 0.75, 1.0, 1.0));
        for i in 0..3 {
            assert!((a[i] + c[i] - 2.0 * b[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn the_whole_lobe_leaves_no_blue_behind() {
        // at a low sun the per-channel cap leaves the lobe's green and blue on covered ground;
        // the whole lobe's sun part leaves the lobe's sky part, neutral as the sky's fill.
        let f = LookFrame::new(18.5);
        let capped = added_irradiance(&f, 0.0, 1.0, 1.0);
        let whole = added_irradiance_whole(&f, 0.0, 1.0, 1.0, 1.0);
        let left_c = [0, 1, 2].map(|i| f.hemi_ground[i] + capped[i]);
        let left_w = [0, 1, 2].map(|i| f.hemi_ground[i] + whole[i]);
        println!("18.5 h covered ground: capped leaves {left_c:?}, whole leaves {left_w:?}");
        assert!(left_c[2] / left_c[0] > 1.3, "the capped residual is blue: {left_c:?}");
        for i in 0..3 {
            let sky = LOBE_SKY_ALBEDO * (f.hemi_sky[i] + f.ambient[i]);
            assert!((left_w[i] - sky.min(f.hemi_ground[i])).abs() < 1e-9, "{i}: {left_w:?}");
        }
        // at noon (the lobe's sun part under the sunlit ground's exitance) and with the
        // street seeing the whole sky the two agree.
        let n = LookFrame::new(12.0);
        for (s, l) in [(1.0, 1.0), (0.3, 1.0), (0.2, 0.5)] {
            let (a, b) = (added_irradiance(&n, s, l, 1.0), added_irradiance_whole(&n, s, l, 1.0, 1.0));
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() < 1e-12);
            }
        }
        // under a deck (the street a quarter of the sky) the open share beyond its edge
        // takes the sky's reflection the covered ground lost.
        let (deck, open) = (added_irradiance_whole(&n, 0.3, 1.0, 1.0, 0.25), added_irradiance_whole(&n, 0.3, 1.0, 1.0, 1.0));
        for i in 0..3 {
            let sky = LOBE_SKY_ALBEDO * (n.hemi_sky[i] + n.ambient[i]);
            assert!((deck[i] - open[i] - 0.3 * sky * 0.75).abs() < 1e-12);
        }
    }

    #[test]
    fn the_lobe_keeps_its_sky_part() {
        // the lobe's sun part is never more than the lobe.
        for h in [7.0, 9.0, 12.0, 15.0, 17.5, 20.0, 23.0] {
            let f = LookFrame::new(h);
            let l = lobe_sun(&f);
            for i in 0..3 {
                assert!(l[i] >= 0.0 && l[i] <= f.hemi_ground[i] + 1e-12, "{h}: {l:?} of {:?}", f.hemi_ground);
            }
        }
    }

    /// A frame under the physical daylight at full weight, its daylight, and the SH
    /// lobe's sun part as the renderer's uniform takes it.
    fn daylit(hour: f64) -> (LookFrame, crate::phys::Daylight, Rgb) {
        let d = crate::phys::Daylight::new(crate::sun::sun_direction(hour).dir(), 1.0, 1.0);
        let mut f = LookFrame::new(hour);
        crate::phys::apply(&mut f, &d);
        let down = crate::sh_eval(&f.env_sh, [0.0, -1.0, 0.0]);
        let up = crate::sh_eval(&f.env_sh, [0.0, 1.0, 0.0]);
        let s = sh_ground_sun(down, up, f.key, f.key_dir[1], 1.0);
        (f, d, s)
    }

    #[test]
    fn the_balanced_bounce_counts_the_sunlit_ground_once() {
        let (f, d, s) = daylit(13.05);
        assert_eq!(f.hemi_ground, [0.0; 3], "the rig's lobe is gone under the daylight");
        let lum = luminance;
        for n in [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, -0.8, 0.0]] {
            let fs = d.face_split(n);
            let env = crate::sh_eval(&f.env_sh, n);
            let lower = 0.5 - 0.5 * n[1];
            // an open field: the open share is the whole lower hemisphere, the SH kept whole.
            let add = added_irradiance_balanced(&f, s, 1.0, lower, lower, lower, 1.0, 1.0, 1.0, true);
            let today = added_irradiance_whole(&f, lower, lower, 1.0, 1.0);
            let ground = [0, 1, 2].map(|i| fs.ground[i] + add[i]);
            let total = [0, 1, 2].map(|i| env[i] + add[i]);
            println!(
                "13 h n {n:?}: open-field ground light / face_split ground {:.4} (today {:.3}); total / (sky + ground) {:.4}",
                lum(ground) / lum(fs.ground),
                (lum(fs.ground) + lum(today)) / lum(fs.ground),
                lum(total) / (lum(fs.sky) + lum(fs.ground))
            );
            for i in 0..3 {
                assert!((ground[i] / fs.ground[i] - 1.0).abs() < 0.01, "{n:?} {i}: {ground:?} against {:?}", fs.ground);
                assert!((total[i] / (fs.sky[i] + fs.ground[i]) - 1.0).abs() < 0.01, "{n:?} {i}: {total:?}");
            }
            // today the open ground's exitance comes on top of the SH's ground: the double count.
            assert!(lum(today) > 0.5 * lum(fs.ground), "{n:?}: today adds {today:?} over {:?}", fs.ground);
            // the ground fully covered (a closed yard, under a deck): no sunlit ground left, its
            // sky-lit part kept (the share of the horizontal light the sky gives).
            let covered = added_irradiance_balanced(&f, s, 1.0, 0.0, lower, lower, 1.0, 1.0, 1.0, true);
            let left = [0, 1, 2].map(|i| fs.ground[i] + covered[i]);
            let sun_h = lum(d.key) * crate::sun::sun_direction(13.05).dir()[1];
            let sky_share = (d.e_h - sun_h) / d.e_h;
            println!("  covered: ground light left {:.4} of the open ground's, the sky's share of the ground's light {sky_share:.4}", lum(left) / lum(fs.ground));
            assert!(left.iter().all(|v| *v >= 0.0), "{left:?}");
            assert!((lum(left) / lum(fs.ground) - sky_share).abs() < 0.25 * sky_share, "{n:?}: {left:?} of {:?}", fs.ground);
            // kept less of the SH (a canyon: `keep` < 1), less of its sun part leaves: never below its sky part.
            let canyon = added_irradiance_balanced(&f, s, 1.0, 0.0, lower, lower, 0.5, 1.0, 0.5, true);
            for i in 0..3 {
                assert!(0.5 * fs.ground[i] + canyon[i] >= -1e-12, "{n:?} {i}: {canyon:?}");
            }
        }
        // linear in the open share, and the same without the occluder light under the daylight.
        let (a, b, c) = (
            added_irradiance_balanced(&f, s, 1.0, 0.1, 0.5, 0.5, 0.8, 1.0, 0.7, true),
            added_irradiance_balanced(&f, s, 1.0, 0.2, 0.5, 0.5, 0.8, 1.0, 0.7, true),
            added_irradiance_balanced(&f, s, 1.0, 0.3, 0.5, 0.5, 0.8, 1.0, 0.7, false),
        );
        for i in 0..3 {
            assert!((a[i] + c[i] - 2.0 * b[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn the_balanced_bounce_is_zero_where_nothing_changes() {
        let (f, _, s) = daylit(13.05);
        // facing up (no lower hemisphere) and in a cloud's full shadow: nothing.
        assert_eq!(added_irradiance_balanced(&f, s, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, true), [0.0; 3]);
        assert_eq!(added_irradiance_balanced(&f, s, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, false), [0.0; 3]);
        for (sh, lo) in [(0.5, 0.5), (0.0, 0.5), (0.3, 1.0)] {
            assert_eq!(added_irradiance_balanced(&f, s, 1.0, sh, lo, lo, 1.0, 0.0, 1.0, true), [0.0; 3]);
        }
        // the sun down: no SH sun part and no exitance.
        let night = LookFrame::new(23.0);
        let down = crate::sh_eval(&night.env_sh, [0.0, -1.0, 0.0]);
        let up = crate::sh_eval(&night.env_sh, [0.0, 1.0, 0.0]);
        assert_eq!(sh_ground_sun(down, up, night.key, night.key_dir[1].min(-0.01), 1.0), [0.0; 3]);
        assert_eq!(sh_ground_sun(down, up, night.key, 0.5, 0.0), [0.0; 3]);
        // up-facing ground whose shading normal tilts (asphalt's relief): today's light, the
        // change only as far as the geometry faces down.
        for (sh, lo) in [(0.05, 0.05), (0.02, 0.1)] {
            assert_eq!(added_irradiance_balanced(&f, s, 1.0, sh, lo, 0.0, 1.0, 1.0, 1.0, true), added_irradiance_whole(&f, sh, lo, 1.0, 1.0));
            let half = added_irradiance_balanced(&f, s, 1.0, sh, lo, 0.5 * lo, 1.0, 1.0, 1.0, true);
            let (a, b) = (added_irradiance_whole(&f, sh, lo, 1.0, 1.0), added_irradiance_balanced(&f, s, 1.0, sh, lo, lo, 1.0, 1.0, 1.0, true));
            for i in 0..3 {
                assert!((half[i] - 0.5 * (a[i] + b[i])).abs() < 1e-12);
            }
        }
        // the daylight out (weight 0): today's functions, bit for bit.
        for h in [7.0, 12.0, 18.5, 23.0] {
            let r = LookFrame::new(h);
            for (sh, lo, cl, vg) in [(1.0, 1.0, 1.0, 1.0), (0.2, 0.5, 0.7, 0.4), (0.0, 1.0, 1.0, 0.25)] {
                assert_eq!(added_irradiance_balanced(&r, [0.3; 3], 0.0, sh, lo, lo, 0.6, cl, vg, true), added_irradiance_whole(&r, sh, lo, cl, vg));
                assert_eq!(added_irradiance_balanced(&r, [0.3; 3], 0.0, sh, lo, lo, 0.6, cl, vg, false), added_irradiance(&r, sh, lo, cl));
            }
        }
    }
}
