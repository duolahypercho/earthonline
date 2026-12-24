//! `--city-bin-folds` (off by default), with `--city-bins`: a bin's shader has as constants what
//! the processor knows about every pixel the bin can get. Lab toggle `city_bin_folds`, bit by bit:
//!
//! - 1 [`MATERIAL`]: a record the shaders have a case of their own for (a `switch` on the record:
//!   the station's textures and signs) gets a bin of its own, and `in.material` is its number.
//! - 2 [`TAG`]: a class of records without a surface tag or a wear tier has both as 0.
//! - 4 [`SEALED`]: a triangle wholly inside a closed volume that keeps out sun and sky is sealed.
//! - 8 [`BAKED`]: a triangle of the station with baked light at all its corners is no sign.
//!
//! The rule everywhere: the class carries the fact, and what is not sure stays where it was. A
//! class of records is a number in `table`; the folded ones are numbers of their own after those
//! of `signature::material_classes`, from a pool of [`SPARE`]. When the pool is used up, a record
//! keeps the class that claims nothing about it. The facts of a record (its whole numbers, its
//! tags, whether a volume or the station reaches its objects) are the processor's, those of a
//! triangle (inside a box, the code at its corners) are read where its pixel is sorted
//! (city_bins.wgsl `variant_of`).
use super::signature;
use crate::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
use crate::{GpuMaterial, GpuObject};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--city-bin-folds", "--no-city-bin-folds"];

pub(crate) const MATERIAL: u32 = 1;
pub(crate) const TAG: u32 = 2;
pub(crate) const SEALED: u32 = 4;
pub(crate) const BAKED: u32 = 8;
const ALL: u32 = MATERIAL | TAG | SEALED | BAKED;

/// Classes beside those of the materials: the first is [`Classes::never`].
pub(crate) const SPARE: usize = 1024;
/// Sealed boxes the sort is told of (`city_bins.wgsl` `Seals`): the rest stays unsealed.
pub(crate) const MAX_BOXES: usize = 8;
/// A record keeps a bin of its own while it draws this share of the city's pixels.
pub(crate) const OWN_SHARE: f32 = 0.02;
/// The words of `material_class` a record: by what its triangle is, sealed 1 and baked 2.
pub(crate) const VARIANTS: usize = 4;
/// The station's kind, and its code for baked light (draw.wgsl `st_baked`).
const STATION: u32 = 4;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub(crate) fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        crate::facade::last_switch(&args, "--city-bin-folds", "--no-city-bin-folds")
    })
}

/// The folds of this frame.
pub(crate) fn bits() -> u32 {
    crate::lab::toggle_u32("city_bin_folds", if asked() { ALL } else { 0 }) & ALL
}

/// A closed volume that keeps out sun and sky, as far as the shader's weight is exactly 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SealBox {
    origin: [f32; 2],
    /// Width across and depth back.
    size: [f32; 2],
    /// World xz to the box's (`InteriorVolume::inv_basis`).
    basis: [f32; 4],
    y: [f32; 2],
}

/// Metres a corner keeps from a wall of its box.
#[cfg(test)]
const INSIDE: f32 = 0.01;

impl SealBox {
    /// What `city_bins.wgsl` `sealed` asks of each corner.
    #[cfg(test)]
    pub(crate) fn holds(&self, p: [f32; 3]) -> bool {
        let (dx, dz) = (p[0] - self.origin[0], p[2] - self.origin[1]);
        let [x, z] = [dx * self.basis[0] + dz * self.basis[1], dx * self.basis[2] + dz * self.basis[3]];
        x >= INSIDE && x <= self.size[0] - INSIDE && z >= INSIDE && z <= self.size[1] - INSIDE && p[1] >= self.y[0] && p[1] <= self.y[1]
    }

    fn words(&self) -> [[f32; 4]; 3] {
        [[self.origin[0], self.origin[1], self.size[0], self.size[1]], self.basis, [self.y[0], self.y[1], 0.0, 0.0]]
    }
}

/// The world bounds of a volume's footprint widened by `pad`, between `low` and `high`.
fn bounds(v: &InteriorVolume, pad: f32, low: f32, high: f32) -> Option<([f32; 3], [f32; 3])> {
    let [ox, oz, w, d] = v.origin_extent;
    let [ax, az, bx, bz] = v.inv_basis;
    let det = ax * bz - az * bx;
    if det.abs() < 1e-8 || w <= 0.0 || d <= 0.0 {
        return None;
    }
    let (across, back) = ([bz / det, -bx / det], [-az / det, ax / det]);
    let (mut lo, mut hi) = ([f32::INFINITY, low, f32::INFINITY], [f32::NEG_INFINITY, high, f32::NEG_INFINITY]);
    for u in [-pad, w + pad] {
        for t in [-pad, d + pad] {
            let p = [ox + across[0] * u + back[0] * t, oz + across[1] * u + back[1] * t];
            (lo[0], hi[0], lo[2], hi[2]) = (lo[0].min(p[0]), hi[0].max(p[0]), lo[2].min(p[1]), hi[2].max(p[1]));
        }
    }
    Some((lo, hi))
}

/// (look_common.wgsl `iv_box_weight`, `closed_box`)
fn closed(v: &InteriorVolume) -> bool {
    let flags = v.y_bounds_flags[2].max(0.0) as u32;
    v.portal_rect[2].max(0.0) as u32 == 0 && flags & (IV_SEAL_SUN | IV_SEAL_SKY) == IV_SEAL_SUN | IV_SEAL_SKY
}

/// The boxes inside which `iv_eval` gives a seal of exactly 1, from the table the shader reads,
/// in its order. It takes the first volume whose weight reaches 0.999, else the largest. So a box
/// gives way to every volume before it: to an open one wherever that might weigh anything, to a
/// closed one wherever it might reach 0.999 without being 1. Where those cannot be told apart by
/// the heights alone, the box is left out.
pub(crate) fn seal_boxes(table: &[InteriorVolume]) -> Vec<SealBox> {
    let mut boxes = vec![];
    for (i, v) in table.iter().enumerate().filter(|(_, v)| closed(v)) {
        let [floor, ceil, _, _] = v.y_bounds_flags;
        // (the weight is 1 from the floor to a little under the ceiling)
        let mut y = [floor, ceil - 0.05];
        let Some(own) = bounds(v, 0.0, y[0], y[1]) else { continue };
        let clear = table[..i].iter().all(|u| {
            let [floor, ceil, _, fade] = u.y_bounds_flags;
            let fade = fade.max(0.05);
            let (pad, low, high) = if closed(u) {
                (0.02, floor - 0.05 - 0.05 * fade, ceil + 0.02)
            } else {
                (fade.max(0.35), floor - fade, ceil + 0.1)
            };
            let Some((lo, hi)) = bounds(u, pad, low, high) else { return false };
            let apart = |k: usize| hi[k] <= own.0[k] || lo[k] >= own.1[k];
            if apart(0) || apart(2) || hi[1] <= y[0] || lo[1] >= y[1] {
                return true;
            }
            // trim what the other reaches from below or above
            if lo[1] <= y[0] {
                y[0] = hi[1];
            } else if hi[1] >= y[1] {
                y[1] = lo[1];
            } else {
                return false;
            }
            y[0] < y[1]
        });
        if clear && y[0] < y[1] {
            let [ox, oz, w, d] = v.origin_extent;
            boxes.push(SealBox { origin: [ox, oz], size: [w, d], basis: v.inv_basis, y });
            if boxes.len() == MAX_BOXES {
                break;
            }
        }
    }
    boxes
}

/// `city_bins.wgsl` `Seals`: the count, then three words a box.
pub(crate) fn seal_words(boxes: &[SealBox]) -> [[f32; 4]; 1 + 3 * MAX_BOXES] {
    let mut out = [[0.0; 4]; 1 + 3 * MAX_BOXES];
    out[0][0] = f32::from_bits(boxes.len().min(MAX_BOXES) as u32);
    for (k, b) in boxes.iter().take(MAX_BOXES).enumerate() {
        out[1 + 3 * k..4 + 3 * k].copy_from_slice(&b.words());
    }
    out
}

/// Whether a record's word of `cc0_mats` carries neither a surface tag nor a wear tier
/// (draw.wgsl `gp_stag_u`, `gp_wear_u`).
pub(crate) fn untagged(w: f32) -> bool {
    ((w.max(0.0) + 0.5) as u32 >> 8) & 0x3f == 0
}

/// The records the shader `src` has a case of its own for (station.rs `st_tex`, `st_sign`).
pub(crate) fn cases(src: &str) -> impl Iterator<Item = usize> + '_ {
    src.lines().filter_map(|line| {
        let rest = line.trim_start().strip_prefix("case ")?;
        let (number, body) = rest.split_once("u: ")?;
        (body.contains("return StTex(") || body.contains("return StSign(")).then(|| number.parse().ok())?
    })
}

/// Which record has which class, and what each class claims.
pub(crate) struct Classes {
    /// The records as they were made, and as they are.
    made: Vec<GpuMaterial>,
    live: Vec<GpuMaterial>,
    /// The classes of `signature::material_classes`: by their words, and of each record as made.
    by_words: HashMap<[u32; 16], u32>,
    base: Vec<u32>,
    /// One record of each class, and the folds it claims. Past the base classes, [`SPARE`] more.
    pub one: Vec<usize>,
    pub folds: Vec<u32>,
    /// Pool numbers given out, by (base class, own record, folds).
    given: HashMap<(u32, Option<usize>, u32), u32>,
    pub untagged: Vec<bool>,
    pub cases: HashSet<usize>,
    /// Records whose own bin drew too little: they are with their class again.
    pub demoted: HashSet<usize>,
}

impl Classes {
    pub(crate) fn new(materials: &[GpuMaterial], spare: usize) -> Self {
        let (base, mut one) = signature::material_classes(materials);
        let by_words = base.iter().enumerate().map(|(r, &c)| (signature::words(&materials[r]), c)).collect();
        let classes = one.len() + spare;
        one.resize(classes, 0);
        Self {
            made: materials.to_vec(),
            live: materials.to_vec(),
            by_words,
            base,
            one,
            folds: vec![0; classes],
            given: HashMap::new(),
            untagged: vec![true; materials.len()],
            cases: HashSet::new(),
            demoted: HashSet::new(),
        }
    }

    /// Classes of the materials: the numbers from here on are the pool's.
    fn bases(&self) -> usize {
        self.by_words.len()
    }

    /// Pool numbers given out.
    pub(crate) fn folded(&self) -> usize {
        self.given.len()
    }

    /// The class no bin is ever made for: its faces stay with their list's whole shader.
    pub(crate) fn never(&self) -> Option<u32> {
        (self.bases() < self.one.len()).then(|| self.bases() as u32)
    }

    /// A record was written while the game runs.
    pub(crate) fn edit(&mut self, record: usize, material: GpuMaterial) {
        if let Some(m) = self.live.get_mut(record) {
            *m = material;
        }
    }

    /// The class of `record`'s triangles that are `variant` (sealed 1, baked 2), with the folds
    /// `bits`. `sealable` and `station`: whether a volume, or the station's baking, reaches the
    /// record's objects.
    fn class(&mut self, bits: u32, record: usize, variant: usize, sealable: bool, station: bool) -> u32 {
        // the class of the record's whole numbers as they are now
        let words = signature::words(&self.live[record]);
        let same = if words == signature::words(&self.made[record]) { Some(self.base[record]) } else { self.by_words.get(&words).copied() };
        let Some(base) = same else { return self.never().unwrap_or(self.base[record]) };
        // (a record of its own is built with its numbers as made: not once they were written)
        let as_made = words == signature::words(&self.made[record]);
        let own = as_made && bits & MATERIAL != 0 && self.cases.contains(&record) && !self.demoted.contains(&record);
        let mut folds = if own { MATERIAL } else { 0 };
        if bits & TAG != 0 && self.untagged[record] {
            folds |= TAG;
        }
        if bits & SEALED != 0 && sealable && variant & 1 != 0 {
            folds |= SEALED;
        }
        if bits & BAKED != 0 && station && variant & 2 != 0 {
            folds |= BAKED;
        }
        // A base class claims the tag fold while that is on: its records have no tag.
        let claimed = bits & TAG;
        if folds == claimed {
            self.folds[base as usize] = claimed;
            return base;
        }
        let key = (base, own.then_some(record), folds);
        let next = self.bases() + 1 + self.given.len();
        let number = match self.given.get(&key) {
            Some(&n) => n,
            None if next < self.one.len() => {
                self.given.insert(key, next as u32);
                // the constants are read off this record as it was made: one of the class's own,
                // never one that was written into it since
                self.one[next] = if own { record } else { self.one[base as usize] };
                self.folds[next] = folds;
                next as u32
            }
            // the pool is used up: the class that claims nothing more about this record
            None if folds & claimed == claimed => {
                self.folds[base as usize] = claimed;
                return base;
            }
            None => return self.never().unwrap_or(base),
        };
        number
    }

    /// `material_class`: [`VARIANTS`] words a record, the class in each, `glass` in bit 31.
    pub(crate) fn assign(&mut self, bits: u32, sealable: &HashSet<usize>, station: &HashSet<usize>, glass: impl Fn(&GpuMaterial) -> bool) -> Vec<u32> {
        let mut table = Vec::with_capacity(VARIANTS * self.live.len());
        for record in 0..self.live.len() {
            let high = u32::from(glass(&self.live[record])) << 31;
            let (sealable, station) = (sealable.contains(&record), station.contains(&record));
            for variant in 0..VARIANTS {
                table.push(self.class(bits, record, variant, sealable, station) | high);
            }
        }
        table
    }
}

/// The records of objects a box reaches, and of the station's objects.
pub(crate) fn reached(objects: &[GpuObject], boxes: &[SealBox]) -> (HashSet<usize>, HashSet<usize>) {
    let reach: Vec<_> = boxes
        .iter()
        .filter_map(|b| {
            let v = InteriorVolume { origin_extent: [b.origin[0], b.origin[1], b.size[0], b.size[1]], inv_basis: b.basis, ..bytemuck::Zeroable::zeroed() };
            bounds(&v, 0.0, b.y[0], b.y[1])
        })
        .collect();
    let (mut sealable, mut station) = (HashSet::new(), HashSet::new());
    for o in objects.iter().filter(|o| o.index_count > 0) {
        if reach.iter().any(|(lo, hi)| (0..3).all(|k| o.max[k] >= lo[k] && o.min[k] <= hi[k])) {
            sealable.insert(o.material as usize);
        }
        if o.kind & 255 == STATION {
            station.insert(o.material as usize);
        }
    }
    (sealable, station)
}

/// A bin's shader `src` (`signature::source`) with the folds of its class.
pub(crate) fn source(mut src: String, folds: u32, record: usize) -> String {
    if folds & MATERIAL != 0 {
        const ENTRY: &str = "fn fs_rtg(in: VOut) -> RtgOut {\n";
        const SURFACE: &str = "fn fs_rtg(in_read: VOut) -> RtgOut {\n    var in = in_read;\n";
        let own = format!("    in.material = {record}u; // (`--city-bin-folds`) the bin's one record\n");
        src = if src.contains(SURFACE) {
            src.replacen(SURFACE, &format!("{SURFACE}{own}"), 1)
        } else {
            assert_eq!(src.matches(ENTRY).count(), 1, "the bin's fragment entry has another form");
            src.replacen(ENTRY, &format!("{SURFACE}{own}"), 1)
        };
    }
    if folds & TAG != 0 {
        src = src
            .replace("gp_stag_u = (gp_tag_code >> 8u) & 0xfu;", "gp_stag_u = 0u;")
            .replace("gp_wear_u = (gp_tag_code >> 12u) & 0x3u;", "gp_wear_u = 0u;");
    }
    if folds & SEALED != 0 {
        for name in ["iv", "iv_s"] {
            src = src.replace(
                &format!("let {name} = iv_eval(world);"),
                &format!("var {name} = iv_eval(world);\n    {name}.seal_sun = 1.0; // (`--city-bin-folds`) sealed\n    {name}.seal_sky = 1.0;"),
            );
        }
    }
    if folds & BAKED != 0 {
        for (name, answer) in [("st_baked", "if (CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_SPECIAL) {\n        return true;\n    }"), ("st_is_sign", "if (true) {\n        return false;\n    }")] {
            let head = format!("fn {name}(in: VOut) -> bool {{\n");
            src = src.replacen(&head, &format!("{head}    {answer}\n"), 1);
        }
    }
    src
}

#[cfg(test)]
mod tests;
