//! Incremental street-lamp pools. A tile owns its uploaded sockets even
//! when an arm reaches over the boundary. The fallback mask, in contrast,
//! uses the head position exactly as lights_lamps does on the GPU.

use super::{LampKind, LampLight, LampMapLayout, LAMP_MAP_ORIGIN_M, LAMP_MAP_TEXEL_M, fallback_lamp_seed, powered_lamp};
use crate::{ambient_bake::f16_bits, props::GpuLampLight};
use eo_sky::cine_lamps::RANGE_MOUNTING_HEIGHTS;
use eo_sky::lights::{STREET_CUTOFF_DEG, STREET_PEAK_DEG};
use eo_sky::photometry::{LAMP_POOL_PEAK_LUX, nadir_candela_for_pool};
use std::collections::{BTreeSet, HashMap};

type Tile = (i32, i32);
type Block = (u32, u32);
const TILE_M: f32 = eo_street::STREET_TILE_M as f32;
const BLOCK: u32 = (TILE_M / LAMP_MAP_TEXEL_M) as u32;
const JS_SOURCE_LIFT_MH: f32 = 0.57; // sky_lights.wgsl LT_JS_SOURCE_LIFT_MH

struct Pool {
    center: [f64; 2],
    height: f64,
    cd: f64,
    outer: f64,
    inner: f64,
    gain: f32,
    /// The lamp's foot (m).
    foot: f32,
}

impl Pool {
    fn center(x: f32, z: f32) -> [f64; 2] {
        [x, z].map(|v| ((v - LAMP_MAP_ORIGIN_M) / LAMP_MAP_TEXEL_M) as f64)
    }

    fn fallback(l: &LampLight, source_lighting: bool, layout: LampMapLayout) -> Option<Self> {
        if l.kind != LampKind::Street || l.candela <= 0. {
            return None;
        }
        let mut cd = l.candela;
        if source_lighting {
            if !powered_lamp(l) { return None; }
            cd *= eo_look::math::luminance(l.color);
            if cd <= 0. { return None; }
        }
        Some(Self {
            center: Self::center(l.pos[0] as f32, l.pos[2] as f32),
            height: (l.candela / LAMP_POOL_PEAK_LUX).sqrt(),
            cd,
            outer: l.cos_outer,
            inner: l.cos_inner,
            gain: if layout.unit_channel { eo_sky::lamp_units::factor(fallback_lamp_seed(l.pos), 1.) as f32 } else { 1. },
            foot: (l.pos[1] - (l.candela / LAMP_POOL_PEAK_LUX).sqrt()) as f32,
        })
    }

    fn district(p: &GpuLampLight, luminaires: bool, layout: LampMapLayout) -> Option<Self> {
        use eo_props::Model::{LampBanner, LampCobra, LampEmbarcadero, LampHistoric};
        // pad0 marks the bore and Skyway optics. Only district fixtures
        // use the foot seed and socket share in the next two words.
        if p.pad[0] != 0 || ![LampHistoric, LampBanner, LampCobra, LampEmbarcadero].iter().any(|&m| p.kind == m as u32) {
            return None;
        }
        let h = p.source_lift / JS_SOURCE_LIFT_MH;
        let share = if luminaires && p.pad[2] != 0 { f32::from_bits(p.pad[2]) } else { 1. };
        let y = eo_look::math::luminance(p.colour.map(f64::from));
        if !p.pos.into_iter().all(f32::is_finite)
            || !(p.intensity.is_finite() && p.intensity > 0. && p.range.is_finite() && p.range > 0.)
            || !(h > 0. && h * RANGE_MOUNTING_HEIGHTS as f32 <= TILE_M)
            || !(share > 0. && share <= 1. && y.is_finite() && y > 0.)
        {
            return None;
        }
        // As in lights_props, the practical's raw intensity enables
        // the head. Its mounting height sets the rated nadir intensity.
        Some(Self {
            center: Self::center(p.pos[0], p.pos[2]),
            height: h as f64,
            cd: nadir_candela_for_pool(h as f64) * y * share as f64,
            outer: STREET_CUTOFF_DEG.to_radians().cos(),
            inner: STREET_PEAK_DEG.to_radians().cos(),
            gain: if layout.unit_channel { eo_sky::lamp_units::factor(p.pad[1], 1.) as f32 } else { 1. },
            foot: p.pos[1] - h,
        })
    }

    // Half-open bounds in global texels, including the halo in adjacent blocks.
    fn span(&self, axis: usize, side: u32) -> std::ops::Range<u32> {
        let c = self.center[axis];
        let r = self.height * RANGE_MOUNTING_HEIGHTS / LAMP_MAP_TEXEL_M as f64;
        if c + r < 0. { return 0..0; }
        let lo = (c - r).floor() as u32;
        let hi = ((c + r).ceil() as u32).saturating_add(1);
        lo.min(side)..hi.min(side)
    }

    fn blocks(&self, side: u32) -> impl Iterator<Item = Block> {
        let blocks = |span: std::ops::Range<u32>| {
            if span.is_empty() { 0..0 } else { span.start / BLOCK..span.end.div_ceil(BLOCK) }
        };
        let xs = blocks(self.span(0, side));
        blocks(self.span(1, side)).flat_map(move |z| xs.clone().map(move |x| (x, z)))
    }

    // Both the initial map and incremental updates evaluate the original
    // batwing and window in global coordinates and sum in f32 before packing.
    fn add(&self, layout: LampMapLayout, origin: [u32; 2], size: [u32; 2], map: &mut [f32]) {
        let clip = |axis: usize| {
            let span = self.span(axis, layout.side);
            span.start.max(origin[axis])..span.end.min(origin[axis] + size[axis])
        };
        let xs = clip(0);
        if xs.is_empty() { return; }
        let h = self.height;
        let range = h * RANGE_MOUNTING_HEIGHTS;
        for z in clip(1) {
            for x in xs.clone() {
                let dx = (x as f64 + 0.5 - self.center[0]) * LAMP_MAP_TEXEL_M as f64;
                let dz = (z as f64 + 0.5 - self.center[1]) * LAMP_MAP_TEXEL_M as f64;
                let r = (dx * dx + dz * dz).sqrt();
                if r >= range { continue; }
                let d2 = h * h + r * r;
                let cos_t = h / d2.sqrt();
                let shape = (1.0 + 1.5 * (1.0 - cos_t * cos_t)) * eo_look::math::smoothstep(self.outer, self.inner, cos_t);
                let w = 1.0 - (r / range).powi(4);
                let lux = (self.cd * shape / d2 * cos_t * w * w) as f32;
                let i = (((z - origin[1]) * size[0] + x - origin[0]) * layout.channels()) as usize;
                map[i] += lux;
                if layout.unit_channel { map[i + 1] += lux * self.gain; }
                if layout.surfaces { map[i + 2] += lux * self.foot; }
            }
        }
    }
}

pub(super) fn bake(lamps: &[LampLight], source_lighting: bool, layout: LampMapLayout) -> Vec<f32> {
    let mut map = vec![0.; (layout.side * layout.side * layout.channels()) as usize];
    for l in lamps {
        if let Some(pool) = Pool::fallback(l, source_lighting, layout) {
            pool.add(layout, [0; 2], [layout.side; 2], &mut map);
        }
    }
    map
}

#[derive(Default)]
struct Bin {
    // Preserve the original summation order even across interleaved tiles.
    fallback: Vec<usize>,
    district: BTreeSet<Tile>,
}

pub(super) struct PoolMap {
    layout: LampMapLayout,
    fallback: Vec<(Tile, Pool)>,
    masked: HashMap<Tile, Vec<Block>>,
    resident: HashMap<Tile, Vec<Pool>>,
    bins: HashMap<Block, Bin>,
    dirty: BTreeSet<Block>,
    uploaded_bytes: u64,
    peak_frame_bytes: u64,
}

impl PoolMap {
    // The caller has already uploaded bake(fallback, true, layout). Index
    // only its contributing records, with no second city-sized texture.
    pub(super) fn new(fallback: &[LampLight], layout: LampMapLayout) -> Self {
        let mut map = Self {
            layout,
            fallback: Vec::new(),
            masked: HashMap::new(),
            resident: HashMap::new(),
            bins: HashMap::new(),
            dirty: BTreeSet::new(),
            uploaded_bytes: 0,
            peak_frame_bytes: 0,
        };
        map.reindex(fallback);
        map
    }

    // A full bake replaced the texture. Retain earlier uploads, reapply
    // their sockets, and mask the new fallback even in empty resident tiles.
    pub(super) fn reindex(&mut self, fallback: &[LampLight]) {
        self.fallback.clear();
        self.masked.clear();
        self.bins.retain(|_, bin| {
            bin.fallback.clear();
            !bin.district.is_empty()
        });
        self.dirty.clear();
        self.dirty.extend(self.bins.keys());
        for l in fallback {
            let Some(pool) = Pool::fallback(l, true, self.layout) else { continue };
            let tile = |v: f64| (v as f32 / TILE_M).floor() as i32;
            let key = (tile(l.pos[0]), tile(l.pos[2]));
            let mut indexed = false;
            for block in pool.blocks(self.layout.side) {
                self.bins.entry(block).or_default().fallback.push(self.fallback.len());
                let blocks = self.masked.entry(key).or_default();
                if !blocks.contains(&block) { blocks.push(block); }
                if self.resident.contains_key(&key) { self.dirty.insert(block); }
                indexed = true;
            }
            if indexed { self.fallback.push((key, pool)); }
        }
    }

    pub(super) fn replace(&mut self, key: Tile, lights: Option<&[GpuLampLight]>, luminaires: bool) {
        let previous = self.resident.remove(&key);
        if previous.is_some() != lights.is_some() {
            if let Some(blocks) = self.masked.get(&key) { self.dirty.extend(blocks); }
        }
        // Dirty the old and new footprints even for a resident-to-resident
        // swap. A replacement socket may land on the other side of the post.
        for pool in previous.into_iter().flatten() {
            for block in pool.blocks(self.layout.side) {
                if let Some(bin) = self.bins.get_mut(&block) {
                    bin.district.remove(&key);
                    if bin.fallback.is_empty() && bin.district.is_empty() { self.bins.remove(&block); }
                }
                self.dirty.insert(block);
            }
        }
        if let Some(lights) = lights {
            let mut pools = Vec::new();
            for p in lights {
                let Some(pool) = Pool::district(p, luminaires, self.layout) else { continue };
                for block in pool.blocks(self.layout.side) {
                    self.bins.entry(block).or_default().district.insert(key);
                    self.dirty.insert(block);
                }
                pools.push(pool);
            }
            // An empty upload still owns the tile and suppresses fallback.
            self.resident.insert(key, pools);
        }
    }

    pub(super) fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "resident_tiles": self.resident.len(),
            "mapped_district_heads": self.resident.values().map(Vec::len).sum::<usize>(),
            "fallback_heads": self.fallback.len(),
            "pending_blocks": self.dirty.len(),
            "stream_bytes": self.uploaded_bytes,
            "peak_frame_bytes": self.peak_frame_bytes,
        })
    }

    pub(super) fn flush(&mut self, mut write: impl FnMut([u32; 2], [u32; 2], &[u16])) {
        if self.dirty.is_empty() { return; }
        let mut bytes = 0;
        let mut sums = [0f32; (BLOCK * BLOCK * 4) as usize];
        let mut bits = [0u16; (BLOCK * BLOCK * 4) as usize];
        for &(x, z) in &self.dirty {
            let origin = [x * BLOCK, z * BLOCK];
            let size = origin.map(|v| BLOCK.min(self.layout.side - v));
            let len = (size[0] * size[1] * self.layout.channels()) as usize;
            sums[..len].fill(0.);
            if let Some(bin) = self.bins.get(&(x, z)) {
                for &i in &bin.fallback {
                    let (key, pool) = &self.fallback[i];
                    if !self.resident.contains_key(key) { pool.add(self.layout, origin, size, &mut sums); }
                }
                for key in &bin.district {
                    for pool in &self.resident[key] { pool.add(self.layout, origin, size, &mut sums); }
                }
            }
            for i in 0..len { bits[i] = f16_bits(sums[i]); }
            write(origin, size, &bits[..len]);
            bytes += len as u64 * 2;
        }
        self.uploaded_bytes += bytes;
        self.peak_frame_bytes = self.peak_frame_bytes.max(bytes);
        self.dirty.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A clipped map corner with seams at texels 16 and 32. All positions
    // are negative, so truncating to a tile would disagree with WGSL floor.
    const SIDE: u32 = 3 * BLOCK + 1;
    const GOOD: u32 = 2_203_747_213;
    const FAILED: u32 = 3_805_875_415;

    fn layout(dual: bool) -> LampMapLayout {
        LampMapLayout { side: SIDE, unit_channel: dual, surfaces: false }
    }

    /// (`--far-lamp-light`) a street of lamps: the map's lux along the road is the lamps' own
    /// (the near lamps' formula) within 10 %, at any distance, and it knows the road's height.
    #[test]
    fn a_far_road_keeps_the_near_roads_lux() {
        let layout = LampMapLayout { side: SIDE, unit_channel: false, surfaces: true };
        // poles every 32 m along x, 8 m over a road at 40 m
        let lamps: Vec<LampLight> = (0..12).map(|i| LampLight { pos: [(coord(4) + 32.0 * i as f32) as f64, 48.0, coord(8) as f64], ..street(0) }).collect();
        let map = bake(&lamps, false, layout);
        let texel = |x: u32, z: u32, c: usize| map[((z * SIDE + x) * 4) as usize + c] as f64;
        // the lamps' lux at a point, as the frame's own lamps light it
        let direct = |x: f64, z: f64| -> f64 {
            lamps.iter().map(|l| {
                let (h, range) = (8.0f64, 8.0 * RANGE_MOUNTING_HEIGHTS);
                let r = ((x - l.pos[0]).powi(2) + (z - l.pos[2]).powi(2)).sqrt();
                if r >= range { return 0.0; }
                let cos = h / (h * h + r * r).sqrt();
                let shape = (1.0 + 1.5 * (1.0 - cos * cos)) * eo_look::math::smoothstep(l.cos_outer, l.cos_inner, cos);
                l.candela * shape / (h * h + r * r) * cos * (1.0 - (r / range).powi(4)).powi(2)
            }).sum()
        };
        // the road's mean between the 3rd and the 9th pole, on its centre line
        let (mut near, mut far, mut n) = (0.0, 0.0, 0.0);
        for x in 14..38 {
            for k in 0..8 {
                near += direct((coord(x) - 4.0 + k as f32 + 0.5) as f64, coord(8) as f64);
                n += 1.0;
            }
            far += texel(x, 8, 0);
        }
        let (near, far) = (near / n, far / 24.0);
        assert!(near > 1.0 && (far / near - 1.0).abs() < 0.1, "{near} {far}");
        // lux is kept over the whole ground too
        let total: f64 = (0..SIDE * SIDE).map(|i| map[(i * 4) as usize] as f64 * 64.0).sum();
        let mut lumens = 0.0;
        for x in 0..(SIDE * 8) {
            for z in 0..(SIDE * 8) {
                lumens += direct((LAMP_MAP_ORIGIN_M + x as f32 + 0.5) as f64, (LAMP_MAP_ORIGIN_M + z as f32 + 0.5) as f64);
            }
        }
        assert!((total / lumens - 1.0).abs() < 0.1, "{total} {lumens}");
        assert!((texel(20, 8, 2) / texel(20, 8, 0) - 40.0).abs() < 0.01, "the foot's height");
    }

    fn coord(i: u32) -> f32 {
        LAMP_MAP_ORIGIN_M + (i as f32 + 0.5) * LAMP_MAP_TEXEL_M
    }

    fn key(i: u32) -> Tile {
        let tile = |x| (coord(x) / TILE_M).floor() as i32;
        (tile(i), tile(8))
    }

    fn street(i: u32) -> LampLight {
        LampLight {
            pos: [coord(i) as f64, 8., coord(8) as f64],
            candela: 1920.,
            color: [1.; 3],
            range: 27.2,
            dir: [0., -1., 0.],
            cos_outer: STREET_CUTOFF_DEG.to_radians().cos(),
            cos_inner: STREET_PEAK_DEG.to_radians().cos(),
            kind: LampKind::Street,
        }
    }

    fn head(i: u32, seed: u32) -> GpuLampLight {
        GpuLampLight {
            pos: street(i).pos.map(|x| x as f32),
            colour: [1.; 3],
            range: 27.2,
            intensity: 150.,
            source_lift: 8. * JS_SOURCE_LIFT_MH,
            kind: eo_props::Model::LampCobra as u32,
            pad: [0, seed, 0],
            ..Default::default()
        }
    }

    fn initial(l: &[LampLight], layout: LampMapLayout) -> Vec<u16> {
        super::super::bake_lamp_map_for(l, true, layout).into_iter().map(f16_bits).collect()
    }

    fn update(map: &mut PoolMap, texture: &mut [u16]) -> usize {
        let channels = map.layout.channels();
        let mut seen = BTreeSet::new();
        map.flush(|[x, z], [w, h], data| {
            assert!(seen.insert((x, z)), "duplicate block upload");
            assert!(x + w <= SIDE && z + h <= SIDE && w <= BLOCK && h <= BLOCK && w * h > 0);
            let row = (w * channels) as usize;
            assert_eq!(data.len(), row * h as usize);
            for (i, src) in data.chunks_exact(row).enumerate() {
                let start = (((z + i as u32) * SIDE + x) * channels) as usize;
                texture[start..start + row].copy_from_slice(src);
            }
        });
        seen.len()
    }

    fn pair(texture: &[u16], x: u32) -> [u16; 2] {
        let i = ((8 * SIDE + x) * 2) as usize;
        [texture[i], texture[i + 1]]
    }

    #[test]
    fn legacy_batwing_and_source_power_are_independent_of_unit_gain() {
        let mut l = street(8);
        l.color = [0.25; 3];
        l.range = 0.;
        let legacy = bake(&[l], false, layout(false));
        let i = (8 * SIDE + 8) as usize;
        // At one mounting height sideways, cosine = 1/sqrt(2),
        // the batwing factor is 1.75 and the cone is fully open.
        let window = 1. - (1. / RANGE_MOUNTING_HEIGHTS).powi(4);
        let one_h = (30. * 1.75 / 2. / 2f64.sqrt() * window * window) as f32;
        assert_eq!(legacy[i], 30.);
        assert_eq!(legacy[i + 1], one_h);
        assert_eq!(legacy[i + 4], 0.);
        assert_eq!(bake(&[l], true, layout(false))[i], 0.);
        l.range = 1.;
        let source = bake(&[l], true, layout(true));
        assert_eq!(source[2 * i], 7.5);
        assert_eq!(source[2 * (i + 1)], one_h * 0.25);
        let gain = eo_sky::lamp_units::factor(fallback_lamp_seed(l.pos), 1.) as f32;
        assert_eq!(source[2 * i + 1], 7.5 * gain);
    }

    #[test]
    fn empty_resident_masks_only_its_heads_and_restores_the_interleaved_halo() {
        let lamps = [street(15), street(16), street(14), street(17), street(40)];
        for layout in [layout(false), layout(true)] {
            let mut map = PoolMap::new(&lamps, layout);
            let original = initial(&lamps, layout);
            let remaining = initial(&[lamps[1], lamps[3], lamps[4]], layout);
            let mut texture = original.clone();
            assert_eq!(update(&mut map, &mut texture), 0);
            for _ in 0..8 {
                map.replace(key(15), Some(&[]), true);
                assert_eq!(update(&mut map, &mut texture), 2);
                assert_eq!(texture, remaining);
                map.replace(key(15), None, true);
                assert_eq!(update(&mut map, &mut texture), 2);
                assert_eq!(texture, original);
                assert_eq!(update(&mut map, &mut texture), 0);
            }
        }
    }

    #[test]
    fn foot_seed_controls_failure_at_fixed_head_and_resident_swap() {
        assert_eq!(eo_sky::lamp_units::factor(FAILED, 1.), 0.);
        let full = eo_sky::lamp_units::factor(GOOD, 1.) as f32;
        assert!(full > 0.);
        let lamps = [street(8)];
        let mut map = PoolMap::new(&lamps, layout(true));
        let original = initial(&lamps, layout(true));
        let mut texture = original.clone();
        for (seed, expected) in [(FAILED, 0.), (GOOD, full), (FAILED, 0.)] {
            map.replace(key(8), Some(&[head(8, seed)]), true);
            assert_eq!(update(&mut map, &mut texture), 1);
            assert_eq!(pair(&texture, 8), [f16_bits(30.), f16_bits(30. * expected)]);
        }
        map.replace(key(8), None, true);
        update(&mut map, &mut texture);
        assert_eq!(texture, original);
    }

    #[test]
    fn split_sockets_cross_tiles_and_neighbors_survive_reordered_updates() {
        let mut left = head(15, GOOD);
        let mut right = head(16, GOOD);
        left.pad[2] = 0.25f32.to_bits();
        right.pad[2] = 0.75f32.to_bits();
        let sockets = [left, right];
        let neighbor = [head(16, FAILED)];
        let mut map = PoolMap::new(&[], layout(true));
        let mut texture = initial(&[], layout(true));
        map.replace(key(15), Some(&sockets), true);
        update(&mut map, &mut texture);
        let mut a = street(15);
        let mut b = street(16);
        a.color = [0.25; 3];
        b.color = [0.75; 3];
        let nominal = initial(&[a, b], layout(false));
        assert!(texture.chunks_exact(2).map(|v| v[0]).eq(nominal));
        let split = texture.clone();
        map.replace(key(16), Some(&neighbor), true);
        update(&mut map, &mut texture);
        let combined = texture.clone();
        assert!(pair(&combined, 16)[0] > pair(&split, 16)[0]);
        assert_eq!(pair(&combined, 16)[1], pair(&split, 16)[1]);
        map.replace(key(15), None, true);
        update(&mut map, &mut texture);
        assert_eq!(pair(&texture, 16), [f16_bits(30.), 0]);
        map.replace(key(15), Some(&sockets), true);
        update(&mut map, &mut texture);
        assert_eq!(texture, combined);
        map.replace(key(16), None, true);
        map.replace(key(15), Some(&sockets), false);
        update(&mut map, &mut texture);
        let unsplit = initial(&[street(15), street(16)], layout(false));
        assert!(texture.chunks_exact(2).map(|v| v[0]).eq(unsplit));
        map.replace(key(15), None, true);
        update(&mut map, &mut texture);
        assert!(texture.iter().all(|&x| x == 0));
    }

    #[test]
    fn bounds_clipped_edges_and_invalid_sources() {
        let mut map = PoolMap::new(&[], layout(true));
        let mut texture = initial(&[], layout(true));
        let p = head(8, GOOD);
        let invalid = [
            GpuLampLight { pad: [1, 0, 0], ..p },
            GpuLampLight { pad: [2, 0, 0], ..p },
            GpuLampLight { kind: crate::landmarks::LIGHT_KIND_LANDMARK, ..p },
            GpuLampLight { kind: eo_props::Model::SignalPole as u32, ..p },
            GpuLampLight { range: 0., ..p },
            GpuLampLight { intensity: 0., ..p },
            GpuLampLight { colour: [0.; 3], ..p },
            GpuLampLight { source_lift: 0., ..p },
            GpuLampLight { source_lift: TILE_M, ..p },
            GpuLampLight { pos: [f32::NAN; 3], ..p },
            GpuLampLight { intensity: f32::INFINITY, ..p },
            GpuLampLight { pad: [0, GOOD, 1.5f32.to_bits()], ..p },
            GpuLampLight { pad: [0, GOOD, f32::NAN.to_bits()], ..p },
        ];
        map.replace(key(8), Some(&invalid), true);
        assert_eq!(update(&mut map, &mut texture), 0);
        for x in [0, SIDE - 1, SIDE + 1, SIDE + 10] {
            map.replace(key(x), Some(&[head(x, GOOD)]), true);
            let n = update(&mut map, &mut texture);
            assert!(n <= 2);
            assert_eq!(n == 0, x == SIDE + 10);
            let nominal = initial(&[street(x)], layout(false));
            assert!(texture.chunks_exact(2).map(|v| v[0]).eq(nominal));
            map.replace(key(x), None, true);
            update(&mut map, &mut texture);
            assert!(texture.iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn fresh_bake_preserves_early_tiles_and_evicts_to_the_new_fallback() {
        let mut map = PoolMap::new(&[street(9)], layout(true));
        map.replace(key(8), Some(&[]), true);
        map.replace(key(24), Some(&[head(24, FAILED)]), true);
        let mut texture = initial(&[street(9)], layout(true));
        update(&mut map, &mut texture);
        let fresh = [street(7), street(23), street(40)];
        map.reindex(&fresh);
        texture = initial(&fresh, layout(true));
        assert_eq!(update(&mut map, &mut texture), 2);
        assert_eq!(pair(&texture, 7), [0, 0]);
        assert_eq!(pair(&texture, 24), [f16_bits(30.), 0]);
        assert_eq!(pair(&texture, 40)[0], f16_bits(30.));
        map.replace(key(8), None, true);
        map.replace(key(24), None, true);
        update(&mut map, &mut texture);
        assert_eq!(texture, initial(&fresh, layout(true)));
    }
}
