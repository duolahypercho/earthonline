//! Copy an existing early visibility result and the VT counters on either
//! side of that same draw. No extra cull, draw, queue submit or wait.
//! A static raster winner need not own the final surface: ordinary geometry
//! can be nearer, exact depth ties can occur, and the late pass is separate.
//! Optional early face keys resolve actual material ownership at this stage.
mod issued;
mod slot_proof;
use super::shaded;
use crate::cluster_draw::kit::ShadedBank;
use crate::{Renderer, cluster_draw::VisibilityView, virtual_texture as vt};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

const EXTENT: (u32, u32) = (1920, 1080);
const PIXEL_BYTES: u64 = EXTENT.0 as u64 * EXTENT.1 as u64 * 8;
const MAX_OWNER_BYTES: u64 = 4 * 1024 * 1024;
#[cfg(test)]
pub(super) const EXTRA_BYTES: u64 = PIXEL_BYTES + 2 * vt::BYTES + MAX_OWNER_BYTES;
pub(super) fn extra_bytes() -> u64 {
    PIXEL_BYTES + 2 * vt::layout().bytes() + MAX_OWNER_BYTES
}
const MAX_KEYS: usize = 4096;

impl Renderer {
    /// Only the explicitly requested, readback-enabled lab configuration.
    pub fn city_coverage_requested() -> bool {
        super::coverage_enabled()
    }

    /// Same frame number and sampling phase as the city's direct stamps.
    /// A regional frame can carry CPU metadata but never an SF raster.
    pub fn city_coverage_frame(&self, frame: u64) -> bool {
        self.city_probe.is_some() && super::coverage_enabled() && sample(frame)
    }
}

pub(super) fn sample(frame: u64) -> bool {
    frame % 32 == 16
}

// Keep only the sampled camera for a requested still. The sky phase
// may already have advanced when the mapped buffers become readable.
struct ShotCamera {
    view: (glam::Mat4, glam::Vec3, glam::Vec3, f32),
    temporal: [f32; 2],
    selected: Option<issued::Selected>,
}

impl ShotCamera {
    fn match_view(&self, source: &crate::camera::Camera) -> Option<Value> {
        let sampled = crate::FrameCameras::new(source, self.temporal).sampled;
        let (vp, eye, forward, fov) = self.view;
        let relative = sampled.view_proj_rel();
        if !vp.is_finite() || !relative.is_finite() || !eye.is_finite()
            || !forward.is_finite() || !fov.is_finite()
            || self.view != (sampled.view_proj(), sampled.eye, sampled.forward(), sampled.fov_y_deg.to_radians())
        {
            return None;
        }
        Some(json!({
            "eye_m":eye.to_array(), "jitter_ndc":sampled.jitter,
            "view_proj_columns":vp.to_cols_array_2d(),
            "view_proj_relative_columns":relative.to_cols_array_2d(),
            "width":EXTENT.0,"height":EXTENT.1,
        }))
    }
}

impl super::ShotCoverage {
    /// Bind the winning still's selected plans before decoding existing copies.
    /// No spatial evidence is emitted for an unmatched camera or frame.
    pub fn report_for_kit(
        mut self, cam: &crate::camera::Camera, winning_frame: u64, sources: &Value,
    ) -> Value {
        if let Some(frame) = self.0.as_mut()
            && frame.set.is_none() && frame.id == winning_frame && winning_frame != 0
            && let Some(shot) = frame.coverage.as_mut().and_then(|c| c.shot.as_mut())
            && let Some(view) = shot.match_view(cam)
        {
            shot.selected = issued::Selected::new(sources, view, winning_frame);
        }
        self.report()
    }
}

#[test]
fn kit_winner_camera_uses_the_sampled_lens() {
    let mut cam = crate::camera::Camera::new(glam::Vec3::Y, 0.3, -0.2, 16. / 9.);
    cam.jitter = [0.0002, 0.];
    let temporal = [-0.0001, 0.0003];
    let c = crate::FrameCameras::new(&cam, temporal).sampled;
    let shot = ShotCamera {
        view: (c.view_proj(), c.eye, c.forward(), c.fov_y_deg.to_radians()),
        temporal, selected: None,
    };
    assert_eq!(shot.match_view(&cam).unwrap()["jitter_ndc"], json!(c.jitter));
    assert!(shot.match_view(&c).is_none());
    cam.eye.x = 1.;
    assert!(shot.match_view(&cam).is_none());
}

pub(super) struct Capture {
    view: Option<VisibilityView>,
    route_banks: Option<Vec<ShadedBank>>,
    slot_proof: Option<Box<slot_proof::Plan>>,
    roster: Option<Value>,
    banks: Vec<crate::cluster_draw::kit::CapturedBank>,
    material_bound: Option<bool>,
    owner_plan: Result<issued::CopyPlan, &'static str>,
    source: Option<wgpu::Buffer>,
    vt: Value,
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    shot: Option<Box<ShotCamera>>,
}

impl Capture {
    pub(super) fn route_inputs(&self) -> Option<(&[[u32; 4]], &[ShadedBank])> {
        Some((self.view.as_ref()?.slots.as_ref(), self.route_banks.as_deref()?))
    }

    pub(super) fn routes_current(&self, r: &Renderer) -> bool {
        let (Some(early), Some(banks)) = (&self.view, &self.route_banks) else { return true };
        r.cluster_draw.as_ref().is_some_and(|draw| {
            draw.shaded_banks().as_ref() == Some(banks)
                && draw.visibility().is_some_and(|late| Arc::ptr_eq(&late.slots, &early.slots))
        })
    }

    pub(super) fn can_measure_faces(&self) -> bool {
        self.view.is_some() && self.owner_plan.is_ok()
    }

    pub(super) fn begin(r: &Renderer, enc: &mut wgpu::CommandEncoder, still: bool) -> Option<Self> {
        if r.planet.is_some() {
            return None;
        }
        let draw = r.cluster_draw.as_ref();
        let material_bound = draw.and_then(|c| c.material_visibility_active());
        let view = draw
            .filter(|_| material_bound == Some(true))
            .and_then(|c| c.visibility())
            .filter(|v| {
                (v.width, v.height) == EXTENT
                    && v.pixels.size() == PIXEL_BYTES
                    && v.pixels.usage().contains(wgpu::BufferUsages::COPY_SRC)
            });
        // The dynamic arena reserves spare suffix capacity. Only the
        // current slots and the fixed scene prefix belong to this frame.
        let ownership = draw.and_then(|c| c.coverage_ownership());
        let owner_plan = match (ownership, &view) {
            (Some((b, scene)), Some(v)) if b.usage().contains(wgpu::BufferUsages::COPY_SRC) =>
                issued::CopyPlan::new(scene, &v.slots, b.size()),
            _ => Err("owner_or_visibility_unavailable"),
        };
        let owner_bytes = owner_plan.as_ref().map_or(0, |plan| plan.bytes);
        // The same camera may have replaced a bank by the time the GPU
        // readback drains. Pair this immutable slot table with its roster.
        let (roster, banks) = draw.filter(|_| owner_plan.is_ok() && r.city_shaded.is_some())
            .map(|c| c.coverage_roster())
            .map_or_else(|| (None, Vec::new()), |(r, banks)| (Some(r), banks));
        let mut vt = r.cc0.virtual_report();
        let source = r.cc0.active_vt().filter(|a| a.ready()).and_then(|a| {
            let (src, _) = r.cc0.table_buffers()?;
            if &a.buffer != src
                || src.size() < vt::layout().bytes()
                || !src.usage().contains(wgpu::BufferUsages::COPY_SRC)
            {
                return None;
            }
            vt["pack_keys"] = json!(a.probe_keys());
            Some(src.clone())
        });
        let size = owner_bytes
            + if view.is_some() { PIXEL_BYTES } else { 0 }
            + if source.is_some() { 2 * vt::layout().bytes() } else { 0 };
        if size == 0 || size > r.look.device.limits().max_buffer_size {
            return None;
        }
        // No extra submission, map or wait. Reserve only unused diagnostic space.
        let slot_proof = (still && owner_plan.is_ok()
            && std::env::var("EO_LAB_CITY_SLOT_PROOF").as_deref() == Ok("1"))
            .then(|| slot_proof::Plan::new(draw?, &banks, view.as_ref()?, owner_bytes))
            .flatten()
            .filter(|p| size.checked_add(p.bytes).is_some_and(|n| n <= r.look.device.limits().max_buffer_size))
            .map(Box::new);
        let size = size + slot_proof.as_ref().map_or(0, |p| p.bytes);
        let buffer = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("early city coverage"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        if let Some(v) = &view {
            enc.copy_buffer_to_buffer(&v.pixels, 0, &buffer, 0, PIXEL_BYTES);
            if let Some(p) = &slot_proof { p.copy(enc, v, &buffer); }
        }
        if let (Some((b, _)), Ok(plan)) = (ownership, &owner_plan) {
            plan.copy(enc, b, &buffer, PIXEL_BYTES);
        }
        if let Some(src) = &source {
            enc.copy_buffer_to_buffer(src, 0, &buffer, size - 2 * vt::layout().bytes(), vt::layout().bytes());
        }
        Some(Self {
            shot: if still && roster.is_some()
                && std::env::var_os("EO_LAB_CITY_PROBE_BUILDINGS").is_some()
                && r.look.render_size() == EXTENT
            {
                r.look.current_camera().map(|view| Box::new(ShotCamera {
                    view, temporal: r.look.sky.jitter(), selected: None,
                }))
            } else {
                None
            },
            slot_proof,
            route_banks: view.as_ref().and_then(|_| draw?.shaded_banks()),
            view,
            roster,
            banks,
            material_bound,
            owner_plan,
            source,
            vt,
            buffer,
            state: Default::default(),
        })
    }

    pub(super) fn end(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(src) = &self.source {
            enc.copy_buffer_to_buffer(src, 0, &self.buffer, self.buffer.size() - vt::layout().bytes(), vt::layout().bytes());
        }
        let state = self.state.clone();
        enc.map_buffer_on_submit(&self.buffer, wgpu::MapMode::Read, .., move |result| {
            state.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
    }

    pub(super) fn report(&self, snapshot: Option<&super::Snapshot>, geometry: &Value) -> Value {
        match self.state.load(Ordering::Acquire) {
            1 => {}
            0 => return json!({"state":"pending"}),
            _ => return json!({"state":"map_failed"}),
        }
        let Ok(raw) = self.buffer.slice(..).get_mapped_range() else {
            return json!({"state":"range_failed"});
        };
        let requests = self.source.as_ref().and_then(|_| {
            let len = raw.len();
            let before = &raw[len - 2 * vt::layout().bytes() as usize..len - vt::layout().bytes() as usize];
            let after = &raw[len - vt::layout().bytes() as usize..];
            demand(before, after)
        });
        let owner_bytes = self.owner_plan.as_ref().map_or(0, |plan| plan.bytes as usize);
        let owner_data = raw.get(PIXEL_BYTES as usize..PIXEL_BYTES as usize + owner_bytes);
        let mut measured = Err(self.owner_plan.as_ref().err().copied().unwrap_or("missing_snapshot_or_depth"));
        let mut keys = std::collections::BTreeSet::new();
        let winners = self.view.as_ref().and_then(|v| {
            let s = snapshot?;
            if s.state.load(Ordering::Acquire) != 1
                || s.formats.first()?.1 != wgpu::TextureFormat::Depth32Float
            {
                return None;
            }
            let images = s.buf.slice(..).get_mapped_range().ok()?;
            let depth = images.get(s.surfaces.first()?.clone())?;
            let pixels = &raw[..PIXEL_BYTES as usize];
            let face_keys = if s.formats.last() == Some(&(shaded::NAME, shaded::FORMAT)) {
                Some(images.get(s.surfaces.last()?.clone())?)
            } else { None };
            if let (Ok(plan), Some(owners)) = (&self.owner_plan, owner_data) {
                measured = issued::Sample {
                    slots: &v.slots, objects: s.objects, geometry,
                    commands: images.get(..s.geometry_bytes)?, plan, owners, pixels, depth,
                }.measure_selected(
                    face_keys, self.roster.as_ref(), &self.banks,
                    s.post_rest.clone().and_then(|range| images.get(range)),
                    self.shot.as_ref().and_then(|shot| shot.selected.as_ref()),
                );
                if let (Some(p), Some(keys), Ok(report)) = (&self.slot_proof, face_keys, &mut measured) {
                    let identity = p.describe(report, keys, &v.slots, &self.banks, &raw);
                    report["replay_identity_v3"] = identity.unwrap_or(Value::Null);
                }
            }
            let mut summary = decode(pixels, depth, s.objects, |hit| v.decode(hit))?;
            if summary["state"] == "winner_limit_exceeded" {
                return Some(summary);
            }
            for row in summary["rows"].as_array()? {
                keys.insert(u32::try_from(row[8].as_u64()?).ok()?);
            }
            summary["slot_count"] = json!(v.slots.len());
            summary["atomic64"] = json!(v.atomic64);
            Some(summary)
        });
        let ownership = self.view.as_ref().and_then(|v| {
            let plan = self.owner_plan.as_ref().ok()?;
            if plan.sparse.is_some() || !winners.as_ref()?["rows"].is_array() {
                return None;
            }
            owners(owner_data?, &v.slots, plan.scene, geometry, &keys)
        });
        // The legacy evidence keeps its full-prefix and row-limit contracts.
        // Aggregate evidence can succeed independently under either pressure.
        let virtualized = measured.unwrap_or_else(|reason| json!({
            "state":"unavailable", "reason":reason, "final_shaded_pixels":Value::Null
        }));
        let complete = winners.as_ref().is_some_and(|v| v["rows"].is_array())
            && requests.is_some()
            && ownership.is_some();
        json!({"state":if complete{"sampled"}else{"incomplete"},
            "readback_bytes":raw.len(),"material_visibility_bound":self.material_bound,
            "owner_readback_bytes": owner_bytes, "early_material_routes":ownership,
            "early_virtualized":virtualized,
            "max_winner_keys":MAX_KEYS, "max_ownership_bytes":MAX_OWNER_BYTES,
            "static_early_visibility":winners,"vt_before":self.vt,"early_requests":requests})
    }
}

// The GPU clears only the header and object offsets. Never count an old
// face from the reused suffix. Read exactly the current issued face count
// for a routed object, and validate against that object's raster slots.
fn owners(
    data: &[u8],
    slots: &[[u32; 4]],
    scene: u32,
    geometry: &Value,
    winners: &std::collections::BTreeSet<u32>,
) -> Option<Value> {
    let word = |i: usize| {
        let at = i.checked_mul(4)?;
        Some(u32::from_le_bytes(
            data.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let header = [word(0)?, word(1)?];
    if scene == 0 || slots.iter().any(|s| s[0] >= scene) { return None; }
    let prefix = data.get(8..8 + 4 * scene as usize)?;
    if geometry["coverage"]["overflow"] != false
        || geometry["counter_above_bound"] != 0
        || geometry["lanes"]
            .as_array()?
            .iter()
            .any(|lane| lane["nonempty_after_counter"] != 0)
    {
        return None;
    }
    if header == [0, 0] {
        return prefix
            .iter()
            .all(|&b| b == 0)
            .then(|| json!({"header":header,"state":"bypass","routes":[],"issued_face_keys":[]}));
    }
    if header != [scene, EXTENT.0] {
        return None;
    }
    let cols = geometry["coverage"]["columns"].as_array()?;
    let object = cols.iter().position(|v| v == "object_id")?;
    let count = cols.iter().position(|v| v == "index_count")?;
    let mut commands = BTreeMap::new();
    for lane in geometry["lanes"].as_array()? {
        for row in lane["coverage_rows"].as_array()? {
            let id = u32::try_from(row[object].as_u64()?).ok()?;
            let n = usize::try_from(row[count].as_u64()?).ok()?;
            if id < scene
                && word(2 + id as usize)? != 0
                && (n % 3 != 0 || commands.insert(id, n / 3).is_some())
            {
                return None;
            }
        }
    }
    let mut capacity = BTreeMap::<u32, usize>::new();
    for slot in slots {
        *capacity.entry(slot[0]).or_default() += 128;
    }
    let mut base = scene as usize + 2;
    let mut routes = Vec::new();
    let mut keys = std::collections::BTreeSet::new();
    for (id, reserved) in capacity {
        let first = word(2 + id as usize)? as usize;
        if first != 0 {
            let n = commands.remove(&id).unwrap_or(0);
            if first != base || n > reserved || keys.len().checked_add(n)? > MAX_KEYS {
                return None;
            }
            routes.push([id as usize, first, n]);
            for i in first..first + n {
                let face = word(i)?;
                let slot = (face >> 8).checked_sub(1)?;
                if face & 255 >= 128
                    || slots.get(slot as usize)?[0] != id
                    || !winners.contains(&face)
                    || !keys.insert(face)
                {
                    return None;
                }
            }
        }
        base = base.checked_add(reserved)?;
    }
    let nonzero = prefix
        .chunks_exact(4)
        .filter(|v| v.iter().any(|&b| b != 0))
        .count();
    if routes.len() != nonzero || !commands.is_empty() || base.checked_mul(4)? != data.len() {
        return None;
    }
    Some(
        json!({"header":header,"state":"active","columns":["object_id","first_word","issued_faces"],
        "routes":routes,"issued_face_keys":keys,"winner_keys_not_issued":winners.difference(&keys).copied().collect::<Vec<_>>() }),
    )
}

// There is only one production histogram. Reuse the paired validator to
// check table residency, padding, counts and misses. Emit a single delta.
fn demand(before: &[u8], after: &[u8]) -> Option<Value> {
    let v = super::demand::report(before, after, after)?;
    if v["equal"] != true {
        return None;
    }
    let rows = v["rows"]
        .as_array()?
        .iter()
        .map(|row| {
            let id = row[0].as_u64()?;
            let count = row[4].as_u64()?.checked_sub(row[2].as_u64()?)?;
            Some([id, row[1].as_u64()?, row[2].as_u64()?, count])
        })
        .collect::<Option<Vec<_>>>()?;
    Some(
        json!({"columns":["page_id","slot","before","added"],"rows":rows,
         "pages":v["pages"],"samples":v["samples"][0],"before_misses":v["misses"][0],
         "added_misses":v["missing"][0],"sha256":[v["sha256"][0],v["sha256"][2]]}),
    )
}

fn decode(
    pixels: &[u8],
    depth: &[u8],
    objects: u32,
    unpack: impl Fn([u32; 2]) -> Option<([u32; 4], u32, f32)>,
) -> Option<Value> {
    if pixels.len() % 8 != 0 || depth.len().checked_mul(2)? != pixels.len() {
        return None;
    }
    let mut counts = BTreeMap::<[u32; 6], [u32; 3]>::new();
    let mut totals = [0u32; 3];
    let mut clear = 0u32;
    for (words, z) in pixels.chunks_exact(8).zip(depth.chunks_exact(4)) {
        let raw = [
            u32::from_le_bytes(words[..4].try_into().ok()?),
            u32::from_le_bytes(words[4..].try_into().ok()?),
        ];
        if raw == [0, 0] {
            clear = clear.checked_add(1)?;
            continue;
        }
        let ([object, material, cluster, first], primitive, raster) = unpack(raw)?;
        let camera = f32::from_le_bytes(z.try_into().ok()?);
        if object >= objects
            || primitive >= 128
            || !(0.0..=1.0).contains(&camera)
            || !(0.0..=1.0).contains(&raster)
        {
            return None;
        }
        let key = [object, material, cluster, first, primitive, raw[0]];
        let index = if camera.to_bits() == raster.to_bits() {
            0
        } else if camera < raster {
            1
        } else {
            2
        };
        let bin = &mut counts.entry(key).or_default()[index];
        *bin = bin.checked_add(1)?;
        totals[index] = totals[index].checked_add(1)?;
        if counts.len() > MAX_KEYS {
            return Some(json!({"state":"winner_limit_exceeded","max_keys":MAX_KEYS}));
        }
    }
    let rows = counts
        .into_iter()
        .map(|([o, m, c, t, p, key], [same, less, more])| [o, m, c, t, p, same, less, more, key])
        .collect::<Vec<_>>();
    Some(
        json!({"columns":["object","registered_material","cluster","slot_first_triangle","primitive","equal_d32","early_d32_less","early_d32_greater","face_key"],
       "rows":rows,"totals":totals,"clear":clear,"pixels":pixels.len()/8,"sha256":Sha256::digest(pixels).iter().map(|byte|format!("{byte:02x}")).collect::<String>()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_texture::BYTES;
    #[test]
    fn ownership_uses_only_current_routes_and_issued_face_counts() {
        let slots = [[2, 9, 0, 0], [0, 42, 1, 0]];
        let winners = [256, 513].into_iter().collect();
        let g = json!({"coverage":{"columns":["object_id","index_count"],"overflow":false},
            "counter_above_bound":0,"lanes":[{"nonempty_after_counter":0,"coverage_rows":[[0,3],[2,9]]}]});
        let mut data = vec![0u32; 5 + 2 * 128];
        data[..5].copy_from_slice(&[3, 1920, 5, 0, 0]);
        data[5] = 513;
        data[6] = u32::MAX; // stale face beyond object 0's current count
        data[133] = 256; // a hit with no active object 2 route
        let read = |data: &[u32]| owners(bytemuck::cast_slice(data), &slots, 3, &g, &winners);
        let v = read(&data).unwrap();
        assert_eq!(v["routes"], json!([[0, 5, 1]]));
        assert_eq!(v["issued_face_keys"], json!([513]));
        assert_eq!(v["winner_keys_not_issued"], json!([256]));
        data[3] = 5; // stale route for an object without any slots
        assert!(read(&data).is_none());
        data[3] = 0;
        data[5] = 256; // key is for a different object
        assert!(read(&data).is_none());
        data[5] = 512; // correct object, never a winner
        assert!(read(&data).is_none());
        data[..2].fill(0);
        assert!(read(&data).is_none());
        data[2] = 0;
        assert_eq!(read(&data).unwrap()["state"], "bypass");
        let mut bad = g.clone();
        bad["coverage"]["overflow"] = json!(true);
        assert!(owners(bytemuck::cast_slice(&data), &slots, 3, &bad, &winners).is_none());
        bad = g.clone();
        bad["counter_above_bound"] = json!(1);
        assert!(owners(bytemuck::cast_slice(&data), &slots, 3, &bad, &winners).is_none());
        assert!(read(&data[..1]).is_none());
    }
    #[test]
    fn empty_pixels_and_zero_depth_hits_do_not_alias() {
        let data = [
            0u32,
            0,
            256,
            0,
            257,
            0.5f32.to_bits(),
            257,
            0.5f32.to_bits(),
        ];
        let z = [0., 0., 0.25, 0.75f32];
        let unpack = |x: [u32; 2]| Some(([6, 81, 99, 128], x[0] & 255, f32::from_bits(x[1])));
        let raw = bytemuck::cast_slice(&data);
        let values = bytemuck::cast_slice(&z);
        let v = decode(raw, values, 7, unpack).unwrap();
        assert_eq!(v["clear"], 1);
        assert_eq!(v["totals"], json!([1, 1, 1]));
        assert_eq!(
            v["rows"],
            json!([
                [6, 81, 99, 128, 0, 1, 0, 0, 256],
                [6, 81, 99, 128, 1, 0, 1, 1, 257]
            ])
        );
        assert!(decode(raw, values, 6, unpack).is_none());
        assert!(decode(raw, values, 7, |_| None).is_none());
        assert!(decode(&raw[..raw.len() - 1], values, 7, unpack).is_none());
    }
    #[test]
    fn key_overflow_is_explicit_and_never_reports_partial_totals() {
        let data: Vec<_> = (1..=MAX_KEYS as u32 + 1)
            .map(|id| [id << 8, 0u32])
            .collect();
        let depth = vec![0u32; data.len()];
        let v = decode(
            bytemuck::cast_slice(&data),
            bytemuck::cast_slice(&depth),
            1,
            |hit| Some(([0, 0, (hit[0] >> 8) - 1, 0], 0, 0.)),
        )
        .unwrap();
        assert_eq!(v["state"], "winner_limit_exceeded");
        assert!(v.get("rows").is_none());
    }
    #[test]
    fn no_coverage_on_unflagged_frames_or_invalid_tables() {
        let hits = (0..128).filter(|&i| sample(i)).collect::<Vec<_>>();
        assert_eq!(hits, [16, 48, 80, 112]);
        assert!(EXTRA_BYTES < 20 * 1024 * 1024);
        let invalid = vec![0u8; BYTES as usize];
        assert!(demand(&invalid, &invalid).is_none());
    }
}
