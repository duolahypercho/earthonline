//! `--city-counts`: what the city cull sends on, by object kind.
//!
//! The cull already counts a few totals (cull.wgsl `counters`). With this
//! switch it also counts, for each kind, the objects and triangles in the
//! frustum, those it writes a draw for, and those whose draw goes through the
//! cluster route. The words are appended to the counter buffer and copied out
//! without a wait, a frame or two late. Off, the shader text and the buffer
//! are the old ones. It draws nothing differently either way.
use crate::COUNTER_WORDS;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--city-counts", "--no-city-counts"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Whether renderers made from now on count; by default the command line's.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().fold(false, |on, arg| match arg.as_str() {
            "--city-counts" => true,
            "--no-city-counts" => false,
            _ => on,
        })
    })
}

/// `scene::ObjectKind` by value.
const KINDS: [&str; 14] = [
    "building", "terrain", "road", "sea", "model", "kit", "street", "street_paint", "skirt",
    "landmark", "landmark_no_shadow", "structure_deck", "structure", "seabed",
];
/// (commands, triangles) in the frustum, drawn, and through the cluster route.
const PER_KIND: usize = 6;

/// Words of the counter buffer.
pub(crate) fn words(on: bool) -> usize {
    COUNTER_WORDS + if on { KINDS.len() * PER_KIND } else { 0 }
}

/// The finished city cull source with the per-kind counts, or `src` itself.
pub(crate) fn source(src: String, on: bool) -> String {
    if !on {
        return src;
    }
    let mut src = src;
    let length = |n| format!("const CC_COUNTER_WORDS: u32 = {n}u;");
    for (at, with) in [
        (length(COUNTER_WORDS), length(words(true))),
        // every place the cull counts an object in the frustum
        (
            "atomicAdd(&counters[12], count / 3u);".into(),
            "atomicAdd(&counters[12], count / 3u); kc_add(o, 0u, count / 3u);".into(),
        ),
        // `count_drawn`, where a count of 0 is a command the cluster route fills
        (
            "atomicAdd(&counters[2], tris);".into(),
            "atomicAdd(&counters[2], tris); if (count == 0u) { kc_add(o, 4u, o.index_count / 3u); } else { kc_add(o, 2u, tris); }".into(),
        ),
    ] {
        assert!(src.contains(&at), "missing count hook {at}");
        src = src.replace(&at, &with);
    }
    src.push_str(&format!(
        "\nfn kc_add(o: Object, at: u32, tris: u32) {{\n    let word = {COUNTER_WORDS}u + min(o.kind & 255u, {}u) * {PER_KIND}u + at;\n    atomicAdd(&counters[word], 1u);\n    atomicAdd(&counters[word + 1u], tris);\n}}\n",
        KINDS.len() - 1
    ));
    src
}

const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

struct Slot {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    serial: u64,
}

struct State {
    slots: [Slot; 3],
    serial: u64,
    last: Option<(u64, Vec<u32>)>,
}

/// Words copied out of GPU buffers a frame or two late, never waited for.
pub(crate) struct Ring(Mutex<State>);

impl Ring {
    pub(crate) fn new(d: &wgpu::Device, words: usize) -> Self {
        let slot = || Slot {
            buf: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("counts readback"),
                size: (words * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(FREE)),
            serial: 0,
        };
        Self(Mutex::new(State { slots: [slot(), slot(), slot()], serial: 0, last: None }))
    }

    /// Takes what has arrived, then copies `parts` (buffer, offset, bytes; one
    /// after the other) if a slot is free. With every slot in flight the frame
    /// is not sampled.
    pub(crate) fn record(&self, enc: &mut wgpu::CommandEncoder, parts: &[(&wgpu::Buffer, u64, u64)]) {
        let mut s = self.0.lock().unwrap();
        let State { slots, serial, last } = &mut *s;
        for slot in slots.iter_mut() {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    if last.as_ref().is_none_or(|(n, _)| *n < slot.serial)
                        && let Ok(data) = slot.buf.slice(..).get_mapped_range()
                    {
                        *last = Some((slot.serial, bytemuck::pod_collect_to_vec(&data[..])));
                    }
                    slot.buf.unmap();
                    slot.state.store(FREE, Ordering::Release);
                }
                FAILED => slot.state.store(FREE, Ordering::Release),
                _ => {}
            }
        }
        *serial += 1;
        let Some(slot) = slots.iter_mut().find(|x| x.state.load(Ordering::Acquire) == FREE) else {
            return;
        };
        slot.serial = *serial;
        slot.state.store(PENDING, Ordering::Release);
        let mut at = 0;
        for &(buf, offset, bytes) in parts {
            enc.copy_buffer_to_buffer(buf, offset, &slot.buf, at, bytes);
            at += bytes;
        }
        let state = slot.state.clone();
        enc.map_buffer_on_submit(&slot.buf, wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release)
        });
    }

    /// The newest words that have arrived and how many frames old they are.
    pub(crate) fn latest(&self) -> Option<(u64, Vec<u32>)> {
        let s = self.0.lock().unwrap();
        s.last.as_ref().map(|(serial, words)| (s.serial - serial, words.clone()))
    }
}

pub(crate) struct Counts(Ring);

impl Counts {
    pub(crate) fn new(d: &wgpu::Device) -> Self {
        Self(Ring::new(d, words(true)))
    }

    pub(crate) fn record(&self, enc: &mut wgpu::CommandEncoder, counters: &wgpu::Buffer) {
        self.0.record(enc, &[(counters, 0, counters.size())]);
    }

    pub(crate) fn status(&self) -> Value {
        match self.0.latest() {
            Some((age, words)) => report(&words, age),
            None => json!({ "ready": false }),
        }
    }
}

fn report(w: &[u32], age_frames: u64) -> Value {
    let pair = |at: usize| json!({ "commands": w[at], "triangles": w[at + 1] });
    let kinds: serde_json::Map<String, Value> = KINDS
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let at = COUNTER_WORDS + k * PER_KIND;
            (name.to_string(), json!({ "in_frustum": pair(at), "drawn": pair(at + 2), "through_clusters": pair(at + 4) }))
        })
        .collect();
    json!({
        "ready": true,
        "age_frames": age_frames,
        "kinds": kinds,
        // the cull's own totals; `drawn_triangles` also has the faces the cluster route drew
        "totals": { "in_frustum_objects": w[11], "in_frustum_triangles": w[12], "drawn_triangles": w[2], "drawn_early_objects": w[13], "occluded_objects": w[14] },
    })
}

impl crate::Renderer {
    /// (`--city-counts`) the cull's counts by kind, with the cluster route's
    /// own; `None` without the switch.
    pub fn city_counts_status(&self) -> Option<Value> {
        let mut status = self.city_counts.as_ref()?.status();
        if let Some(c) = &self.cluster_draw {
            let s = c.stats();
            status["nanite"] = json!({ "shaded_triangles": s.triangles, "kit_triangles": s.kit_triangles, "source_triangles": s.source_triangles });
        }
        Some(status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn city(paged: bool, on: bool) -> String {
        let src = format!(
            "{}\n{}{}{}{}",
            crate::cluster_draw::cull_source(crate::wgsl!("cull.wgsl"), true, paged),
            crate::occlusion::OCCLUSION_WGSL,
            crate::landmarks::cull_constants_wgsl(),
            crate::hlod::cull_constants_wgsl(),
            crate::CityClasses::cull_wgsl()
        );
        source(src, on)
    }

    #[test]
    fn city_counts_off_is_the_old_cull_and_on_validates() {
        assert_eq!(words(false), COUNTER_WORDS);
        for paged in [false, true] {
            let old = city(paged, false);
            assert!(!old.contains("kc_add"));
            let new = city(paged, true);
            let m = wgpu::naga::front::wgsl::parse_str(&new).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&new)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&new)));
            // every frustum count has its per-kind count beside it
            assert_eq!(new.matches("kc_add(o, 0u,").count(), old.matches("atomicAdd(&counters[12],").count());
        }
    }

    #[test]
    fn city_counts_report_reads_each_kind_from_its_own_words() {
        let w: Vec<u32> = (0..words(true) as u32).collect();
        let r = report(&w, 2);
        let kit = COUNTER_WORDS as u32 + 5 * PER_KIND as u32;
        assert_eq!(r["kinds"]["kit"]["in_frustum"]["commands"], kit);
        assert_eq!(r["kinds"]["kit"]["through_clusters"]["triangles"], kit + 5);
        assert_eq!(r["totals"]["drawn_triangles"], 2);
    }
}
