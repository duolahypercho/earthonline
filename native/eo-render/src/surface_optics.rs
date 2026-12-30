//! Sparse individual overrides, shared by the main view and the traced reflections.
//! Two sorted runs address windows and visible cars. The intervening stackless
//! BVH indexes world boxes. Only the car tail moves with draw order.
use eo_data::material_live::{scoped_revision, store};
use eo_data::material_record::Value;
use eo_data::optics::{self, Target};
use eo_data::scoped::Layer;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--surface-optics", "--no-surface-optics"];
fn requested() -> Option<bool> {
    static MODE: OnceLock<Option<bool>> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::args()
            .rev()
            .find(|a| SWITCHES.contains(&a.as_str()))
            .map(|a| a == SWITCHES[0])
    })
}
/// A material or saved layer works in a normal run. With no edits its table is empty.
pub fn enabled() -> bool {
    requested().unwrap_or(true)
}
/// Additional visual treatments still need the matched release review.
pub fn enhanced() -> bool {
    requested() == Some(true)
}

type Row = [f32; 4];
type Entry = [Row; 4];
type Cars = Vec<(String, usize)>;
static VISIBLE: Mutex<(u64, Cars)> = Mutex::new((0, Vec::new()));
pub fn visible_cars(cars: Cars) {
    let mut c = VISIBLE.lock().unwrap();
    if c.1 != cars {
        c.1 = cars;
        c.0 = c.0.wrapping_add(1);
    }
}

/// Interior nodes carry their min and max, then the row after the subtree.
/// Leaves store centre, half extents, parameters and tint. Smaller volumes
/// win independent of traversal order, with scope order breaking ties.
fn tree(out: &mut Vec<Row>, items: &mut [Entry]) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        out.extend(items[0]);
        return;
    }
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    for e in items.iter() {
        for i in 0..3 {
            lo[i] = lo[i].min(e[0][i] - e[1][i]);
            hi[i] = hi[i].max(e[0][i] + e[1][i]);
        }
    }
    let axis = (0..3)
        .max_by(|&i, &j| (hi[i] - lo[i]).total_cmp(&(hi[j] - lo[j])))
        .unwrap();
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| a[0][axis].total_cmp(&b[0][axis]));
    let start = out.len();
    lo[3] = 0.;
    out.extend([lo, hi]);
    let (left, right) = items.split_at_mut(mid);
    tree(out, left);
    tree(out, right);
    out[start + 1][3] = out.len() as f32;
}

#[derive(Default)]
struct Index {
    rows: Vec<Row>,
    cars: BTreeMap<String, Vec<Entry>>,
    fixed: usize,
    static_frost: bool,
    car_frost: bool,
    opaque_box: bool,
    opaque_car: bool,
}
impl Index {
    fn build(layer: &Layer) -> Self {
        let mut windows = Vec::new();
        let mut boxes = Vec::new();
        let mut index = Self::default();
        for (scope, edits) in &layer.at {
            let Some(id) = scope.strip_prefix("object/") else {
                continue;
            };
            let e = &edits.values;
            if !e.keys().any(|k| optics::relevant(k)) {
                continue;
            }
            // Small maps; avoid allocating two field paths per lookup per target.
            let get = |field: &str| {
                e.iter().find_map(|(path, value)| {
                    (optics::relevant(path) && path.rsplit_once('.')?.1 == field).then_some(value)
                })
            };
            let number = |name| {
                if let Some(Value::Number(v)) = get(name) {
                    *v as f32
                } else {
                    -1.
                }
            };
            let mut tint = [-1.; 4];
            if let Some(Value::Vector(v)) = get("tint") {
                for i in 0..3 {
                    tint[i] = v[i] as f32;
                }
            }
            tint[3] = number("dirt");
            let params = [
                number("roughness"),
                number("metalness"),
                number("reflect"),
                number("tv"),
            ];
            let mut bits = match get("sides") {
                Some(Value::Text(s)) => match s.as_str() {
                    "none" => 0,
                    "front" => 1,
                    "back" => 2,
                    "both" => 3,
                    _ => unreachable!("validated sides"),
                },
                _ => 3,
            };
            if !e.keys().any(|k| k.starts_with("surface/optics.")) {
                bits |= 4;
            }
            // Low three bits carry the faces and glass-only flag. Two unorm8
            // channels share this exact integer without growing every entry.
            let unorm = |v: f32| (v.clamp(0., 1.) * 255.).round() as u32;
            let opacity = unorm(number("opacity"));
            let frost = if opacity == 255 {
                0
            } else {
                unorm(number("frost"))
            };
            bits |= (opacity << 3) | (frost << 11);
            index.static_frost |= frost != 0 && !id.starts_with("car/");
            let flags = [0., 0., 0., bits as f32];
            match optics::target(id).expect("validated optical target") {
                Target::Window(key) => {
                    windows.push((
                        key,
                        [
                            [(key >> 16) as f32, (key & 65535) as f32, 0., 1.],
                            flags,
                            params,
                            tint,
                        ],
                    ));
                }
                Target::Surface {
                    center: [x, y, z],
                    half: [w, h, d],
                } => {
                    index.opaque_box |= opacity == 255;
                    boxes.push((
                        w as f64 * h as f64 * d as f64,
                        [[x, y, z, 0.], [w, h, d, bits as f32], params, tint],
                    ));
                }
                Target::Car { id, part } => {
                    // A car needs no world bounds. Use the spare lanes for
                    // the optional UV rectangle that moves with the model.
                    let mut uv = [0.; 4];
                    if let Some(Value::Vector(v)) = get("uv") {
                        for (out, value) in uv.iter_mut().zip(v) {
                            *out = *value as f32;
                        }
                    }
                    index.cars.entry(id.into()).or_default().push([
                        [0., part as f32, uv[0], 1.],
                        [uv[1], uv[2], uv[3], flags[3]],
                        params,
                        tint,
                    ]);
                }
            }
        }
        index.rows.push([windows.len() as f32, 0., 0., 0.]);
        windows.sort_unstable_by_key(|(key, _)| *key);
        for (_, e) in windows {
            index.rows.extend(e);
        }
        index.rows[0][1] = index.rows.len() as f32;
        boxes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ranked: Vec<_> = boxes
            .into_iter()
            .enumerate()
            .map(|(i, (_, mut e))| {
                e[0][3] = (i + 1) as f32;
                e
            })
            .collect();
        tree(&mut index.rows, &mut ranked);
        index.fixed = index.rows.len();
        index.rows[0][2] = index.fixed as f32;
        index
    }

    fn update_cars(&mut self, visible: &[(String, usize)]) {
        self.rows.truncate(self.fixed);
        self.car_frost = false;
        self.opaque_car = false;
        let mut sorted = BTreeMap::new();
        for (name, i) in visible {
            if let Some(parts) = self.cars.get(name) {
                for mut e in parts.iter().copied() {
                    e[0][0] = (*i + 1) as f32;
                    let k = (*i, e[0][1] as u32);
                    if name == "player" {
                        sorted.insert(k, e);
                    } else {
                        sorted.entry(k).or_insert(e);
                    }
                }
            }
        }
        self.rows[0][3] = sorted.len() as f32;
        for e in sorted.into_values() {
            let bits = e[1][3] as u32;
            self.car_frost |= (bits >> 11) != 0;
            self.opaque_car |= (bits >> 3) & 255 == 255;
            self.rows.extend(e);
        }
    }
}

#[cfg(test)]
pub(crate) fn pack(layer: &Layer, cars: &[(String, usize)]) -> Vec<Row> {
    let mut index = Index::build(layer);
    index.update_cars(cars);
    index.rows
}

// The engine has one live settings store. Stage its immutable index at install
// time, before the first frame using that revision. A second view, or a
// renderer embedded without eo-app, can still build from the same layer.
static STAGED: Mutex<Option<(u64, Index)>> = Mutex::new(None);
const MAX_BYTES: u64 = 16 * (1 << 24); // indices are exact integers in f32 rows
static CAPACITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(MAX_BYTES);

pub fn stage(settings: &eo_data::material_live::Store) {
    if enabled() {
        let index = Index::build(settings.layer());
        *STAGED.lock().unwrap() = Some((settings.scoped_revision(), index));
    }
}

// The full ray-traced glass layout already uses all 29 Metal fragment
// buffers. One unfiltered RGBA32F texel preserves each four-float row.
pub(crate) const BINDING: wgpu::BindingType = wgpu::BindingType::Texture {
    sample_type: wgpu::TextureSampleType::Float { filterable: false },
    view_dimension: wgpu::TextureViewDimension::D2,
    multisampled: false,
};

fn extent(count: u32, side: u32) -> wgpu::Extent3d {
    let width = count.next_power_of_two().min(side);
    let height = count.div_ceil(width).next_power_of_two().min(side);
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn max_side(limits: &wgpu::Limits) -> u32 {
    // 4096² texels reach the last exactly representable f32 row count.
    limits.max_texture_dimension_2d.min(4096)
}

pub(crate) fn device_capacity(limits: &wgpu::Limits) -> anyhow::Result<()> {
    let bytes = 16 * u64::from(max_side(limits)).pow(2);
    CAPACITY.store(bytes, std::sync::atomic::Ordering::Release);
    if enabled() && scoped_revision() != 0 {
        check_capacity(store().layer())?;
    }
    Ok(())
}

/// Check the whole edit atomically, including the case where every edited
/// car is visible. Unedited surfaces consume no rows.
pub fn check_capacity(layer: &Layer) -> anyhow::Result<()> {
    let mut count = 0u64;
    let mut boxes = 0u64;
    for (scope, edits) in &layer.at {
        let Some(id) = scope.strip_prefix("object/") else {
            continue;
        };
        if edits.values.keys().any(|k| optics::relevant(k)) {
            count += 1;
            boxes += u64::from(id.starts_with("surface/"));
        }
    }
    let bytes = 16 * (1 + 4 * count + 2 * boxes.saturating_sub(1));
    let max = CAPACITY.load(std::sync::atomic::Ordering::Acquire);
    anyhow::ensure!(
        bytes <= max,
        "individual optics require {bytes} bytes, device limit {max}"
    );
    Ok(())
}

/// At most a partial first scanline, full scanlines and a partial last one.
fn spans(mut first: u32, end: u32, stride: u32) -> impl Iterator<Item = (u32, u32, u32)> {
    std::iter::from_fn(move || {
        if first >= end {
            return None;
        }
        let width = (stride - first % stride).min(end - first);
        let height = if width == stride {
            (end - first) / stride
        } else {
            1
        };
        let start = first;
        first += width * height;
        Some((start, width, height))
    })
}

#[derive(Default)]
pub(crate) struct Table {
    revision: Option<u64>,
    generation: u64,
    index: Index,
    bound: Option<wgpu::Texture>,
    rejected: bool,
}

impl Table {
    pub(crate) fn needs_agent_depth(&self) -> bool {
        !self.rejected && (self.index.opaque_box || self.index.opaque_car)
    }

    pub(crate) fn needs_backdrop(&self) -> bool {
        !self.rejected && (self.index.static_frost || self.index.car_frost)
    }

    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &mut Row,
    ) -> Option<wgpu::TextureView> {
        if !enabled() {
            return None;
        }
        let changed = self.revision != Some(scoped_revision());
        if changed {
            let mut settings = store();
            settings.add_settings().expect("native settings");
            settings.set_drawn(optics::RECORD);
            settings.set_drawn(optics::WINDOW);
            self.revision = Some(settings.scoped_revision());
            self.index = STAGED
                .lock()
                .unwrap()
                .take()
                .filter(|(revision, _)| Some(*revision) == self.revision)
                .map(|(_, index)| index)
                .unwrap_or_else(|| Index::build(settings.layer()));
        }
        let moved = if self.index.cars.is_empty() {
            false
        } else {
            let c = VISIBLE.lock().unwrap();
            let moved = self.generation != c.0;
            if changed || moved {
                self.index.update_cars(&c.1);
                self.generation = c.0;
            }
            moved
        };
        let rows = &self.index.rows;
        if rows.len() <= 1 {
            return None;
        }
        let mut new = None;
        if changed || moved {
            let side = max_side(&device.limits());
            self.rejected = rows.len() > side as usize * side as usize;
            if self.rejected {
                eprintln!(
                    "surface optics exceeds the device texture size. Using inherited materials."
                );
                return None;
            }
            let count = rows.len() as u32;
            if self
                .bound
                .as_ref()
                .is_none_or(|t| t.width() * t.height() < count)
            {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("individual surface settings"),
                    size: extent(count, side),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                new = Some(texture.create_view(&Default::default()));
                self.bound = Some(texture);
            }
            let first = if changed || new.is_some() {
                0
            } else {
                self.index.fixed
            };
            let texture = self.bound.as_ref().unwrap();
            // Moving cars replace only the tail, even when it straddles a scanline.
            for (offset, width, height) in spans(first as u32, count, texture.width()) {
                let end = offset + width * height;
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: offset % texture.width(),
                            y: offset / texture.width(),
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&rows[offset as usize..end as usize]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 16),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        if !self.rejected {
            *header = rows[0];
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optics_upload_preserves_every_texel_and_skips_unchanged_rows() {
        for side in [7, 64, 4096] {
            for count in [1, side - 1, side, side + 1, side * side - 1, side * side] {
                let size = extent(count, side);
                assert!(
                    size.width <= side && size.height <= side && size.width * size.height >= count
                );
                for start in [0, 1, count / 3, count - 1, count] {
                    let mut cursor = start;
                    for (pos, w, h) in spans(start, count, size.width) {
                        assert_eq!(cursor, pos);
                        assert!(
                            pos % size.width + w <= size.width
                                && pos / size.width + h <= size.height
                        );
                        assert!(h == 1 || w == size.width);
                        cursor += w * h;
                    }
                    assert_eq!(cursor, count);
                }
            }
        }
    }

    #[test]
    fn only_opaque_film_that_can_cover_agent_glass_needs_depth() {
        let mut table = Table::default();
        let layer = Layer {
            at: serde_json::from_str(r#"{
                "object/window/123":{"window/glass.opacity":1},
                "object/car/player/front-left":{"surface/optics.opacity":1,"surface/optics.uv":[0.2,0.3,0.7,0.8]},
                "object/surface/1,2,3/1,2,3":{"window/glass.opacity":0.5,"window/glass.frost":1}
            }"#).unwrap(),
            ..Default::default()
        };
        table.index = Index::build(&layer);
        assert!(!table.needs_agent_depth());
        table.index.update_cars(&[("player".into(), 9)]);
        assert!(table.needs_agent_depth());
        table.index.update_cars(&[]);
        assert!(!table.needs_agent_depth());
        table.index = Index::build(&Layer {
            at: serde_json::from_str(r#"{"object/surface/1,2,3/1,2,3":{"window/glass.opacity":1}}"#).unwrap(),
            ..Default::default()
        });
        assert!(table.needs_agent_depth());
        assert!(!table.needs_backdrop());
    }

    #[test]
    fn moving_cars_update_only_the_tail_and_release_their_slots() {
        let layer = Layer {
            at: serde_json::from_str(
                r#"{
          "object/car/player/cabin":{"surface/optics.roughness":0.02},
          "object/window/4294967295":{"window/glass.tv":0.25},
          "object/surface/1,2,3/1,2,1":{"surface/optics.sides":"front"}
        }"#,
            )
            .unwrap(),
            ..Default::default()
        };
        let mut index = Index::build(&layer);
        assert_eq!(index.rows[0], [1., 5., 9., 0.]);
        assert_eq!(index.rows[1], [65535., 65535., 0., 1.]);
        let before = index.rows.clone();
        index.update_cars(&[("player".into(), 9)]);
        assert_eq!(index.rows[9], [10., 3., 0., 1.]);
        assert_eq!(&index.rows[1..9], &before[1..]);
        index.update_cars(&[]);
        assert_eq!(index.rows, before);
    }
}
