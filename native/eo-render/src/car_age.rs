//! (`--car-wear`, CM3's shader stage of Docs/CAR-MATERIALS-PLAN.md section 6.5) Each car's
//! age and dirt in the car shader, beside CM8's masks (car_wear.rs) and behind the same switch.
//!
//! - Group 2's slot 25 is the state table (`Rgba32Uint`): 4096 keys of 3 texels each, 64 keys
//!   a row, twice: private cars, then fleet cars (`FLEET`: police, taxis, delivery vans, washed
//!   on the fleet's intervals). A car's key is its paint code and model hashed (car_age.wgsl
//!   `ag_age_key`); private key k holds eo-agents `CarState::from_id(k)` on the game's date,
//!   fleet key k `CarState::fleet_from_id(KEYS + k)`: `Wear::pack`, then [days since the wash,
//!   years, the seed's low 32 bits, model year], then the failed clear coat for each paint
//!   class. The row after the keys is the header [dark paint below, light metallic above,
//!   snapshot year, textures in], then one bit a model: a fleet body (`fleet_body`). After
//!   the header, four rows hold each model's four measured handle centres from `car-age.json`
//!   (`car/wear/handles`, 48 models a row, four texels each). The table depends on the date
//!   alone: it is made again when the day changes, never per frame. Wetness is the frame's weather.
//! - Slot 26 is the two imperfection textures (wear-scan.png, wear-marks.png), one BC7 array
//!   from 2048 with mips, cooked on a thread and cached like the masks.
//!
//! Without the switch both slots hold 1 x 1 stand-ins and none of car_age.wgsl is compiled.

use anyhow::{Context, Result, ensure};
use eo_assets::material_live::{self, LiveRecords};
use eo_agents::automotive::wear::{CAR_AGE, CarState, PaintClass, RainCalendar, TextureState, Wear, WearData, WearInputs, WearTextures};
use std::sync::{Mutex, mpsc};

/// The live settings' record (eo-assets data/settings.json): an edit makes the table again, once.
pub const RECORD: &str = "car/wear";

/// How much of its dirt and of its age each car shows, as edited for the city or the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub dirt: f32,
    pub age: f32,
}

/// One car with an edit of its own. Its instance's third clip byte is its place in the list, from 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OwnWear {
    pub color: u32,
    pub model: u32,
    /// Its clip bytes are its panels: its own key's place in the table takes the edit.
    pub panels: bool,
    pub shown: Shown,
}

impl Shown {
    pub fn of(s: &LiveRecords) -> Result<Self> {
        Self::at(s, None)
    }

    /// `object`'s own, and what the city or the world gives it where it sets none.
    pub fn at(s: &LiveRecords, object: Option<&str>) -> Result<Self> {
        let here = eo_data::scoped::Here { object, ..crate::wall_settings::everywhere(s) };
        let get = |name| s.resolve_number(&format!("{RECORD}.{name}"), &here, 1.0).map(|v| v as f32);
        Ok(Self { dirt: get("dirt")?, age: get("age")? })
    }
}

/// Every car as its own state has it.
impl Default for Shown {
    fn default() -> Self {
        Self { dirt: 1.0, age: 1.0 }
    }
}

/// The table's keys, keys a row and texels a key (car_age.wgsl `AG_AGE_*`).
pub const KEYS: u32 = 4096;
const KEYS_ROW: u32 = 64;
const KEY_TEXELS: u32 = 3;
const WIDTH: u32 = KEYS_ROW * KEY_TEXELS;
/// The private cars' keys, then the fleet's.
const CLASSES: u32 = 2;
/// The header row after the two key halves.
const HEADER_ROW: u32 = CLASSES * KEYS / KEYS_ROW;
/// The model handle rows after the header: 4 texels a model (FL, FR, RL, RR xyz), 48 a row.
const HANDLES_PER_ROW: u32 = WIDTH / 4;
const HANDLE_ROWS: u32 = 4;
/// The row of the cars with an edit of their own (car_age.wgsl `AG_AGE_OWN`).
const OWN_ROW: u32 = HEADER_ROW + 1 + HANDLE_ROWS;
const HEIGHT: u32 = OWN_ROW + 1;
/// The most cars with an edit of their own.
pub const OWN: usize = KEYS_ROW as usize - 1;
/// Models the header row can mark (one bit each after its first texel).
const MODELS: usize = (WIDTH as usize - 1) * 128;

/// A fleet body: police, taxi, delivery van and city bus models, washed on the fleet's intervals
/// (car-age.json `car/wear/washing` `fleet_interval_days`).
pub fn fleet_body(id: &str) -> bool {
    // a car with a profile says so itself (`looks.wear`); the old fleet's by its id
    eo_data::vehicle_profile::get(id).map_or_else(
        || id.starts_with("taxi") || id.starts_with("patrol") || id.starts_with("police"),
        |p| p.looks.wear.as_deref() == Some("fleet"),
    )
}

/// The textures' finest level on the GPU, as a step down their 4096 chain (2048).
const TOP: usize = 1;

static LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// (tests) Whether `--car-wear` draws CM3's layer, in pipelines made after this: off, CM8's
/// masks alone, the old grime as before.
pub fn set_layer(on: bool) {
    LAYER.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (engine) Also the resident lab's toggle `car_age` (on unless a side turns it off), so a
/// look change A/Bs as `--toggle car_wear=1 --base-toggle car_wear=1 --base-toggle car_age=0`.
pub(crate) fn layer() -> bool {
    crate::lab::toggle_bool("car_age", LAYER.load(std::sync::atomic::Ordering::Relaxed))
}

static VIEW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// (evidence) A debug view of the layer's channels in pipelines made after this: 0 none, 1
/// red the region channel, green the failed clear coat, blue the bared base coat.
pub fn set_view(view: u32) {
    VIEW.store(view, std::sync::atomic::Ordering::Relaxed);
}

/// The shader's code with the switch (car_wear.rs `source`): car_age.wgsl, its constants set
/// from car-age.json.
pub(crate) fn code() -> String {
    let code = crate::car_records::apply_other("car-age.json", crate::shader_src::live_wgsl!("car_age.wgsl").to_owned());
    match VIEW.load(std::sync::atomic::Ordering::Relaxed) {
        0 => code,
        v => code.replacen("const AG_AGE_VIEW: u32 = 0u;", &format!("const AG_AGE_VIEW: u32 = {v}u;"), 1),
    }
}

/// Group 2's slots 25 (the state table) and 26 (the textures), fragment only.
pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let tex = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
        count: None,
    };
    [
        tex(25, wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2),
        tex(26, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2Array),
    ]
}

/// A car's key in the table (car_age.wgsl `ag_age_key`): its paint code and model hashed.
/// Key k holds `CarState::from_id(k)`.
pub fn key(color: u32, model: u32) -> u32 {
    let mut x = (color & 0xff_ffff) ^ model.wrapping_mul(0x9e37_79b9);
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    x % KEYS
}

/// Days since 1970-01-01 of (year, month, day), proleptic Gregorian (eo-agents `civil`'s inverse).
fn epoch_day(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (i64::from(m) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The game's date as a day count: the records' snapshot year at the sun's day of the year.
pub fn game_day(d: &WearData) -> i64 {
    epoch_day(d.snapshot_year.floor() as i64, 1, 1) + eo_look::sun::day_of_year().floor() as i64 - 1
}

/// (car-age.json `car/wear/handles`) Each vehicle model's measured handle centres in body
/// space, [FL, FR, RL, RR] (the delivery van: FL, FR, slide, rear handle); an absent handle
/// is (0, 0, 0), which no surface point matches.
pub fn model_handles(lib: &eo_agents::library::Library) -> Vec<[[f32; 3]; 4]> {
    let mut out = vec![[[0.0f32; 3]; 4]; lib.models.len()];
    let Ok(set) = eo_assets::material_record::RecordSet::parse(CAR_AGE) else { return out };
    let Some(rec) = set.get("car/wear/handles") else { return out };
    for (id, &model) in &lib.meta.vehicle_models {
        let Some(p) = rec.params.get(id) else { continue };
        let Ok(mut v) = p.value.components() else { continue };
        // (`--sf-patrol-sedan`) a replaced body's handles are its own
        if let Some(own) = eo_agents::catalog::own_handles(id) {
            v = own.map(Into::into).to_vec();
        }
        if v.len() != 12 {
            continue;
        }
        if let Some(slot) = out.get_mut(model as usize) {
            for (k, h) in slot.iter_mut().enumerate() {
                *h = [v[3 * k] as f32, v[3 * k + 1] as f32, v[3 * k + 2] as f32];
            }
        }
    }
    out
}

/// The texels of the table's `slot`-th car.
fn place(slot: u32) -> std::ops::Range<usize> {
    let at = ((slot / KEYS_ROW) * WIDTH + (slot % KEYS_ROW) * KEY_TEXELS) as usize;
    at..at + KEY_TEXELS as usize
}

/// The state of key `slot` (the fleet's after the private cars') on `day`, as the shader reads it.
fn car(d: &WearData, day: i64, rain: &RainCalendar, slot: u32, shown: Shown) -> [[u32; 4]; KEY_TEXELS as usize] {
    let s = if slot < KEYS { CarState::from_id(slot, d) } else { CarState::fleet_from_id(slot, d) };
    let i = s.inputs(day, rain, 0.0, PaintClass::Other);
    let of = |i: &WearInputs| Wear::of(i, d).times(shown.dirt, shown.age);
    let coat = [PaintClass::Dark, PaintClass::LightMetallic, PaintClass::Other].map(|paint| of(&WearInputs { paint, ..i }).clearcoat);
    [
        of(&i).pack(s.seed),
        [(i.days_since_wash as f32).to_bits(), s.age_years.to_bits(), s.seed as u32, u32::from(s.model_year)],
        [coat[0].to_bits(), coat[1].to_bits(), coat[2].to_bits(), 0],
    ]
}

/// Write the cars with an edit of their own into table `t`: each as its own key has it, but for
/// the edit.
fn write_own(t: &mut [[u32; 4]], d: &WearData, day: i64, fleet: &[bool], own: &[OwnWear]) {
    let rain = RainCalendar::new(day, d);
    for (i, o) in own.iter().take(OWN).enumerate() {
        let class = u32::from(fleet.get(o.model as usize).copied().unwrap_or(false));
        let slot = class * KEYS + key(o.color, o.model);
        let to = if o.panels { slot } else { OWN_ROW * KEYS_ROW + 1 + i as u32 };
        t[place(to)].copy_from_slice(&car(d, day, &rain, slot, o.shown));
    }
}

/// The state table on day `day` (texels, `WIDTH` x `HEIGHT`, row-major); `fleet` marks the
/// models (by index) that are fleet bodies; `handles` holds each model's four handle
/// centres (model_handles); `shown` is the live settings'.
pub fn table(d: &WearData, day: i64, textures_in: bool, fleet: &[bool], handles: &[[[f32; 3]; 4]], shown: Shown) -> Vec<[u32; 4]> {
    let rain = RainCalendar::new(day, d);
    let mut t = vec![[0u32; 4]; (WIDTH * HEIGHT) as usize];
    for slot in 0..CLASSES * KEYS {
        t[place(slot)].copy_from_slice(&car(d, day, &rain, slot, shown));
    }
    let head = (HEADER_ROW * WIDTH) as usize;
    t[head] = [(d.dark_below as f32).to_bits(), (d.light_above as f32).to_bits(), (d.snapshot_year as f32).to_bits(), f32::from(u8::from(textures_in)).to_bits()];
    for (m, _) in fleet.iter().enumerate().take(MODELS).filter(|(_, f)| **f) {
        t[head + 1 + m / 128][m / 32 % 4] |= 1 << (m % 32);
    }
    for (m, hs) in handles.iter().enumerate().take((HANDLE_ROWS * HANDLES_PER_ROW) as usize) {
        let row = HEADER_ROW + 1 + m as u32 / HANDLES_PER_ROW;
        let at = (row * WIDTH + (m as u32 % HANDLES_PER_ROW) * 4) as usize;
        for (k, p) in hs.iter().enumerate() {
            t[at + k] = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), 0];
        }
    }
    t
}

/// The textures' chains (layer 0 the scan, 1 the marks), from the cache or made and cached.
fn cook(pin: &WearTextures) -> Result<[Vec<Vec<u8>>; 2]> {
    let repo = eo_data::DataPaths::discover()?.repo_root;
    let root = WearTextures::root(&repo).context("no masks' folder this run")?;
    let chain = |f: &eo_agents::automotive::masks::MaskFile| -> Result<Vec<Vec<u8>>> {
        let cache = eo_assets::default_cache_dir().join("vehicle-masks").join(format!("{}-{}.bin", f.sha256, crate::car_wear::CACHE_VERSION));
        if let Some(levels) = crate::car_wear::read_chain(&cache) {
            return Ok(levels);
        }
        let png = f.read(&root)?;
        let levels = crate::car_wear::bc7_chain(crate::car_wear::decode(&png).with_context(|| f.path.clone())?);
        crate::car_wear::write_chain(&cache, &levels);
        Ok(levels)
    };
    Ok([chain(&pin.files.scan)?, chain(&pin.files.marks)?])
}

struct State {
    day: Option<i64>,
    shown: Shown,
    /// The settings' revision `shown` was read at.
    seen: u64,
    own: Vec<OwnWear>,
    textures_in: bool,
    job: Option<mpsc::Receiver<Result<[Vec<Vec<u8>>; 2], String>>>,
    note: Option<String>,
}

/// CM3's GPU side, beside `AgentsGpu`'s: the state table and the textures, or stand-ins.
pub(crate) struct AgeGpu {
    state_tex: wgpu::Texture,
    maps: wgpu::Texture,
    views: [wgpu::TextureView; 2],
    data: Option<WearData>,
    /// The fleet bodies, by model index.
    fleet: Vec<bool>,
    /// Each model's four measured handle centres (car-age.json `car/wear/handles`).
    handles: Vec<[[f32; 3]; 4]>,
    bytes: u64,
    state: Mutex<State>,
}

impl AgeGpu {
    pub(crate) fn new(d: &wgpu::Device, lib: &eo_agents::library::Library) -> Self {
        let mut fleet = vec![false; lib.models.len()];
        for (id, &model) in &lib.meta.vehicle_models {
            if let Some(f) = fleet.get_mut(model as usize) {
                *f = fleet_body(id);
            }
        }
        let handles = model_handles(lib);
        let on = crate::car_wear::loads(); // (the engine copy) with the switch or in the lab
        let data = on.then(WearData::compiled).transpose().unwrap_or_else(|e| panic!("car wear: car-age.json: {e:#}"));
        let side = (4096usize >> TOP) as u32;
        let levels = if on { (side / 4).ilog2() + 1 } else { 1 };
        let state_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("car-age-state"),
            size: if on { wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 } } else { wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 } },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let maps = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("car-age-maps"),
            size: if on { wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 2 } } else { wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 } },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if on { wgpu::TextureFormat::Bc7RgbaUnorm } else { wgpu::TextureFormat::Rgba8Unorm },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let views = [
            state_tex.create_view(&wgpu::TextureViewDescriptor::default()),
            maps.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
        ];
        let mut bytes = 0;
        let mut state = State { day: None, shown: Shown::default(), seen: 0, own: vec![], textures_in: false, job: None, note: None };
        if on {
            let mut live = material_live::store();
            match live.add_settings() {
                Ok(()) => live.set_drawn(RECORD),
                Err(e) => eprintln!("car wear: no live settings: {e:#}"),
            }
            drop(live);
            bytes = u64::from(WIDTH * HEIGHT) * 16 + (0..levels).map(|l| u64::from((side >> l) / 4).pow(2) * 16 * 2).sum::<u64>();
            match WearTextures::compiled().and_then(|pin| {
                let root = WearTextures::root(&eo_data::DataPaths::discover()?.repo_root);
                Ok((pin.verify(root.as_deref())?, pin))
            }) {
                Ok((TextureState::Present, pin)) => {
                    let (tx, rx) = mpsc::channel();
                    std::thread::Builder::new()
                        .name("car-age".into())
                        .spawn(move || {
                            let _ = tx.send(cook(&pin).map_err(|e| format!("{e:#}")));
                        })
                        .expect("car age thread");
                    state.job = Some(rx);
                }
                Ok((TextureState::NotFetched, _)) => state.note = Some("the imperfection textures are not fetched (build_wear.py --fetch): the layer draws each tell's mean".into()),
                Err(e) => state.note = Some(format!("the imperfection textures are refused: {e:#}")),
            }
            if let Some(n) = &state.note {
                eprintln!("car wear: {n}");
            }
        }
        Self { state_tex, maps, views, data, fleet, handles, bytes, state: Mutex::new(state) }
    }

    /// Slots 25 and 26's views (the stand-ins without the switch).
    pub(crate) fn views(&self) -> &[wgpu::TextureView; 2] {
        &self.views
    }

    /// (`AgentsGpu::update`) The table again when the day or an edit has changed it; the textures
    /// once cooked.
    pub(crate) fn update(&self, queue: &wgpu::Queue) {
        let Some(data) = &self.data else { return };
        let mut s = self.state.lock().unwrap();
        let ready = s.job.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(cooked) = ready {
            s.job = None;
            self.install(queue, &mut s, cooked);
        }
        let now = material_live::scoped_revision();
        if s.seen != now {
            s.seen = now;
            match Shown::of(&material_live::store()) {
                Ok(shown) if shown != s.shown => (s.shown, s.day) = (shown, None),
                Ok(_) => {}
                Err(e) => eprintln!("car wear: {RECORD}: {e:#}"),
            }
        }
        let day = game_day(data);
        if s.day != Some(day) {
            s.day = Some(day);
            self.write_table(queue, data, day, &s);
        }
    }

    /// The cars with an edit of their own, for the table's next `update`.
    pub(crate) fn set_own(&self, own: &[OwnWear]) {
        let mut s = self.state.lock().unwrap();
        if s.own != own {
            s.own = own.to_vec();
            s.day = None;
        }
    }

    /// The textures now, on this thread (tests, captures), and the table; why not, if not.
    pub(crate) fn preload(&self, queue: &wgpu::Queue) -> Option<String> {
        let data = self.data.as_ref()?;
        let mut s = self.state.lock().unwrap();
        if let Some(rx) = s.job.take() {
            let cooked = rx.recv().unwrap_or_else(|_| Err("the cook thread ended".into()));
            self.install(queue, &mut s, cooked);
        }
        let day = game_day(data);
        s.day = Some(day);
        self.write_table(queue, data, day, &s);
        s.note.clone()
    }

    /// The bytes on the GPU (table and textures, 0 with stand-ins) and whether the textures are in.
    pub(crate) fn loaded(&self) -> (u64, bool) {
        (self.bytes, self.state.lock().unwrap().textures_in)
    }

    fn install(&self, queue: &wgpu::Queue, s: &mut State, cooked: Result<[Vec<Vec<u8>>; 2], String>) {
        match cooked.and_then(|c| check(&c).map(|_| c).map_err(|e| format!("{e:#}"))) {
            Ok(chains) => {
                for (layer, chain) in chains.iter().enumerate() {
                    for (mip, level) in chain.iter().skip(TOP).enumerate().take(self.maps.mip_level_count() as usize) {
                        let side = self.maps.width() >> mip;
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &self.maps, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                            level,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side / 4 * 16), rows_per_image: Some(side / 4) },
                            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                        );
                    }
                }
                s.textures_in = true;
                s.day = None;
                eprintln!("car wear: the imperfection textures are on the GPU ({:.1} MB with the table)", self.bytes as f64 / 1e6);
            }
            Err(e) => {
                s.note = Some(format!("the imperfection textures failed: {e}"));
                eprintln!("car wear: {}", s.note.as_ref().unwrap());
            }
        }
    }

    fn write_table(&self, queue: &wgpu::Queue, data: &WearData, day: i64, s: &State) {
        let mut t = table(data, day, s.textures_in, &self.fleet, &self.handles, s.shown);
        write_own(&mut t, data, day, &self.fleet, &s.own);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.state_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&t),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(WIDTH * 16), rows_per_image: Some(HEIGHT) },
            wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
        );
    }
}

/// The chains are the 4096 ones the upload expects.
fn check(c: &[Vec<Vec<u8>>; 2]) -> Result<()> {
    for chain in c {
        ensure!(chain.first().is_some_and(|l| l.len() == 1024 * 1024 * 16), "a chain that does not start at 4096");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table's days count as eo-agents' calendar does.
    #[test]
    fn car_age_epoch_day_is_civils_inverse() {
        for day in [-1000i64, 0, 59, 60, 365, 11_016, 20_454, 20_800] {
            let (y, m, d) = eo_agents::automotive::wear::civil(day);
            assert_eq!(epoch_day(y, m, d), day);
        }
    }

    /// Every key has a state, the header holds the paint classes' cuts, and the table is the
    /// same for the same day.
    #[test]
    fn car_age_table_is_the_cars_state() {
        let d = WearData::compiled().unwrap();
        let day = epoch_day(d.snapshot_year as i64, 6, 1);
        let fleet = [false, true, false, true];
        let handles = vec![[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]; 2];
        let t = table(&d, day, true, &fleet, &handles, Shown::default());
        assert_eq!(t, table(&d, day, true, &fleet, &handles, Shown::default()));
        assert_eq!(t.len(), (WIDTH * HEIGHT) as usize);
        let s = CarState::from_id(7, &d);
        let at = (7 * KEY_TEXELS) as usize;
        assert_eq!(t[at + 1][3], u32::from(s.model_year));
        assert_eq!(f32::from_bits(t[at + 1][1]), s.age_years);
        let header = t[(HEADER_ROW * WIDTH) as usize];
        assert_eq!(f32::from_bits(header[0]), d.dark_below as f32);
        assert_eq!(f32::from_bits(header[3]), 1.0);
        let h1 = (((HEADER_ROW + 1) * WIDTH) + 4) as usize;
        assert_eq!(f32::from_bits(t[h1][0]), 1.0);
        assert_eq!(f32::from_bits(t[h1 + 3][2]), 12.0);
        assert_eq!(t[h1 + 4], [0; 4], "the next model's handle row starts 4 texels on");
        let dusty = (0..KEYS as usize).filter(|k| t[k / 64 * WIDTH as usize + k % 64 * 3][0] & 0xff > 0).count();
        assert!(dusty > KEYS as usize / 2, "most cars carry some dust ({dusty})");
        // the fleet's half: washed on the fleet's intervals; the header marks models 1 and 3
        let f = CarState::fleet_from_id(KEYS + 7, &d);
        let at = ((KEYS / KEYS_ROW) * WIDTH + 7 * KEY_TEXELS) as usize;
        assert_eq!(t[at + 1][3], u32::from(f.model_year));
        assert!(d.fleet_wash_days.contains(&f64::from(f.wash_interval_days)) && !f.home_wash);
        assert!((0..KEYS).all(|k| CarState::fleet_from_id(KEYS + k, &d).model_year + d.fleet_years as u16 > d.last_year), "fleet bodies are of the last {} model years", d.fleet_years);
        let washed = |half: u32| (0..KEYS).map(|k| f32::from_bits(t[(((half * KEYS + k) / KEYS_ROW) * WIDTH + (k % KEYS_ROW) * KEY_TEXELS) as usize + 1][0])).sum::<f32>() / KEYS as f32;
        assert!(washed(1) < washed(0) / 2.0, "fleet cars are washed more often ({} against {} days)", washed(1), washed(0));
        let head = (HEADER_ROW * WIDTH) as usize;
        assert_eq!(t[head + 1][0], 0b1010);
        assert!(fleet_body("patrolSuv") && fleet_body("taxiCheckered") && fleet_body("deliveryVan") && fleet_body("cityBus") && !fleet_body("sedan"));
    }

    /// `car/wear.dirt` washes every car and leaves its years, `car/wear.age` the other way round;
    /// unset, the table is the same bytes.
    #[test]
    fn car_age_live_settings_wash_and_renew_the_cars() {
        let d = WearData::compiled().unwrap();
        let day = epoch_day(d.snapshot_year as i64, 6, 1);
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let mut at = |layer: &str| {
            let at = serde_json::from_str(layer).unwrap();
            s.set_layer(eo_data::scoped::Layer { at, ..Default::default() }).unwrap();
            table(&d, day, true, &[], &[], Shown::of(&s).unwrap())
        };
        let own = at("{}");
        assert!(own == table(&d, day, true, &[], &[], Shown::default()), "unset");
        let sums = |t: &[[u32; 4]]| {
            let cars = (0..(CLASSES * KEYS) as usize).map(|k| Wear::unpack(t[k / KEYS_ROW as usize * WIDTH as usize + k % KEYS_ROW as usize * KEY_TEXELS as usize]));
            cars.fold([0.0; 2], |[dirt, age], w| [dirt + w.dust_top + w.film + w.prints, age + w.swirls + w.chips + w.trim_fade + f32::from(w.dings)])
        };
        let [dirt, age] = sums(&own);
        assert!(dirt > 0.0 && age > 0.0);
        assert_eq!(sums(&at(r#"{"world": {"car/wear.dirt": 0}}"#)), [0.0, age]);
        assert_eq!(sums(&at(r#"{"world": {"car/wear.age": 0}}"#)), [dirt, 0.0]);
        let [more, same] = sums(&at(r#"{"world": {"car/wear.dirt": 2}}"#));
        assert!(more > 1.3 * dirt && same == age, "{more} against {dirt}");
        let clean = at(r#"{"world": {"car/wear.age": 0}}"#);
        assert!((0..CLASSES * KEYS).all(|k| clean[(k / KEYS_ROW * WIDTH + k % KEYS_ROW * KEY_TEXELS) as usize + 2] == [0; 4]), "no clear coat has failed");
        assert!(s.set_layer(eo_data::scoped::Layer { at: serde_json::from_str(r#"{"world": {"car/wear.dirt": 9}}"#).unwrap(), ..Default::default() }).is_err(), "its bounds");
    }

    /// One car's own edit is a row of its own with that car's age and seed; every other car's
    /// bytes stay. A car whose clip bytes are its panels has it at its key's place.
    #[test]
    fn car_age_one_car_takes_an_edit_of_its_own() {
        let d = WearData::compiled().unwrap();
        let day = epoch_day(d.snapshot_year as i64, 6, 1);
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let at = serde_json::from_str(r#"{"object/car/player": {"car/wear.dirt": 3}, "world": {"car/wear.dirt": 0.5, "car/wear.age": 2}}"#).unwrap();
        s.set_layer(eo_data::scoped::Layer { at, ..Default::default() }).unwrap();
        let (all, mine) = (Shown::of(&s).unwrap(), Shown::at(&s, Some("car/player")).unwrap());
        assert_eq!((all, mine, Shown::at(&s, Some("car/2a")).unwrap()), (Shown { dirt: 0.5, age: 2.0 }, Shown { dirt: 3.0, age: 2.0 }, all));

        let fleet = [false, true, false];
        let plain = table(&d, day, true, &fleet, &[], all);
        let cars = [(0x204060, 0, false), (0x204060, 1, false), (0x808080, 2, true)];
        let own = cars.map(|(color, model, panels)| OwnWear { color, model, panels, shown: mine });
        let mut t = plain.clone();
        write_own(&mut t, &d, day, &fleet, &own);
        let mut changed: Vec<usize> = (0..t.len()).filter(|&i| t[i] != plain[i]).collect();
        for (i, o) in own.iter().enumerate() {
            let key = u32::from(fleet[o.model as usize]) * KEYS + key(o.color, o.model);
            let to = place(if o.panels { key } else { OWN_ROW * KEYS_ROW + 1 + i as u32 });
            let (was, now) = (Wear::unpack(plain[place(key).start]), Wear::unpack(t[to.start]));
            assert!(now.film > was.film && now.dust_top > was.dust_top && (now.swirls, now.dings) == (was.swirls, was.dings), "{was:?} {now:?}");
            assert_eq!(t[to.start + 1], plain[place(key).start + 1], "its age and seed");
            changed.retain(|i| !to.contains(i));
        }
        assert!(changed.is_empty(), "{changed:?}");
        let wgsl = include_str!("car_age.wgsl");
        assert!(wgsl.contains("(AG_AGE_HANDLE_ROW + 4u) * AG_AGE_KEYS_ROW") && HANDLE_ROWS == 4 && OWN <= 255, "the shader's place for it");
    }

    /// The handle record carries four finite centres (12 values) for every fleet row body.
    #[test]
    fn car_age_handles_record_covers_the_fleet() {
        let set = eo_assets::material_record::RecordSet::parse(CAR_AGE).unwrap();
        let rec = set.get("car/wear/handles").expect("car/wear/handles");
        for id in ["sedan", "coupe", "compactSuv", "deliveryVan", "patrolSuv", "sedanSport"] {
            let v = rec.params.get(id).unwrap_or_else(|| panic!("{id}: no handle record")).value.components().unwrap();
            assert_eq!(v.len(), 12, "{id}: four xyz centres");
            assert!(v.iter().all(|x| x.is_finite()), "{id}: finite");
            assert!(v[..3].iter().any(|&x| x != 0.0), "{id}: a driver handle");
        }
        let van = rec.params.get("deliveryVan").unwrap().value.components().unwrap();
        assert!(van[9..12].iter().any(|&x| x != 0.0), "deliveryVan: the rear handle");
    }

    /// With `--car-wear` the cars' own, receiver, traced and traced-maps modules carry the
    /// layer in place of the old grime and validate; the layer's code has no `discard`.
    #[test]
    fn car_age_modules_validate() {
        let f = crate::look::ShaderFeatures { car_rt: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            let cars = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                crate::agents::agents_city_source(),
                crate::agents::people_shading_wgsl(),
                crate::agents::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            assert!(!crate::wgsl!("car_age.wgsl").lines().any(|l| l.trim_start().starts_with("discard")), "no discard in car_age.wgsl");
            // an array indexed per pixel costs the agents' pipelines by being compiled in
            // (about 15 ms at kit_street, run or not): arrays only as the records' constants
            assert!(
                crate::wgsl!("car_age.wgsl").lines().filter(|l| l.contains("array<") && !l.contains("texture_2d_array")).all(|l| l.starts_with("const AG_WEAR_ROLE_")),
                "no array outside the role records in car_age.wgsl"
            );
            let on = crate::car_wear::source_on(cars.clone());
            assert_eq!(on.matches("if (false &&  wx_level() != 0u").count(), 1, "the old grime is out");
            assert_eq!(on.matches("mix(vec3<f32>(1.0), AG_CAR_CHALK, 0.0)").count(), 1, "the old chalk is out");
            assert_eq!(on.matches("let fail_car = 0.0 * select(").count(), 1, "car-finish's failed lacquer is out");
            assert_eq!(on.matches("fn ag_age_surface(").count(), 1);
            let validate = |label: &str, src: &str| {
                let src = format!("enable primitive_index;\n{src}");
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            };
            validate("own", &on);
            let (input, shade) = ("AgOut, @builtin(primitive_index) wear_prim: u32, @builtin(barycentric) wear_bary: vec3<f32>", "ag_wear_shade(in, wear_prim, wear_bary)");
            validate("receiver", &crate::rt_composite::receiver_source(&on, input, shade));
            validate("traced", &crate::agents::car_rt_source(&on).expect("every splice point"));
            validate("traced maps", &crate::agents::car_rt_maps_source(&on).expect("every splice point"));
        });
    }

    /// car_age.wgsl's constants are the records' as written, so the records leave the
    /// shader's text as it is.
    #[test]
    fn car_age_records_set_the_layers_constants() {
        let raw = crate::shader_src::live_wgsl!("car_age.wgsl");
        assert_eq!(code(), raw, "car_age.wgsl's constants differ from car-age.json's records");
    }
}
