//! Earth Online's interface, drawn with wgpu over the 3D frame: the title
//! screen and its menu, boot progress, the pause menu with its map, the
//! settings screens, and the in-game HUD with its radar.
//!
//! Ported from the JS game (`src/ui/title-menu.*`, `pause-menu.*`,
//! `performance-settings.*`, `player-hud.*`, `hud-tokens.css`, `hud-map.js`,
//! `pause-map.js`, `city-map-render.js`). The design tokens are data in
//! [`theme`], copied from the earlier browser version's stylesheets.
//!
//! The crate needs only a device, a queue and a target view. Input arrives
//! as plain data ([`Input`]); the host decides what [`Event`]s mean.
//!
//! Cost model: a draw list is rebuilt only when something on screen changes
//! (input, state, a running transition); text runs are shaped once and
//! cached; map images are re-rendered only when their view changes. An
//! unchanged HUD frame writes nothing and records one render pass with one
//! or two draw calls.

pub mod clipper;
pub mod contrast; // WCAG 2.2 text contrast: the play HUD halo's derivation and a frame's measure
pub mod draw;
pub mod icons;
pub mod light_switches; // the critic-gated lighting switches: the one table of the tiers that turn each on
pub mod map;
pub mod map_palette; // the map marks' palettes, from the design system's tokens (`MapPois::palette`)
pub mod nav; // (`--car-hud`) a car's centre screen: the streets round it
mod car_nav;
pub use car_nav::car_mark_request;
pub mod route; // (`--car-hud`) the way to a marked place on the city's roads
pub mod photo; // the photo mode panel
pub mod pins; // the pause map's place pins: `map::MapPois::places`, drawn and clicked (`Ui::set_map_places`)
mod screens;
pub mod settings;
pub mod text;
pub mod theme;

use draw::{DrawList, ImageId, Painter, Rect, Scratch, UiGpu};
use map::{MapGpu, MapMesh, MapTarget, MapView, StreetIndex, Style};
pub use settings::{PlayerSettingsTab, SettingsCategory, StartupSnapshot};
use settings::Settings;
use std::path::{Path, PathBuf};
use text::TextSystem;
use theme::Viewport;

/// Keys the interface reacts to (bit flags in [`Input::keys`]).
pub mod key {
    pub const UP: u32 = 1;
    pub const DOWN: u32 = 2;
    pub const LEFT: u32 = 4;
    pub const RIGHT: u32 = 8;
    pub const ENTER: u32 = 16;
    pub const ESCAPE: u32 = 32;
    pub const TAB: u32 = 64;
    pub const SHIFT_TAB: u32 = 128;
    pub const RESET: u32 = 256;
    pub const DIGIT_1: u32 = 512;
    pub const DIGIT_2: u32 = 1024;
    pub const DIGIT_3: u32 = 2048;
    pub const DIGIT_4: u32 = 4096;
    /// `Space` or `Enter` continuously held down (interactive Clipper NFC tap-and-hold disc).
    pub const HOLD_CONFIRM: u32 = 8192;
}

/// what the interface did this frame, for its sounds (bits in [`Ui::cues`];
/// the same bits as `eo_audio::city::cue`).
pub mod cue {
    pub const HOVER: u32 = 1;
    pub const MOVE: u32 = 2;
    pub const CONFIRM: u32 = 4;
    pub const BACK: u32 = 8;
    pub const TOGGLE: u32 = 16;
    pub const START: u32 = 32;
    pub const OPEN: u32 = 64;
}

/// One frame of input, as plain data (the host maps its window events,
/// and later a gamepad, onto this).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Input {
    /// Pointer position in window pixels, if the pointer is over the window.
    pub mouse: Option<[f32; 2]>,
    /// The primary button went down this frame.
    pub click: bool,
    /// The primary button went up this frame (the pause map's click-to-mark, `Ui::map_teleport`).
    pub release: bool,
    /// The primary button is held (for dragging the pause map).
    pub held: bool,
    /// Pointer movement while held, pixels.
    pub drag: [f32; 2],
    /// Wheel steps this frame (positive = away from the user = zoom in).
    pub wheel: f32,
    /// Keys pressed this frame (`key::*`).
    pub keys: u32,
}

/// What the host should do after a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// Start Game (or Ghost View): show boot progress and load the city.
    StartGame { observe: bool },
    /// Close Game from the title's Exit view.
    Exit,
    /// Resume from the pause menu.
    Resume,
    /// Quit to title from the pause menu.
    QuitToTitle,
    /// A setting changed (already saved to the settings file).
    SettingsChanged,
    /// Teleport the player to (x, z), city metres: the pause map's pin (`Ui::map_teleport`).
    Teleport { x: f32, z: f32 },
    /// Player completed a Clipper card purchase or reload at the ticket kiosk.
    ClipperPurchased { added_cents: u32, new_card: bool },
    /// The Clipper ticket kiosk was dismissed (`Esc` / Close button or post-purchase auto-close).
    ClipperClosed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Title,
    /// The title with Start pressed: the boot progress line.
    Loading,
    Hud,
    Pause,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleView {
    Main,
    Settings,
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseTab {
    Map,
    Journal,
    Inventory,
    Garage,
    Settings,
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HudMode {
    OnFoot,
    /// The camera is known even when the optional car instruments are disabled.
    Drive { speed_kph: f32, first_person: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeaponKind {
    Fists,
    Pistol,
    Smg,
    Rifle,
    Shotgun,
    Thrown,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weapon {
    pub kind: WeaponKind,
    pub magazine: u32,
    pub reserve: u32,
}

/// Top-left origin, normalized to the current view. The app owns selection.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct InteractionHints {
    pub anchor: Option<[f32; 2]>,
    pub dots: Vec<[f32; 2]>,
    /// Fraction of a deliberate hold. None for a tap.
    pub hold: Option<f32>,
}

/// The HUD's input: plain numbers read from the runtime once per frame
/// (`update(snapshot)` in src/ui/player-hud.js).
#[derive(Clone, Debug, PartialEq)]
pub struct HudState {
    /// Player position, city metres (x east, z south).
    pub player: [f32; 2],
    /// Heading: 0 looks north (-z), positive turns east.
    pub heading: f32,
    pub health: f32,
    pub armour: f32,
    pub cash: i64,
    pub wanted: u8,
    /// Hour of day, 0..24.
    pub hour: f32,
    pub mode: HudMode,
    pub weapon: Option<Weapon>,
    pub objective: Option<(String, String)>,
    /// Action key and label. An empty key centres a status line without an input badge.
    pub prompt: Option<(String, String)>,
    pub interaction: InteractionHints,
    /// Compact cyan-accented station Clipper balance pill shown above/beside the
    /// bottom HUD prompt when active (e.g. `"CLIPPER  $17.60"`). `None` by default
    /// so exterior San Francisco HUD is 100% unchanged.
    pub clipper_badge: Option<String>,
    /// `--hud-sky-r/g/b`.
    pub sky: theme::Color,
    /// (`--car-hud`) The driven car, for its own HUD set. `None`: the HUD as before.
    pub drive: Option<DriveHud>,
}

/// What the car's HUD reads of the driven car, besides the speed and camera in [`HudMode::Drive`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DriveHud {
    /// The car draws a speedometer of its own the driver reads.
    pub dials: bool,
    /// Forward gear from 0 (the car's telemetry), unless `reverse`.
    pub gear: u8,
    pub reverse: bool,
    pub rpm: f32,
    /// How far the two pedals are down, 0 to 1.
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    /// A loaded tyre spins, drags toward lock or slides sideways past peak grip.
    pub slip: bool,
    /// Where the engine's red band starts (the car's driving record).
    pub redline_rpm: f32,
    /// The full scale of the car's own engine dial, 0 where it has none.
    pub dial_full_rpm: f32,
    /// The lamps the driver has on ([`lamp`] bits).
    pub lamps: u8,
    /// The driver is getting in or out: the instruments are away.
    pub away: bool,
    /// The car's own heading (0 north, positive east); the host's is the walker's.
    pub heading: f32,
}

/// The lamp signs' bits of [`DriveHud::lamps`].
pub mod lamp {
    pub const LEFT: u8 = 1;
    pub const RIGHT: u8 = 2;
    pub const SIDE: u8 = 4;
    pub const LOW: u8 = 8;
    pub const HIGH: u8 = 16;
    /// (32 is the engine's lamp, car_hud.rs) The flasher's lamp is lit at this moment.
    pub const FLASH: u8 = 64;
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            player: [0.0, 0.0],
            heading: 0.0,
            health: 1.0,
            armour: 0.0,
            cash: 0,
            wanted: 0,
            hour: 9.0,
            mode: HudMode::OnFoot,
            weapon: None,
            objective: Some(("Explore freely".into(), "San Francisco".into())),
            prompt: None,
            interaction: InteractionHints::default(),
            clipper_badge: None,
            sky: theme::hud::SKY,
            drive: None,
        }
    }
}

/// A label over another player (online). The host decides where it hangs
/// (`x`, `y`: the point over the head it points at, window pixels), how far
/// away the head is (`depth`, metres: the nearer tag keeps its place and is
/// drawn on top), how opaque (distance fade, occlusion) and how large it is;
/// the HUD lays the tags out: a tag that would cover a nearer one moves up
/// out of its way and keeps a 1 px leader line down to its head, and one
/// with no room left is not drawn. Drawn under the HUD's plates.
#[derive(Clone, Debug, PartialEq)]
pub struct NameTag {
    pub x: f32,
    pub y: f32,
    pub depth: f32,
    pub name: String,
    /// A second line inside the plate (what the player is doing: "waving"), or none.
    pub detail: Option<String>,
    pub alpha: f32,
    /// The name's text size, window pixels; the second line is `detail_size`.
    pub size: f32,
    pub detail_size: f32,
    /// Its own player's head on screen (x0, y0, x1, y1): the one face in
    /// `Ui::tag_avoid` its plate may cover.
    pub head: [f32; 4],
}

/// Boot progress (`setLoadingStatus` in title-menu.js).
#[derive(Clone, Debug, PartialEq)]
pub struct Loading {
    pub progress: f32,
    pub phase: String,
    pub detail: String,
}

impl Default for Loading {
    fn default() -> Self {
        Self { progress: 0.02, phase: "Preparing graphics".into(), detail: "Reserving the graphics device.".into() }
    }
}

/// Severity level for a line shown in the live DevLogs HUD overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevLogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

/// One tagged line rendered inside the live DevLogs HUD overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct DevLogLine {
    pub time_s: f64,
    pub level: DevLogLevel,
    pub tag: String,
    pub message: String,
}

/// Live DevLogs HUD drawer state supplied by the host when DevLogs mode is active.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DevLogsHud {
    pub visible: bool,
    pub total: u64,
    pub filter: String,
    pub output: String,
    pub lines: Vec<DevLogLine>,
}

/// What the city data gives the map (loaded by the host from `eo-data`).
pub struct MapInputs<'a> {
    pub city: &'a eo_data::City,
    pub tunnels: bool,
    pub land: Option<&'a eo_data::LandCover>,
    /// The marks over the cartography (the host fills them from its switches).
    pub pois: Option<&'a map::MapPois>,
    /// The title backdrop's centre (the spawn), city metres.
    pub backdrop_centre: [f32; 2],
}

/// Hit-test regions recorded while building (reused, not reallocated).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Action {
    Start,
    Observe,
    TitleSettings,
    TitleExit,
    Back,
    Close,
    InvertY,
    Slider(&'static str),
    ResScale,
    PlayerTab(PlayerSettingsTab),
    PauseSettingsTab(PlayerSettingsTab),
    PlayerCycle(&'static str, i32),
    PlayerToggle(&'static str),
    PlayerSlider(&'static str),
    ResetDefaults,
    Volume,
    Mix(&'static str),
    Resume,
    Quit,
    QuitConfirm,
    Tab(PauseTab),
    MapIn,
    MapOut,
    MapPlayer,
    MapFit,
    MapPane,
    /// The pin card's "Teleport here".
    MapTeleport,
    /// A layer toggle of the pause map (`map::MapPois::layer_toggles`).
    MapLayer(map::MapLayer),
    /// The layer panel around its toggles: a click there marks nothing on the map under it.
    MapLegend,
}

pub(crate) struct Hit {
    pub rect: Rect,
    pub action: Action,
    pub focusable: bool,
}

/// Counters for the "no work when nothing changed" checks and the bench.
#[derive(Clone, Copy, Debug, Default)]
pub struct UiStats {
    pub frames: u64,
    pub rebuilds: u64,
    pub uploads: u64,
    pub map_renders: u64,
    pub shaped_runs: u64,
    pub rasterised_glyphs: u64,
    pub vertices: usize,
    pub draw_calls: usize,
}

pub(crate) struct MapState {
    gpu: MapGpu,
    streets: StreetIndex,
    geo: eo_data::geo::GeoFrame,
    hud: MapTarget,
    hud_image: ImageId,
    pause: Option<MapTarget>,
    pause_image: ImageId,
    title: Option<MapTarget>,
    title_image: ImageId,
    backdrop_centre: [f32; 2],
    /// The marks drawn in the map images, and labelled on the pause map.
    pois: Option<map::MapPois>,
    mesh_ms: f64,
}

/// Presentation memory for the HUD (the JS keeps the same).
#[derive(Clone, Debug, Default)]
pub(crate) struct HudMemory {
    pub cash: Option<i64>,
    pub cash_from: i64,
    pub cash_changed_at: f64,
    pub clock_key: Option<i32>,
    pub clock_at: f64,
    pub objective: Option<(String, String)>,
    pub objective_at: f64,
    pub weapon: Option<WeaponKind>,
    pub weapon_at: f64,
    pub street: String,
    pub street_at: [f32; 2],
    pub readout: HudReadout,
    pub car: CarHudMemory,
}

/// When each part of the car's HUD last changed, for its fade.
#[derive(Clone, Debug, Default)]
pub(crate) struct CarHudMemory {
    /// Shown speed (rounded, the set unit), gear and view.
    pub cluster: (i32, u8, bool, bool),
    pub cluster_at: f64,
    /// The gear last shown and when it came in.
    pub gear: (u8, bool),
    pub gear_at: f64,
    /// How far the instruments are in, 0 to 1, and when that was so.
    pub shown: f32,
    pub shown_at: f64,
    pub street: String,
    pub street_at: f64,
    /// Whether the car HUD was drawn on the last HUD frame.
    pub seen: bool,
    /// A street name not yet held long enough to announce, and since when.
    pub next_street: String,
    pub next_street_at: f64,
    pub lamps: u8,
    pub lamps_at: f64,
    /// Since when the engine lamp has been on.
    pub engine_at: Option<f64>,
    /// The rev needle's angle and its turning speed (car_gauge.rs `swing`).
    pub needle: f32,
    pub needle_v: f32,
    pub needle_at: f64,
    /// The highest revs lately and when they were reached (car_gauge.rs `peak`).
    pub peak: f32,
    pub peak_at: f64,
}

/// What the HUD drew (`Ui::hud_readout`): counted by eo-app's play window (`play-counters.json`)
/// so a run of real play shows the HUD ran and what it showed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HudReadout {
    /// Frames the HUD screen drew with its visibility not "off".
    pub frames: u64,
    /// Of those, frames whose street and district line was not empty.
    pub frames_with_street_line: u64,
    /// Of those, frames that drew the radar plate (visibility "full").
    pub frames_with_radar: u64,
    /// (`Ui::text_halo`) Of those, frames that drew the clock on its halo (`PLAY_TEXT_HALO`).
    pub frames_with_clock_halo: u64,
    /// The last frame's clock line box, x, y, w, h in the frame's pixels: where
    /// `contrast::measure_text` reads the clock in a saved frame.
    pub clock_box: [f32; 4],
    /// The last frame's street and district line, clock and compass.
    pub street_district: String,
    pub clock: String,
    pub compass: bool,
}

pub(crate) const HUD_MAP_SIZE: u32 = 2048;
pub(crate) const HUD_MAP_S: f32 = 2.0;
/// (`--car-hud`) The car HUD's map picture is coarser, so that the wide panel's far corners
/// stay on it (car_gauge.rs).
pub(crate) const HUD_MAP_CAR_S: f32 = 1.6;
/// Focusable items with a hover/focus transition, enough for every screen and
/// settings category tab; an item past the slots would show no hover.
pub(crate) const HOVER_SLOTS: usize = 64;
pub(crate) const HUD_MAP_RECENTRE_M: f32 = 200.0;
/// The same for a driven car's map, which looks further (`car_gauge::zoom`).
pub(crate) const HUD_MAP_RECENTRE_DRIVE_M: f32 = 100.0;

// The visible HUD also depends on choices a stationary player can change
// without changing their position, target or the prompt text.
#[derive(Clone, Copy, PartialEq, Eq)]
struct HudDisplay {
    chrome: bool,
    hidden: bool,
    minimal: bool,
    prompts: bool,
    minimap: bool,
    compass: bool,
    mph: bool,
}

pub struct Ui {
    hdr: Option<HdrOutput>,
    pub(crate) text: TextSystem,
    list: DrawList,
    scratch: Scratch,
    gpu: UiGpu,
    pub(crate) map: Option<MapState>,
    pub screen: Screen,
    pub title_view: TitleView,
    pub pause_tab: PauseTab,
    pub settings_cat: SettingsCategory,
    pub player_tab: PlayerSettingsTab,
    /// True when the host rendered a live 3D San Francisco scene directly behind
    /// the Title screen (skipping the tilted fallback map canvas).
    pub live_scene_bg: bool,
    /// True when the host populates `preview_image` via `update_backdrop_from_texture`.
    pub scene_preview: bool,
    /// True when hosted inside interactive `--play` (controls effective default
    /// display for unset feature-group toggles).
    pub play_defaults: bool,
    /// Process-launch snapshot of restart-bound settings for the header badge.
    pub startup: Option<StartupSnapshot>,
    pub settings: Settings,
    settings_path: Option<PathBuf>,
    pub loading: Loading,
    pub hud: HudState,
    /// Name tags over the other players (the HUD screen draws them).
    pub tags: Vec<NameTag>,
    last_tags: Vec<NameTag>,
    /// Faces on screen (x0, y0, x1, y1: the other players' and the street
    /// people's heads) a tag's plate keeps off, moving aside or up with a
    /// leader line (a plate never sits on someone else's face).
    pub tag_avoid: Vec<[f32; 4]>,
    last_avoid: Vec<[f32; 4]>,
    /// The HUD's plates (radar, objective, clock); false leaves only the
    /// name tags (captures of a scene, a photo).
    pub hud_chrome: bool,
    /// (eo-app `--play-hud`; off: as before) The clock and the street line get a feathered dark
    /// halo that keeps 4.5:1 text contrast (WCAG 2.2 SC 1.4.3) over the palest play-look sky.
    pub text_halo: bool,
    context_hud: bool,
    car_map_header: bool,
    pub(crate) hud_mem: HudMemory,
    car: Option<car_nav::CarNav>,
    /// The player chose a HUD of their own (a saved setting, or the menu's row): the car's HUD
    /// keeps "minimal" only then, not when `--play-hud` set it for walking.
    hud_picked: bool,
    pub(crate) hits: Vec<Hit>,
    pub(crate) focus: Option<usize>,
    pub(crate) hover: Option<usize>,
    /// Per focusable item: hover/focus transition progress 0..1.
    pub(crate) hover_t: [f32; HOVER_SLOTS],
    pub(crate) screen_t0: f64,
    pub(crate) now: f64,
    last_now: f64,
    pub(crate) vp: Viewport,
    pub(crate) scroll: f32,
    pub(crate) scroll_max: f32,
    pub(crate) pause_view: Option<(f32, f32, f32)>,
    pub(crate) pause_pane: Rect,
    /// The pause map teleports (set by a host that can move its player, `--play`): a click on
    /// the map that barely moves marks a pin with a "Teleport here" card, a double-click goes
    /// at once (`Event::Teleport`). False: the map as before.
    pub map_teleport: bool,
    pub(crate) map_pin: Option<[f32; 2]>,
    map_clicks: map::MapClicks,
    /// The pinned place the map pin marks (an index in the map's
    /// `MapPois::places`), as a click on it put it.
    map_place: Option<usize>,
    /// Where the last pause map put its pins (px), for the clicks on them.
    map_pin_layout: Vec<pins::Placed>,
    /// The layers of marks the player shows (the pause map's toggles), kept
    /// for the whole run: the map is closed and opened again as it was left.
    map_layers: map::MapLayers,
    /// Why the last teleport did not happen (the host's answer), shown on the pin's card.
    pub(crate) map_note: Option<String>,
    /// The world is built and Start may be pressed.
    pub ready: bool,
    /// Respect `prefers-reduced-motion` (no entry animations).
    pub reduced_motion: bool,
    dirty: bool,
    last_hud: Option<(HudState, HudDisplay)>,
    pub(crate) animating: bool,
    format: Option<wgpu::TextureFormat>,
    pub stats: UiStats,
    /// Formatting buffer reused for numbers and labels.
    pub(crate) fmt: String,
    /// the cues since the host last took them (`take_cues`).
    pub cues: u32,
    /// photo mode's panel: while set, it is drawn in place of the HUD.
    pub photo: Option<photo::PhotoPanel>,
    last_photo: Option<photo::PhotoPanel>,
    /// Live DevLogs drawer state supplied by the host (`--devlogs` / F9 / Settings).
    pub devlogs: DevLogsHud,
    last_devlogs: DevLogsHud,
    /// Interactive BART / Clipper Ticket Kiosk modal overlay state.
    pub(crate) clipper: clipper::ClipperKiosk,
    clipper_manual_tick: bool,
    has_backdrop: bool,
    backdrop_from_scene: bool,
    title_blur_valid: bool,
    title_blur_at: f64,
}

/// Linear display and interface limits, both in units of SDR white.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HdrOutput {
    peak: f32,
    white: f32,
}

impl Ui {
    /// `repo_root` locates the fallback font; `settings_path` is where
    /// settings persist (None: in memory only, as with blocked storage).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, repo_root: Option<&Path>, settings_path: Option<PathBuf>, map: Option<MapInputs<'_>>) -> Ui {
        let settings = settings_path.as_deref().map(Settings::load).unwrap_or_default();
        let hud_picked = !settings.player.is_default_except_hdr();
        // (`--car-hud`) the streets and the road graph, built only with the switch on
        let car = map.as_ref().filter(|_| eo_data::drive_next::on("car-hud")).map(|m| car_nav::CarNav::new(m.city));
        let mut gpu = UiGpu::new(device, queue);
        let map = map.map(|m| {
            let mesh = MapMesh::build_with_pois(m.city, m.tunnels, m.pois);
            let mesh_ms = mesh.build_ms;
            let mut mg = MapGpu::new(device, queue, &mesh, m.land);
            mg.station_icons = m.pois.is_some_and(|p| p.station_icons);
            mg.palette = m.pois.map_or(Default::default(), |p| p.palette);
            // (`--car-hud`) its map is drawn with smooth edges
            mg.car = eo_data::drive_next::on("car-hud");
            let hud = mg.target(device, Style::Hud, HUD_MAP_SIZE, HUD_MAP_SIZE, mg.car);
            let hud_image = gpu.add_image(device, &hud.view_tex);
            MapState {
                gpu: mg,
                streets: StreetIndex::build(m.city),
                geo: eo_data::geo::GeoFrame::of_city(&m.city.meta),
                hud,
                hud_image,
                pause: None,
                pause_image: 0,
                title: None,
                title_image: 0,
                backdrop_centre: m.backdrop_centre,
                pois: m.pois.cloned(),
                mesh_ms,
            }
        });
        // with the toggles, the layers as they start (the transit lines hidden with `hide_lines`); without, every layer
        let start = map.as_ref().and_then(|m| m.pois.as_ref()).filter(|p| p.layer_toggles);
        let map_layers = start.map_or(map::MapLayers::ALL_SHOWN, |p| map::MapLayers::ALL_SHOWN.with(map::MapLayer::Lines, !p.hide_lines));
        Ui {
            hdr: None,
            text: TextSystem::new(repo_root),
            list: DrawList::default(),
            scratch: Scratch::default(),
            gpu,
            map,
            screen: Screen::Title,
            title_view: TitleView::Main,
            pause_tab: PauseTab::Map,
            settings_cat: SettingsCategory::Quality,
            player_tab: PlayerSettingsTab::Graphics,
            live_scene_bg: false,
            scene_preview: false,
            play_defaults: false,
            startup: None,
            settings,
            settings_path,
            loading: Loading::default(),
            hud: HudState::default(),
            tags: vec![],
            last_tags: vec![],
            tag_avoid: vec![],
            last_avoid: vec![],
            hud_chrome: true,
            text_halo: false,
            context_hud: false,
            car_map_header: false,
            hud_mem: HudMemory::default(),
            car,
            hud_picked,
            hits: Vec::with_capacity(64),
            focus: Some(0),
            hover: None,
            hover_t: [0.0; HOVER_SLOTS],
            screen_t0: 0.0,
            now: 0.0,
            last_now: 0.0,
            vp: Viewport { w: 1920.0, h: 1080.0 },
            scroll: 0.0,
            scroll_max: 0.0,
            pause_view: None,
            pause_pane: Rect::new(0.0, 0.0, 0.0, 0.0),
            map_teleport: false,
            map_pin: None,
            map_clicks: map::MapClicks::default(),
            map_place: None,
            map_pin_layout: Vec::new(),
            map_layers,
            map_note: None,
            ready: true,
            reduced_motion: false,
            dirty: true,
            last_hud: None,
            animating: true,
            format: None,
            stats: UiStats::default(),
            fmt: String::with_capacity(64),
            cues: 0, // audio
            photo: None,
            last_photo: None,
            devlogs: DevLogsHud::default(),
            last_devlogs: DevLogsHud::default(),
            clipper: clipper::ClipperKiosk::default(),
            clipper_manual_tick: false,
            has_backdrop: false,
            backdrop_from_scene: false,
            title_blur_valid: false,
            title_blur_at: -1.0,
        }
    }

    /// Milliseconds spent building the map mesh at start-up.
    pub fn map_mesh_ms(&self) -> Option<f64> {
        self.map.as_ref().map(|m| m.mesh_ms)
    }

    /// Fonts the stacks resolved to so far.
    pub fn fonts(&self) -> Vec<(String, text::Resolved)> {
        self.text.resolved()
    }

    /// Switch screens (resets focus and the screen's motion clock).
    /// the interface's cues since the last call (`cue::*` bits).
    pub fn take_cues(&mut self) -> u32 {
        std::mem::take(&mut self.cues)
    }

    pub fn set_screen(&mut self, s: Screen) {
        if self.screen != s {
            // Loading keeps the title's clock: it is the same scene.
            if !(self.screen == Screen::Title && s == Screen::Loading) {
                self.screen_t0 = self.now;
            }
            self.screen = s;
            self.focus = Some(0);
            self.scroll = 0.0;
            self.hover_t = [0.0; HOVER_SLOTS];
            self.has_backdrop = false;
            self.backdrop_from_scene = false;
            self.title_blur_valid = false;
            if s == Screen::Pause {
                self.pause_tab = PauseTab::Map;
                self.pause_view = None;
            }
            self.dirty = true;
        }
    }

    pub fn set_title_view(&mut self, v: TitleView) {
        self.title_view = v;
        self.focus = if v == TitleView::Settings { Some(6) } else { Some(0) };
        self.scroll = 0.0;
        self.title_blur_valid = false;
        if v == TitleView::Main {
            self.has_backdrop = false;
            self.backdrop_from_scene = false;
        }
        self.dirty = true;
    }

    pub fn set_pause_tab(&mut self, t: PauseTab) {
        self.pause_tab = t;
        self.focus = match t {
            PauseTab::Settings | PauseTab::Quit => Some(6),
            _ => None,
        };
        self.scroll = 0.0;
        self.title_blur_valid = false;
        self.dirty = true;
    }

    pub fn set_settings_category(&mut self, cat: SettingsCategory) {
        self.settings_cat = cat;
        self.player_tab = match cat {
            SettingsCategory::AudioInput => PlayerSettingsTab::Audio,
            _ => PlayerSettingsTab::Graphics,
        };
        self.focus = Some(6);
        self.scroll = 0.0;
        self.dirty = true;
    }

    pub fn set_player_settings_tab(&mut self, tab: PlayerSettingsTab) {
        self.player_tab = tab;
        self.focus = Some(6);
        self.scroll = 0.0;
        self.dirty = true;
    }

    /// Set the negotiated peak and UI white before preparing a frame. A zero
    /// peak denotes SDR. A change can invalidate the HUD halo even when the
    /// clock and every other element on screen are still.
    pub fn set_hdr_output(&mut self, headroom: f32, ui_white: f32) {
        let hdr = (headroom.is_finite() && headroom >= 1.0).then(|| HdrOutput {
            peak: headroom,
            white: if ui_white.is_finite() { ui_white.clamp(0.5, 1.0) } else { 1.0 },
        });
        if self.hdr != hdr {
            self.hdr = hdr;
            self.gpu.globals.screen[2] = hdr.map_or(0.0, |h| 1.0 - h.white);
            self.dirty = true;
        }
    }

    /// Tell the UI whether the host rendered a live 3D San Francisco scene directly behind Title/Loading.
    pub fn set_live_scene_bg(&mut self, live: bool) {
        if self.live_scene_bg != live {
            self.live_scene_bg = live;
            self.dirty = true;
        }
    }

    /// Tell the UI whether a sharp 3D San Francisco preview frame is available for Settings' right card.
    pub fn set_scene_preview(&mut self, ready: bool) {
        if self.scene_preview != ready {
            self.scene_preview = ready;
            self.dirty = true;
        }
    }

    /// Record the restart-bound settings the process started with so the
    /// Settings header shows `Restart required` only when a restart setting differs.
    pub fn capture_startup(&mut self) {
        self.startup = Some(StartupSnapshot::from_settings(&self.settings, self.play_defaults));
        self.dirty = true;
    }

    pub fn set_startup_snapshot(&mut self, snap: StartupSnapshot) {
        self.startup = Some(snap);
        self.dirty = true;
    }

    /// The motion clock, seconds (the host passes its frame time).
    /// What the HUD drew so far (`HudReadout`).
    /// (`--car-hud`) The rows of a car's centre screen (`nav::NavIndex::rows`); empty
    /// without a map.
    pub fn car_screen_rows(&self, at: [f32; 2], heading: f32, hour: f32, aspect: f32) -> Vec<[f32; 4]> {
        let mph = self.settings.player.speed_mph;
        self.car.as_ref().map_or_else(Vec::new, |c| c.streets.rows(at, heading, hour, aspect, c.route.as_ref().map(|r| (r, mph))))
    }

    /// (`--car-hud` turned on while the game runs) Build what the car navigates by, once.
    pub fn car_nav_load(&mut self, city: &eo_data::City) {
        if self.car.is_none() {
            self.car = Some(car_nav::CarNav::new(city));
        }
    }

    /// The place marked to drive to, and the way there.
    pub fn car_destination(&self) -> Option<[f32; 2]> {
        self.car.as_ref().and_then(|c| c.dest)
    }

    pub fn set_context_hud(&mut self, enabled: bool) {
        if self.context_hud != enabled {
            self.context_hud = enabled;
            self.dirty = true;
        }
    }

    pub fn hud_readout(&self) -> &HudReadout {
        &self.hud_mem.readout
    }

    pub fn set_time(&mut self, now: f64) {
        self.now = now;
    }

    /// Reset the screen's motion clock to `now - t` (captures pick a moment).
    pub fn set_screen_age(&mut self, t: f64) {
        self.screen_t0 = self.now - t;
        self.dirty = true;
    }

    /// Scroll a scrolled panel (settings) to `px` from its top.
    pub fn set_scroll(&mut self, px: f32) {
        self.scroll = px.max(0.0);
        self.dirty = true;
    }

    /// Centre and scale of the pause map (px per metre); None = the opening view.
    pub fn set_pause_map_view(&mut self, v: Option<(f32, f32, f32)>) {
        self.pause_view = v;
        self.dirty = true;
    }

    /// Open the interactive BART / Clipper Ticket Kiosk mini-game overlay
    /// (requests blurred 3D scene backdrop via [`Ui::needs_backdrop_blur`]).
    pub fn open_clipper_kiosk(&mut self, current_balance_cents: u32, has_card: bool, station_name: &str) {
        self.clipper.open(current_balance_cents, has_card, station_name);
        self.last_now = self.now;
        self.cues |= cue::OPEN;
        self.dirty = true;
        self.animating = true;
    }

    /// Close the Clipper Ticket Kiosk overlay immediately.
    pub fn close_clipper_kiosk(&mut self) {
        if self.clipper.is_open() {
            self.clipper.close();
            self.dirty = true;
        }
    }

    /// True while the Clipper Ticket Kiosk overlay is open (including its brief
    /// post-purchase confirmation state).
    pub fn is_clipper_kiosk_open(&self) -> bool {
        self.clipper.is_open()
    }

    /// Advance the interactive Clipper Ticket Kiosk tap-and-hold NFC progress
    /// ring and dispense feedback smoothly by `dt` seconds.
    ///
    /// Emits `Some(Event::ClipperPurchased { added_cents, new_card })` once
    /// when the hold reaches 100%, and `Some(Event::ClipperClosed)` when the
    /// `0.95 s` confirmation finishes and auto-closes.
    pub fn tick_clipper_kiosk(&mut self, dt: f32) -> Option<Event> {
        self.clipper_manual_tick = true;
        if !self.clipper.is_open() {
            return None;
        }
        let (ev, cues) = self.clipper.tick(dt);
        self.cues |= cues;
        self.dirty = true;
        ev
    }

    /// Read-only access to the Clipper Ticket Kiosk state.
    pub fn clipper_kiosk(&self) -> &clipper::ClipperKiosk {
        &self.clipper
    }

    /// Mutable access to the Clipper Ticket Kiosk state (e.g. capture previews).
    pub fn clipper_kiosk_mut(&mut self) -> &mut clipper::ClipperKiosk {
        self.dirty = true;
        &mut self.clipper
    }

    pub fn save_settings(&self) {
        if let Some(p) = &self.settings_path {
            if let Err(e) = self.settings.save(p) {
                eprintln!("settings: could not write {}: {e}", p.display());
            }
        }
    }

    /// Handle input, rebuild the draw list if anything on screen changed,
    /// upload it, and render any map image whose view changed. Map renders
    /// are recorded into `enc` (submit it before or with the UI pass).
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, width: u32, height: u32, input: &Input) -> Option<Event> {
        self.stats.frames += 1;
        let vp = Viewport { w: width as f32, h: height as f32 };
        if vp != self.vp {
            self.vp = vp;
            self.title_blur_valid = false;
            self.dirty = true;
        }
        let dt = (self.now - self.last_now).clamp(0.0, 0.1) as f32;
        self.last_now = self.now;
        let event = if self.clipper.is_open() {
            let (in_ev, in_cues) = self.clipper.handle_input(input, self.vp);
            self.cues |= in_cues;
            let ev = if in_ev.is_some() {
                in_ev
            } else if !self.clipper_manual_tick && dt > 0.0 {
                let (tick_ev, tick_cues) = self.clipper.tick(dt);
                self.cues |= tick_cues;
                tick_ev
            } else {
                None
            };
            if *input != Input::default() || ev.is_some() || self.clipper.is_open() {
                self.dirty = true;
            }
            ev
        } else {
            let ev = if *input != Input::default() { self.handle_input(input) } else { None };
            if *input != Input::default() {
                self.dirty = true;
            }
            ev
        };
        // Hover/focus transitions.
        let mut moving = false;
        for i in 0..self.hover_t.len() {
            let target = if Some(i) == self.hover || Some(i) == self.focus { 1.0 } else { 0.0 };
            let cur = self.hover_t[i];
            if cur != target {
                let step = dt / (theme::title::HOVER_MS / 1000.0);
                self.hover_t[i] = if target > cur { (cur + step).min(1.0) } else { (cur - step).max(0.0) };
                moving = true;
            }
        }
        // A live change also updates the cached HUD of a stationary car.
        let header = self.hud.drive.is_some() && matches!(self.hud.mode, HudMode::Drive { .. })
            && eo_data::drive_next::on("car-map-header");
        self.dirty |= header != self.car_map_header;
        self.car_map_header = header;
        // a driven car's maps and compass turn with the car
        if let Some(d) = self.hud.drive {
            self.hud.heading = d.heading;
        }
        if let Some(car) = self.car.as_mut().filter(|_| self.screen == Screen::Hud) {
            let previous = (car.dest, car.route.is_some());
            car.tick(self.hud.player, self.hud.heading, self.now);
            self.dirty |= previous != (car.dest, car.route.is_some());
        }
        let display = (self.screen == Screen::Hud).then(|| {
            let player = &self.settings.player;
            HudDisplay {
                chrome: self.hud_chrome,
                hidden: player.hud_visibility == "off",
                minimal: player.hud_visibility == "minimal",
                prompts: player.show_prompts,
                minimap: player.show_minimap,
                compass: player.show_compass,
                mph: player.speed_mph,
            }
        });
        if let Some(options) = display {
            self.dirty |= self.last_hud.as_ref().is_none_or(|(hud, old)| *old != options || *hud != self.hud)
                || self.tags != self.last_tags || self.tag_avoid != self.last_avoid;
        }
        if self.photo != self.last_photo {
            self.last_photo = self.photo.clone();
            self.dirty = true;
        }
        if self.devlogs != self.last_devlogs {
            self.last_devlogs = self.devlogs.clone();
            self.dirty = true;
        }
        self.update_maps(device, queue, enc);
        let rebuild = self.dirty || self.animating || moving;
        if rebuild {
            self.build();
            self.gpu.upload(device, queue, &self.list, &mut self.text);
            self.stats.rebuilds += 1;
            self.stats.uploads += 1;
            self.dirty = false;
            if let Some(options) = display && !self.clipper.is_open() {
                self.last_hud = Some((self.hud.clone(), options));
                self.last_tags.clone_from(&self.tags);
                self.last_avoid.clone_from(&self.tag_avoid);
            }
        }
        if !self.needs_backdrop_blur() {
            self.has_backdrop = false;
            self.backdrop_from_scene = false;
            self.title_blur_valid = false;
        } else if !self.clipper.is_open()
            && ((self.screen == Screen::Pause && self.pause_tab == PauseTab::Map)
                || (self.screen == Screen::Title && self.title_view != TitleView::Main && !self.backdrop_from_scene))
        {
            // Self-blur the full-bleed map (Pause Map floating chrome, or Title Settings fallback) at 4 Hz.
            let refresh = !self.title_blur_valid || (self.now - self.title_blur_at).abs() >= 0.25;
            if refresh {
                if let Some(split) = self.gpu.backdrop_split {
                    self.gpu.globals.screen[0] = self.vp.w;
                    self.gpu.globals.screen[1] = self.vp.h;
                    self.gpu.globals.screen[3] = 1.0;
                    self.gpu.write_globals(queue);
                    let ok = self.gpu.blur_self_background(device, queue, enc, width, height, split);
                    self.has_backdrop = ok;
                    self.title_blur_valid = ok;
                    self.title_blur_at = self.now;
                } else {
                    self.has_backdrop = false;
                    self.title_blur_valid = false;
                }
            } else {
                self.has_backdrop = true;
            }
        } else {
            self.title_blur_valid = false;
        }
        self.write_globals(queue);
        self.stats.shaped_runs = self.text.shaped_runs;
        self.stats.rasterised_glyphs = self.text.rasterised_glyphs;
        self.stats.vertices = self.list.verts.len();
        self.stats.draw_calls = self.gpu.cmds.len();
        event
    }

    /// True when the current screen displays frosted-glass panels that benefit
    /// from the 1/4-res Dual-Kawase backdrop blur (`false` on Title Main, and on the HUD but
    /// while a glass instrument is on screen).
    pub fn needs_backdrop_blur(&self) -> bool {
        self.instrument_glass()
            || self.clipper.is_open()
            || self.screen == Screen::Pause
            || (self.screen == Screen::Hud && self.photo.is_some())
            || (self.screen == Screen::Title && self.title_view != TitleView::Main)
    }

    /// (`--car-hud`) The HUD shows glass instruments: only the picture under them is blurred.
    fn instrument_glass(&self) -> bool {
        self.screen == Screen::Hud && self.photo.is_none() && !self.clipper.is_open() && !self.list.panes.is_empty()
    }

    /// Clear any cached external backdrop blur state (graceful fallback to deeper glass tint).
    pub fn clear_backdrop(&mut self) {
        self.has_backdrop = false;
        self.backdrop_from_scene = false;
        self.title_blur_valid = false;
        self.scene_preview = false;
        self.live_scene_bg = false;
        self.gpu.has_preview = false;
        self.gpu.globals.screen[3] = 0.0;
    }

    /// Capture and Dual-Kawase blur an external 3D scene framebuffer (`src`) for
    /// Pause, Settings and Photo Mode frosted glass, while saving a crisp 1/2-res
    /// unblurred `preview_image` for the Settings inspection card.
    pub fn update_backdrop_from_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        src_view: Option<&wgpu::TextureView>,
    ) {
        self.update_backdrop_timed(device, queue, enc, src, src_view, None);
    }

    /// Returns whether the instrument glass pass wrote the optional pair of GPU timestamps.
    pub fn update_backdrop_timed(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture, src_view: Option<&wgpu::TextureView>, timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) -> bool {
        if !self.needs_backdrop_blur() || (!self.clipper.is_open() && self.screen == Screen::Pause && self.pause_tab == PauseTab::Map) {
            return false;
        }
        let glass = self.instrument_glass();
        let ok = if glass {
            self.gpu.blur_panes(device, queue, enc, src, &self.gpu.panes.clone(), timestamps)
        } else {
            self.gpu.blur_from_texture(device, queue, enc, src, src_view)
        };
        self.has_backdrop = ok;
        self.backdrop_from_scene = ok && !glass;
        if ok && !glass {
            self.scene_preview = true;
        }
        self.gpu.globals.screen[3] = if ok { 1.0 } else { 0.0 };
        self.gpu.write_globals(queue);
        glass && ok && timestamps.is_some()
    }

    /// Record the UI pass over `view` (the 3D frame already in it).
    pub fn draw(&mut self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, format: wgpu::TextureFormat, timestamps: Option<(&wgpu::QuerySet, u32)>) {
        if self.format != Some(format) {
            self.format = Some(format);
        }
        self.gpu.encode(device, enc, view, format, None, timestamps);
    }

    /// Build the pipeline for `format` now rather than on the first frame.
    pub fn warm(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        self.gpu.warm(device, format);
    }

    fn write_globals(&mut self, queue: &wgpu::Queue) {
        let g = &mut self.gpu.globals;
        g.screen[0] = self.vp.w;
        g.screen[1] = self.vp.h;
        g.screen[3] = if self.has_backdrop { 1.0 } else { 0.0 };
        if let Some(m) = &self.map {
            let h = &self.hud;
            let (s, c) = h.heading.sin_cos();
            let pitch = theme::hud::CAM_PITCH_DEG.to_radians();
            let (plate_h, zoom) = screens::hud_map_view(self.vp, h);
            g.radar0 = [h.player[0], h.player[1], s, -c];
            g.radar1 = [theme::hud::FOCAL_RATIO * plate_h, theme::hud::CAM_HEIGHT_M * zoom, theme::hud::CAM_BACK_M * zoom, 1.0];
            if let Some(v) = m.hud.current {
                let span = v.w as f32 / v.s;
                g.radar2 = [pitch.sin(), pitch.cos(), v.cx - span * 0.5, v.cz - span * 0.5];
                g.radar3 = [1.0 / span, 1.0 / span, 0.0, 0.0];
            }
        }
        self.gpu.write_globals(queue);
    }

    // A pin can be valid even if the road graph cannot find a path to it.
    // Keep the pause map independent of this gameplay-only visibility rule.
    fn minimap_enabled(&self) -> bool {
        if self.screen == Screen::Hud && !self.hud_chrome { return false; }
        if self.context_hud && matches!(self.hud.mode, HudMode::Drive { .. }) {
            return self.settings.player.hud_visibility != "off";
        }
        self.settings.player.show_minimap && (!self.context_hud || self.car_destination().is_some())
    }

    fn update_maps(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.screen == Screen::Hud && (!self.hud_chrome || self.context_hud) && !self.minimap_enabled() {
            return;
        }
        let layers = self.map_layers;
        let Some(m) = self.map.as_mut() else { return };
        let mut rendered = 0;
        match self.screen {
            Screen::Hud => {
                // (`--car-hud`) its own cartography; drawn again when the switch changes
                let car = eo_data::drive_next::on("car-hud");
                if m.gpu.car != car {
                    m.gpu.car = car;
                    m.hud.current = None;
                }
                let p = self.hud.player;
                let far = if self.hud.drive.is_some() { HUD_MAP_RECENTRE_DRIVE_M } else { HUD_MAP_RECENTRE_M };
                let need = match m.hud.current {
                    Some(v) => (v.cx - p[0]).abs() > far || (v.cz - p[1]).abs() > far || v.layers != layers,
                    None => true,
                };
                if need {
                    let v = MapView { cx: p[0].round(), cz: p[1].round(), s: if car { HUD_MAP_CAR_S } else { HUD_MAP_S }, w: HUD_MAP_SIZE, h: HUD_MAP_SIZE, layers };
                    if m.gpu.render(queue, enc, &mut m.hud, v) {
                        rendered += 1;
                    }
                    self.dirty = true;
                }
            }
            Screen::Title | Screen::Loading => {
                if m.title.is_none() {
                    let t = m.gpu.target(device, Style::Title, theme::map::BACKDROP_W, theme::map::BACKDROP_H, false);
                    if m.title_image == 0 {
                        m.title_image = self.gpu.add_image(device, &t.view_tex);
                    } else {
                        self.gpu.set_image(device, m.title_image, &t.view_tex);
                    }
                    m.title = Some(t);
                }
                let t = m.title.as_mut().unwrap();
                let c = m.backdrop_centre;
                let v = MapView { cx: c[0], cz: c[1], s: theme::map::BACKDROP_W as f32 / theme::map::BACKDROP_METRES_WIDE, w: theme::map::BACKDROP_W, h: theme::map::BACKDROP_H, layers: map::MapLayers::default() };
                if m.gpu.render(queue, enc, t, v) {
                    rendered += 1;
                }
            }
            Screen::Pause => {
                let pane = self.pause_pane;
                if pane.w >= 1.0 && pane.h >= 1.0 && self.pause_tab == PauseTab::Map {
                    let (w, h) = (pane.w.round() as u32, pane.h.round() as u32);
                    let fits = m.pause.as_ref().is_some_and(|t| t.texture.width() == w && t.texture.height() == h);
                    if !fits {
                        let t = m.gpu.target(device, Style::Pause, w, h, true);
                        if m.pause_image == 0 {
                            m.pause_image = self.gpu.add_image(device, &t.view_tex);
                        } else {
                            self.gpu.set_image(device, m.pause_image, &t.view_tex);
                        }
                        m.pause = Some(t);
                    }
                    let (cx, cz, s) = self.pause_view.unwrap_or_else(|| screens::pause_default_view(self.hud.player, self.vp, Some(m.geo)));
                    let v = MapView { cx, cz, s, w, h, layers };
                    if m.gpu.render(queue, enc, m.pause.as_mut().unwrap(), v) {
                        rendered += 1;
                        self.dirty = true;
                    }
                }
            }
        }
        self.stats.map_renders += rendered;
    }

    /// Drop the pause map's textures (call when the pause menu closes).
    pub fn release_pause_map(&mut self) {
        if let Some(m) = self.map.as_mut() {
            m.pause = None;
        }
        // a pin is for this visit to the map
        self.map_pin = None;
        self.map_place = None;
        self.map_note = None;
        self.map_clicks = map::MapClicks::default();
    }

    /// The pause map's pin (city metres), as a click put it (`map_teleport`).
    pub fn map_pin(&self) -> Option<[f32; 2]> {
        self.map_pin
    }

    /// Put the pause map's pin (a capture, or the host), or take it away.
    pub fn set_map_pin(&mut self, pin: Option<[f32; 2]>) {
        self.map_pin = pin;
        self.map_place = None;
        self.map_note = None;
        self.dirty = true;
    }

    /// Set the places the map's marks pin on the pause map (`map::MapPois::places`:
    /// a badge by kind and a name, a click marks the place), once the host has
    /// built its world: they are drawn over the map, not in its images, so they
    /// need no new mesh. Empty (`--no-map-places`, `--no-map-pois`): the map
    /// as before. Without a map, nothing.
    pub fn set_map_places(&mut self, places: Vec<pins::PlaceMark>) {
        if let Some(m) = self.map.as_mut() {
            m.pois.get_or_insert_with(Default::default).places = places;
        }
        self.map_place = None;
        self.map_pin_layout.clear();
        self.dirty = true;
    }

    /// The layers of marks the map shows (the pause map's toggles; all on until the player turns one off).
    pub fn map_layers(&self) -> map::MapLayers {
        self.map_layers
    }

    /// Show the map's layers `layers` (a toggle, a capture or the host): a
    /// marked place a hidden layer holds is unmarked with its pin.
    pub fn set_map_layers(&mut self, layers: map::MapLayers) {
        self.map_layers = layers;
        if self.map_place().is_some_and(|pl| !layers.shown(map::MapLayer::of(pl.kind))) {
            self.map_pin = None;
            self.map_place = None;
            self.map_note = None;
        }
        self.map_pin_layout.clear();
        self.dirty = true;
    }

    /// The places the pause map pins (`map::MapPois::places`).
    pub fn map_places(&self) -> &[pins::PlaceMark] {
        self.map.as_ref().and_then(|m| m.pois.as_ref()).map_or(&[][..], |p| p.places.as_slice())
    }

    /// The pinned place the map pin marks, as a click on it (or `select_map_place`) put it.
    pub fn map_place(&self) -> Option<&pins::PlaceMark> {
        self.map_place.and_then(|i| self.map_places().get(i))
    }

    /// Mark the pinned place `index` as a click on it does (a capture, or the host):
    /// the map pin at its teleport spot, its card naming it.
    pub fn select_map_place(&mut self, index: usize) {
        let Some(go) = self.map_places().get(index).map(|p| p.go) else { return };
        self.set_map_pin(Some(go));
        self.map_place = Some(index);
    }

    /// The host's answer to a teleport it could not make, shown on the pin's card.
    pub fn set_map_note(&mut self, note: Option<String>) {
        self.map_note = note;
        self.dirty = true;
    }

    /// The pause map's click-to-mark (`map_teleport`): a press on the map that
    /// barely moves before its release marks a pin there; a second close by
    /// soon after asks for the teleport. Dragging pans as before.
    fn map_pin_input(&mut self, input: &Input) -> Option<Event> {
        if !(self.map_teleport || self.car.is_some()) || self.screen != Screen::Pause || self.pause_tab != PauseTab::Map {
            self.map_clicks = map::MapClicks::default();
            return None;
        }
        if input.click
            && let Some(m) = input.mouse
            && self.hits.iter().rev().find(|h| h.rect.contains(m)).is_some_and(|h| h.action == Action::MapPane)
        {
            self.map_clicks.press(m);
        }
        self.map_clicks.moved(input.drag);
        if !input.release {
            return None;
        }
        let (px, click) = self.map_clicks.release(self.now)?;
        // On a cluster of pins: zoom in on it, two steps, centred there (`MapPois::clusters`).
        if let Some(cl) = pins::hit_placed(&self.map_pin_layout, px).filter(|p| p.count > 1) {
            let (_, _, s) = self.pause_view_or_default();
            let [x, z] = screens::pause_world_at(self.pause_view_or_default(), self.vp, cl.icon);
            self.pause_view = Some((x, z, (s * theme::pause::ZOOM_STEP * theme::pause::ZOOM_STEP).min(theme::pause::MAX_SCALE)));
            self.dirty = true;
            return None;
        }
        // On a pinned place: its teleport spot, its card naming it (`pins::hit`).
        let place = pins::hit(&self.map_pin_layout, px).filter(|&i| i < self.map_places().len());
        let [x, z] = match place {
            Some(i) => self.map_places()[i].go,
            None => screens::pause_world_at(self.pause_view_or_default(), self.vp, px),
        };
        self.set_map_pin(Some([x, z]));
        self.map_place = place;
        // (`--car-hud`) the click marks the place to drive to; a click on it again takes it away
        let near = 22.0 / self.pause_view_or_default().2.max(1e-4);
        if let Some(car) = self.car.as_mut()
            && click != map::MapClick::Go
        {
            let again = car.dest.is_some_and(|d| (d[0] - x).hypot(d[1] - z) < near);
            car.mark((!again).then_some([x, z]));
            if car.dest.is_some() {
                car.tick(self.hud.player, self.hud.heading, self.now);
            }
        }
        (click == map::MapClick::Go && self.map_teleport).then_some(Event::Teleport { x, z })
    }

    fn build(&mut self) {
        let minimap = self.minimap_enabled();
        self.list.clear();
        self.hits.clear();
        let mut p = Painter::new(&mut self.list, &mut self.text, &mut self.scratch);
        let mut ctx = screens::Ctx {
            vp: self.vp,
            t: (self.now - self.screen_t0) as f32,
            now: self.now,
            screen: self.screen,
            title_view: self.title_view,
            pause_tab: self.pause_tab,
            player_tab: self.player_tab,
            live_scene_bg: self.live_scene_bg,
            scene_preview: self.scene_preview,
            preview_image: self.gpu.preview_image,
            play_defaults: self.play_defaults,
            // Linear highlights behind labels can exceed the color of the glyphs.
            text_halo: self.text_halo || self.hdr.is_some(),
            context_hud: self.context_hud,
            car_map_header: self.car_map_header,
            minimap,
            hdr: self.hdr,
            startup: self.startup.as_ref(),
            settings: &self.settings,
            loading: &self.loading,
            hud: &self.hud,
            mem: &mut self.hud_mem,
            hits: &mut self.hits,
            focus: self.focus,
            hover: self.hover,
            hover_t: &self.hover_t,
            scroll: self.scroll,
            scroll_max: 0.0,
            ready: self.ready,
            reduced_motion: self.reduced_motion,
            map: self.map.as_ref().map(|m| screens::MapRefs {
                hud_image: m.hud_image,
                pause_image: m.pause_image,
                title_image: m.title_image,
                streets: &m.streets,
                geo: m.geo,
                pause_view: m.pause.as_ref().and_then(|t| t.current),
                bounds: m.gpu.bounds,
                pois: m.pois.as_ref(),
            }),
            pause_view: self.pause_view,
            map_teleport: self.map_teleport,
            map_pin: self.map_pin.filter(|_| self.map_teleport),
            hud_picked: self.hud_picked,
            destination: self.car.as_ref().and_then(|c| c.dest),
            route: self.car.as_ref().and_then(|c| c.route.as_ref()),
            map_places: self.map.as_ref().and_then(|m| m.pois.as_ref()).map_or(&[][..], |p| p.places.as_slice()),
            map_place: self.map_place.filter(|_| self.map_teleport && self.map_pin.is_some()),
            map_pin_layout: &mut self.map_pin_layout,
            map_layers: self.map_layers,
            map_note: self.map_note.as_deref(),
            animating: false,
            pause_pane: Rect::new(0.0, 0.0, 0.0, 0.0),
            fmt: &mut self.fmt,
            tags: &self.tags,
            avoid: &self.tag_avoid,
            chrome: self.hud_chrome,
            devlogs: &self.devlogs,
        };
        if self.clipper.is_open() {
            self.clipper.draw(&mut p, self.vp, self.reduced_motion);
            ctx.animating = !self.reduced_motion || self.clipper.is_holding() || self.clipper.hold_progress() > 0.0;
            if self.devlogs.visible {
                screens::devlogs_overlay(&mut p, &mut ctx);
            }
        } else {
            match (&self.photo, self.screen) {
                // photo mode hides the HUD.
                (Some(panel), Screen::Hud) => {
                    photo::draw(&mut p, self.vp, panel);
                    ctx.animating = false;
                }
                _ => {
                    screens::build(&mut p, &mut ctx);
                    if self.devlogs.visible {
                        screens::devlogs_overlay(&mut p, &mut ctx);
                    }
                }
            }
        }
        self.animating = ctx.animating;
        self.pause_pane = ctx.pause_pane;
        self.scroll_max = ctx.scroll_max;
        if self.scroll > self.scroll_max {
            self.scroll = self.scroll_max;
        }
    }

    fn focusables(&self) -> usize {
        self.hits.iter().filter(|h| h.focusable).count()
    }

    fn focused_action(&self) -> Option<(Action, Rect)> {
        let f = self.focus?;
        self.hits.iter().filter(|h| h.focusable).nth(f).map(|h| (h.action, h.rect))
    }

    fn handle_input(&mut self, input: &Input) -> Option<Event> {
        if self.screen == Screen::Hud || self.screen == Screen::Loading {
            return None;
        }
        // Hover follows the pointer onto focusable items.
        if let Some(m) = input.mouse {
            let mut k = 0;
            let mut over = None;
            for h in &self.hits {
                if h.focusable {
                    if h.rect.contains(m) {
                        over = Some(k);
                    }
                    k += 1;
                }
            }
            if over.is_some() && over != self.hover {
                self.cues |= cue::HOVER; // audio
            }
            self.hover = over;
        }
        let n = self.focusables();
        let k = input.keys;
        if k & (key::DOWN | key::TAB) != 0 && n > 0 {
            if let Some((Action::Slider(_) | Action::Volume | Action::Mix(_), _)) = self.focused_action() {
                if k & key::TAB == 0 {
                    // Ranges own their arrows in the title; down still moves.
                }
            }
            self.focus = Some(self.focus.map(|f| (f + 1) % n).unwrap_or(0));
            self.cues |= cue::MOVE; // audio
        }
        if k & (key::UP | key::SHIFT_TAB) != 0 && n > 0 {
            self.focus = Some(self.focus.map(|f| (f + n - 1) % n).unwrap_or(n - 1));
            self.cues |= cue::MOVE; // audio
        }
        if k & key::RESET != 0
            && ((self.screen == Screen::Title && self.title_view == TitleView::Settings)
                || (self.screen == Screen::Pause && self.pause_tab == PauseTab::Settings))
        {
            self.cues |= cue::CONFIRM;
            self.settings.reset_defaults();
            self.save_settings();
            return Some(Event::SettingsChanged);
        }
        if k & (key::LEFT | key::RIGHT) != 0 {
            let dir = if k & key::RIGHT != 0 { 1.0 } else { -1.0 };
            let idir = if k & key::RIGHT != 0 { 1 } else { -1 };
            match self.focused_action() {
                Some((Action::Slider(key), _)) => {
                    self.cues |= cue::TOGGLE;
                    self.settings.input.step(key, dir);
                    if key == "lookX" {
                        self.settings.input.look_y = self.settings.input.look_x;
                    }
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::Volume, _)) => {
                    self.cues |= cue::TOGGLE;
                    self.settings.audio_volume = ((self.settings.audio_volume + dir * settings::AUDIO_VOLUME_STEP).clamp(0.0, 1.0) * 100.0).round() / 100.0;
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::Mix(key), _)) => {
                    self.cues |= cue::TOGGLE;
                    let slot = match key {
                        "sfx" => &mut self.settings.audio_mix.sfx,
                        "music" => &mut self.settings.audio_mix.music,
                        _ => &mut self.settings.audio_mix.dialogue,
                    };
                    *slot = ((*slot + dir * settings::AUDIO_VOLUME_STEP).clamp(0.0, 1.0) * 100.0).round() / 100.0;
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::ResScale, _)) => {
                    self.cues |= cue::TOGGLE;
                    let s = ((self.settings.performance.resolution_scale + dir * 0.05).clamp(0.5, 2.0) * 100.0).round() / 100.0;
                    self.settings.performance.resolution_scale = s;
                    if self.settings.features.preset.is_some() {
                        self.settings.features.preset = Some("custom".into());
                    }
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::PlayerCycle(key, _), _)) => {
                    self.cues |= cue::TOGGLE;
                    self.step_player_cycle(key, idir);
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::PlayerToggle(key), _)) => {
                    self.cues |= cue::TOGGLE;
                    self.toggle_player_setting(key);
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::PlayerSlider(key), _)) => {
                    self.cues |= cue::TOGGLE;
                    self.step_player_slider(key, dir);
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
                Some((Action::PlayerTab(_), _)) => {
                    self.cues |= cue::OPEN;
                    let all = PlayerSettingsTab::ALL;
                    let i = all.iter().position(|c| *c == self.player_tab).unwrap_or(0);
                    let next = (i as i32 + idir).rem_euclid(all.len() as i32) as usize;
                    self.set_player_settings_tab(all[next]);
                    return None;
                }
                _ => {
                    if n > 0 && matches!(self.screen, Screen::Title) && self.title_view == TitleView::Main {
                        self.focus = Some(self.focus.map(|f| (f + if dir > 0.0 { 1 } else { n - 1 }) % n).unwrap_or(0));
                    }
                }
            }
        }
        if k & key::ESCAPE != 0 {
            self.cues |= cue::BACK; // audio
            match self.screen {
                Screen::Title if self.title_view != TitleView::Main => self.set_title_view(TitleView::Main),
                Screen::Pause if self.pause_tab == PauseTab::Settings || self.pause_tab == PauseTab::Quit => self.set_pause_tab(PauseTab::Map),
                Screen::Pause => return Some(Event::Resume),
                _ => {}
            }
            return None;
        }
        if input.wheel != 0.0 {
            if self.screen == Screen::Pause && self.pause_tab == PauseTab::Map && input.mouse.is_some_and(|m| self.pause_pane.contains(m)) {
                self.zoom_pause(if input.wheel > 0.0 { theme::pause::ZOOM_STEP } else { 1.0 / theme::pause::ZOOM_STEP });
            } else {
                self.scroll = (self.scroll - input.wheel * 48.0).clamp(0.0, self.scroll_max);
            }
        }
        if input.held && (input.drag[0] != 0.0 || input.drag[1] != 0.0) && self.screen == Screen::Pause && self.pause_tab == PauseTab::Map {
            let (cx, cz, s) = self.pause_view_or_default();
            self.pause_view = Some((cx - input.drag[0] / s, cz - input.drag[1] / s, s));
        }
        if let Some(teleport) = self.map_pin_input(input) {
            self.cues |= cue::CONFIRM;
            return Some(teleport);
        }
        let mut act: Option<(Action, Rect)> = None;
        if k & key::ENTER != 0 {
            act = self.focused_action();
        }
        if input.click {
            if let Some(m) = input.mouse {
                act = self.hits.iter().rev().find(|h| h.rect.contains(m)).map(|h| (h.action, h.rect));
            }
        }
        let (action, rect) = act?;
        // the activation's sound.
        self.cues |= match action {
            Action::Start | Action::Observe if self.ready => cue::START,
            Action::Start | Action::Observe | Action::MapPane | Action::MapLegend => 0,
            Action::Back => cue::BACK,
            Action::TitleSettings | Action::TitleExit | Action::Quit | Action::Tab(_) | Action::PlayerTab(_) | Action::PauseSettingsTab(_) => cue::OPEN,
            Action::InvertY
            | Action::Slider(_)
            | Action::ResScale
            | Action::PlayerCycle(_, _)
            | Action::PlayerToggle(_)
            | Action::PlayerSlider(_)
            | Action::Volume
            | Action::Mix(_)
            | Action::MapLayer(_) => cue::TOGGLE,
            _ => cue::CONFIRM,
        };
        self.activate(action, rect, input.mouse)
    }

    fn pause_default_view(&self) -> (f32, f32, f32) {
        screens::pause_default_view(self.hud.player, self.vp, self.map.as_ref().map(|m| m.geo))
    }

    fn pause_view_or_default(&self) -> (f32, f32, f32) {
        self.pause_view.unwrap_or_else(|| self.pause_default_view())
    }

    fn zoom_pause(&mut self, k: f32) {
        let (cx, cz, s) = self.pause_view_or_default();
        let min = self.pause_fit_scale();
        self.pause_view = Some((cx, cz, (s * k).clamp(min, theme::pause::MAX_SCALE)));
    }

    fn pause_fit_scale(&self) -> f32 {
        let b = self.map.as_ref().map(|m| m.gpu.bounds).unwrap_or([0.0, 0.0, 1.0, 1.0]);
        let pane = self.pause_pane;
        ((pane.w - 48.0).max(1.0) / (b[2] - b[0]).max(1.0)).min((pane.h - 48.0).max(1.0) / (b[3] - b[1]).max(1.0))
    }

    fn activate(&mut self, a: Action, rect: Rect, mouse: Option<[f32; 2]>) -> Option<Event> {
        self.dirty = true;
        match a {
            Action::Start if self.ready => {
                self.set_screen(Screen::Loading);
                return Some(Event::StartGame { observe: false });
            }
            Action::Observe if self.ready => {
                self.set_screen(Screen::Loading);
                return Some(Event::StartGame { observe: true });
            }
            Action::Start | Action::Observe => {}
            Action::TitleSettings => self.set_title_view(TitleView::Settings),
            Action::TitleExit => self.set_title_view(TitleView::Exit),
            Action::Back => match self.screen {
                Screen::Pause => self.set_pause_tab(PauseTab::Map),
                _ => self.set_title_view(TitleView::Main),
            },
            Action::Close => return Some(Event::Exit),
            Action::InvertY => {
                self.settings.input.invert_y = !self.settings.input.invert_y;
                self.save_settings();
                return Some(Event::SettingsChanged);
            }
            Action::Slider(key) => {
                if let Some(m) = mouse {
                    let r = settings::InputSettings::range(key);
                    let f = ((m[0] - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) as f64;
                    let v = r.min + f * (r.max - r.min);
                    let v = ((v - r.min) / r.step).round() * r.step + r.min;
                    let v = (v * 1e6).round() / 1e6;
                    match key {
                        "lookX" => self.settings.input.look_x = v,
                        "lookY" => self.settings.input.look_y = v,
                        _ => self.settings.input.aim_multiplier = v,
                    }
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
            }
            Action::Volume => {
                if let Some(m) = mouse {
                    let f = ((m[0] - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) as f64;
                    self.settings.audio_volume = ((f / settings::AUDIO_VOLUME_STEP).round() * settings::AUDIO_VOLUME_STEP * 100.0).round() / 100.0;
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
            }
            Action::Mix(key) => {
                if let Some(m) = mouse {
                    let f = ((m[0] - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) as f64;
                    let v = ((f / settings::AUDIO_VOLUME_STEP).round() * settings::AUDIO_VOLUME_STEP * 100.0).round() / 100.0;
                    match key {
                        "sfx" => self.settings.audio_mix.sfx = v,
                        "music" => self.settings.audio_mix.music = v,
                        _ => self.settings.audio_mix.dialogue = v,
                    }
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
            }
            Action::ResScale => {
                if let Some(m) = mouse {
                    let f = ((m[0] - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) as f64;
                    let v = 0.5 + f * 1.5;
                    let snapped = ((v / 0.05).round() * 0.05).clamp(0.5, 2.0);
                    self.settings.performance.resolution_scale = (snapped * 100.0).round() / 100.0;
                    if self.settings.features.preset.is_some() {
                        self.settings.features.preset = Some("custom".into());
                    }
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
            }
            Action::PlayerTab(tab) => self.set_player_settings_tab(tab),
            Action::PauseSettingsTab(tab) => {
                self.player_tab = tab;
                self.set_pause_tab(PauseTab::Settings);
            }
            Action::PlayerCycle(key, dir) => {
                let d = if dir == 0 {
                    if let Some(m) = mouse {
                        if m[0] < rect.x + rect.w * 0.5 { -1 } else { 1 }
                    } else {
                        1
                    }
                } else {
                    dir
                };
                self.step_player_cycle(key, d);
                self.save_settings();
                return Some(Event::SettingsChanged);
            }
            Action::PlayerToggle(key) => {
                self.toggle_player_setting(key);
                self.save_settings();
                return Some(Event::SettingsChanged);
            }
            Action::PlayerSlider(key) => {
                if let Some(m) = mouse {
                    let f = ((m[0] - rect.x) / rect.w.max(1.0)).clamp(0.0, 1.0) as f64;
                    self.set_player_slider_frac(key, f);
                    self.save_settings();
                    return Some(Event::SettingsChanged);
                }
            }
            Action::ResetDefaults => {
                self.settings.reset_defaults();
                self.save_settings();
                return Some(Event::SettingsChanged);
            }
            Action::Resume => return Some(Event::Resume),
            Action::Quit => self.set_pause_tab(PauseTab::Quit),
            Action::QuitConfirm => return Some(Event::QuitToTitle),
            Action::Tab(t) => self.set_pause_tab(t),
            Action::MapIn => self.zoom_pause(theme::pause::ZOOM_STEP),
            Action::MapOut => self.zoom_pause(1.0 / theme::pause::ZOOM_STEP),
            Action::MapPlayer => self.pause_view = Some((self.hud.player[0], self.hud.player[1], theme::pause::LOCATE_SCALE)),
            Action::MapFit => {
                let b = self.map.as_ref().map(|m| m.gpu.bounds).unwrap_or([0.0, 0.0, 1.0, 1.0]);
                self.pause_view = Some(((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5, self.pause_fit_scale()));
            }
            Action::MapPane => {}
            Action::MapLayer(l) => self.set_map_layers(self.map_layers.toggled(l)),
            Action::MapLegend => {}
            Action::MapTeleport => {
                if let Some([x, z]) = self.map_pin {
                    return Some(Event::Teleport { x, z });
                }
            }
        }
        None
    }

    fn step_player_cycle(&mut self, key: &str, dir: i32) {
        let cycle_str = |slot: &mut String, list: &[&str]| {
            let i = list.iter().position(|v| *v == slot.as_str()).unwrap_or(0) as i32;
            *slot = list[(i + dir).rem_euclid(list.len() as i32) as usize].to_string();
        };
        match key {
            "preset" => self.settings.step_graphics_preset(dir),
            "displayMode" => cycle_str(&mut self.settings.player.display_mode, settings::DISPLAY_MODES),
            "hdrMode" => cycle_str(&mut self.settings.player.hdr_mode, settings::HDR_MODES),
            "resolution" => self.settings.step_resolution(dir),
            "shadows" => self.settings.step_shadow_quality(dir, self.play_defaults),
            "lighting" => self.settings.step_lighting_quality(dir, self.play_defaults),
            "world" => self.settings.step_world_detail(dir, self.play_defaults),
            "foliage" => self.settings.step_foliage_detail(dir, self.play_defaults),
            "fpsCap" => cycle_str(&mut self.settings.player.fps_cap, settings::FPS_CAPS),
            "antialiasing" => {
                let metalfx_sup = self.startup.as_ref().is_none_or(|st| st.metalfx_supported);
                let list = if metalfx_sup {
                    settings::ANTIALIAS_LEVELS
                } else {
                    settings::ANTIALIAS_LEVELS_NO_METALFX
                };
                let cur = self.settings.effective_antialiasing_for(self.play_defaults, metalfx_sup);
                let i = list.iter().position(|v| *v == cur).unwrap_or(0) as i32;
                let next = (i + dir).rem_euclid(list.len() as i32) as usize;
                self.settings.performance.antialiasing = list[next].to_string();
                self.settings.features.preset = Some("custom".into());
            }
            "dynamicRes" => {
                cycle_str(&mut self.settings.performance.dynamic_res, settings::DYNAMIC_RES_LEVELS);
                if self.settings.features.preset.is_some() {
                    self.settings.features.preset = Some("custom".into());
                }
            }
            "hudVisibility" => {
                self.hud_picked = true;
                cycle_str(&mut self.settings.player.hud_visibility, settings::HUD_VISIBILITY_MODES)
            }
            "perfReadout" => {
                cycle_str(&mut self.settings.player.perf_readout, settings::PERF_READOUT_MODES);
                self.settings.performance.show_fps = self.settings.player.perf_readout != "off";
            }
            "interactionKey" => self.settings.player.interact_with_f = !self.settings.player.interact_with_f,
            "sprintToggle" => self.settings.player.sprint_toggle = !self.settings.player.sprint_toggle,
            "speedMph" => self.settings.player.speed_mph = !self.settings.player.speed_mph,
            _ => {}
        }
        if self.play_defaults && key == "preset" {
            self.settings.keep_play_map();
        }
    }

    fn toggle_player_setting(&mut self, key: &str) {
        // (and the lighting switches' rows, light_switches.rs: a feature toggle each)
        if matches!(key, "dof" | "motionBlur") || light_switches::index_of_key(key).is_some() {
            let tier = self.settings.performance.lighting.clone();
            self.settings.features.toggle(key, &tier, self.play_defaults);
            return;
        }
        let pl = &mut self.settings.player;
        match key {
            "vsync" => pl.vsync = !pl.vsync,
            "muteUnfocused" => pl.mute_unfocused = !pl.mute_unfocused,
            "spatialAudio" => pl.spatial_audio = !pl.spatial_audio,
            "sprintToggle" => pl.sprint_toggle = !pl.sprint_toggle,
            "showMinimap" => pl.show_minimap = !pl.show_minimap,
            "showCompass" => pl.show_compass = !pl.show_compass,
            "speedMph" => pl.speed_mph = !pl.speed_mph,
            "showPrompts" => pl.show_prompts = !pl.show_prompts,
            "devlogs" => pl.devlogs = !pl.devlogs,
            _ => {}
        }
    }

    fn step_player_slider(&mut self, key: &str, dir: f64) {
        match key {
            "hdrPeak" => self.settings.player.set_hdr_peak_step(self.settings.player.hdr_peak_step() + dir),
            "hdrPaperWhite" => self.settings.player.set_hdr_paper_white(self.settings.player.hdr_paper_white + dir * 0.05),
            "hdrUiBrightness" => self.settings.player.set_hdr_ui_brightness(self.settings.player.hdr_ui_brightness + dir * 0.05),
            "trafficDensity" => self.settings.set_traffic_density(self.settings.player.traffic_density + dir * 0.05),
            "fov" => self.settings.player.fov_deg = (self.settings.player.fov_deg + dir * 1.0).clamp(60.0, 105.0).round(),
            "brightness" => self.settings.player.brightness = ((self.settings.player.brightness + dir * 0.05).clamp(0.5, 1.5) * 20.0).round() / 20.0,
            "ambience" => self.settings.player.ambience_vol = ((self.settings.player.ambience_vol + dir * 0.05).clamp(0.0, 1.0) * 20.0).round() / 20.0,
            "vehicles" => self.settings.player.vehicles_vol = ((self.settings.player.vehicles_vol + dir * 0.05).clamp(0.0, 1.0) * 20.0).round() / 20.0,
            "driveSens" => self.settings.player.drive_sensitivity = ((self.settings.player.drive_sensitivity + dir * 0.05).clamp(0.2, 3.0) * 20.0).round() / 20.0,
            "headMotion" => self.settings.player.head_motion_pct = ((self.settings.player.head_motion_pct + dir * 5.0).clamp(0.0, 100.0) / 5.0).round() * 5.0,
            "seatFov" => self.settings.player.seat_fov_deg = (self.settings.player.seat_fov_deg + dir).clamp(45.0, 85.0).round(),
            _ => {}
        }
    }

    fn set_player_slider_frac(&mut self, key: &str, frac: f64) {
        let f = frac.clamp(0.0, 1.0);
        match key {
            "hdrPeak" => self.settings.player.set_hdr_peak_step(f * settings::HDR_PEAK_STEPS),
            "hdrPaperWhite" => self.settings.player.set_hdr_paper_white(0.50 + f),
            "hdrUiBrightness" => self.settings.player.set_hdr_ui_brightness(0.50 + f * 0.50),
            "trafficDensity" => self.settings.set_traffic_density(0.20 + f * 0.80),
            "fov" => self.settings.player.fov_deg = (60.0 + f * 45.0).round(),
            "brightness" => self.settings.player.brightness = (((0.5 + f * 1.0) * 20.0).round() / 20.0).clamp(0.5, 1.5),
            "ambience" => self.settings.player.ambience_vol = ((f * 20.0).round() / 20.0).clamp(0.0, 1.0),
            "vehicles" => self.settings.player.vehicles_vol = ((f * 20.0).round() / 20.0).clamp(0.0, 1.0),
            "driveSens" => self.settings.player.drive_sensitivity = (((0.2 + f * 2.8) * 20.0).round() / 20.0).clamp(0.2, 3.0),
            "headMotion" => self.settings.player.head_motion_pct = (f * 20.0).round() * 5.0,
            "seatFov" => self.settings.player.seat_fov_deg = (45.0 + f * 40.0).round(),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        loop {
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(v) => return v,
                std::task::Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    pub(crate) fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on_ready(inst.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    #[test]
    fn instrument_blur_writes_a_gpu_interval() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = block_on_ready(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping instrument timestamps, no GPU adapter");
            return;
        };
        let features = wgpu::Features::TIMESTAMP_QUERY;
        if !adapter.features().contains(features) {
            eprintln!("skipping instrument timestamps, unsupported adapter");
            return;
        }
        let (device, queue) = block_on_ready(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features, ..Default::default()
        })).unwrap();
        let mut gpu = draw::UiGpu::new(&device, &queue);
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: 640, height: 360, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb, usage: wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None, ty: wgpu::QueryType::Timestamp, count: 4,
        });
        let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 16, usage, mapped_at_creation: false,
        });
        let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let result = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut enc = device.create_command_encoder(&Default::default());
        let timer = Some((&queries, 2));
        assert!(!gpu.blur_panes(&device, &queue, &mut enc, &source, &[], timer));
        assert!(gpu.blur_panes(&device, &queue, &mut enc, &source, &[[5., 24., 260., 245.]], timer));
        enc.resolve_query_set(&queries, 2..4, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &result, 0, 16);
        queue.submit([enc.finish()]);
        result.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = result.slice(..).get_mapped_range().unwrap();
        let start = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let end = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        assert!(end >= start && end != 0, "instrument GPU timestamps {start} and {end}");
        eprintln!("instrument GPU timestamps {start} and {end}");
    }

    #[test]
    fn hdr_display_controls_accept_keyboard_and_pointer_input() {
        let Some((device, queue)) = test_device() else {
            eprintln!("skipping HDR display controls test, no GPU adapter");
            return;
        };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_title_view(TitleView::Settings);
        ui.set_player_settings_tab(PlayerSettingsTab::Display);
        ui.build();
        let keyboard = |ui: &mut Ui, action, keys| {
            let row = ui.hits.iter().filter(|h| h.focusable).position(|h| h.action == action).unwrap();
            ui.focus = Some(row);
            assert_eq!(ui.handle_input(&Input { keys, ..Default::default() }), Some(Event::SettingsChanged));
        };
        for mode in ["on", "off", "auto"] {
            keyboard(&mut ui, Action::PlayerCycle("hdrMode", 0), key::RIGHT);
            assert_eq!(ui.settings.player.hdr_mode, mode);
        }
        keyboard(&mut ui, Action::PlayerSlider("hdrPeak"), key::RIGHT);
        assert_eq!(ui.settings.player.hdr_peak, 1.0);
        keyboard(&mut ui, Action::PlayerSlider("hdrPeak"), key::LEFT);
        assert_eq!(ui.settings.player.hdr_peak, 0.0);
        ui.set_screen(Screen::Pause);
        ui.set_pause_tab(PauseTab::Settings);
        ui.set_hdr_output(4.0, 1.0);
        ui.build();
        for (key, fraction) in [("hdrPeak", 0.99), ("hdrPaperWhite", 0.75), ("hdrUiBrightness", 0.50)] {
            let r = ui.hits.iter().find(|h| h.action == Action::PlayerSlider(key)).unwrap().rect;
            assert!(r.w > 0.0 && r.h > 0.0, "visible control for {key}");
            let mouse = Some([r.x + r.w * fraction, r.y + r.h * 0.5]);
            assert_eq!(ui.handle_input(&Input { mouse, click: true, ..Default::default() }), Some(Event::SettingsChanged));
        }
        assert_eq!(ui.settings.player.hdr_peak, 16.0);
        assert_eq!(ui.settings.player.hdr_paper_white, 1.25);
        assert_eq!(ui.settings.player.hdr_ui_brightness, 0.75);
    }

    /// The pause map's place pins (`pins`): a click on one marks that place (its card names
    /// it), a second teleports to its spot; with none (`--no-map-places`) the same click marks
    /// the map under it, as before.
    #[test]
    fn a_click_on_a_place_pin_marks_the_place_and_a_second_goes_there() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs { city: &city, land: None, tunnels: false, pois: None, backdrop_centre: [0.0, 0.0] }));
        let prep = |ui: &mut Ui, input: &Input| -> Option<Event> {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1920, 1080, input)
        };
        let (cx, cz, s) = (2000.0, -1700.0, theme::pause::LOCATE_SCALE);
        let open = |ui: &mut Ui| {
            ui.set_time(10.0);
            ui.map_teleport = true;
            ui.set_screen(Screen::Pause);
            ui.set_pause_tab(PauseTab::Map);
            ui.set_pause_map_view(Some((cx, cz, s)));
        };
        // A landmark 200 m east of the view's centre, its teleport at the street 6 m off.
        let place = pins::PlaceMark::new(pins::PlaceKind::Landmark, "Ferry Building", [cx + 200.0, cz]).going_to([cx + 206.0, cz]);
        let at = [960.0 + 200.0 * s, 540.0];
        let click = |ui: &mut Ui, px: [f32; 2]| -> Option<Event> {
            assert_eq!(prep(ui, &Input { mouse: Some(px), click: true, held: true, ..Default::default() }), None);
            prep(ui, &Input { mouse: Some(px), release: true, ..Default::default() })
        };

        // The kill switch: no pins, and a click there marks the map under it, as before.
        open(&mut ui);
        prep(&mut ui, &Input::default());
        assert_eq!(click(&mut ui, at), None);
        let plain = ui.map_pin().expect("a pin on the map");
        assert!((plain[0] - (cx + 200.0)).abs() < 0.01 && (plain[1] - cz).abs() < 0.01, "{plain:?}");
        assert!(ui.map_place().is_none());
        ui.release_pause_map();

        // With the place pinned (the map's marks hold only it): the same click (4 px off its badge) marks it.
        ui.set_map_places(vec![place.clone()]);
        open(&mut ui);
        prep(&mut ui, &Input::default());
        ui.set_time(20.0);
        assert_eq!(click(&mut ui, [at[0] + 4.0, at[1] - 3.0]), None, "the first click marks");
        assert_eq!(ui.map_place(), Some(&place));
        assert_eq!(ui.map_pin(), Some(place.go), "the teleport aims at the place's street");
        // A second click on it at once goes there.
        assert_eq!(click(&mut ui, at), Some(Event::Teleport { x: place.go[0], z: place.go[1] }));
        // Off the pins, a click marks the map as before.
        ui.set_time(30.0);
        assert_eq!(click(&mut ui, [at[0] - 400.0, at[1] + 200.0]), None);
        assert!(ui.map_place().is_none());
        // Without the map teleport the pins show but a click marks nothing.
        ui.release_pause_map();
        ui.map_teleport = false;
        prep(&mut ui, &Input::default());
        assert_eq!(click(&mut ui, at), None);
        assert_eq!((ui.map_pin(), ui.map_place()), (None, None));
    }

    /// The pause map's layer toggles (`MapPois::layer_toggles`): the transit
    /// lines start hidden and the rest shown; a click on one hides its layer (a
    /// place it holds is unpinned, and unmarked if marked) or shows it, and
    /// redraws the map; and the choice outlasts closing the map. Without them
    /// (`--no-map-layers`) there is no toggle to click and every layer shows.
    #[test]
    fn a_layer_toggle_hides_its_marks_and_the_choice_is_kept() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let (cx, cz, s) = (2000.0, -1700.0, theme::pause::LOCATE_SCALE);
        let place = pins::PlaceMark::new(pins::PlaceKind::Landmark, "Ferry Building", [cx + 200.0, cz]).going_to([cx + 206.0, cz]);
        let pois = map::MapPois {
            rails: vec![map::RailWay { railway: "tram".into(), line: map::RailLine::Streetcar, points: vec![[cx - 300.0, cz + 60.0], [cx + 300.0, cz + 60.0]] }],
            garages: vec![map::GarageMark { at: [cx - 150.0, cz - 80.0], kind: "multi-storey".into(), name: None, capacity: None }],
            places: vec![place.clone()],
            layer_toggles: true,
            station_icons: true,
            hide_lines: true,
            ..Default::default()
        };
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs { city: &city, land: None, tunnels: false, pois: Some(&pois), backdrop_centre: [0.0, 0.0] }));
        let prep = |ui: &mut Ui, input: &Input| -> Option<Event> {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1920, 1080, input)
        };
        let open = |ui: &mut Ui| {
            ui.set_time(10.0);
            ui.map_teleport = true;
            ui.set_screen(Screen::Pause);
            ui.set_pause_tab(PauseTab::Map);
            ui.set_pause_map_view(Some((cx, cz, s)));
        };
        let click = |ui: &mut Ui, px: [f32; 2]| -> Option<Event> {
            assert_eq!(prep(ui, &Input { mouse: Some(px), click: true, held: true, ..Default::default() }), None);
            prep(ui, &Input { mouse: Some(px), release: true, ..Default::default() })
        };
        let toggle = |ui: &Ui, l: map::MapLayer| -> [f32; 2] {
            let h = ui.hits.iter().find(|h| h.action == Action::MapLayer(l)).unwrap_or_else(|| panic!("a {l:?} toggle"));
            [h.rect.x + h.rect.w * 0.5, h.rect.y + h.rect.h * 0.5]
        };
        let renders = |ui: &Ui| ui.map.as_ref().and_then(|m| m.pause.as_ref()).map_or(0, |t| t.renders);
        open(&mut ui);
        prep(&mut ui, &Input::default());
        prep(&mut ui, &Input::default());
        assert_eq!(ui.map_layers(), map::MapLayers::default(), "the lines start hidden, the rest shown");
        assert_eq!(pois.layers(), vec![map::MapLayer::Landmarks, map::MapLayer::Lines, map::MapLayer::Parking]);
        for l in pois.layers() {
            toggle(&ui, l);
        }
        assert!(!ui.hits.iter().any(|h| h.action == Action::MapLayer(map::MapLayer::Fuel)), "no fuel place: no Fuel toggle");
        assert_eq!(ui.map_pin_layout.len(), 1, "the place is pinned");
        // Mark the place, then hide the Landmarks: it is unpinned and unmarked.
        let at = [960.0 + 200.0 * s, 540.0];
        assert_eq!(click(&mut ui, at), None);
        assert_eq!(ui.map_place(), Some(&place));
        ui.set_time(20.0);
        let before = renders(&ui);
        let t = toggle(&ui, map::MapLayer::Landmarks);
        assert_eq!(click(&mut ui, t), None);
        assert!(!ui.map_layers().landmarks && !ui.map_layers().lines && ui.map_layers().parking);
        assert_eq!((ui.map_place(), ui.map_pin()), (None, None), "a hidden place is unmarked");
        prep(&mut ui, &Input::default());
        assert!(ui.map_pin_layout.is_empty(), "a hidden place is not pinned");
        // Showing the transit lines redraws the map's image (its lines come).
        ui.set_time(30.0);
        let t = toggle(&ui, map::MapLayer::Lines);
        assert_eq!(click(&mut ui, t), None);
        prep(&mut ui, &Input::default());
        assert!(renders(&ui) > before, "the map is redrawn with the lines");
        assert!(ui.map_layers().lines);
        // Closing the map keeps the choice; the toggle shows the layer again.
        ui.release_pause_map();
        open(&mut ui);
        prep(&mut ui, &Input::default());
        assert_eq!(ui.map_layers(), map::MapLayers::default().with(map::MapLayer::Landmarks, false).with(map::MapLayer::Lines, true));
        ui.set_time(40.0);
        let t = toggle(&ui, map::MapLayer::Landmarks);
        assert_eq!(click(&mut ui, t), None);
        prep(&mut ui, &Input::default());
        assert!(ui.map_layers().landmarks);
        assert_eq!(ui.map_pin_layout.len(), 1, "the place is pinned again");
        // A click on the panel between its toggles (its eyebrow) marks nothing under it.
        let panel = ui.hits.iter().find(|h| h.action == Action::MapLegend).expect("the panel takes its clicks").rect;
        ui.set_time(50.0);
        assert_eq!(click(&mut ui, [panel.x + panel.w * 0.5, panel.y + 6.0]), None);
        assert_eq!((ui.map_pin(), ui.map_layers()), (None, map::MapLayers::default().with(map::MapLayer::Lines, true)));
        // Without the toggles there is no panel and every mark shows.
        let plain = map::MapPois { layer_toggles: false, ..pois };
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs { city: &city, land: None, tunnels: false, pois: Some(&plain), backdrop_centre: [0.0, 0.0] }));
        open(&mut ui);
        prep(&mut ui, &Input::default());
        assert!(!ui.hits.iter().any(|h| matches!(h.action, Action::MapLayer(_))), "no toggle");
        assert_eq!(ui.map_layers(), map::MapLayers::ALL_SHOWN, "every layer shown");
    }

    /// Decluttered (`MapPois::declutter`), two places 12 m apart are one
    /// badge with their count; a click on it marks nothing and zooms in two
    /// steps on it, where the two part.
    #[test]
    fn a_click_on_a_cluster_zooms_in_on_it() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let (cx, cz, s) = (2000.0, -1700.0, theme::pause::LOCATE_SCALE);
        let pois = map::MapPois { declutter: true, ..Default::default() };
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs { city: &city, land: None, tunnels: false, pois: Some(&pois), backdrop_centre: [0.0, 0.0] }));
        let prep = |ui: &mut Ui, input: &Input| -> Option<Event> {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1920, 1080, input)
        };
        let a = pins::PlaceMark::new(pins::PlaceKind::Landmark, "A", [cx + 200.0, cz]);
        let b = pins::PlaceMark::new(pins::PlaceKind::Landmark, "B", [cx + 212.0, cz]); // 11 px apart, 29 px two steps in
        ui.set_map_places(vec![a, b]);
        ui.set_time(10.0);
        ui.map_teleport = true;
        ui.set_screen(Screen::Pause);
        ui.set_pause_tab(PauseTab::Map);
        ui.set_pause_map_view(Some((cx, cz, s)));
        prep(&mut ui, &Input::default());
        assert_eq!(ui.map_pin_layout.len(), 1, "one badge");
        assert_eq!(ui.map_pin_layout[0].count, 2, "with its count");
        let at = ui.map_pin_layout[0].icon;
        ui.set_time(20.0);
        assert_eq!(prep(&mut ui, &Input { mouse: Some(at), click: true, held: true, ..Default::default() }), None);
        assert_eq!(prep(&mut ui, &Input { mouse: Some(at), release: true, ..Default::default() }), None);
        assert_eq!((ui.map_pin(), ui.map_place()), (None, None), "nothing marked");
        let (vx, vz, vs) = ui.pause_view.expect("a view");
        assert!((vs - s * theme::pause::ZOOM_STEP * theme::pause::ZOOM_STEP).abs() < 1e-4, "two steps in: {vs}");
        assert!((vx - (cx + 200.0)).abs() < 1.0 && (vz - cz).abs() < 1.0, "centred on the cluster: {vx} {vz}");
        ui.set_time(30.0);
        prep(&mut ui, &Input::default());
        assert_eq!(ui.map_pin_layout.iter().map(|p| p.count).collect::<Vec<_>>(), vec![1, 1], "zoomed in, they part");
    }

    #[test]
    fn a_still_player_can_hide_and_restore_the_hud_and_its_prompts() {
        let Some((device, queue)) = test_device() else { return };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_screen(Screen::Hud);
        ui.set_context_hud(true);
        ui.settings.player.show_minimap = false;
        ui.set_time(30.0);
        let draw = |ui: &mut Ui| {
            ui.set_time(ui.now + 0.1);
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1280, 720, &Input::default());
            queue.submit([enc.finish()]);
            ui.stats.vertices
        };
        // Let the initial focus animation finish before changing only a preference.
        for _ in 0..5 { draw(&mut ui); }
        for key in ["", "F"] {
            ui.hud.prompt = Some((key.into(), "Waiting".into()));
            for chrome in [true, false] {
                ui.hud_chrome = chrome;
                let visible = draw(&mut ui);
                assert!(visible > 0);
                assert_eq!(draw(&mut ui), visible);
                ui.settings.player.show_prompts = false;
                assert_eq!(draw(&mut ui), 0, "hidden prompt {key:?}, chrome {chrome}");
                ui.settings.player.show_prompts = true;
                assert_eq!(draw(&mut ui), visible);
                ui.settings.player.hud_visibility = "off".into();
                assert_eq!(draw(&mut ui), 0, "hidden HUD {key:?}, chrome {chrome}");
                ui.settings.player.hud_visibility = "full".into();
                assert_eq!(draw(&mut ui), visible);
            }
        }
        ui.hud.prompt = None;
        ui.hud_chrome = true;
        ui.set_context_hud(false);
        assert!(draw(&mut ui) > 0);
        ui.settings.player.hud_visibility = "off".into();
        assert_eq!(draw(&mut ui), 0, "an idle compass must disappear too");
    }

    #[test]
    fn context_minimap_follows_the_destination_across_travel_and_pause() {
        let Some((device, queue)) = test_device() else { return };
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs {
            city: &city, land: None, tunnels: false, pois: None, backdrop_centre: [0.0, 0.0],
        }));
        ui.car_nav_load(&city);
        ui.set_context_hud(true);
        ui.set_screen(Screen::Hud);
        let frame = |ui: &mut Ui, input: Input| {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1280, 720, &input);
            queue.submit([enc.finish()]);
        };
        let pause = |ui: &mut Ui, mark: bool| {
            ui.set_screen(Screen::Pause);
            ui.set_pause_tab(PauseTab::Map);
            ui.set_pause_map_view(Some((0.0, 0.0, 1.0)));
            // First lay out the map pane, then render the target at its measured size.
            frame(ui, Input::default());
            frame(ui, Input::default());
            assert!(ui.map.as_ref().unwrap().pause.is_some());
            if mark {
                let mouse = Some([840.0, 360.0]);
                frame(ui, Input { mouse, click: true, held: true, ..Default::default() });
                frame(ui, Input { mouse, release: true, ..Default::default() });
            }
            ui.set_screen(Screen::Hud);
            ui.release_pause_map();
            frame(ui, Input::default());
        };
        ui.hud.player = [0.0, 0.0];
        frame(&mut ui, Input::default());
        assert_eq!(ui.stats.map_renders, 0);
        assert_eq!(ui.stats.vertices, 0);
        pause(&mut ui, false);
        assert_eq!(ui.hud_readout().frames_with_radar, 0);
        pause(&mut ui, true);
        assert_eq!(ui.hud_readout().frames_with_radar, 1);
        assert!(ui.hud_readout().street_district.is_empty());
        ui.set_time(30.0);
        ui.hud.mode = HudMode::Drive { speed_kph: 0.0, first_person: false };
        ui.hud.drive = Some(DriveHud::default());
        frame(&mut ui, Input::default());
        assert_eq!(ui.hud_readout().frames_with_radar, 2);
        pause(&mut ui, true);
        assert!(ui.car_destination().is_none());
        assert_eq!(ui.hud_readout().frames_with_radar, 3);
        ui.hud_picked = true;
        ui.settings.player.hud_visibility = "minimal".into();
        ui.settings.player.show_minimap = false;
        ui.hud.mode = HudMode::Drive { speed_kph: 0.0, first_person: true };
        ui.hud.drive = Some(DriveHud { dials: true, ..Default::default() });
        ui.set_time(45.0);
        frame(&mut ui, Input::default());
        assert_eq!(ui.hud_readout().frames_with_radar, 4);
        assert!(ui.stats.vertices > 0);
        ui.hud.mode = HudMode::Drive { speed_kph: 65.0, first_person: true };
        frame(&mut ui, Input::default());
        assert_eq!(ui.hud_readout().frames_with_radar, 5);
        ui.settings.player.hud_visibility = "off".into();
        frame(&mut ui, Input::default());
        assert_eq!(ui.stats.vertices, 0);
        ui.settings.player.hud_visibility = "full".into();
        ui.settings.player.show_minimap = true;
        ui.hud.mode = HudMode::OnFoot;
        ui.hud.drive = None;
        ui.set_time(60.0);
        frame(&mut ui, Input::default());
        assert_eq!(ui.stats.vertices, 0);
        pause(&mut ui, true);
        ui.hud.player = ui.car_destination().unwrap();
        frame(&mut ui, Input::default());
        assert!(ui.car_destination().is_none());
        assert_eq!(ui.stats.vertices, 0);
        assert_eq!(ui.hud_readout().frames_with_radar, 6);
        ui.hud.prompt = Some(("F".into(), "Enter car".into()));
        frame(&mut ui, Input::default());
        assert!(ui.stats.vertices > 0);
        assert_eq!(ui.hud_readout().frames_with_radar, 6);
    }

    #[test]
    fn interaction_key_defaults_to_f_and_survives_a_settings_round_trip() {
        let mut pl: settings::PlayerSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(pl.interaction_key(), "F");
        pl.interact_with_f = false;
        let loaded: settings::PlayerSettings = serde_json::from_str(&serde_json::to_string(&pl).unwrap()).unwrap();
        assert_eq!(loaded.interaction_key(), "E");
    }

    #[test]
    fn interaction_discovery_and_focus_follow_the_prompt_setting() {
        let Some((device, queue)) = test_device() else { return };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_context_hud(true);
        ui.set_screen(Screen::Hud);
        let frame = |ui: &mut Ui| {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1280, 720, &Input::default());
            queue.submit([enc.finish()]);
            ui.stats.vertices
        };
        ui.hud_chrome = false;
        ui.set_context_hud(false);
        let idle = frame(&mut ui);
        assert_eq!(idle, 0);
        assert!(!ui.minimap_enabled());
        ui.hud.interaction.dots.push([0.25, 0.4]);
        let discovery = frame(&mut ui);
        assert!(discovery > idle);
        ui.hud.interaction.dots.clear();
        ui.hud.interaction.anchor = Some([0.5, 0.45]);
        ui.hud.prompt = Some(("F".into(), "Enter".into()));
        let tap = frame(&mut ui);
        assert!(tap > discovery);
        // A hold adds a track immediately. Filling it must never move the key
        // or its label, even while the stroke rounds a corner or closes.
        let glyphs = |ui: &Ui| ui.list.verts.iter().filter(|v| v.mode == draw::MODE_GLYPH)
            .map(|v| v.pos).collect::<Vec<_>>();
        ui.hud.interaction.hold = Some(0.0);
        let track = frame(&mut ui);
        assert!(track > tap);
        let fixed = glyphs(&ui);
        assert!(!fixed.is_empty());
        for progress in [0.1, 0.25, 0.55, 0.875, 1.0] {
            ui.hud.interaction.hold = Some(progress);
            assert!(frame(&mut ui) > track);
            assert_eq!(glyphs(&ui), fixed);
        }
        ui.settings.player.show_prompts = false;
        ui.hud.interaction.dots.push([0.25, 0.4]);
        assert_eq!(frame(&mut ui), idle);
    }

    #[test]
    fn driving_header_keeps_the_map_fixed_and_only_gives_directions_for_a_route() {
        let Some((device, queue)) = test_device() else { return };
        let city = eo_data::City::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
        let mut ui = Ui::new(&device, &queue, None, None, Some(MapInputs {
            city: &city, land: None, tunnels: false, pois: None, backdrop_centre: [0.0, 0.0],
        }));
        ui.car_nav_load(&city);
        ui.set_screen(Screen::Hud);
        ui.set_context_hud(true);
        ui.car_map_header = true;
        ui.vp = Viewport { w: 1280.0, h: 720.0 };
        ui.hud.mode = HudMode::Drive { speed_kph: 60.0, first_person: false };
        ui.hud.drive = Some(DriveHud::default());
        ui.hud.player = geo.plan_xz(37.7649292, -122.41877702).map(|v| v as f32);
        let dest = geo.plan_xz(37.79905377, -122.41648364).map(|v| v as f32);
        let frame = |ui: &mut Ui, turn: bool| {
            ui.set_time(ui.now + 0.1);
            ui.build();
            let radar: Vec<_> = ui.list.verts.iter().filter(|v| v.mode == draw::MODE_RADAR).map(|v| v.pos).collect();
            let y = radar.iter().map(|v| v[1]).reduce(f32::min).unwrap();
            let text = |lo: f32, hi: f32| ui.list.verts.iter().any(|v| v.mode == draw::MODE_GLYPH
                && (lo..hi).contains(&v.pos[0]) && v.pos[1] < y && v.pos[1] > y - 60.0);
            assert!(text(30.0, 125.0), "current street above the map");
            assert_eq!(text(180.0, 260.0), turn, "distance to the next turn");
            radar
        };
        for _ in 0..6 {
            ui.set_time(ui.now + 0.1);
            ui.build();
        }
        let idle = frame(&mut ui, false);
        ui.car.as_mut().unwrap().mark(Some(dest));
        assert_eq!(frame(&mut ui, false), idle, "pin without a route");
        ui.car.as_mut().unwrap().tick(ui.hud.player, ui.hud.heading, ui.now);
        assert!(ui.car.as_ref().unwrap().route.is_some(), "expected a connected driving route");
        assert_eq!(frame(&mut ui, true), idle);
        ui.hud.health = 0.5;
        ui.hud.armour = 0.6;
        ui.hud.prompt = Some(("F".into(), "Exit".into()));
        assert_eq!(frame(&mut ui, true), idle);
        ui.car.as_mut().unwrap().mark(None);
        assert_eq!(frame(&mut ui, false), idle);
    }

    #[test]
    fn driving_camera_switches_keep_navigation_and_clear_the_speedometer_immediately() {
        let Some((device, queue)) = test_device() else { return };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_context_hud(true);
        ui.set_screen(Screen::Hud);
        ui.hud_picked = true;
        let mut now = 0.0;
        let mut frame = |ui: &mut Ui, first_person| {
            ui.hud.mode = HudMode::Drive { speed_kph: 67.6, first_person };
            now += 0.1;
            ui.set_time(now);
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1280, 720, &Input::default());
            ui.list.verts.iter().any(|v| v.pos[0] > 850.0 && v.pos[1] > 360.0)
        };
        // Both the car HUD and its fallback must follow the camera without a speed change.
        for drive in [Some(DriveHud { gear: 3, rpm: 2400.0, ..Default::default() }), None] {
            ui.hud.drive = drive;
            for visibility in ["full", "minimal"] {
                ui.settings.player.hud_visibility = visibility.into();
                for _ in 0..6 {
                    frame(&mut ui, false);
                }
                let before = ui.hud_readout().frames_with_radar;
                assert!(frame(&mut ui, true));
                assert!(!frame(&mut ui, false));
                assert!(frame(&mut ui, true));
                assert_eq!(ui.hud_readout().frames_with_radar, before + 3);
            }
        }
    }

    #[test]
    fn context_hud_keeps_time_and_compass_off_walk_and_drive_frames() {
        let Some((device, queue)) = test_device() else { return };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_screen(Screen::Hud);
        ui.settings.player.show_compass = true;
        let frame = |ui: &mut Ui| {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1280, 720, &Input::default());
        };
        frame(&mut ui);
        assert!(ui.hud_readout().compass && !ui.hud_readout().clock.is_empty());
        ui.set_context_hud(true);
        frame(&mut ui);
        assert!(!ui.hud_readout().compass && ui.hud_readout().clock.is_empty());
        ui.hud.mode = HudMode::Drive { speed_kph: 40.0, first_person: false };
        ui.hud.drive = Some(DriveHud::default());
        frame(&mut ui);
        assert!(!ui.hud_readout().compass && ui.hud_readout().clock.is_empty());
        assert!(!ui.needs_backdrop_blur());
        ui.set_context_hud(false);
        ui.hud.mode = HudMode::OnFoot;
        ui.hud.drive = None;
        frame(&mut ui);
        assert!(ui.hud_readout().compass && !ui.hud_readout().clock.is_empty());
    }

    #[test]
    fn hud_state_default_has_no_clipper_badge() {
        let hud = HudState::default();
        assert_eq!(hud.clipper_badge, None, "exterior SF HUD must be unchanged by default");
    }

    #[test]
    fn ui_clipper_kiosk_full_lifecycle_blur_purchase_and_dismiss() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        ui.set_screen(Screen::Hud);
        assert!(!ui.is_clipper_kiosk_open());
        assert!(!ui.needs_backdrop_blur(), "regular HUD must never request backdrop blur");

        // Open kiosk with no card -> requests blurred backdrop and defaults to BuyNewCard + $20.00.
        ui.set_time(10.0);
        ui.open_clipper_kiosk(0, false, "Embarcadero Station");
        assert!(ui.is_clipper_kiosk_open());
        assert!(ui.needs_backdrop_blur(), "Clipper kiosk modal must request blurred backdrop");
        assert_eq!(ui.clipper_kiosk().selected_option().value_cents, 2000);
        assert_eq!(ui.clipper_kiosk().mode(), clipper::KioskMode::BuyNewCard);

        let prep = |ui: &mut Ui, input: &Input| -> Option<Event> {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1920, 1080, input)
        };

        // Pick option [4] ($40.00) via digit key, then click option [1] ($5.00).
        assert_eq!(prep(&mut ui, &Input { keys: key::DIGIT_4, ..Default::default() }), None);
        assert_eq!(ui.clipper_kiosk().selected_option().value_cents, 4000);

        let lay = clipper::KioskLayout::compute(Viewport { w: 1920.0, h: 1080.0 });
        let opt0 = lay.option_rects[0];
        let click0 = Input { mouse: Some([opt0.x + 20.0, opt0.y + 20.0]), click: true, ..Default::default() };
        assert_eq!(prep(&mut ui, &click0), None);
        assert_eq!(ui.clipper_kiosk().selected_option().value_cents, 500);

        // Early release on blue NFC target via mouse click/hold + tick_clipper_kiosk decays cleanly without purchasing.
        let nfc_press = Input { mouse: Some(lay.nfc_center), click: true, held: true, ..Default::default() };
        assert_eq!(prep(&mut ui, &nfc_press), None);
        assert_eq!(ui.tick_clipper_kiosk(0.40), None);
        assert!(ui.clipper_kiosk().hold_progress() > 0.40);
        assert_eq!(prep(&mut ui, &Input { mouse: Some(lay.nfc_center), release: true, ..Default::default() }), None);
        assert_eq!(ui.tick_clipper_kiosk(0.80), None);
        assert_eq!(ui.clipper_kiosk().hold_progress(), 0.0);
        assert!(ui.is_clipper_kiosk_open());

        // Hold Space/Enter (`HOLD_CONFIRM`) for 0.85 s -> emits ClipperPurchased once, confirms, then auto-closes after 0.95 s.
        assert_eq!(prep(&mut ui, &Input { keys: key::DIGIT_3, ..Default::default() }), None);
        let hold = Input { keys: key::HOLD_CONFIRM, ..Default::default() };
        let mut purchase_events = Vec::new();
        for _ in 0..55 {
            assert_eq!(prep(&mut ui, &hold), None);
            if let Some(ev) = ui.tick_clipper_kiosk(1.0 / 60.0) {
                purchase_events.push(ev);
            }
        }
        assert_eq!(
            purchase_events,
            vec![Event::ClipperPurchased { added_cents: 2000, new_card: true }]
        );
        assert!(ui.is_clipper_kiosk_open(), "remains open briefly during emerald confirmation");

        let mut close_events = Vec::new();
        for _ in 0..70 {
            let _ = prep(&mut ui, &Input::default());
            if let Some(ev) = ui.tick_clipper_kiosk(1.0 / 60.0) {
                close_events.push(ev);
            }
        }
        assert_eq!(close_events, vec![Event::ClipperClosed]);
        assert!(!ui.is_clipper_kiosk_open());
        assert!(!ui.needs_backdrop_blur());

        // Re-open with existing card ($20.00) and dismiss cleanly with Esc.
        ui.open_clipper_kiosk(2000, true, "Embarcadero Station");
        assert!(ui.is_clipper_kiosk_open());
        assert_eq!(ui.clipper_kiosk().mode(), clipper::KioskMode::AddValue);
        assert_eq!(prep(&mut ui, &Input { keys: key::ESCAPE, ..Default::default() }), Some(Event::ClipperClosed));
        assert!(!ui.is_clipper_kiosk_open());
    }

    /// The player's own ways out of the pause menu, from every tab and every settings page: Esc,
    /// twice at most, also with the mouse button held and dragging; and one click on Resume.
    #[test]
    fn the_player_always_gets_out_of_the_pause_menu() {
        let Some((device, queue)) = test_device() else {
            eprintln!("skipping the way out of the pause menu, no GPU adapter");
            return;
        };
        let prep = |ui: &mut Ui, input: &Input| -> Option<Event> {
            let mut enc = device.create_command_encoder(&Default::default());
            ui.prepare(&device, &queue, &mut enc, 1920, 1080, input)
        };
        let mut ui = Ui::new(&device, &queue, None, None, None);
        let mut tried = 0;
        for tab in [PauseTab::Map, PauseTab::Journal, PauseTab::Inventory, PauseTab::Garage, PauseTab::Settings, PauseTab::Quit] {
            for page in PlayerSettingsTab::ALL {
                if tab != PauseTab::Settings && page != PlayerSettingsTab::Graphics {
                    continue;
                }
                let open = |ui: &mut Ui| {
                    ui.set_screen(Screen::Hud);
                    ui.set_screen(Screen::Pause);
                    ui.set_player_settings_tab(page);
                    ui.set_pause_tab(tab);
                    prep(ui, &Input::default());
                };
                for dragging in [false, true] {
                    open(&mut ui);
                    let mut esc = Input { keys: key::ESCAPE, ..Default::default() };
                    if dragging {
                        // on a slider where the page has one, else on the middle of the screen
                        let at = ui.hits.iter().find(|h| matches!(h.action, Action::PlayerSlider(_) | Action::Volume | Action::Mix(_)))
                            .map_or([960.0, 540.0], |h| [h.rect.x + 0.5 * h.rect.w, h.rect.y + 0.5 * h.rect.h]);
                        prep(&mut ui, &Input { mouse: Some(at), click: true, held: true, ..Default::default() });
                        esc = Input { mouse: Some([at[0] + 9.0, at[1]]), held: true, drag: [9.0, 0.0], ..esc };
                    }
                    let out = (0..2).any(|_| prep(&mut ui, &esc) == Some(Event::Resume));
                    assert!(out, "{tab:?} {page:?} dragging {dragging}: Esc twice does not resume");
                    prep(&mut ui, &Input { release: true, ..Default::default() });
                }
                open(&mut ui);
                let resume = ui.hits.iter().find(|h| h.action == Action::Resume).unwrap_or_else(|| panic!("{tab:?} {page:?}: no Resume button")).rect;
                let at = [resume.x + 0.5 * resume.w, resume.y + 0.5 * resume.h];
                let pressed = prep(&mut ui, &Input { mouse: Some(at), click: true, held: true, ..Default::default() });
                let released = prep(&mut ui, &Input { mouse: Some(at), release: true, ..Default::default() });
                assert!([pressed, released].contains(&Some(Event::Resume)), "{tab:?} {page:?}: Resume does not resume");
                tried += 1;
            }
        }
        println!("out of the pause menu from {tried} pages, by Esc, by Esc while dragging, by Resume");
    }
}
