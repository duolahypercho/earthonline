//! (`--settled-uniforms`) The shaders with the settings of the moment built in.
//!
//! The city's, the light's and the glass' shaders read hundreds of switches and strengths
//! from uniform buffers that hold the same values for minutes. Apple's compiler has to keep
//! room for every value, which costs registers, and what does not fit is written to memory at
//! every pixel. With the switch, the vendored `wgpu-hal` builds a second pipeline on worker
//! threads from the same shader, with the values that have held still written in, and takes it
//! for a draw only while the bound buffers hold exactly those values. A setting that changes
//! goes through the pipeline as it was made from the next frame on. Whole numbers go in after
//! a second and a half, other values after 20 seconds if they seldom change.
//!
//! Each build takes Apple's compiler up to a minute and more, and there are some hundreds of
//! them. So what the pipelines in use had built in is kept in the native cache ([`remember`]),
//! and the next start builds those first, with code that the system's shader cache still has.
//! See `vendor/wgpu-hal/src/metal/settled.rs`.

/// The pair eo-app accepts. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--settled-uniforms", "--no-settled-uniforms"];

/// Threads that build the second pipelines. (Apple's compiler ran out of memory with more than
/// ten large shaders at once.)
#[cfg(target_vendor = "apple")]
const THREADS: u32 = 8;

/// Labels of the pipelines that take the most time, longest first: they get theirs first.
#[cfg(target_vendor = "apple")]
const FIRST: [&str; 11] = [
    "city-bin-street",
    "agent-car-receiver",
    "agent-people-receiver",
    "city-bin-general",
    "city-bin",
    "Lumen probe",
    "rt-reflect",
    "rt-gi",
    "light-field",
    "blend",
    "prop",
];

/// Uses after which a pipeline is worth having again in the next run: some 10 to 30 seconds.
#[cfg(target_vendor = "apple")]
const WORTH: u32 = 600;

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Takes one of [`SWITCHES`], before the GPU context is made; false for any other argument.
pub fn accepts(arg: &str) -> bool {
    let Some(i) = SWITCHES.iter().position(|s| *s == arg) else { return false };
    ON.store(i == 0, std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    {
        wgpu_hal::metal::settle_uniforms_after(1500, 20_000, 24);
        wgpu_hal::metal::settle_uniforms_first(&FIRST);
        wgpu_hal::metal::set_settled_uniforms(if i == 0 { THREADS } else { 0 });
    }
    true
}

/// Whether pipelines are picked by what the uniform buffers hold at encode time.
pub(crate) fn on() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Keep what the pipelines in use had built in under `cache` (`None`: nowhere), and begin with
/// what the last run kept there. The first call counts.
pub fn remember(cache: Option<std::path::PathBuf>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    #[cfg(target_vendor = "apple")]
    if on() {
        ONCE.call_once(|| {
            let file = cache.map(|dir| dir.join("settled-uniforms.txt"));
            wgpu_hal::metal::remember_settled_uniforms(file, WORTH);
        });
    }
}

/// Once a frame: the lab toggle `settled` (0: every draw takes the pipeline as it was made).
pub(crate) fn frame((width, height): (u32, u32)) {
    #[cfg(not(target_vendor = "apple"))]
    let _ = (width, height);
    #[cfg(target_vendor = "apple")]
    if on() {
        wgpu_hal::metal::settled_uniforms_frame(u64::from(width) * u64::from(height));
        wgpu_hal::metal::use_settled_uniforms(crate::lab::toggle_bool("settled", true));
    }
}

/// The pixels the pipelines with these labels draw now, for the order of the builds.
pub(crate) fn pixels(pixels: Vec<(String, u64)>) {
    #[cfg(target_vendor = "apple")]
    if on() {
        wgpu_hal::metal::settled_uniforms_pixels(pixels);
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = pixels;
}

/// A city bin's shader on screen, as the status shows it.
#[derive(Debug, PartialEq, Eq)]
pub struct Bin {
    pub label: String,
    /// Pixels on screen now; `estimated` unless the bins' look counted them.
    pub pixels: u64,
    pub estimated: bool,
    /// `yes`, `no`, `waiting` or `failed`.
    pub settled: &'static str,
    pub for_s: u64,
}

/// The city bins' shaders on screen while the switch is on, the one with the most first.
pub fn bins() -> Option<Vec<Bin>> {
    #[cfg(target_vendor = "apple")]
    if on() {
        let mut bins: Vec<Bin> = wgpu_hal::metal::settled_uniforms_rows()
            .into_iter()
            .filter(|r| r.label.starts_with("city-bin-"))
            .map(|r| Bin { label: r.label, pixels: r.pixels, estimated: r.estimated, settled: r.settled, for_s: u64::from(r.for_ms / 1000) })
            .collect();
        // (a pipeline made again leaves the one before for a few frames)
        bins.sort_by(|a, b| a.label.cmp(&b.label).then(a.for_s.cmp(&b.for_s)));
        bins.dedup_by(|a, b| a.label == b.label);
        bins.sort_by(|a, b| b.pixels.cmp(&a.pixels).then(a.label.cmp(&b.label)));
        return Some(bins);
    }
    None
}

/// The ten shaders of any kind with the most on screen that are not settled.
pub fn waiting() -> Option<Vec<Bin>> {
    #[cfg(target_vendor = "apple")]
    if on() {
        let mut rows = wgpu_hal::metal::settled_uniforms_rows();
        rows.retain(|r| r.settled != "yes");
        rows.sort_by(|a, b| b.pixels.cmp(&a.pixels).then_with(|| a.label.cmp(&b.label)));
        rows.truncate(10);
        return Some(rows.into_iter().map(|r| Bin { label: r.label, pixels: r.pixels, estimated: r.estimated, settled: r.settled, for_s: u64::from(r.for_ms / 1000) }).collect());
    }
    None
}

/// What the status shows while it is on: counts since the start, by name.
pub fn status() -> Option<Vec<(&'static str, u64)>> {
    #[cfg(target_vendor = "apple")]
    if on() {
        let s = wgpu_hal::metal::settled_uniforms();
        return Some(vec![
            ("buffers", s.buffers),
            ("pipelines", s.pipelines),
            ("variants", s.variants),
            ("remembered", s.remembered),
            ("bare", s.bare),
            ("failed", s.failed),
            ("waiting", s.waiting),
            ("reads", s.reads),
            ("uses_settled", s.uses_settled),
            ("uses_general", s.uses_general),
            ("changes", s.changes),
            ("late", s.late),
            ("build_ms", s.build_ms),
        ]);
    }
    None
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests;
