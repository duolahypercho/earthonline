//! Zero-allocation Dynamic Resolution Scaling (DRS) controller (`--dynamic-res [fps]`).
//!
//! Pure closed-loop controller with no GPU handles or heap allocations. Drives the
//! active render sub-rectangle `(active_w, active_h) <= (out_w, out_h)` inside
//! fixed output-sized scene/depth/history targets so scale changes trigger zero
//! texture or bind-group reallocations.
//!
//! Control loop properties:
//! - Reserve the rolling median render-thread cost inside the target frame.
//!   Cap the GPU budget at the configured share (default 88%).
//! - Exponential moving average (`alpha = 0.25`) with a single-frame outlier spike guard
//!   so isolated OS/driver hitches never trigger spurious drops.
//! - Asymmetric hysteresis with a wide deadband (`0.78..0.96` of budget):
//!   - Fast drop when `ema >= 0.96 * budget_ms` (4-frame cooldown, step in `0.02..=0.08`).
//!   - Steady climb when `ema <= 0.78 * budget_ms` for 24 consecutive frames (step `<= 0.03`).
//! - Active dimensions quantized to even integers so every half-resolution pass has
//!   exact `w / 2 == w.div_ceil(2)` parity with zero edge mismatch.
//! - Strictly OFF by default (`target_fps == 0.0`), returning `(out_w, out_h)` untouched.

use std::sync::OnceLock;

const EMA_ALPHA: f64 = 0.25;
const DOWN_RATIO: f64 = 0.96;
const UP_RATIO: f64 = 0.78;
const TARGET_BAND_RATIO: f64 = 0.90;
const DOWN_COOLDOWN_FRAMES: u32 = 6;
const UP_COOLDOWN_FRAMES: u32 = 24;
const MIN_DOWN_STEP: f32 = 0.02;
const MAX_DOWN_STEP: f32 = 0.08;
const MIN_UP_STEP: f32 = 0.01;
const MAX_UP_STEP: f32 = 0.03;
const SCALE_MIN_FLOOR: f32 = 0.50;
const SCALE_EPS: f32 = 1e-4;
const MIN_ACTIVE_DIM: u32 = 64;

/// Configuration for [`DrsController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrsConfig {
    /// Target frame rate in frames per second (`0.0` = disabled).
    pub target_fps: f32,
    /// Minimum linear render scale (clamped to `0.50..=1.0`).
    pub min_scale: f32,
    /// Maximum linear render scale (clamped to `min_scale..=1.0`, default `1.0`).
    pub max_scale: f32,
    /// Fraction of `1000.0 / target_fps` targeted as GPU budget (default `0.88`).
    pub headroom_frac: f32,
    /// Emit `drs: scale=... gpu_ms=...` lines to stderr on scale changes (also enabled by `EO_DRS_LOG=1`).
    pub telemetry: bool,
}

impl Default for DrsConfig {
    fn default() -> Self {
        Self {
            target_fps: 0.0,
            min_scale: SCALE_MIN_FLOOR,
            max_scale: 1.0,
            headroom_frac: 0.88,
            telemetry: false,
        }
    }
}

impl DrsConfig {
    fn sanitized(self) -> Self {
        let target_fps = if self.target_fps.is_finite() && self.target_fps > 0.0 {
            self.target_fps.clamp(1.0, 1000.0)
        } else {
            0.0
        };
        let min_scale = if self.min_scale.is_finite() {
            self.min_scale.clamp(SCALE_MIN_FLOOR, 1.0)
        } else {
            SCALE_MIN_FLOOR
        };
        let max_scale = if self.max_scale.is_finite() {
            self.max_scale.clamp(min_scale, 1.0)
        } else {
            1.0
        };
        let headroom_frac = if self.headroom_frac.is_finite() {
            self.headroom_frac.clamp(0.50, 1.0)
        } else {
            0.88
        };
        Self { target_fps, min_scale, max_scale, headroom_frac, telemetry: self.telemetry }
    }

    #[inline]
    fn budget_ms(self) -> f64 {
        if self.target_fps > 0.0 {
            (1000.0 / self.target_fps as f64) * self.headroom_frac as f64
        } else {
            0.0
        }
    }
}

/// Runtime telemetry snapshot for [`DrsController`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrsStats {
    pub scale: f32,
    pub min_seen: f32,
    pub max_seen: f32,
    pub changes: u64,
    pub ema_gpu_ms: f64,
    pub budget_ms: f64,
}

fn env_drs_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_DRS_LOG").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Closed-loop GPU frame-time controller for zero-allocation dynamic resolution scaling.
#[derive(Clone, Debug)]
pub struct DrsController {
    cfg: DrsConfig,
    scale: f32,
    min_seen: f32,
    max_seen: f32,
    changes: u64,
    ema_gpu_ms: f64,
    ema_ready: bool,
    frames_since_change: u32,
    up_streak: u32,
    pending_spike: u8,
    cpu_ms: [f64; 5],
}

impl DrsController {
    /// Create a controller from `cfg` (disabled when `cfg.target_fps <= 0.0`).
    pub fn new(cfg: DrsConfig) -> Self {
        let cfg = cfg.sanitized();
        let scale = if cfg.target_fps > 0.0 { cfg.max_scale } else { 1.0 };
        Self {
            cfg,
            scale,
            min_seen: scale,
            max_seen: scale,
            changes: 0,
            ema_gpu_ms: 0.0,
            ema_ready: false,
            frames_since_change: DOWN_COOLDOWN_FRAMES,
            up_streak: 0,
            pending_spike: 0,
            cpu_ms: [-1.; 5],
        }
    }

    /// Update configuration at runtime without reallocating or losing stability.
    pub fn set_config(&mut self, cfg: DrsConfig) {
        let was_enabled = self.enabled();
        let cfg = cfg.sanitized();
        if self.cfg.target_fps != cfg.target_fps {
            self.cpu_ms = [-1.; 5];
        }
        self.cfg = cfg;
        if cfg.target_fps <= 0.0 {
            self.scale = 1.0;
            self.min_seen = 1.0;
            self.max_seen = 1.0;
            self.ema_gpu_ms = 0.0;
            self.ema_ready = false;
            self.frames_since_change = DOWN_COOLDOWN_FRAMES;
            self.up_streak = 0;
            self.pending_spike = 0;
            return;
        }
        if !was_enabled {
            self.scale = cfg.max_scale;
            self.min_seen = self.scale;
            self.max_seen = self.scale;
            self.ema_gpu_ms = 0.0;
            self.ema_ready = false;
            self.frames_since_change = DOWN_COOLDOWN_FRAMES;
            self.up_streak = 0;
            self.pending_spike = 0;
        } else {
            self.scale = self.scale.clamp(cfg.min_scale, cfg.max_scale);
            self.min_seen = self.min_seen.min(self.scale);
            self.max_seen = self.max_seen.max(self.scale);
        }
    }

    /// Current sanitized configuration.
    #[inline]
    pub fn config(&self) -> DrsConfig {
        self.cfg
    }

    /// Whether dynamic resolution scaling is active (`target_fps > 0.0`).
    #[inline]
    pub fn enabled(&self) -> bool {
        self.cfg.target_fps > 0.0
    }

    /// Current linear render scale (`1.0` when disabled).
    #[inline]
    pub fn current_scale(&self) -> f32 {
        if self.enabled() { self.scale } else { 1.0 }
    }

    /// Quantized active render dimensions inside an output-sized target `(out_w, out_h)`.
    ///
    /// Returns `out_size` unchanged when disabled or at full scale (`>= 0.999`).
    /// Otherwise quantizes each axis to an even integer in `[min(64, out & !1), out]`,
    /// guaranteeing exact half-resolution division (`w / 2 == w.div_ceil(2)`) for every
    /// downstream pass.
    pub fn active_dims(&self, out_size: (u32, u32)) -> (u32, u32) {
        if !self.enabled() || self.scale >= 0.999 {
            return out_size;
        }
        let quant = |out: u32| -> u32 {
            if out <= 2 {
                return out.max(1);
            }
            let max_even = out & !1u32;
            let min_even = MIN_ACTIVE_DIM.min(max_even).max(2);
            let scaled = ((out as f32) * self.scale).round() as u32;
            (scaled & !1u32).clamp(min_even, max_even)
        };
        (quant(out_size.0), quant(out_size.1))
    }

    /// Render-thread work only. Keep presentation and any wait for a
    /// swapchain image out of this measurement. The median of five samples
    /// rejects an isolated upload spike and does not allocate.
    pub fn observe_cpu_ms(&mut self, ms: f64) {
        if !self.enabled() || !ms.is_finite() || ms < 0. {
            return;
        }
        self.cpu_ms.rotate_left(1);
        self.cpu_ms[4] = ms;
    }

    fn gpu_budget_ms(&self) -> f64 {
        let ceiling = self.cfg.budget_ms();
        if !self.enabled() || self.cpu_ms[0] < 0. {
            return ceiling;
        }
        let mut samples = self.cpu_ms;
        samples.sort_unstable_by(f64::total_cmp);
        let frame_ms = 1000. / f64::from(self.cfg.target_fps);
        // Lowering resolution cannot recover an entire CPU-bound frame.
        // Stop reducing the target at the controller's minimum pixel fraction.
        let floor = frame_ms * f64::from(SCALE_MIN_FLOOR * SCALE_MIN_FLOOR);
        (frame_ms - samples[2]).clamp(floor, ceiling)
    }

    /// Feed the latest measured GPU frame time in milliseconds.
    ///
    /// Returns `Some(new_scale)` only when the linear render scale actually changed.
    pub fn observe_gpu_ms(&mut self, gpu_ms: f64) -> Option<f32> {
        if !self.enabled() || !gpu_ms.is_finite() || gpu_ms <= 0.0 {
            return None;
        }
        let budget = self.gpu_budget_ms();
        if budget <= 0.0 {
            return None;
        }

        // Single-frame outlier spike guard: ignore one isolated hitch (> 2.5x EMA and
        // > 2.0x budget) so shader/OS stalls never trigger spurious resolution drops,
        // while two consecutive high frames pass through immediately.
        let spike_limit = (self.ema_gpu_ms * 2.5).max(budget * 2.0);
        if self.ema_ready && gpu_ms > spike_limit {
            if self.pending_spike == 0 {
                self.pending_spike = 1;
                return None;
            }
        } else {
            self.pending_spike = 0;
        }

        let clamped_ms = gpu_ms.min((budget * 4.0).max(200.0));
        if !self.ema_ready {
            self.ema_gpu_ms = clamped_ms;
            self.ema_ready = true;
        } else {
            self.ema_gpu_ms += EMA_ALPHA * (clamped_ms - self.ema_gpu_ms);
        }
        self.pending_spike = 0;
        self.frames_since_change = self.frames_since_change.saturating_add(1);

        let down_thr = budget * DOWN_RATIO;
        let up_thr = budget * UP_RATIO;

        if self.ema_gpu_ms >= down_thr {
            self.up_streak = 0;
            if self.frames_since_change < DOWN_COOLDOWN_FRAMES || self.scale <= self.cfg.min_scale + SCALE_EPS {
                return None;
            }
            // Pixel count scales as scale^2; aim smoothly for the middle of the deadband.
            let ratio = ((budget * TARGET_BAND_RATIO) / self.ema_gpu_ms).clamp(0.25, 1.0);
            let desired = self.scale * (ratio.sqrt() as f32);
            let step = (self.scale - desired).clamp(MIN_DOWN_STEP, MAX_DOWN_STEP);
            let next = (self.scale - step).clamp(self.cfg.min_scale, self.cfg.max_scale);
            return self.commit_scale(next, gpu_ms, budget);
        }

        if self.ema_gpu_ms <= up_thr {
            self.up_streak = self.up_streak.saturating_add(1);
            if self.up_streak < UP_COOLDOWN_FRAMES
                || self.frames_since_change < UP_COOLDOWN_FRAMES
                || self.scale >= self.cfg.max_scale - SCALE_EPS
            {
                return None;
            }
            let headroom = ((up_thr - self.ema_gpu_ms) / budget).max(0.0) as f32;
            let step = (0.015 + headroom * 0.05).clamp(MIN_UP_STEP, MAX_UP_STEP);
            let next = (self.scale + step).clamp(self.cfg.min_scale, self.cfg.max_scale);
            return self.commit_scale(next, gpu_ms, budget);
        }

        // Deadband (0.78..0.96 of budget): hold steady with zero oscillation.
        self.up_streak = 0;
        None
    }

    fn commit_scale(&mut self, next: f32, gpu_ms: f64, budget: f64) -> Option<f32> {
        if (next - self.scale).abs() <= SCALE_EPS {
            return None;
        }
        let old_scale = self.scale.max(SCALE_MIN_FLOOR);
        self.scale = next;
        // Pre-adjust EMA for the expected partial pixel-load shift so 2-3 frames of async
        // GPU timestamp readback lag don't trigger stacked overshoot drops (resolution pumping).
        if self.ema_ready {
            let ratio = (next / old_scale).clamp(0.5, 1.5) as f64;
            self.ema_gpu_ms *= 0.35 + 0.65 * ratio * ratio;
        }
        self.min_seen = self.min_seen.min(next);
        self.max_seen = self.max_seen.max(next);
        self.changes = self.changes.saturating_add(1);
        self.frames_since_change = 0;
        self.up_streak = 0;
        if self.cfg.telemetry || env_drs_log() {
            eprintln!(
                "drs: scale={:.4} gpu_ms={:.2} ema_ms={:.2} budget_ms={:.2}",
                self.scale, gpu_ms, self.ema_gpu_ms, budget
            );
        }
        Some(self.scale)
    }

    /// Snapshot of current controller state and lifetime statistics.
    pub fn stats(&self) -> DrsStats {
        DrsStats {
            scale: self.current_scale(),
            min_seen: self.min_seen,
            max_seen: self.max_seen,
            changes: self.changes,
            ema_gpu_ms: self.ema_gpu_ms,
            budget_ms: self.gpu_budget_ms(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_frame_reserve_responds_to_sustained_cpu_work_only() {
        let cfg = DrsConfig { target_fps: 100., ..Default::default() };
        let mut d = DrsController::new(cfg);
        let default_budget = d.stats().budget_ms;
        for ms in [1., 1., 60., 1., 1.] {
            d.observe_cpu_ms(ms);
        }
        assert_eq!(d.stats().budget_ms, default_budget);
        for _ in 0..12 {
            d.observe_cpu_ms(4.);
            d.observe_gpu_ms(7.);
        }
        assert_eq!(d.stats().budget_ms, 6.);
        assert!(d.current_scale() < 1.);
        for ms in [f64::NAN, -1., f64::INFINITY, 100.] {
            d.observe_cpu_ms(ms);
        }
        assert_eq!(d.stats().budget_ms, 6.);
        for _ in 0..5 {
            d.observe_cpu_ms(20.);
        }
        assert_eq!(d.stats().budget_ms, 2.5);
        d.set_config(DrsConfig::default());
        d.observe_cpu_ms(7.);
        assert_eq!(d.active_dims((1920, 1080)), (1920, 1080));
        d.set_config(cfg);
        assert_eq!(d.stats().budget_ms, default_budget);
    }

    #[test]
    fn default_config_is_disabled_and_identity() {
        let mut c = DrsController::new(DrsConfig::default());
        assert!(!c.enabled());
        assert_eq!(c.current_scale(), 1.0);
        assert_eq!(c.active_dims((1920, 1080)), (1920, 1080));
        assert_eq!(c.active_dims((1281, 721)), (1281, 721));
        assert_eq!(c.observe_gpu_ms(25.0), None);
        let st = c.stats();
        assert_eq!(st.scale, 1.0);
        assert_eq!(st.changes, 0);
        assert_eq!(st.budget_ms, 0.0);
    }

    #[test]
    fn active_dims_are_always_even_and_bounded() {
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, ..Default::default() });
        // Drive scale down through several distinct values.
        let mut scales = vec![c.current_scale()];
        for _ in 0..80 {
            if let Some(s) = c.observe_gpu_ms(24.0) {
                scales.push(s);
            }
        }
        assert!(scales.len() > 3, "expected multiple scale drops: {scales:?}");
        for &(ow, oh) in &[(1920, 1080), (2560, 1440), (3840, 2160), (1280, 720), (1366, 768), (801, 601), (64, 64), (32, 32)] {
            let (aw, ah) = c.active_dims((ow, oh));
            assert!(aw <= ow && ah <= oh, "({aw}, {ah}) exceeded ({ow}, {oh})");
            assert_eq!(aw % 2, 0, "width {aw} not even for out {ow}");
            assert_eq!(ah % 2, 0, "height {ah} not even for out {oh}");
            if ow >= 64 {
                assert!(aw >= 64, "width {aw} fell below 64 for out {ow}");
            }
            if oh >= 64 {
                assert!(ah >= 64, "height {ah} fell below 64 for out {oh}");
            }
        }
    }

    #[test]
    fn fast_drop_respects_cooldown_and_max_step() {
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, min_scale: 0.50, ..Default::default() });
        let mut drop_frames = Vec::new();
        let mut prev = c.current_scale();
        for f in 0usize..60 {
            if let Some(next) = c.observe_gpu_ms(22.0) {
                let delta = prev - next;
                assert!(delta >= MIN_DOWN_STEP - 1e-4 || (next - 0.50).abs() < 1e-4, "unexpected small drop {delta}");
                assert!(delta <= MAX_DOWN_STEP + 1e-4, "drop {delta} exceeded max step {MAX_DOWN_STEP}");
                if let Some(&last_f) = drop_frames.last() {
                    assert!(f - last_f >= DOWN_COOLDOWN_FRAMES as usize, "cooldown violated: {last_f} -> {f}");
                }
                drop_frames.push(f);
                prev = next;
            }
        }
        assert!((c.current_scale() - 0.50).abs() < 1e-4, "expected clamp to min_scale 0.50, got {}", c.current_scale());
        assert_eq!(c.stats().min_seen, c.current_scale());
        assert_eq!(c.stats().max_seen, 1.0);
        assert_eq!(c.stats().changes, drop_frames.len() as u64);
    }

    #[test]
    fn steady_climb_requires_24_headroom_frames_and_caps_step() {
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, min_scale: 0.50, ..Default::default() });
        for _ in 0..60 {
            c.observe_gpu_ms(24.0);
        }
        assert!((c.current_scale() - 0.50).abs() < 1e-4);

        // Feed very low frame times so EMA crosses <= 0.78 * budget quickly and stays there.
        let mut climb_frames = Vec::new();
        let mut prev = c.current_scale();
        for f in 0usize..500 {
            if let Some(next) = c.observe_gpu_ms(5.0) {
                let delta = next - prev;
                assert!(delta > 0.0 && delta <= MAX_UP_STEP + 1e-4, "invalid climb step {delta}");
                if let Some(&last_f) = climb_frames.last() {
                    assert!(f - last_f >= UP_COOLDOWN_FRAMES as usize, "up cooldown violated: {last_f} -> {f}");
                }
                climb_frames.push(f);
                prev = next;
            }
        }
        assert!(!climb_frames.is_empty());
        assert!((c.current_scale() - 1.0).abs() < 1e-4, "expected recovery to 1.0, got {}", c.current_scale());
    }

    #[test]
    fn deadband_holds_steady_with_zero_oscillation() {
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, min_scale: 0.50, ..Default::default() });
        let budget = c.stats().budget_ms; // ~14.67 ms
        // Drop slightly first so scale sits in the middle (~0.85).
        for _ in 0..10 {
            c.observe_gpu_ms(budget * 1.15);
        }
        let settled_before = c.current_scale();
        assert!(settled_before < 1.0 && settled_before > 0.50);

        // Settle EMA cleanly inside deadband (0.86 * budget) then fluctuate inside [0.80, 0.93] * budget.
        for _ in 0..20 {
            c.observe_gpu_ms(budget * 0.86);
        }
        let after_settle = c.current_scale();
        let changes_before = c.stats().changes;
        for f in 0..300 {
            let ms = if f % 2 == 0 { budget * 0.81 } else { budget * 0.92 };
            assert_eq!(c.observe_gpu_ms(ms), None, "oscillated inside deadband at frame {f}");
        }
        assert_eq!(c.current_scale(), after_settle);
        assert_eq!(c.stats().changes, changes_before);
    }

    #[test]
    fn single_frame_outlier_spike_is_ignored() {
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, ..Default::default() });
        let budget = c.stats().budget_ms;
        // Steady healthy GPU time.
        for _ in 0..10 {
            assert_eq!(c.observe_gpu_ms(budget * 0.65), None);
        }
        let ema_before = c.stats().ema_gpu_ms;
        // Isolated 60 ms OS/driver hitch must not alter EMA or drop scale.
        assert_eq!(c.observe_gpu_ms(60.0), None);
        assert_eq!(c.current_scale(), 1.0);
        assert!((c.stats().ema_gpu_ms - ema_before).abs() < 1e-9);
        // Back to healthy frame -> guard resets cleanly.
        assert_eq!(c.observe_gpu_ms(budget * 0.65), None);
        assert_eq!(c.current_scale(), 1.0);
        // Two consecutive extreme frames represent genuine load and DO pass through.
        assert_eq!(c.observe_gpu_ms(60.0), None);
        let dropped = c.observe_gpu_ms(60.0);
        assert!(dropped.is_some() && dropped.unwrap() < 1.0, "expected drop on sustained high load");
    }

    #[test]
    fn invalid_inputs_and_runtime_config_changes_are_safe() {
        let mut c = DrsController::new(DrsConfig {
            target_fps: 60.0,
            min_scale: 0.20, // clamps to 0.50
            max_scale: 1.50, // clamps to 1.0
            headroom_frac: 2.0, // clamps to 1.0
            telemetry: false,
        });
        assert_eq!(c.config().min_scale, 0.50);
        assert_eq!(c.config().max_scale, 1.0);
        assert_eq!(c.config().headroom_frac, 1.0);

        for bad in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(c.observe_gpu_ms(bad), None);
        }
        assert_eq!(c.current_scale(), 1.0);

        // Drop below 0.80, then raise min_scale to 0.80 -> scale clamps immediately.
        for _ in 0..40 {
            c.observe_gpu_ms(30.0);
        }
        assert!(c.current_scale() < 0.80);
        c.set_config(DrsConfig { target_fps: 60.0, min_scale: 0.80, ..Default::default() });
        assert!((c.current_scale() - 0.80).abs() < 1e-5);

        // Disable at runtime -> restores 1.0 immediately.
        c.set_config(DrsConfig::default());
        assert!(!c.enabled());
        assert_eq!(c.current_scale(), 1.0);
        assert_eq!(c.active_dims((1920, 1080)), (1920, 1080));
    }

    #[test]
    fn closed_loop_converges_without_hunting() {
        // Synthetic GPU whose cost scales with pixel count (scale^2): 22 ms at 1.0 -> budget 14.67 ms at 60 fps.
        // Equilibrium scale is around sqrt(14.67 * 0.88 / 22) ~ 0.77.
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, min_scale: 0.50, ..Default::default() });
        for _ in 0..200 {
            let s = c.current_scale() as f64;
            let gpu_ms = 2.0 + 20.0 * s * s;
            c.observe_gpu_ms(gpu_ms);
        }
        let settled = c.current_scale();
        let changes_at_200 = c.stats().changes;
        assert!(settled > 0.65 && settled < 0.88, "unexpected equilibrium scale {settled}");
        // Must remain completely stable over the next 200 frames (zero hunting).
        for _ in 0..200 {
            let s = c.current_scale() as f64;
            let gpu_ms = 2.0 + 20.0 * s * s;
            assert_eq!(c.observe_gpu_ms(gpu_ms), None, "controller hunted after convergence");
        }
        assert_eq!(c.stats().changes, changes_at_200);
    }

    #[test]
    fn async_readback_lag_does_not_pump_or_overshoot() {
        // Simulate a 3-frame async GPU timestamp readback ring where a pan from open Bay
        // (11 ms at 1.0x) to Financial District (16.5 ms at 1.0x) crosses the 60 fps budget.
        let mut c = DrsController::new(DrsConfig { target_fps: 60.0, min_scale: 0.50, ..Default::default() });
        let mut ring = std::collections::VecDeque::from([11.0, 11.0, 11.0]);
        for _ in 0..30 {
            let s = c.current_scale() as f64;
            ring.push_back(2.5 + 8.5 * s * s);
            c.observe_gpu_ms(ring.pop_front().unwrap());
        }
        assert!((c.current_scale() - 1.0).abs() < 1e-4);
        // Sudden heavy scene load (2.5 + 14.0 * s^2 -> 16.5 ms at 1.0x; equilibrium ~0.91x).
        for _ in 0..120 {
            let s = c.current_scale() as f64;
            ring.push_back(2.5 + 14.0 * s * s);
            c.observe_gpu_ms(ring.pop_front().unwrap());
        }
        let settled = c.current_scale();
        let changes_at_120 = c.stats().changes;
        assert!(settled > 0.80 && settled < 0.96, "overshot or failed to scale under 3-frame lag: {settled}");
        assert!(c.stats().min_seen >= settled - 0.05, "excessive overshoot drop: min_seen={} settled={settled}", c.stats().min_seen);
        // Must hold steady for 120 more frames with zero pumping.
        for _ in 0..120 {
            let s = c.current_scale() as f64;
            ring.push_back(2.5 + 14.0 * s * s);
            assert_eq!(c.observe_gpu_ms(ring.pop_front().unwrap()), None, "pumped under 3-frame lag");
        }
        assert_eq!(c.stats().changes, changes_at_120);
    }
}
