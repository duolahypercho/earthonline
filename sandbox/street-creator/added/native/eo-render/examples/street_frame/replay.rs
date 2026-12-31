//! One resident patch and the verified pedestrian path. No city loader or game state.
use super::*;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

pub(super) struct Walk {
    pub name: String,
    pub geometry: Geometry,
    pub cameras: Vec<(usize, Camera)>,
    pub signs: Option<furniture::Signs>,
    pub library: Option<furniture::Library>,
    pub kit: Option<eo_render::KitUpload>,
    pub vehicle: Option<vehicle::Check>,
    pub scans: Scans,
    pub materials: MaterialTable,
}
// All six saved skies use 32.5° elevation and Cycles rotation 244°.
// Cycles rotates counterclockwise from north. In Earth Online this
// is bearing 116°. Solve once with eo-look for the matching day/hour.
const GUIDE_DAY: f64 = 260.991658;
const GUIDE_HOUR: f64 = 9.774715;

pub(super) fn guide_light(renderer: &Renderer) {
    eo_look::sun::set_day_of_year(GUIDE_DAY);
    renderer.look.set_time_of_day(GUIDE_HOUR);
}

const FPS: f64 = 30.;
const END: f64 = 60.;
const STEP: Duration = Duration::from_nanos(33_333_333);
struct Playback {
    seconds: f64,
    since: Option<Instant>,
    presented_frame: Option<usize>,
    yaw: f32,
    pitch: f32,
    walker: Option<foot::Walker>,
    resume: bool,
}
impl Playback {
    fn new(now: Instant) -> Self {
        Self {
            seconds: 0.,
            since: Some(now),
            presented_frame: None,
            yaw: 0.,
            pitch: 0.,
            walker: None,
            resume: false,
        }
    }
    fn advance(&mut self, now: Instant) {
        if self.presented_frame.is_none() {
            return;
        }
        if let Some(start) = self.since {
            self.seconds =
                (self.seconds + now.saturating_duration_since(start).as_secs_f64()).min(END);
            self.since = (self.seconds < END).then_some(now);
        }
    }
    fn presented(&mut self, frame: usize, now: Instant) {
        // Surface acquisition and the first upload may take time. Frame
        // zero remains visible until the first presentation succeeds.
        if self.presented_frame.replace(frame).is_none() && self.since.is_some() {
            self.since = Some(now);
        }
    }
    fn signals_changed(&self, frame: usize) -> bool {
        self.presented_frame != Some(frame)
    }
    fn frame(&self) -> usize {
        ((self.seconds * FPS) as usize).min((END * FPS) as usize - 1)
    }
    fn inspect(
        &mut self,
        grid: &foot::Grid,
        geometry: &Geometry,
        base: Camera,
        now: Instant,
    ) -> bool {
        let camera = self.camera(base, base.aspect);
        let Some(walker) = foot::Walker::begin(grid, geometry, camera, now) else {
            return false;
        };
        self.resume = self.since.take().is_some();
        self.walker = Some(walker);
        true
    }

    fn key(&mut self, key: KeyCode, now: Instant) {
        self.advance(now);
        if self.walker.take().is_some() {
            self.since = self.resume.then_some(now);
            self.pitch = 0.;
            self.yaw = 0.;
            if key == KeyCode::Space {
                self.since = None;
            }
        }
        match key {
            KeyCode::Space => {
                if self.seconds >= END {
                    self.seconds = 0.;
                }
                self.since = self.since.is_none().then_some(now);
            }
            KeyCode::Home => self.seconds = 0.,
            KeyCode::ArrowLeft => self.seconds = (self.seconds - 5.).max(0.),
            KeyCode::ArrowRight => {
                self.seconds = (self.seconds + 5.).min(END);
                if self.seconds == END {
                    self.since = None;
                }
            }
            KeyCode::KeyR => {
                self.pitch = 0.;
                self.yaw = 0.;
            }
            _ => (),
        }
    }
    fn camera(&self, mut camera: Camera, aspect: f32) -> Camera {
        camera.yaw += self.yaw;
        camera.pitch = (camera.pitch + self.pitch).clamp(-1.52, 1.52);
        camera.aspect = aspect;
        camera.fov_y_deg = (2.0 * (36.0 / (2.0 * 28.0 * aspect)).atan()).to_degrees();
        camera
    }
}
fn guided_title(name: &str) -> String {
    format!(
        "Street sandbox · {name}     WASD  walk     Drag  look     R  reset     Space  pause     ← / →  5s     Home  start     Esc  close"
    )
}

// Keep proof motion independent of the pedestrian frame and signal clocks.
struct MotionClock {
    seconds: f64,
    end: f64,
    fps: f64,
    since: Option<Instant>,
    presented: Option<usize>,
}

impl MotionClock {
    fn new(len: usize, fps: f64, now: Instant) -> Self {
        Self {
            seconds: 0.,
            end: (len - 1) as f64 / fps,
            fps,
            since: Some(now),
            presented: None,
        }
    }
    fn advance(&mut self, now: Instant) {
        if self.presented.is_some()
            && let Some(start) = self.since
        {
            self.seconds =
                (self.seconds + now.saturating_duration_since(start).as_secs_f64()).min(self.end);
            self.since = (self.seconds < self.end).then_some(now);
        }
    }
    fn frame(&self) -> usize {
        (self.seconds * self.fps).round() as usize
    }
    fn presented(&mut self, now: Instant) {
        if self.presented.replace(self.frame()).is_none() && self.since.is_some() {
            self.since = Some(now);
        }
    }
    fn key(&mut self, key: KeyCode, now: Instant) {
        self.advance(now);
        match key {
            KeyCode::Space => {
                if self.seconds >= self.end {
                    self.seconds = 0.;
                }
                self.since = self.since.is_none().then_some(now);
            }
            KeyCode::Home => {
                self.seconds = 0.;
                self.since = Some(now);
            }
            KeyCode::ArrowLeft => self.seconds = (self.seconds - 1.).max(0.),
            KeyCode::ArrowRight => {
                self.seconds = (self.seconds + 1.).min(self.end);
                if self.seconds >= self.end {
                    self.since = None;
                }
            }
            _ => (),
        }
    }
}

struct View {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    ctx: GpuContext,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    targets: Targets,
    playback: Playback,
    inspecting_vehicle: bool,
    motion: Option<MotionClock>,
    grid: Option<foot::Grid>,
    next: Instant,
    occluded: bool,
    minimized: bool,
    dragging: bool,
    cursor: Option<(f64, f64)>,
}
impl View {
    fn new(el: &ActiveEventLoop, walk: &Walk) -> Result<Self> {
        let motion = walk
            .vehicle
            .as_ref()
            .and_then(vehicle::Check::motion_length);
        let title = if motion.is_some() {
            let label = if walk.vehicle.as_ref().is_some_and(vehicle::Check::is_bus) {
                "Bus turnout"
            } else {
                "Two-car passage"
            };
            format!(
                "{} · {label}     Space  pause     ← / →  1s     Home  replay     R  guide     Esc  close",
                walk.name
            )
        } else if walk.vehicle.is_some() {
            format!(
                "{} · Vehicle inspection     Drag  look     Space  start guide     Home  start     Esc  close",
                walk.name
            )
        } else {
            guided_title(&walk.name)
        };
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title(title)
                    .with_inner_size(PhysicalSize::new(WIDTH, HEIGHT)),
            )?,
        );
        let opts = GpuOptions::default();
        let instance = GpuContext::create_instance(&opts);
        let surface = instance.create_surface(window.clone())?;
        let ctx = GpuContext::new(instance, Some(&surface), opts)?;
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let mut config = surface
            .get_default_config(&ctx.adapter, w, h)
            .context("Cannot present on this device")?;
        config.format = surface
            .get_capabilities(&ctx.adapter)
            .formats
            .into_iter()
            .find(|f| f.is_srgb())
            .context("No sRGB surface")?;
        surface.configure(&ctx.device, &config);
        let mut renderer = walk
            .geometry
            .renderer(&ctx, &walk.materials, config.format, false)?;
        guide_light(&renderer);
        if let Some(kit) = &walk.kit {
            renderer.upload_kit(&ctx.queue, kit)?;
        }
        if let (Some(signs), Some(lib)) = (&walk.signs, &walk.library) {
            signs.attach(&ctx, &renderer, lib)?;
        }
        if let Some(check) = &walk.vehicle {
            check.attach(&ctx, &mut renderer)?;
        }
        walk.scans.bind(&ctx, &renderer, &walk.materials)?;
        let targets = Targets::new(&ctx.device, w, h, config.format, 1);
        let now = Instant::now();
        window.request_redraw();
        let mut playback = Playback::new(now);
        if let Some(check) = &walk.vehicle {
            playback.since = None;
            playback.seconds = (check.frame as f64 + 0.5) / FPS;
        }
        Ok(Self {
            window,
            surface,
            ctx,
            config,
            renderer,
            targets,
            playback,
            inspecting_vehicle: walk.vehicle.is_some(),
            motion: motion.map(|(len, fps)| MotionClock::new(len, fps, now)),
            grid: None,
            next: now,
            occluded: false,
            minimized: false,
            dragging: false,
            cursor: None,
        })
    }
    fn handle_key(&mut self, walk: &Walk, key: KeyCode, down: bool, now: Instant) {
        if let Some(motion) = &mut self.motion {
            if !down {
                return;
            }
            if key != KeyCode::KeyR {
                motion.key(key, now);
                return;
            }
            self.motion = None;
            self.playback.since = Some(now);
        }
        if self.inspecting_vehicle {
            if !down
                || !matches!(
                    key,
                    KeyCode::Space
                        | KeyCode::KeyR
                        | KeyCode::Home
                        | KeyCode::ArrowLeft
                        | KeyCode::ArrowRight
                )
            {
                return;
            }
            self.inspecting_vehicle = false;
            self.playback.yaw = 0.;
            self.playback.pitch = 0.;
            if key == KeyCode::KeyR {
                self.playback.seconds = 0.;
            }
        }
        if let Some(k) = foot::movement(key) {
            if down && self.playback.walker.is_none() {
                self.playback.advance(now);
                let grid = match self.grid.as_ref() {
                    Some(grid) => grid,
                    None => {
                        let grid = match foot::Grid::build(&walk.geometry) {
                            Ok(grid) => grid,
                            Err(err) => {
                                eprintln!("Walk unavailable: {err:#}");
                                self.window
                                    .set_title("Walk unavailable · R reset · Home start");
                                return;
                            }
                        };
                        self.grid.insert(grid)
                    }
                };
                let base = walk.cameras[self.playback.frame()].1;
                if !self.playback.inspect(grid, &walk.geometry, base, now) {
                    self.window
                        .set_title("No clear footing here · move along the route or press R");
                    return;
                }
                self.window.set_title(&format!("{}  ·  Exploring     WASD  walk     Drag  look     R  return     Home  start     Esc  close", walk.name));
            }
            if let Some(walker) = self.playback.walker.as_mut() {
                walker.input(k, down, now);
            }
        } else if down {
            self.playback.key(key, now);
            self.window.set_title(&guided_title(&walk.name));
        }
    }

    fn stop_walking(&mut self) {
        if let Some(walker) = self.playback.walker.as_mut() {
            walker.stop();
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        self.minimized = size.width == 0 || size.height == 0;
        if self.minimized {
            self.stop_walking();
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.ctx.device, &self.config);
        self.targets = Targets::new(
            &self.ctx.device,
            size.width,
            size.height,
            self.config.format,
            1,
        );
    }
    fn draw(&mut self, walk: &Walk) -> Result<()> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.resize(self.window.inner_size());
                self.window.request_redraw();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            err => bail!("Could not acquire frame: {err:?}"),
        };
        let now = Instant::now();
        self.playback.advance(now);
        let (index, base) = walk.cameras[self.playback.frame()];
        let base = if let Some(motion) = &mut self.motion {
            motion.advance(now);
            let frame = motion.frame();
            let check = walk.vehicle.as_ref().context("moving vehicle inspection")?;
            if motion.presented != Some(frame) {
                check.upload(&self.ctx, &self.renderer, Some(frame))?;
            }
            check
                .motion_camera(frame)
                .context("missing motion camera")?
        } else if self.inspecting_vehicle {
            walk.vehicle.as_ref().context("vehicle inspection")?.camera
        } else {
            base
        };
        let mut cam = self
            .playback
            .camera(base, self.config.width as f32 / self.config.height as f32);
        if self.inspecting_vehicle {
            let half_width = (0.5 * base.fov_y_deg.to_radians()).tan() * base.aspect;
            cam.fov_y_deg = (2. * (half_width / cam.aspect).atan()).to_degrees();
        }
        if let (Some(walker), Some(grid)) = (&mut self.playback.walker, &self.grid) {
            walker.update(grid, &walk.geometry, &mut cam, now);
        }
        if self.playback.signals_changed(index) {
            if let (Some(signs), Some(lib)) = (&walk.signs, &walk.library) {
                signs.update(&self.ctx, &self.renderer, lib, index)?;
            }
        }
        let queue = &self.ctx.queue;
        self.renderer.update(queue, &cam);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        self.renderer.encode(
            &mut enc,
            &frame.texture.create_view(&Default::default()),
            None,
            &self.targets.depth,
            None,
        );
        queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        queue.present(frame);
        let now = Instant::now();
        self.playback.presented(index, now);
        if let Some(motion) = &mut self.motion {
            motion.presented(now);
        }
        Ok(())
    }
}
struct App {
    walk: Walk,
    view: Option<View>,
    error: Option<anyhow::Error>,
}
impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        match View::new(el, &self.walk) {
            Ok(view) => self.view = Some(view),
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(view) = self.view.as_mut() else {
            return;
        };
        if view.window.id() != id {
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                el.exit();
                return;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape && event.state == ElementState::Pressed {
                        el.exit();
                        return;
                    }
                    if !event.repeat || matches!(key, KeyCode::ArrowLeft | KeyCode::ArrowRight) {
                        if foot::movement(key).is_some()
                            || matches!(
                                key,
                                KeyCode::Home
                                    | KeyCode::KeyR
                                    | KeyCode::Space
                                    | KeyCode::ArrowLeft
                                    | KeyCode::ArrowRight
                            )
                        {
                            view.handle_key(
                                &self.walk,
                                key,
                                event.state == ElementState::Pressed,
                                Instant::now(),
                            );
                        }
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => view.dragging = state == ElementState::Pressed,
            WindowEvent::CursorMoved { position, .. } => {
                let old = view.cursor.replace((position.x, position.y));
                if !view.dragging {
                    return;
                }
                if let Some((x, y)) = old {
                    let radians = 2. / view.config.width as f32;
                    view.playback.yaw += (position.x - x) as f32 * radians;
                    view.playback.pitch = (view.playback.pitch - (position.y - y) as f32 * radians)
                        .clamp(-1.52, 1.52);
                }
            }
            WindowEvent::Focused(false) => {
                view.stop_walking();
                view.cursor = None;
                view.dragging = false;
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                view.cursor = None;
                view.dragging = false;
                return;
            }
            WindowEvent::Resized(size) => view.resize(size),
            WindowEvent::Occluded(hidden) => {
                view.occluded = hidden;
                if hidden {
                    view.stop_walking();
                }
            }
            WindowEvent::RedrawRequested => {
                if !view.minimized && !view.occluded {
                    if let Err(e) = view.draw(&self.walk) {
                        self.error = Some(e);
                        el.exit();
                    }
                }
                return;
            }
            _ => return,
        }
        if !view.minimized && !view.occluded {
            view.window.request_redraw();
        }
    }
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let Some(view) = self.view.as_mut() else {
            return;
        };
        let moving = view
            .playback
            .walker
            .as_ref()
            .is_some_and(foot::Walker::moving)
            || view.motion.as_ref().is_some_and(|m| m.since.is_some());
        if view.occluded || view.minimized || (view.playback.since.is_none() && !moving) {
            el.set_control_flow(ControlFlow::Wait);
        } else {
            let now = Instant::now();
            if now >= view.next {
                view.window.request_redraw();
                view.next += STEP;
                if view.next <= now {
                    view.next = now + STEP;
                }
            }
            el.set_control_flow(ControlFlow::WaitUntil(view.next));
        }
    }
}
pub(super) fn play(walk: Walk) -> Result<()> {
    ensure!(
        walk.cameras.len() == (FPS * END) as usize
            && walk.cameras.iter().enumerate().all(|(n, (i, _))| n == *i),
        "missing path frames"
    );
    let mut app = App {
        walk,
        view: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    if let Some(e) = app.error {
        Err(e)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guide_sun_matches_the_saved_sky_basis() {
        let sun = eo_look::sun::sun_at(GUIDE_DAY, GUIDE_HOUR);
        let elevation = 32.5_f64.to_radians();
        let rotation = 244.0_f64.to_radians();
        // Cycles east/north/up to game east/up/south.
        let expected = [
            -rotation.sin() * elevation.cos(),
            elevation.sin(),
            -rotation.cos() * elevation.cos(),
        ];
        for (actual, target) in sun.dir().into_iter().zip(expected) {
            assert!((actual - target).abs() < 0.00001);
        }
    }

    #[test]
    fn moving_proof_starts_on_present_and_pauses_independently() {
        let start = Instant::now();
        let t = |s| start + Duration::from_secs(s);
        let mut motion = MotionClock::new(301, 30., start);
        motion.advance(t(5));
        assert_eq!(motion.frame(), 0);
        motion.presented(t(5));
        motion.advance(t(8));
        assert_eq!(motion.frame(), 90);
        motion.key(KeyCode::Space, t(8));
        motion.advance(t(20));
        assert_eq!(motion.frame(), 90);
        motion.key(KeyCode::ArrowRight, t(20));
        assert_eq!(motion.frame(), 120);
        motion.key(KeyCode::Space, t(21));
        motion.advance(t(50));
        assert_eq!(motion.frame(), 300);
        assert!(motion.since.is_none());
        motion.key(KeyCode::Home, t(51));
        assert_eq!(motion.frame(), 0);
        motion.advance(t(52));
        assert_eq!(motion.frame(), 30);
    }

    #[test]
    fn first_present_starts_the_clock_and_repeated_draws_reuse_lamps() {
        let start = Instant::now();
        let t = |s| start + Duration::from_secs(s);
        let mut p = Playback::new(start);
        p.advance(t(8));
        assert_eq!(p.frame(), 0);
        assert!(p.signals_changed(0));
        p.presented(0, t(10));
        p.advance(t(11));
        assert_eq!(p.frame(), 30);
        assert!(p.signals_changed(30));
        p.presented(30, t(11));
        p.key(KeyCode::Space, t(11));
        p.advance(t(30));
        assert_eq!(p.frame(), 30);
        assert!(!p.signals_changed(30));
        p.key(KeyCode::Home, t(30));
        assert!(p.signals_changed(0));
        let mut paused = Playback::new(start);
        paused.key(KeyCode::Space, t(2));
        paused.presented(0, t(10));
        paused.advance(t(20));
        assert_eq!(paused.frame(), 0);
        assert!(paused.since.is_none());
    }

    #[test]
    fn pause_seek_end_and_replay_keep_the_signal_index_in_range() {
        let start = Instant::now();
        let t = |s| start + Duration::from_secs(s);
        let mut p = Playback::new(start);
        p.presented(0, start);
        p.key(KeyCode::Space, t(11));
        p.advance(t(40));
        assert_eq!(p.frame(), 330);
        p.key(KeyCode::ArrowLeft, t(41));
        assert_eq!(p.frame(), 180);
        p.key(KeyCode::ArrowRight, t(42));
        assert_eq!(p.frame(), 330);
        p.key(KeyCode::Home, t(42));
        p.key(KeyCode::ArrowLeft, t(43));
        assert_eq!(p.frame(), 0);
        p.key(KeyCode::Space, t(44));
        p.advance(t(110));
        assert_eq!(p.frame(), 1799);
        assert!(p.since.is_none());
        p.key(KeyCode::Space, t(111));
        p.advance(t(112));
        assert_eq!(p.frame(), 30);
    }
    #[test]
    fn inspection_freezes_guide_and_returns_to_the_original_time() -> Result<()> {
        let geo = foot::tests::example();
        let grid = foot::Grid::build(&geo)?;
        let camera = Camera::new(Vec3::new(1., 1.7, 1.), 0., 0., 16. / 9.);
        let start = Instant::now();
        let t = |s| start + Duration::from_secs(s);
        let mut p = Playback::new(start);
        p.presented(0, start);
        p.advance(t(5));
        assert!(p.inspect(&grid, &geo, camera, t(5)));
        p.advance(t(18));
        assert_eq!(p.frame(), 150);
        assert!(p.since.is_none());
        p.yaw = 0.4;
        p.key(KeyCode::KeyR, t(19));
        assert!(p.walker.is_none());
        assert_eq!(p.frame(), 150);
        assert_eq!(p.yaw, 0.);
        p.advance(t(20));
        assert_eq!(p.frame(), 180);
        p.key(KeyCode::Space, t(20));
        assert!(p.inspect(&grid, &geo, camera, t(21)));
        p.key(KeyCode::KeyR, t(25));
        assert_eq!(p.frame(), 180);
        assert!(p.since.is_none());
        assert!(p.inspect(&grid, &geo, camera, t(26)));
        p.key(KeyCode::Home, t(27));
        assert_eq!(p.frame(), 0);
        assert!(p.walker.is_none());
        assert!(p.inspect(&grid, &geo, camera, t(28)));
        p.key(KeyCode::Space, t(29));
        p.advance(t(30));
        assert_eq!(p.frame(), 30);
        assert!(p.inspect(&grid, &geo, camera, t(30)));
        p.key(KeyCode::ArrowRight, t(31));
        assert_eq!(p.frame(), 180);
        assert!(p.walker.is_none());
        Ok(())
    }

    #[test]
    fn looking_around_does_not_move_the_pedestrian() {
        let mut p = Playback::new(Instant::now());
        let base = Camera::new(Vec3::new(14., 1.6, -7.), 0., 0., 16. / 9.);
        p.yaw = std::f32::consts::FRAC_PI_2;
        p.pitch = 0.1;
        let looked = p.camera(base, 4. / 3.);
        assert_eq!(looked.eye, base.eye);
        assert_eq!(looked.aspect, 4. / 3.);
        assert!(looked.forward().x > 0.98 && looked.forward().y > 0.);
        p.key(KeyCode::KeyR, Instant::now());
        assert_eq!(p.camera(base, base.aspect).forward(), base.forward());
    }
}
