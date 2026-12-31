//! Windowed fly-through. Not launched by the bench or the tests.
//!
//! Controls: right mouse button toggles mouse look (cursor captured);
//! W/A/S/D move, Q/E down/up, Shift x5 speed, Ctrl x0.2, Esc releases the
//! mouse or quits, F prints the camera position.

use crate::models::{ModelRuntime, make_renderer};
use crate::{Args, World, load_world};
use anyhow::Result;
use eo_render::camera::Camera;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    display: crate::display::Display,
    ctx: GpuContext,
    smoke: Option<eo_render::lab_smoke::Smoke>,
    renderer: Renderer,
    targets: Targets,
    models: ModelRuntime,
    agents: crate::agents::AgentRuntime, // agents
    audio: crate::audio::AudioRuntime, // the device (`--no-audio`, `--audio-null`)
    pacer: eo_render::pace::WaitPacer, // the driver's submission spike, taken in the swapchain wait
    perf: crate::perf_log::LivePerfTracker,
}

struct App {
    world: World,
    args: Args,
    msaa: u32,
    opts: GpuOptions,
    gfx: Option<Gfx>,
    lab: Option<crate::shader_lab::Lab>,
    cam: Camera,
    keys: HashSet<KeyCode>,
    looking: bool,
    last: Instant,
    fps_frames: u32,
    fps_t: Instant,
    process_start: Instant,
    first_frame_reported: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum OpeningView {
    Site(eo_render::seabed::Habitat),
    Underwater,
    Lake,
    Street,
}

pub(crate) fn opening_view(args: &Args, has_park: bool) -> OpeningView {
    if let Some(habitat) = args.dive_site {
        OpeningView::Site(habitat)
    } else if args.start_underwater {
        OpeningView::Underwater
    } else if has_park {
        OpeningView::Lake
    } else {
        OpeningView::Street
    }
}

pub fn run(args: &Args, process_start: Instant) -> Result<()> {
    if args.perf.thread_priority {
        eo_render::hitch::raise_render_thread(); // render thread above the streaming workers
    }
    let world = load_world(args)?;
    let aspect = args.width as f32 / args.height as f32;
    let mut cam = match opening_view(args, world.park.is_some()) {
        OpeningView::Site(habitat) => {
            let site = world.dive_sites.iter().find(|s| s.habitat == habitat)
                .ok_or_else(|| anyhow::anyhow!("the requested dive site requires water and a shallow, submerged bed"))?;
            if args.surface_start && site.beach.is_none() { anyhow::bail!("the cove beach waterline is unavailable"); }
            if args.surface_start { site.surface_camera(aspect, args.far) } else { site.camera(aspect, args.far) }
        }
        OpeningView::Underwater => crate::bench::dive_camera(&world, aspect, args.far)
            .ok_or_else(|| anyhow::anyhow!("the underwater start requires an open-water point above the bay bed"))?,
        OpeningView::Lake => crate::park::cameras(&world, aspect, args.far)[1].1,
        OpeningView::Street => {
            let spawn = crate::bench::spawn();
            let ground = world.elevation.ground(spawn[0] as f64, spawn[1] as f64) as f32;
            Camera::new(Vec3::new(spawn[0], ground + 1.7, spawn[1]), 0.8, 0.0, aspect)
        }
    };
    let lab = args.shader_lab.then(|| {
        let mut lab = crate::shader_lab::Lab::new(&world, &mut cam, args.far);
        lab.smoke = usize::from(args.lab_smoke);
        lab
    });
    let event_loop = EventLoop::new()?;
    let mut app = App {
        world,
        args: args.clone(),
        msaa: args.msaa,
        opts: GpuOptions {
            indirect_validation: args.indirect_validation,
            force_no_indirect_count: args.no_indirect_count,
            force_no_count_emulation: args.no_count_emulation,
            bounded_draws: args.bounded_draws,
            ..Default::default()
        },
        gfx: None,
        lab,
        cam,
        keys: HashSet::new(),
        looking: false,
        last: Instant::now(),
        fps_frames: 0,
        fps_t: Instant::now(),
        process_start,
        first_frame_reported: false,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}

impl App {
    fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
        let attrs = Window::default_attributes()
            .with_title("Earth Online native slice")
            .with_inner_size(PhysicalSize::new(1920u32, 1080u32));
        let window = Arc::new(el.create_window(attrs)?);
        let instance = GpuContext::create_instance(&self.opts);
        let surface = instance.create_surface(window.clone())?;
        let ctx = GpuContext::new(instance, Some(&surface), self.opts)?;
        let size = window.inner_size();
        let (config, display) = crate::display::Display::configure(&ctx, &surface, size, &self.args, crate::display::Overlay::None)?;
        let format = config.format;
        let (renderer, base): (Renderer, _) = make_renderer(&ctx, &mut self.world, &self.args, format, false)?;
        crate::perf_log::log_config("window", &ctx, &self.args, &renderer);
        crate::perf_log::log_window("init", config.width, config.height, window.scale_factor(), self.msaa, config.present_mode);
        let mut perf = crate::perf_log::LivePerfTracker::new(&ctx);
        perf.set_drs_active(renderer.look.drs_active());
        let targets = Targets::new(&ctx.device, config.width, config.height, format, self.msaa);
        println!(
            "adapter {} ({:?}); indirect count {}; {} static objects, {} triangles loaded; {} Blender buildings streaming",
            ctx.info.name,
            ctx.info.backend,
            renderer.compact,
            self.world.scene.stats.objects,
            self.world.scene.stats.triangles,
            self.world.authored.buildings.len()
        );
        let models = ModelRuntime::start(&mut self.world, &self.args, base, self.cam.eye, self.process_start);
        let agents = crate::agents::AgentRuntime::start(&self.world, &self.args, crate::agents::AgentRuntime::focus_of(self.cam.eye, self.cam.forward())); // agents
        crate::props::global_start(&self.world, &self.args); // props
        let pacer = eo_render::pace::WaitPacer::new(self.args.perf.submit_pacing);
        let audio = crate::audio::AudioRuntime::start(&self.world, eo_audio::Output::Device, &self.args); // audio
        let smoke = self.lab.as_ref().map(|_| eo_render::lab_smoke::Smoke::new(&ctx.device, format, &targets.depth, self.msaa));
        self.gfx = Some(Gfx { smoke, window, surface, config, display, ctx, renderer, targets, models, agents, audio, pacer, perf });
        Ok(())
    }

    fn resize(&mut self, w: u32, h: u32) {
        let Some(g) = self.gfx.as_mut() else { return };
        if w == 0 || h == 0 {
            return;
        }
        g.config.width = w;
        g.config.height = h;
        g.surface.configure(&g.ctx.device, &g.config);
        g.targets = Targets::new(&g.ctx.device, w, h, g.config.format, self.msaa);
        if let Some(smoke) = &mut g.smoke { smoke.resize(&g.ctx.device, &g.targets.depth); }
        self.cam.aspect = w as f32 / h as f32;
        crate::perf_log::log_window("resize", w, h, g.window.scale_factor(), self.msaa, g.config.present_mode);
    }

    fn step_camera(&mut self, dt: f32) {
        let k = |c| self.keys.contains(&c);
        let mut speed = 12.0;
        if k(KeyCode::ShiftLeft) || k(KeyCode::ShiftRight) {
            speed *= 5.0;
        }
        if k(KeyCode::ControlLeft) {
            speed *= 0.2;
        }
        if let Some(lab) = &mut self.lab {
            if !lab.paused { lab.seconds += dt; }
            let axis = |a,b| k(a) as i32 as f32 - k(b) as i32 as f32;
            use KeyCode::*;
            self.cam.yaw += axis(ArrowRight, ArrowLeft) * dt;
            self.cam.pitch = (self.cam.pitch + axis(ArrowUp, ArrowDown) * dt).clamp(-1.5,1.5);
            if lab.orbit {
                self.cam.yaw += axis(KeyD, KeyA) * dt;
                self.cam.pitch = (self.cam.pitch + axis(KeyQ, KeyE) * dt).clamp(-1.5,1.5);
                lab.zoom(&mut self.cam, axis(KeyW, KeyS)*speed*dt);
                return;
            }
        }
        let f = self.cam.forward();
        let r = self.cam.right();
        let mut m = Vec3::ZERO;
        if k(KeyCode::KeyW) {
            m += f;
        }
        if k(KeyCode::KeyS) {
            m -= f;
        }
        if k(KeyCode::KeyD) {
            m += r;
        }
        if k(KeyCode::KeyA) {
            m -= r;
        }
        if k(KeyCode::KeyE) {
            m += Vec3::Y;
        }
        if k(KeyCode::KeyQ) {
            m -= Vec3::Y;
        }
        self.cam.eye += m.normalize_or_zero() * speed * dt;
    }

    fn set_looking(&mut self, on: bool) {
        self.looking = on;
        if let Some(g) = &self.gfx {
            if on {
                let _ = g
                    .window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| g.window.set_cursor_grab(CursorGrabMode::Confined));
            } else {
                let _ = g.window.set_cursor_grab(CursorGrabMode::None);
            }
            g.window.set_cursor_visible(!on);
        }
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.1);
        self.last = now;
        self.step_camera(dt);
        let Some(g) = self.gfx.as_mut() else { return };
        let mut fg = g.perf.frame_begin(&g.ctx.device);
        if let Some(gpu_ms) = g.perf.take_last_gpu_ms() {
            g.renderer.observe_drs_gpu_ms(gpu_ms);
        }
        g.display.update(&g.ctx, &g.surface, &mut g.renderer, None);
        let t_acq = Instant::now();
        let (acquired, _) = g.pacer.around(&g.ctx.device, &g.ctx.queue, || g.surface.get_current_texture());
        g.perf.note_present_wait(&mut fg, t_acq.elapsed().as_secs_f64() * 1e3);
        let frame = match acquired {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => {
                g.surface.configure(&g.ctx.device, &g.config);
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        // Streamed models and kit packs: nearest to the camera first, at most
        // the upload budget per frame.
        g.models.set_camera(self.cam.eye);
        if let Err(e) = g.models.pump(&g.ctx, &g.renderer, &self.world, &self.cam) {
            eprintln!("model streaming: {e:#}");
        }
        eo_render::hitch::timed(eo_render::hitch::Phase::PropsPump, || {
            crate::props::global_pump_live(&g.ctx, &g.renderer, &mut g.models.uploads, self.cam.eye, g.agents.sim_time, dt as f64); // props
        });
        if g.agents.opts.npc.vehicles {
            crate::props::global_set_occupied_stalls(g.agents.occupied_stalls()); // (`--npc-life`) stalls residents' cars hold
        }
        g.agents.parked = eo_render::hitch::timed(eo_render::hitch::Phase::ParkedAgents, || {
            crate::props::global_parked(g.agents.lib.as_deref(), self.cam.eye) // props
        });
        eo_render::hitch::timed(eo_render::hitch::Phase::Agents, || {
            g.agents.pump(&g.ctx, &g.renderer, crate::agents::AgentRuntime::focus_of(self.cam.eye, self.cam.forward()), dt as f64); // agents
        });
        g.audio.frame(crate::audio::FrameIn::camera(&self.cam, dt as f64, &mut g.agents, &g.renderer, &self.world.elevation)); // audio
        eo_render::hitch::timed(eo_render::hitch::Phase::CameraUpdate, || {
            g.renderer.update(&g.ctx.queue, &self.cam);
        });
        let mut enc = g.ctx.device.create_command_encoder(&Default::default());
        let (attach, resolve) = match &g.targets.msaa {
            Some(m) => (m, Some(&view)),
            None => (&view, None),
        };
        {
            let ts = g.perf.gpu_ts_begin(&g.renderer, &fg);
            eo_render::hitch::timed(eo_render::hitch::Phase::Encode, || {
                g.renderer.arm_split_finish(); // (`--split-finish`; off: nothing) its parts finish on workers
                g.renderer.encode(&mut enc, attach, resolve, &g.targets.depth, ts);
            });
        }
        if let (Some(lab), Some(smoke)) = (&self.lab, &g.smoke) {
            if lab.smoke != 0 {
                smoke.encode(&g.ctx, &mut enc, &view, &self.cam, &g.renderer.look.frame(),
                    lab.pivot, lab.seconds, [0., 1.2, 3.8][lab.smoke], None);
            }
        }
        g.perf.gpu_ts_resolve(&mut enc, &g.renderer);
        let cbs = eo_render::hitch::timed(eo_render::hitch::Phase::Finish, || g.renderer.finish_frame(enc));
        eo_render::hitch::timed(eo_render::hitch::Phase::Submit, || {
            eo_render::pace::submit(&g.ctx.queue, cbs); // counted
        });
        g.window.pre_present_notify();
        g.perf.record_render_work(&g.renderer, &fg);
        g.ctx.queue.present(frame);
        g.perf.frame_end(&g.renderer, self.cam.eye, fg);
        if !self.first_frame_reported {
            self.first_frame_reported = true;
            println!("process start -> first presented frame: {:.0} ms", self.process_start.elapsed().as_secs_f64() * 1e3);
        }
        self.fps_frames += 1;
        let el = self.fps_t.elapsed().as_secs_f32();
        if el >= 1.0 {
            if let Some(lab) = &self.lab {
                g.window.set_title(&lab.title(&g.renderer.look));
            } else {
                g.window.set_title(&format!(
                    "Earth Online native slice - {:.0} fps ({:.2} ms) - slice renderer, not the game",
                    self.fps_frames as f32 / el,
                    el * 1e3 / self.fps_frames as f32
                ));
            }
            self.fps_frames = 0;
            self.fps_t = Instant::now();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            if let Err(e) = self.init(el) {
                eprintln!("init failed: {e:#}");
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => self.resize(s.width, s.height),
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.set_looking(false);
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Right, .. } => {
                let on = !self.looking;
                self.set_looking(on);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if let Some(lab) = &mut self.lab {
                    use winit::event::MouseScrollDelta::*;
                    lab.zoom(&mut self.cam, match delta { LineDelta(_, y) => y, PixelDelta(p) => p.y as f32 / 80. });
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            let shift = self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
                            if !event.repeat && crate::devlog::handle_hotkey(code, shift, None) {
                                return;
                            }
                            if !event.repeat && let (Some(lab), Some(g)) = (&mut self.lab, &self.gfx) {
                                lab.key(&mut self.cam, code, shift, &g.renderer, &g.ctx.queue);
                                g.window.set_title(&lab.title(&g.renderer.look));
                            }
                            if code == KeyCode::Escape {
                                if self.looking {
                                    self.set_looking(false);
                                } else {
                                    el.exit();
                                }
                            }
                            if code == KeyCode::KeyF {
                                println!("camera eye {:?} yaw {:.3} pitch {:.3}", self.cam.eye, self.cam.yaw, self.cam.pitch);
                                eo_render::devlog_msg!(eo_render::devlog::Channel::App, eo_render::devlog::Level::Info, "camera eye={:?} yaw={:.3} pitch={:.3}", self.cam.eye, self.cam.yaw, self.cam.pitch);
                            }
                            self.keys.insert(code);
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.looking {
                self.cam.yaw += delta.0 as f32 * 0.0025;
                self.cam.pitch = (self.cam.pitch - delta.1 as f32 * 0.0025).clamp(-1.5, 1.5);
            }
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }
}
