//! (`--car-lamp-master`, CM6 of Docs/CAR-MATERIALS-PLAN.md section 7.1) The cars' lamps
//! from their records. CM1's frame (car_split.rs `shot`) keeps its cars' lamps dark (with
//! `--car-lamps` the night is the sky's night rig, which the bare test sky leaves at
//! zero), so this file draws its own: six vehicle bodies turned away from the camera,
//! every other one braking, the play look's lamp stack (`--car-lamps` off, the night from
//! the sun), with and without `--car-signals`; HDR target, 13 h and 21.5 h; the cars' own
//! module and the mixed one. Needs a GPU and the agent library.
//!
//! - Off, the frames are the frames drawn before the switch, byte for byte:
//!   `EO_CAR_LAMP_FRAMES_BEFORE=<dir>` compares with frames a build without the switch
//!   saved (`EO_CAR_LAMP_FRAMES_SAVE=<dir>`); without it, two draws agree.
//! - On, the lit lamps' pixels move; no pixel of the HDR target has a negative channel
//!   (every lamp colour enters the shaders inside Rec. 709, the records' colour as drawn),
//!   and by night the lit red pixels sit at that colour's Oklab hue.

use super::car_split::{H, HOURS, ONE, W, differing, frame, library, slab, vehicles};
use eo_agents::GpuAgent;
use eo_render::camera::Camera;
use eo_render::car_lamp_master::{TEXELS, with_car_lamp_master};
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::{GpuContext, GpuOptions, Renderer, wgpu};
use glam::{Quat, Vec3};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

/// The stacks drawn: (name, `--car-finish`, `--car-signals`).
const STACKS: [(&str, bool, bool); 3] = [("cars-module", true, false), ("mixed-module", false, false), ("cars-module-signals", true, true)];

/// The agent's braking flag (eo-sim `FLAG_BRAKING`, agents_types.wgsl `AG_FLAG_BRAKING`).
const BRAKING: u32 = 1;

/// One frame a time of day of six bodies seen from behind, half of them braking.
fn rears(ctx: &GpuContext, car_finish: bool, car_signals: bool) -> Vec<Vec<u8>> {
    let lib = library();
    let bodies = vehicles(lib, 6);
    assert!(!bodies.is_empty(), "the library draws vehicles");
    let cam = Camera::new(Vec3::new(0.0, 1.2, 0.0), 0.0, -0.06, W as f32 / H as f32);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish, car_signals, car_lamps: false, car_wet: false, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_finish: u8::from(car_finish), car_signals, car_lamps: 0, car_wet: 0, car_reflections: 1, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        let agents: Vec<GpuAgent> = bodies
            .iter()
            .enumerate()
            .map(|(n, &model)| {
                let x = (n as f32 - (bodies.len() as f32 - 1.0) * 0.5) * 3.0;
                let z = -10.0 - (n % 2) as f32 * 6.0;
                let rot = Quat::from_rotation_y(std::f32::consts::PI + (n as f32 - 2.5) * 0.12);
                let flags = if n % 2 == 0 { BRAKING } else { 0 };
                GpuAgent { pos: [x, 0.0, z], model, rot: rot.to_array(), color: 0xff6b6b6b + n as u32 * 0x0011_0f0d, flags, speed: 0.0, scale: 1.0, ..Default::default() }
            })
            .collect();
        r.agents.get().unwrap().upload(&ctx.queue, &agents);
        let imgs = HOURS
            .iter()
            .map(|&hour| {
                r.look.set_time_of_day(hour);
                frame(ctx, &r, &cam, 2)
            })
            .collect();
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("{e}");
        }
        imgs
    })
}

fn f16(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

/// The frame's pixels as linear Rec. 709 RGB.
fn rgb(frame: &[u8]) -> Vec<[f32; 3]> {
    frame.chunks(8).map(|p| std::array::from_fn(|k| f16(u16::from_le_bytes([p[2 * k], p[2 * k + 1]])))).collect()
}

fn lum(c: &[f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// CIE 1931 (x, y) of linear Rec. 709 (D65).
fn xy(c: [f32; 3]) -> (f32, f32) {
    let x = 0.4124 * c[0] + 0.3576 * c[1] + 0.1805 * c[2];
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let z = 0.0193 * c[0] + 0.1192 * c[1] + 0.9505 * c[2];
    let s = x + y + z;
    (x / s, y / s)
}

/// Pixels with a negative channel.
fn negative(f: &[u8]) -> usize {
    rgb(f).iter().filter(|c| c.iter().any(|&v| v < 0.0)).count()
}

fn hue(c: [f32; 3]) -> f64 {
    eo_agents::car_lamps::oklab_hue(c.map(f64::from)).0
}

/// The lamps' red pixels: red over green and blue fourfold, at least a fifth of the
/// brightest such pixel's luminance (the lit lenses, not the grey paint round them).
fn red_lit(f: &[u8]) -> Vec<[f32; 3]> {
    let reds: Vec<[f32; 3]> = rgb(f).into_iter().filter(|c| c[0] > 4.0 * c[1].max(0.0) && c[0] > 4.0 * c[2].max(0.0) && lum(c) > 0.0).collect();
    let top = reds.iter().map(lum).fold(0.0f32, f32::max);
    reds.into_iter().filter(|c| lum(c) > 0.2 * top).collect()
}

fn sum(v: &[[f32; 3]]) -> [f32; 3] {
    v.iter().fold([0.0f32; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]])
}

/// (item 6) `lamp_areas` takes the whole lens the mesh draws: each body's rear tail lens on
/// its left side (x > 0, the high-mounted stop left out as the shader leaves it out), the
/// triangles facing back projected along the axis, is the tail area within the left and
/// right lamps' difference; printed with the lens's outline seen from behind and how much
/// of it is lens.
#[test]
fn car_lamp_master_lit_lens_is_the_whole_mesh_lens() {
    let lib = library();
    let areas = eo_render::car_lamp_master::lamp_areas(lib);
    let mut checked = 0;
    for (m, model) in lib.models.iter().enumerate() {
        if model.class != eo_agents::CLASS_VEHICLE || model.meshes[0] == eo_agents::NO_MESH || areas[TEXELS * m][0] == 0.0 {
            continue;
        }
        let c = areas[TEXELS * m + 1];
        let mesh = &lib.meshes[model.meshes[0] as usize];
        let idx = &lib.indices[mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize];
        let (mut sides, mut lo, mut hi) = ([0.0f64; 2], [f64::MAX; 2], [f64::MIN; 2]);
        for t in idx.chunks_exact(3) {
            let p: Vec<[f64; 3]> = t.iter().map(|&i| lib.vertices[(mesh.base_vertex + i as i32) as usize].pos.map(f64::from)).collect();
            let mat = &lib.materials[(lib.vertices[(mesh.base_vertex + t[0] as i32) as usize].tag & 0xffff) as usize];
            let q = [0, 1, 2].map(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
            let high_stop = c[1] > 0.0 && q[0].abs() <= f64::from(c[3]) + 0.01 && q[1] >= f64::from(c[2]) - 0.01;
            if mat.flags & eo_agents::M_TAIL == 0 || q[2] > f64::from(model.center[2]) || high_stop {
                continue;
            }
            let back = -0.5 * ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]));
            if back <= 0.0 {
                continue;
            }
            sides[usize::from(q[0] <= 0.0)] += back;
            if q[0] > 0.0 {
                for v in &p {
                    for k in 0..2 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
            }
        }
        if sides[0] <= 0.0 {
            continue;
        }
        let outline = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        eprintln!(
            "car lamp master tail lens, model {m} {}: left {:.4} m^2, right {:.4}, lamp_areas {:.4}; left outline {:.3} x {:.3} m = {:.4} m^2, lens {:.0}% of it",
            lib.meta.model_names.get(m).map(String::as_str).unwrap_or("?"),
            sides[0],
            sides[1],
            areas[TEXELS * m][0],
            hi[0] - lo[0],
            hi[1] - lo[1],
            outline,
            100.0 * sides[0] / outline
        );
        let (a, l, r) = (f64::from(areas[TEXELS * m][0]), sides[0], sides[1]);
        assert!(a >= 0.999 * l.min(r.max(l * 1e-3)) && a <= 1.001 * l.max(r), "model {m}: lamp_areas {a} outside the sides' {l} and {r}");
        checked += 1;
    }
    assert!(checked >= 15, "{checked} bodies checked");
}

/// (item 6) Each body's lens luminance on the axis by lamp, cd/m^2: the record's design
/// intensity over the body's measured lens, and over it floored at FMVSS 108's least lens for
/// the lamp (agents_draw.wgsl `ag_lm_emit`, `AG_CAR_STOP_LENS_MIN_M2` ..); with the night's
/// radiance units per cd/m^2 and the drawn red: printed. Floored, no stop, turn or
/// high-mounted stop lens is over its design intensity over its least lens.
#[test]
fn car_lamp_master_lens_luminance_figures() {
    use eo_agents::car_lamps::Kind;
    let night = eo_sky::night::lamp_units_per_lux();
    let red = eo_render::car_lamp_master::emitted(Kind::Stop, 1.0);
    eprintln!(
        "car lamp master units: night {night:.5e} per cd/m^2 (day x {:.1}); red at unit luminance {red:?}; the LEDs' peak over their mean {:.3}",
        night * eo_sky::photometry::lux_per_unit(),
        2.65 / eo_render::car_lamp_master::led_mean()
    );
    let l = eo_agents::car_lamps::current();
    let cd = |k: Kind| l.number(k, "design_cd");
    let min = |k: Kind| l.number(k, "lens_area_min_m2");
    let lens = l.number(Kind::Tail, "lens_area_m2");
    let lib = library();
    let areas = eo_render::car_lamp_master::lamp_areas(lib);
    let mut floored = 0;
    for (m, model) in lib.models.iter().enumerate() {
        let (r, f) = (areas[TEXELS * m].map(f64::from), areas[TEXELS * m + 1].map(f64::from));
        if model.class != eo_agents::CLASS_VEHICLE || r.iter().chain(f.iter()).all(|&a| a == 0.0) {
            continue;
        }
        let tail = if r[0] > 0.0 { r[0] } else { lens };
        let tail_f = tail.max(if r[1] <= 0.0 { min(Kind::Stop) } else { 0.0 });
        let stop = if r[1] > 0.0 { r[1] } else { tail };
        let stop_f = (if r[1] > 0.0 { r[1] } else { tail_f }).max(min(Kind::Stop));
        let turn = if r[2] > 0.0 { r[2] } else { tail };
        let turn_f = (if r[2] > 0.0 { r[2] } else { tail_f }).max(min(Kind::TurnRear));
        let front = if f[0] > 0.0 { f[0] } else { lens };
        let front_f = front.max(min(Kind::TurnFront));
        let mut line = format!(
            "car lamp master luminance, model {m} {}: tail {:.0} -> {:.0}, stop {:.0} -> {:.0}, rear turn {:.0} -> {:.0}, front turn {:.0} -> {:.0}",
            lib.meta.model_names.get(m).map(String::as_str).unwrap_or("?"),
            cd(Kind::Tail) / tail,
            cd(Kind::Tail) / tail_f,
            cd(Kind::Stop) / stop,
            cd(Kind::Stop) / stop_f,
            cd(Kind::TurnRear) / turn,
            cd(Kind::TurnRear) / turn_f,
            cd(Kind::TurnFront) / front,
            cd(Kind::TurnFront) / front_f
        );
        let mut worst = [cd(Kind::Stop) / stop_f / (cd(Kind::Stop) / min(Kind::Stop)), turn_f.recip() * min(Kind::TurnRear), front_f.recip() * min(Kind::TurnFront)];
        if f[1] > 0.0 {
            let chmsl_f = f[1].max(min(Kind::HighMountedStop));
            line += &format!(", high-mounted stop {:.0} -> {:.0}", cd(Kind::HighMountedStop) / f[1], cd(Kind::HighMountedStop) / chmsl_f);
            worst[0] = worst[0].max(min(Kind::HighMountedStop) / chmsl_f);
        }
        eprintln!("{line} cd/m^2");
        assert!(worst.iter().all(|&w| w <= 1.0 + 1e-9), "model {m}: a lens over its design intensity over its least lens ({worst:?})");
        floored += usize::from(stop_f > stop || turn_f > turn || front_f > front);
    }
    eprintln!("car lamp master luminance: {floored} bodies have a lens floored at FMVSS 108's least");
}

/// (item 6) Each vehicle body's lit lens per lamp, measured from its mesh (group 2 binding
/// 17): printed for the plan, and where a body has a tail lens, one lamp's is between a
/// thumbnail's and a light bar's (5 cm^2 to 0.15 m^2).
#[test]
fn car_lamp_master_lit_lens_areas_come_from_the_meshes() {
    let lib = library();
    let areas = eo_render::car_lamp_master::lamp_areas(lib);
    let mut tails = vec![];
    for (m, model) in lib.models.iter().enumerate() {
        let (r, f) = (areas[TEXELS * m], areas[TEXELS * m + 1]);
        if r.iter().chain(f.iter()).all(|&a| a == 0.0) {
            continue;
        }
        eprintln!(
            "car lamp master lit lens, model {m} (radius {:.2} m): tail {:.4} stop {:.4} rear turn {:.4} reverse {:.4} front turn {:.4} m^2",
            model.radius, r[0], r[1], r[2], r[3], f[0]
        );
        if r[0] > 0.0 {
            tails.push(r[0]);
        }
    }
    // (item 7) each body's high-mounted stop lamp: a tail lens on the centre line above the others,
    // or its own stop lens (the studio cars). This library is cooked without `CookOptions::high_stop`;
    // with it, eo-agents `high_stop` gives the bodies that have none theirs, and its test checks each.
    let mut chmsl = 0;
    for (m, model) in lib.models.iter().enumerate() {
        let f = areas[TEXELS * m + 1];
        if model.class != eo_agents::CLASS_VEHICLE || areas[TEXELS * m][0] == 0.0 {
            continue;
        }
        let name = lib.meta.model_names.get(m).map(String::as_str).unwrap_or("?");
        if f[1] > 0.0 {
            chmsl += 1;
            eprintln!("car lamp master CHMSL, model {m} {name}: {:.4} m^2, from {:.2} m up, half width {:.2} m (body centre y {:.2})", f[1], f[2], f[3], model.center[1]);
            assert!(f[3] < 0.5 && f[1] < 0.05 && f[2] > model.center[1], "model {m} {name}: a CHMSL {f:?}");
        } else {
            eprintln!("car lamp master CHMSL, model {m} {name}: none among its tail lenses");
        }
    }
    eprintln!("car lamp master: {chmsl} of {} bodies with a tail lens have a CHMSL among them", tails.len());
    assert!(chmsl >= 8, "the bodies with a CHMSL among their tail lenses keep it found");
    assert!(!tails.is_empty(), "the library's vehicles have tail lenses");
    for a in &tails {
        assert!((5e-4..0.15).contains(a), "a tail lens of {a} m^2");
    }
    let mut sorted = tails.clone();
    sorted.sort_by(f32::total_cmp);
    eprintln!("car lamp master: {} bodies with a tail lens, median {:.4} m^2 (the records' 0.0125)", sorted.len(), sorted[sorted.len() / 2]);
}

/// Off: each stack's frames are the same bytes twice and, given saved frames, the saved bytes.
#[test]
fn car_lamp_master_off_draws_the_frames_drawn_before_it() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    for (stack, car_finish, car_signals) in STACKS {
        let now = with_car_lamp_master(false, || rears(&ctx, car_finish, car_signals));
        let again = with_car_lamp_master(false, || rears(&ctx, car_finish, car_signals));
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{stack}-{hour}h.hdr");
            assert!(differing(&now[n], &again[n]).is_empty(), "{name}: one build draws the same bytes twice");
            eprintln!("car lamp master off, {name}: {} red lit pixels", red_lit(&now[n]).len());
            if let Ok(dir) = std::env::var("EO_CAR_LAMP_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), &now[n]).unwrap();
            }
            if let Ok(dir) = std::env::var("EO_CAR_LAMP_FRAMES_BEFORE") {
                let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                let differ = differing(&before, &now[n]);
                eprintln!("car lamp master off, {name}: {} of {} pixels differ from the saved frame", differ.len(), now[n].len() / 8);
                assert!(differ.is_empty(), "{name}: the switch off draws the bytes drawn before it");
            }
        }
    }
}

/// On: the lamps' pixels move; no pixel is negative; by night the lit red pixels' mean
/// sits at the stop record's drawn colour's Oklab hue.
#[test]
fn car_lamp_master_lamps_read_back_at_the_records_hue() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let lamps = eo_agents::car_lamps::current();
    let drawn = lamps.get(eo_agents::car_lamps::Kind::Stop).rec709_drawn().map(|v| v as f32);
    for (stack, car_finish, car_signals) in STACKS {
        let off = with_car_lamp_master(false, || rears(&ctx, car_finish, car_signals));
        let on = with_car_lamp_master(true, || rears(&ctx, car_finish, car_signals));
        let on2 = with_car_lamp_master(true, || rears(&ctx, car_finish, car_signals));
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{stack}-{hour}h");
            assert!(differing(&on[n], &on2[n]).is_empty(), "{name}: on draws the same bytes twice");
            if let Ok(dir) = std::env::var("EO_CAR_LAMP_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}-on.hdr")), &on[n]).unwrap();
            }
            let moved = differing(&off[n], &on[n]);
            let (r_off, r_on) = (red_lit(&off[n]), red_lit(&on[n]));
            let (neg_off, neg_on) = (negative(&off[n]), negative(&on[n]));
            eprintln!(
                "car lamp master, {name}: {} pixels moved; negative pixels off {neg_off}, on {neg_on}; red lit pixels off {} (xy {:?}, Oklab hue {:.2}, mean lum {:.3}), on {} (xy {:?}, hue {:.2}, mean lum {:.3}); drawn hue {:.2}",
                moved.len(),
                r_off.len(),
                xy(sum(&r_off)),
                hue(sum(&r_off)),
                lum(&sum(&r_off)) / r_off.len().max(1) as f32,
                r_on.len(),
                xy(sum(&r_on)),
                hue(sum(&r_on)),
                lum(&sum(&r_on)) / r_on.len().max(1) as f32,
                hue(drawn),
            );
            assert_eq!(neg_on, 0, "{name}: every lamp colour in Rec. 709, no pixel goes negative");
            if *hour > 18.0 {
                assert!(!moved.is_empty(), "{name}: the switch reaches the lit lamps");
                assert!(!r_on.is_empty() && (hue(sum(&r_on)) - hue(drawn)).abs() < 2.0, "{name}: the lit red at the record's drawn hue");
            }
        }
    }
}
