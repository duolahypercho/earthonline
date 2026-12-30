//! (`--car-damage`, CM11's drawing; Docs/CAR-MATERIALS-PLAN.md 11.4) The dented cars' vertices
//! follow their crash cages in every pass that draws the car body: the colour pass and its depth
//! pre-pass (`agent_vs`), the velocity pass (`agent_vel_vs`), the sun's cascades
//! (`agent_shadow_vs`) and the lamps' shadows (`ls_agent_vs`). Only with the library's dent
//! weights (eo-agents `Library::dents`, cooked with `--car-damage`): then the agents' group 2
//! takes bindings 15 (the weights, once) and 16 (the dented cars, each frame), agents_dents.wgsl
//! joins the modules and each vertex stage is spliced to call `ag_dent` before it poses the
//! vertex. Without them nothing here is made, every module's text and every layout is as
//! before. A car with no dent costs nothing more when no drawn car is dented (a uniform bit), and
//! one load when one is.
//!
//! (CM11's marks) The colour stage reads the same blocks (binding 16 is seen by the fragment
//! stage too): `ag_shade` is spliced to call agents_marks.wgsl's `ag_mk_surface` after the cars'
//! own layers, and CM5's `ag_cg_damage` (with `--car-glass-master`) to `ag_mk_glass`. The
//! shadow, depth and velocity stages draw no marks.
//!
//! Not moved: the cars' traced copy (`--car-rt`'s scene holds LOD 1 rigid; `--dented-car-rays`,
//! agents_dents_rays.rs, gives the nearest dented cars one of their own), the far slot (LOD 3: the boxes or the
//! far body, at a distance a dent cannot be seen) and the impostors.
use eo_agents::automotive::dent_stream::{BLOCK_HEADER_ROWS, DentStream, MARK_ROWS, POINT_ROWS};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Dented cars drawn at once; past them the nearest the caller lists first are dented.
pub const MAX_DENTED: usize = 16;
/// Crash marks a car's block keeps (eo-player `MAX_HITS_PER_CAR` plus `MAX_DENTS_PER_CAR` fit).
pub const MAX_MARKS: usize = 16;
/// `AgParams::misc.z` bit 24 (agents_dents.wgsl `AG_DENTS_LIVE`).
pub const MISC_DENTS_LIVE: u32 = 1 << 24;

/// One dented car drawn this frame: its index in the uploaded agent list, its record's key and
/// revision (the block is written again only when they change), and its block
/// (eo-agents `dent_stream::car_block`).
pub struct DentDraw<'a> {
    pub agent: u32,
    pub key: u64,
    pub rev: u64,
    pub block: &'a [[u32; 4]],
}

pub struct DentGpu {
    pub weights: wgpu::Buffer,
    pub cars: wgpu::Buffer,
    /// Rows of the agent table, and each car's block room.
    table_rows: u32,
    block_rows: u32,
    state: Mutex<State>,
    /// The table matches the agents uploaded last (`set`, after each `upload`).
    valid: AtomicBool,
}

#[derive(Default)]
struct State {
    /// Each block's car: (key, revision).
    slots: [Option<(u64, u64)>; MAX_DENTED],
    /// The agents whose table word is set.
    set: Vec<u32>,
}

impl DentGpu {
    /// The buffers for `lib`'s dent weights (None without them), `mesh_count` meshes, `capacity` agents.
    pub fn new(d: &wgpu::Device, q: &wgpu::Queue, dents: Option<&DentStream>, mesh_count: usize, capacity: u32) -> Option<Self> {
        let dents = dents.filter(|s| !s.models.is_empty() && !s.weights.is_empty())?;
        let rows = dents.gpu_rows(mesh_count);
        let weights = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agent-dent-weights"),
            size: (rows.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&weights, 0, bytemuck::cast_slice(&rows));
        let points = dents.models.iter().map(|m| m.points.len()).max().unwrap_or(0);
        let block_rows = (BLOCK_HEADER_ROWS + POINT_ROWS * points + MARK_ROWS * MAX_MARKS) as u32;
        let table_rows = capacity.div_ceil(4);
        let cars = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agent-dent-cars"),
            size: (table_rows as u64 + block_rows as u64 * MAX_DENTED as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        cars.unmap(); // zeroed: no agent dented
        Some(Self { weights, cars, table_rows, block_rows, state: Mutex::default(), valid: AtomicBool::new(false) })
    }

    /// GPU bytes held: (the weights, the cars' table and blocks).
    pub fn bytes(&self) -> (u64, u64) {
        (self.weights.size(), self.cars.size())
    }

    /// The group 2 layout entries: the weights vertex-only, the cars' blocks the fragment stage's
    /// too (CM11's marks, agents_marks.wgsl).
    pub fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
        let e = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        [e(15, wgpu::ShaderStages::VERTEX), e(16, wgpu::ShaderStages::VERTEX_FRAGMENT)]
    }

    pub fn bind_entries(&self) -> [wgpu::BindGroupEntry<'_>; 2] {
        [
            wgpu::BindGroupEntry { binding: 15, resource: self.weights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: self.cars.as_entire_binding() },
        ]
    }

    /// The agent list changed (`AgentsGpu::upload`): no car is dented until `set` names them again.
    pub fn invalidate(&self) {
        self.valid.store(false, Ordering::Relaxed);
    }

    /// Whether a drawn car is dented this frame (`AgParams::misc.z` bit 24).
    pub fn live(&self) -> bool {
        self.valid.load(Ordering::Relaxed) && !self.state.lock().unwrap().set.is_empty()
    }

    /// This frame's dented cars, after the agents' upload. The first `MAX_DENTED` (the caller
    /// lists the nearest first) take a block; a block is written only when its car or record
    /// changed; the table's words of last frame's cars are cleared.
    pub fn set(&self, q: &wgpu::Queue, cars: &[DentDraw<'_>]) {
        let mut st = self.state.lock().unwrap();
        let cars = &cars[..cars.len().min(MAX_DENTED)];
        // Keep the blocks of the cars still drawn; free the rest.
        let held: Vec<Option<(u64, u64)>> = st.slots.to_vec();
        for (i, s) in held.iter().enumerate() {
            if s.is_some_and(|(key, _)| !cars.iter().any(|c| c.key == key)) {
                st.slots[i] = None;
            }
        }
        let mut words: Vec<(u32, u32)> = Vec::with_capacity(cars.len());
        for c in cars {
            let rows = c.block.len().min(self.block_rows as usize);
            if rows < c.block.len() || c.block.is_empty() {
                continue; // (a block past its room: a bigger cage than the library's)
            }
            let slot = match st.slots.iter().position(|s| s.is_some_and(|(key, _)| key == c.key)) {
                Some(i) => i,
                None => match st.slots.iter().position(Option::is_none) {
                    Some(i) => i,
                    None => continue,
                },
            };
            let first = self.table_rows + slot as u32 * self.block_rows;
            if st.slots[slot] != Some((c.key, c.rev)) {
                q.write_buffer(&self.cars, first as u64 * 16, bytemuck::cast_slice(c.block));
                st.slots[slot] = Some((c.key, c.rev));
            }
            if c.agent < self.table_rows * 4 {
                words.push((c.agent, first));
            }
        }
        // The table: last frame's words cleared, this frame's written.
        let old = std::mem::take(&mut st.set);
        for a in old {
            if !words.iter().any(|(b, _)| *b == a) {
                q.write_buffer(&self.cars, a as u64 * 4, &0u32.to_le_bytes());
            }
        }
        for &(a, first) in &words {
            q.write_buffer(&self.cars, a as u64 * 4, &first.to_le_bytes());
            st.set.push(a);
        }
        self.valid.store(true, Ordering::Relaxed);
    }
}

/// `src` with the agents' vertex stages it holds spliced to call `ag_dent` (and agents_dents.wgsl
/// appended), or None when a stage it holds does not have its splice points (then the module is
/// kept as it was: that pass draws the cars undented, and one line says so).
pub fn splice(src: &str) -> Option<String> {
    // (entry point, [(the text, its replacement, required)])
    type Cut = (&'static str, &'static str, bool);
    const VS: &[Cut] = &[
        ("    @builtin(instance_index) inst: u32,\n) -> AgOut {", "    @builtin(instance_index) inst: u32,\n    @builtin(vertex_index) ag_dent_vid: u32,\n) -> AgOut {", true),
        (
            "    let pose = ag_pose(ag_visible[inst], bind_pos, nrm, joints, weights, tag);",
            "    ag_dent(ag_visible[inst], ag_dent_vid, &bind_pos, &nrm);\n    let pose = ag_pose(ag_visible[inst], bind_pos, nrm, joints, weights, tag);",
            true,
        ),
    ];
    const SHADOW: &[Cut] = &[
        (
            "    @builtin(instance_index) inst: u32,\n) -> @builtin(position) vec4<f32> {",
            "    @builtin(instance_index) inst: u32,\n    @builtin(vertex_index) ag_dent_vid: u32,\n) -> @builtin(position) vec4<f32> {",
            true,
        ),
        (
            "    let pose = ag_pose(ag_visible[inst], pos, normal.xyz, joints, weights, tag);\n    if (SF_NPC_FADE)",
            "    var ag_dent_p = pos;\n    var ag_dent_n = normal.xyz;\n    ag_dent(ag_visible[inst], ag_dent_vid, &ag_dent_p, &ag_dent_n);\n    let pose = ag_pose(ag_visible[inst], ag_dent_p, ag_dent_n, joints, weights, tag);\n    if (SF_NPC_FADE)",
            true,
        ),
    ];
    const VEL: &[Cut] = &[
        ("    @builtin(instance_index) inst: u32,\n) -> AgVelOut {", "    @builtin(instance_index) inst: u32,\n    @builtin(vertex_index) ag_dent_vid: u32,\n) -> AgVelOut {", true),
        (
            "    let pose = ag_pose(entry, pos, normal.xyz, joints, weights, tag);",
            "    var ag_dent_p = pos;\n    var ag_dent_n = normal.xyz;\n    ag_dent(entry, ag_dent_vid, &ag_dent_p, &ag_dent_n);\n    let pose = ag_pose(entry, ag_dent_p, ag_dent_n, joints, weights, tag);",
            true,
        ),
        // (`--taa-polish`, `--motion-blur`, MetalFX) the previous frame's pose from the dented rest
        ("    prev_world = ag_prev_world(entry, pos, joints, weights, tag, pose.world, prev_world);", "    prev_world = ag_prev_world(entry, ag_dent_p, joints, weights, tag, pose.world, prev_world);", false),
    ];
    const LIGHTS: &[Cut] = &[(
        "    let pose = ag_pose(rec.payload, p, n, joints, weights, ls_vtx[w + 7u]);",
        "    var ag_dent_p = p;\n    var ag_dent_n = n;\n    ag_dent(rec.payload, iv.x, &ag_dent_p, &ag_dent_n);\n    let pose = ag_pose(rec.payload, ag_dent_p, ag_dent_n, joints, weights, ls_vtx[w + 7u]);",
        true,
    )];
    // The colour stage's place on the undented body (`rest`): a dent carries its paint, its
    // stickers and its scuffs with it. `local` less the dent's move: `local` itself, to the
    // bit, where nothing is dented. (A panel standing open: the move as if it were shut.)
    const REST: &[Cut] = &[
        ("    @location(5) @interpolate(flat) agent: u32,\n", "    @location(5) @interpolate(flat) agent: u32,\n    @location(10) rest: vec3<f32>,\n", true),
        ("    ag_dent(ag_visible[inst], ag_dent_vid, &bind_pos, &nrm);\n", "    let ag_dent_rest = bind_pos;\n    ag_dent(ag_visible[inst], ag_dent_vid, &bind_pos, &nrm);\n", true),
        ("    out.local = pose.local;\n", "    out.local = pose.local;\n    out.rest = pose.local + (ag_dent_rest - bind_pos);\n", true),
        // (`--car-decals`) a sticker's plane is on the undented body
        ("        let rel = in.local - bitcast<vec3<f32>>(t0.xyz);\n", "        let rel = in.rest - bitcast<vec3<f32>>(t0.xyz);\n", false),
    ];
    // (CM11's marks, agents_marks.wgsl) the colour stage's: the scuffs, the other car's paint and
    // the broken lamps after the cars' own surface (CM3's and CM9's layers), and the glass's
    // damage through CM5's hook (`--car-glass-master`: its pane code is compiled out without it),
    // its cracks' glints after look_light, before CM5's gain
    const MARKS: &[Cut] = &[
        ("    // CAR_DAMAGE_SURFACE\n", "    ag_mk_surface(&g, &car, in, cd, ag_is_car);\n", false),
        ("    let dmg = ag_cg_damage(a, local, screen);", "    let dmg = ag_mk_glass(k, in.agent, local, nout, screen, fr.z < 0.5 || near, cg, fr, max(d.px, 0.0015 * distance(in.world, frame.cam_pos.xyz)));", false),
        ("    let cg_fog = look.fog_color.xyz * ag_car_fog(in.world, g.m);", "    c = ag_mk_glints(c, in.agent, g, in.world, vec2<f32>(AG_MK_OPEN_SKY));\n    let cg_fog = look.fog_color.xyz * ag_car_fog(in.world, g.m);", false),
    ];
    // (entry point, its cuts, whether they are the marks')
    let stages: [(&str, &[Cut], bool); 5] = [("fn agent_vs(", VS, false), ("fn agent_shadow_vs(", SHADOW, false), ("fn agent_vel_vs(", VEL, false), ("fn ls_agent_vs(", LIGHTS, false), ("fn ag_shade(", MARKS, true)];
    let mut out = src.to_owned();
    let mut spliced = 0;
    let rest = src.contains("fn agent_vs(") && src.contains("fn ag_shade(");
    let mut marks = false;
    for (stage, cuts, of_marks) in stages {
        if !src.contains(stage) {
            continue;
        }
        for (from, to, required) in cuts {
            match out.matches(from).count() {
                1 => {
                    out = out.replacen(from, to, 1);
                    marks |= of_marks;
                }
                0 if !required => {}
                n => {
                    eprintln!("car dents: {stage}..) has {n} of a splice point; that pass draws the cars undented");
                    return None;
                }
            }
        }
        spliced += usize::from(!of_marks);
    }
    if rest {
        for (from, to, required) in REST {
            match out.matches(from).count() {
                1 => out = out.replacen(from, to, 1),
                0 if !required => {}
                n => {
                    eprintln!("car dents: the colour stage has {n} of a splice point of its undented place; that pass draws the cars undented");
                    return None;
                }
            }
        }
    }
    if spliced == 0 {
        return None;
    }
    // a bent front wheel: in the pose, after its spin and steer
    const WHEEL_AT: &str = "            p = q + piv;\n            n = qn;\n";
    if out.matches(WHEEL_AT).count() == 1 {
        out = out.replacen(WHEEL_AT, "            ag_dent_wheel(entry, wi, piv, &q, &qn);\n            p = q + piv;\n            n = qn;\n", 1);
    } else {
        eprintln!("car dents: the pose's wheel is not where it was; a hit bends no wheel");
    }
    // (the cracks' glints) the open sky over the glass and the garages' light as look_light left
    // them, where the module has them (`--enclosed-light`'s portals, `--ref-lookdev`'s garages)
    if out.contains("AG_MK_OPEN_SKY") {
        let sky = if out.contains("var<private> lk_outdoor_visibility") { "lk_outdoor_visibility" } else { "1.0" };
        let lit = if out.contains("var<private> gl_e_last") && out.contains("const SF_REF_LOOKDEV") { "select(1.0, gl_e_last, SF_REF_LOOKDEV)" } else { "1.0" };
        out = out.replacen("AG_MK_OPEN_SKY", &format!("{sky} * {lit}, {lit}"), 1);
    }
    out.push('\n');
    out.push_str(&crate::wgsl!("agents_dents.wgsl"));
    if marks {
        out.push('\n');
        let text = crate::wgsl!("agents_marks.wgsl");
        out.push_str(&if rest { text.replacen("    let p = in.local;", "    let p = in.rest;", 1) } else { text.to_string() });
    }
    Some(out)
}

/// `src` spliced when `on` (and its stages have their splice points), else as it was.
pub fn splice_if(src: String, on: bool) -> String {
    if !on {
        return src;
    }
    splice(&src).unwrap_or(src)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each agent vertex stage's splice points are in its shader once, and the spliced modules
    /// are valid WGSL (naga), so `--car-damage` cannot quietly leave a pass undented.
    #[test]
    fn car_dents_splice_every_agent_vertex_stage() {
        let types = crate::wgsl!("agents_types.wgsl");
        let common = crate::wgsl!("agents_common.wgsl");
        let shadow = format!("{types}\n{common}\n{}", crate::wgsl!("agents_shadow.wgsl"));
        let spliced = splice(&shadow).expect("the sun shadow stage");
        assert!(spliced.contains("ag_dent(ag_visible[inst], ag_dent_vid, &ag_dent_p, &ag_dent_n);"));
        assert!(spliced.contains("ag_dent_wheel(entry, wi, piv, &q, &qn);"), "a bent wheel is posed");
        let module = wgpu::naga::front::wgsl::parse_str(&spliced).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&spliced)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("the spliced shadow module: {e:?}"));
        for name in ["agents_draw.wgsl", "sky_velocity.wgsl", "light_shadow_agents.wgsl"] {
            let text = match name {
                "agents_draw.wgsl" => crate::wgsl!("agents_draw.wgsl"),
                "sky_velocity.wgsl" => crate::wgsl!("sky_velocity.wgsl"),
                _ => crate::wgsl!("light_shadow_agents.wgsl"),
            };
            let stage = ["fn agent_vs(", "fn agent_vel_vs(", "fn ls_agent_vs("].into_iter().find(|s| text.contains(s)).unwrap();
            let out = splice(text).unwrap_or_else(|| panic!("{name}: its splice points"));
            assert_eq!(out.matches("ag_dent(").count(), 2, "{name}: one call and the function ({stage})");
        }
        let head = format!("const AG_DENT_HEAD: u32 = {BLOCK_HEADER_ROWS}u;");
        assert!(crate::wgsl!("agents_dents.wgsl").contains(&head), "the shader reads the block's header as eo-agents writes it: {head}");
        // (CM11's marks) the colour stage's call after the cars' surface, CM5's glass hook (with
        // `--car-glass-master`'s code in the module), and the marks as eo-agents writes them
        let draw = crate::wgsl!("agents_draw.wgsl");
        let out = splice(draw).unwrap();
        assert!(out.contains("    // CAR_DECALS_SURFACE\n    ag_mk_surface(&g, &car, in, cd, ag_is_car);\n"), "after CM9's layer");
        assert!(out.contains("let dmg = ag_mk_glass(k, in.agent, local, nout, screen, fr.z < 0.5 || near, cg, fr, max(d.px, 0.0015 * distance(in.world, frame.cam_pos.xyz)));") && !out.contains("ag_cg_damage(a, local, screen)"));
        // (the cracks' glints after look_light, before CM5's gain; the open sky's share filled in)
        assert!(out.contains("    c = ag_mk_glints(c, in.agent, g, in.world, vec2<f32>(") && out.contains("));\n    let cg_fog = look.fog_color.xyz * ag_car_fog(in.world, g.m);") && !out.contains("AG_MK_OPEN_SKY"));
        assert_eq!(out.matches("fn ag_mk_surface(").count(), 1);
        let marks = crate::wgsl!("agents_marks.wgsl");
        assert!(marks.contains(&format!("const AG_MK_ROWS: u32 = {MARK_ROWS}u;")) && marks.contains(&format!("const AG_MK_MAX: u32 = {MAX_MARKS}u;")));
        assert!(marks.contains(&format!("const AG_MK_DENT: u32 = {}u;", eo_agents::feed::MARK_DENT)));
        assert!(!splice(&shadow).unwrap().contains("fn ag_mk_surface("), "no colour stage: no marks");
        assert!(splice("fn other_vs() {}").is_none(), "no agent stage: nothing to splice");
        assert_eq!(splice_if(shadow.clone(), false), shadow, "off: the module's text as before");
    }

    /// (CM11's marks) The cars' colour module spliced (the dents, the marks, CM5's glass hook and
    /// the cracks' glints, with `--car-glass-master`'s blocks in) is valid WGSL (naga), in the
    /// cars' pipeline and the mixed one.
    #[test]
    fn car_marks_splice_validates_the_draw_module() {
        let f = crate::look::ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_lamps: true, car_wet: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            // (the glass switch's blocks kept whatever it says: their markers negated, as
            // agents.rs `car_glass_text`)
            let raw = crate::wgsl!("agents_draw.wgsl").replace("// sf:CAR_GLASS+", "// sf:!CAR_GLASS+").replace("// sf:CAR_GLASS-", "// sf:!CAR_GLASS-");
            let draw = crate::car_records::apply(crate::look::sf_select(&raw));
            for pipe in ["0u", "1u"] {
                let src = format!(
                    "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    crate::agents::agents_city_source(),
                    crate::agents::people_shading_wgsl(),
                    crate::agents::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    draw,
                    crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
                )
                .replacen("const AG_PIPE: u32 = 0u;", &format!("const AG_PIPE: u32 = {pipe};"), 1);
                let out = splice(&src).expect("the draw module's splice points");
                assert!(out.contains("ag_mk_glass(k, in.agent, local, nout,") && out.contains("c = ag_mk_glints(c, in.agent, g, in.world,"), "AG_PIPE {pipe}: the glass hook and the glints");
                let module = wgpu::naga::front::wgsl::parse_str(&out).unwrap_or_else(|e| panic!("AG_PIPE {pipe}: {}", e.emit_to_string(&out)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("AG_PIPE {pipe}, the spliced draw module: {e:?}"));
                // a crack counts as its own width however far the eye is: as many pixels wide as
                // the shader draws it, times the share it keeps (`ag_mk_glass`)
                let shader = crate::wgsl_cpu::Shader::new(module);
                let (crack, step) = (shader.named("AG_MK_CRACK_W_M").f(), 2e-5);
                for px in [0.0003, 0.001, 0.004, 0.012f32] {
                    let w = crack.max(px);
                    let line = |i: i32| shader.call("ag_mk_crack", vec![crate::wgsl_cpu::V::F((i as f32 * step).abs()), crate::wgsl_cpu::V::F(w)]).unwrap().f();
                    let wide: f32 = (-900..=900).map(line).sum::<f32>() * step * (crack / w);
                    assert!((wide - crack).abs() < 0.03 * crack, "a pixel of {px} m: {wide} m for {crack}");
                }
            }
        });
    }
}
