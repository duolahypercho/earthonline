//! Bounded, opt-in provenance from the actual forward cache gather.
//! One invocation owns each sampled record. No ray or gather is repeated.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use crate::rt_scene::RtScene;

const MAX: usize = 32;
const HEAD: usize = 16;
const CASCADE_WORDS: usize = 8;
const TAP_WORDS: usize = 19;
const TAP_BASE: usize = HEAD + 3 * CASCADE_WORDS;
const ROW_WORDS: usize = TAP_BASE + 24 * TAP_WORDS;
pub(super) const BYTES: u64 = (MAX * ROW_WORDS * 4) as u64;

pub(super) fn enabled(record: bool) -> bool {
    record && std::env::var("EO_LF_SUPPORT_SAMPLES").as_deref() == Ok("1")
}

// Reject an unavailable probe without changing the scene or its regular feed.
pub(super) fn unsupported(native: bool, limits: &wgpu::Limits) -> Option<&'static str> {
    if !native { return Some("requires native radiance cache"); }
    if limits.max_storage_buffers_per_shader_stage < 13
        || limits.max_uniform_buffers_per_shader_stage < 6
        || limits.max_bindings_per_bind_group < 7
        || u64::from(limits.max_storage_buffer_binding_size) < BYTES
        || u64::from(limits.max_uniform_buffer_binding_size) < std::mem::size_of::<Control>() as u64 {
        return Some("device cannot bind probe buffers");
    }
    None
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Control {
    bounds: [u32; 4],
    points: [[u32; 4]; MAX],
}

pub(super) struct Buffers {
    pub control: wgpu::Buffer,
    pub output: wgpu::Buffer,
}

impl Buffers {
    pub fn new(d: &wgpu::Device) -> Self {
        Self {
            control: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf-support-positions"),
                size: std::mem::size_of::<Control>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            output: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lf-support-corners"),
                size: BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    pub fn bytes(&self) -> u64 { self.control.size() + self.output.size() }

    pub fn prepare(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
                   uv: Vec<[f32; 2]>, active: [u32; 4], scene: &RtScene) -> Samples {
        assert!(uv.len() <= MAX && uv.iter().flatten().all(|x| (0.0..=1.0).contains(x)),
                "invalid bounded light-field sample coordinates");
        let (unique, indices) = pixels(&uv, active);
        let mut control = Control { bounds: [unique.len() as u32, 0, u32::MAX, 0], points: [[0; 4]; MAX] };
        for (i, xy) in unique.iter().enumerate() {
            control.bounds[2] = control.bounds[2].min(xy[1]);
            control.bounds[3] = control.bounds[3].max(xy[1]);
            control.points[i][..2].copy_from_slice(xy);
        }
        queue.write_buffer(&self.control, 0, bytemuck::bytes_of(&control));
        enc.clear_buffer(&self.output, 0, None);
        Samples { uv, unique, indices, player: scene.player_skin_witness() }
    }
}

fn pixels(uv: &[[f32; 2]], [w, h, _, _]: [u32; 4]) -> (Vec<[u32; 2]>, Vec<usize>) {
    let mut unique = Vec::new();
    let indices = uv.iter().map(|p| {
        let xy = [(p[0] * w as f32).round() as u32, (p[1] * h as f32).round() as u32];
        let xy = [xy[0].min(w - 1), xy[1].min(h - 1)];
        match unique.iter().position(|v| *v == xy) {
            Some(i) => i,
            None => {
                unique.push(xy);
                unique.len() - 1
            }
        }
    }).collect();
    (unique, indices)
}

pub(super) struct Samples {
    uv: Vec<[f32; 2]>,
    unique: Vec<[u32; 2]>,
    indices: Vec<usize>,
    player: Option<Value>,
}

fn number(word: u32) -> Result<f32> {
    let value = f32::from_bits(word);
    ensure!(value.is_finite(), "nonfinite LF support value");
    Ok(value)
}

fn xyz(words: &[u32]) -> Result<[f32; 3]> {
    Ok([number(words[0])?, number(words[1])?, number(words[2])?])
}

impl Samples {
    pub fn report(&self, bytes: &[u8], frame: u32, uv: &[[f32; 2]], producer: &Value) -> Result<Value> {
        ensure!(self.uv.as_slice() == uv && bytes.len() == BYTES as usize, "LF support coordinates or buffer changed");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut rows = Vec::new();
        for (i, xy) in self.unique.iter().enumerate() {
            let row = &words[i * ROW_WORDS..(i + 1) * ROW_WORDS];
            ensure!(row[0] == 1 + (frame & 0xffffff) && row[13] == frame && row[1..3] == xy[..],
                    "stale LF support sample at {xy:?}");
            let status = row[3];
            ensure!(matches!(status, 1 | 2), "missing LF support receiver");
            let depth = number(row[4])?;
            let confidence = number(row[11])?;
            let weight = number(row[12])?;
            ensure!(depth >= 0. && confidence >= 0. && weight >= 0. && (status == 1) == (depth == 0.),
                    "invalid LF support receiver");
            let mut cascades = Vec::new();
            let mut published = 0;
            let mut connected = 0;
            let mut admitted = 0;
            for c in 0..3 {
                let ch = &row[HEAD + c * CASCADE_WORDS..HEAD + (c + 1) * CASCADE_WORDS];
                let label = match ch[0] {
                    0 => "unvisited", 1 => "no-spacing", 2 => "outside-grid",
                    4 => "insufficient-weight", 5 => "accepted",
                    _ => anyhow::bail!("invalid LF support cascade stage"),
                };
                let mut taps = Vec::new();
                let mut counts = [0u32; 5];
                for tap in 0..8 {
                    let b = TAP_BASE + (c * 8 + tap) * TAP_WORDS;
                    let tr = &row[b..b + TAP_WORDS];
                    if matches!(ch[0], 0 | 1 | 2) {
                        ensure!(tr[0] == 0, "unexpected LF support corner");
                        continue;
                    }
                    let stage = match tr[0] {
                        1 => "unpublished", 2 => "blocked", 3 => "missing-moments",
                        4 => "missing-irradiance", 5 => "admitted",
                        _ => anyhow::bail!("invalid LF support corner stage"),
                    };
                    counts[(tr[0] - 1) as usize] += 1;
                    let query = tr[9];
                    let hit = tr[10];
                    ensure!(query <= 2 && hit <= 2 && (tr[0] == 1) == (query == 0)
                            && (tr[0] == 2) == (hit != 0) && (hit == 0 || query == 1),
                            "inconsistent LF support ray");
                    let span = number(tr[7])?;
                    let t = number(tr[8])?;
                    ensure!(span >= 0. && t >= 0. && (hit == 0 || t <= span), "invalid LF support segment distance");
                    let blocker = match hit {
                        0 => Value::Null,
                        1 => json!({
                            "kind": "triangle", "t_m": t,
                            "instance_index": tr[11], "instance_custom_data": tr[12],
                            "geometry_index": tr[13], "primitive_index": tr[14],
                            "geo_base": tr[15], "dynamic_kind": tr[16],
                            "winding_dot_ray": if tr[18] == 1 { Some(number(tr[17])?) } else { None },
                        }),
                        2 => json!({"kind":"analytic-water","t_m":t}),
                        _ => unreachable!(),
                    };
                    taps.push(json!({
                        "corner": tap, "toroidal_slot": &tr[1..4], "stage": stage,
                        "published_flag": number(tr[4])?, "trilinear_weight": number(tr[5])?,
                        "admitted_weight": number(tr[6])?, "query": query,
                        "span_m": span, "blocker": blocker,
                    }));
                }
                let cp = counts[1..].iter().sum::<u32>();
                let cc = counts[2..].iter().sum::<u32>();
                published += cp;
                connected += cc;
                admitted += counts[4];
                cascades.push(json!({
                    "cascade":c,"stage":label,"coverage_edge":number(ch[1])?,
                    "total_weight":number(ch[2])?,"valid_trilinear_weight":number(ch[3])?,
                    "confidence":number(ch[4])?,"spacing_m":number(ch[5])?,
                    "published":cp,"connected":cc,"admitted":counts[4],
                    "outcomes":counts,"taps":taps,
                }));
            }
            if status == 1 { ensure!(cascades.iter().all(|c| c["stage"] == "unvisited"), "sky sampled cache"); }
            rows.push(json!({
                "ao_pixel":xy,"depth_pixel":[2 * xy[0], 2 * xy[1]],
                "stage":if status == 1 {"sky"} else {"gather"},
                "reverse_z":depth,"world":if status == 1 {None} else {Some(xyz(&row[5..8])?)},
                "normal":if status == 1 {None} else {Some(xyz(&row[8..11])?)},
                "confidence":confidence,"weight":weight,"published":published,"connected":connected,
                "admitted":admitted,"cascades":cascades,
            }));
        }
        let parent = producer["samples"].as_array().ok_or_else(|| anyhow::anyhow!("missing LF producer samples"))?;
        ensure!(parent.len() == self.indices.len(), "LF support parent sample count changed");
        let mut samples = Vec::new();
        for (i, key) in self.indices.iter().enumerate() {
            let mut row = rows[*key].clone();
            ensure!(row["ao_pixel"] == parent[i]["ao_pixel"] &&
                    row["reverse_z"] == parent[i]["reverse_z"] &&
                    row["confidence"] == parent[i]["confidence"] &&
                    row["weight"] == parent[i]["weight"], "LF support does not match winning producer");
            row["uv"] = json!(self.uv[i]);
            samples.push(row);
        }
        Ok(json!({
            "scope":"Actual forward-cache gather; blocker identities are TLAS custom data, not raster ownership. Winding dot is geometric triangle orientation for person hits; it does not prove receiver self-exit.",
            "cache_frame":frame,"player_skin_witness":self.player,"unique_pixels":self.unique.len(),
            "status":if self.uv.is_empty() {"no_samples"} else {"recorded"},"samples":samples,
        }))
    }
}

const DIAG_WGSL: &str = include_str!("support.wgsl");

fn one(s: &mut String, old: &str, new: &str) {
    assert_eq!(s.matches(old).count(), 1, "LF support shader source drift: {old}");
    *s = s.replacen(old, new, 1);
}

/// Decorate only this assembled diagnostic shader, after the original scene
/// source has expanded the existing visibility ray. No shared consumer changes.
pub(super) fn shader_source(mut s: String, guard: bool) -> String {
    one(&mut s, "// lc:member", "lf_support_owner: vec4u, lf_support_extra: vec4u, lf_support_facing_valid: bool,");
    one(&mut s, "// lc:owner", r#"
    if (lf_support_row != LF_SUPPORT_NO) {
        r.lf_support_owner = vec4u(h.instance_index, h.instance_custom_data, h.geometry_index, h.primitive_index);
        r.lf_support_extra.x = 1u;
        r.lf_support_extra.y = h.instance_custom_data;
        if ((h.instance_custom_data & RT_DYN_BIT) != 0u && (h.instance_custom_data & RT_LEAF_BIT) == 0u) {
            let ib = (h.instance_custom_data & 0x7fffffu) * RT_DYN_INST_WORDS;
            let geo = rt_dyn[ib + 4u];
            let kind = rt_dyn[ib + 5u];
            r.lf_support_extra.y = geo;
            r.lf_support_extra.z = kind;
            if (kind == RT_DYN_KIND_PERSON) {
                let gb = RT_DYN_GEO_BASE_W + (geo + h.geometry_index) * RT_DYN_GEO_WORDS;
                let ia = RT_DYN_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * h.primitive_index;
                let vb = rt_dyn[gb];
                let p0 = rt_dyn_vpos(vb + rt_dyn[ia]);
                let p1 = rt_dyn_vpos(vb + rt_dyn[ia + 1u]);
                let p2 = rt_dyn_vpos(vb + rt_dyn[ia + 2u]);
                let geom = rt_dynamic_normal(cross(p1 - p0, p2 - p0), h.object_to_world, h.world_to_object, kind);
                let n2 = dot(geom, geom);
                if (n2 > 1e-20) {
                    r.lf_support_extra.w = bitcast<u32>(dot(geom * inverseSqrt(n2), d));
                    r.lf_support_facing_valid = true;
                }
            }
        }
    }
    "#);
    one(&mut s, "r.t = t_w;\n                if (t_w < distance_only_before)",
        "r.t = t_w;\n                if (lf_support_row != LF_SUPPORT_NO) { r.lf_support_extra.x = 2u; }\n                if (t_w < distance_only_before)");
    one(&mut s, "if(span<=1e-5){return true;}", "if(span<=1e-5){lf_support_empty_ray(span);return true;}");
    one(&mut s, "return !rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.).hit;",
        "let blocker = rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.); lf_support_ray(span, blocker); return !blocker.hit;");
    one(&mut s, "if (!(os.w>0.)) {return vec4f(0.);}",
        "if (!(os.w>0.)) {lf_support_cascade(c,1u,0.,0.,0.,0.,0.);return vec4f(0.);}");
    one(&mut s, "if (coverage<=0.) {return vec4f(0.);}",
        "if (coverage<=0.) {lf_support_cascade(c,2u,coverage,0.,0.,0.,os.w);return vec4f(0.);}");
    one(&mut s, "if(state.w<.5){continue;}", "if (lf_support_row != LF_SUPPORT_NO) { lf_support_corner(c,i,slot,state.w,lrc_weight(f,q)); } if(state.w<.5){continue;}");
    let connection = if guard {"if(!lrc_connected(world+normal*lf_receiver_start(),pos)){continue;}"} else {"if(!lrc_connected(world,pos)){continue;}"};
    one(&mut s, connection, &connection.replace("{continue;}", "{lf_support_stage(2u,0.);continue;}"));
    one(&mut s, "if(!(moments.w>0.)){continue;}", "if(!(moments.w>0.)){lf_support_stage(3u,0.);continue;}");
    one(&mut s, "if(!(sample.w>0.)){continue;}", "if(!(sample.w>0.)){lf_support_stage(4u,0.);continue;}");
    one(&mut s, "let weight=tri*lrc_weighted_visibility(pos-world,normal,dist/os.w,moments);",
        "let weight=tri*lrc_weighted_visibility(pos-world,normal,dist/os.w,moments); lf_support_stage(5u,weight);");
    one(&mut s, "if(total<.0001*8.*1.5){return vec4f(0.);}",
        "if(total<.0001*8.*1.5){lf_support_cascade(c,4u,coverage,total,valid,0.,os.w);return vec4f(0.);}");
    one(&mut s, "return vec4f(normalized*normalized,clamp(coverage*valid,0.,1.));",
        "lf_support_cascade(c,5u,coverage,total,valid,clamp(coverage*valid,0.,1.),os.w); return vec4f(normalized*normalized,clamp(coverage*valid,0.,1.));");
    one(&mut s, "let c = lf_pos(px);", "let c = lf_pos(px); lf_support_begin(hp,c.w);");
    one(&mut s, "let n = lf_normal(px, c.xyz);", "let n = lf_normal(px, c.xyz); lf_support_surface(c.xyz + lf.cam.xyz,n);");
    one(&mut s, "let w = clamp(e.a, 0.0, 1.0) * lf.params.x;",
        "let w = clamp(e.a, 0.0, 1.0) * lf.params.x; lf_support_finish(e.a,w);");
    s.push('\n');
    s.push_str(DIAG_WGSL);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_pixel_centres_are_unique_and_clamped() {
        // Coordinates are AO texels. Odd raster pixels round on the AO grid.
        let uv = [[0., 0.], [1. / 8., 1. / 4.], [2. / 8., 2. / 4.], [1., 1.]];
        let (unique, map) = pixels(&uv, [4, 2, 8, 4]);
        assert_eq!(unique, [[0, 0], [1, 1], [3, 1]]);
        assert_eq!(map, [0, 1, 1, 2]);
        assert_eq!(std::mem::size_of::<Control>(), 528);
        assert_eq!(BYTES, 63_488);
        assert_eq!(crate::radiance_cache::CASCADES, 3);
        let mut l = wgpu::Limits::default();
        l.max_storage_buffers_per_shader_stage = 13;
        l.max_uniform_buffers_per_shader_stage = 6;
        assert!(unsupported(false, &l).is_some());
        assert!(unsupported(true, &l).is_none());
        l.max_storage_buffers_per_shader_stage = 12;
        assert!(unsupported(true, &l).is_some());
    }

    #[test]
    fn support_receipt_checks_stamps_and_distinguishes_visibility() {
        let samples = Samples { uv: vec![[0.5, 0.5]], unique: vec![[8, 4]], indices: vec![0], player: None };
        let mut words = vec![0u32; MAX * ROW_WORDS];
        words[0] = 8;
        words[1..3].copy_from_slice(&[8, 4]);
        words[3] = 2;
        words[4] = 0.5f32.to_bits();
        words[11] = 0.25f32.to_bits();
        words[12] = 0.25f32.to_bits();
        words[13] = 7;
        words[HEAD] = 5;
        for tap in 0..8 {
            let at = TAP_BASE + tap * TAP_WORDS;
            words[at] = 1;
        }
        let blocked = TAP_BASE + TAP_WORDS;
        words[blocked] = 2;
        words[blocked + 7] = 2f32.to_bits();
        words[blocked + 8] = 0.04f32.to_bits();
        words[blocked + 9] = 1;
        words[blocked + 10] = 1;
        words[blocked + 11] = 123;
        let admitted = TAP_BASE + 2 * TAP_WORDS;
        words[admitted] = 5;
        words[admitted + 9] = 1;
        let producer = json!({"samples":[{"ao_pixel":[8,4],"reverse_z":0.5f32,"confidence":0.25f32,"weight":0.25f32}]});
        let bytes = |w: &[u32]| w.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
        let r = samples.report(&bytes(&words), 7, &[[0.5,0.5]], &producer).unwrap();
        assert_eq!(r["samples"][0]["published"], 2);
        assert_eq!(r["samples"][0]["connected"], 1);
        assert_eq!(r["samples"][0]["admitted"], 1);
        assert_eq!(r["samples"][0]["cascades"][0]["taps"][1]["blocker"]["instance_index"], 123);
        assert!(samples.report(&bytes(&words), 8, &[[0.5,0.5]], &producer).is_err());
        words[blocked + 10] = 0;
        assert!(samples.report(&bytes(&words), 7, &[[0.5,0.5]], &producer).is_err());
    }
}
