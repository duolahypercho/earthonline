//! Bounded, opt-in provenance from the actual forward cache gather.
//! One invocation owns each sampled record. The optional exit probe
//! adds only camera and continuation queries on those same records.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use crate::rt_scene::RtScene;

const MAX: usize = 32;
const HEAD: usize = 16;
const CASCADE_WORDS: usize = 8;
const TAP_WORDS: usize = 19;
const TAP_BASE: usize = HEAD + 3 * CASCADE_WORDS;
const ROW_WORDS: usize = TAP_BASE + 24 * TAP_WORDS;
const BASE_WORDS: usize = MAX * ROW_WORDS;
const EXIT_KEY: usize = 20;
const EXIT_HEAD: usize = 44;
const EXIT_TAP: usize = 16;
const EXIT_ROW: usize = EXIT_HEAD + 24 * EXIT_TAP;
pub(super) const BYTES: u64 = ((BASE_WORDS + MAX * EXIT_ROW) * 4) as u64;

// Only consulted for an already enabled support probe. Freeze the source
// permutation and control interpretation together, even across a resize.
fn exit_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EO_LF_EXIT_PROBE").as_deref() == Ok("1"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExitKey([u32; EXIT_KEY]);

impl ExitKey {
    // Consume the current TLAS publication captured by RtScene at encode.
    // A player camera selection, upgrade request or person kind alone is
    // insufficient. Both mesh sources can supply the ordinary player.
    fn from_submission(p: &Value) -> Option<Self> {
        use crate::rt_scene::{DYN_INST_CAP, MAX_INSTANCES, RT_DYN_KIND_PERSON,
            decode_dyn_custom_data, encode_dyn_custom_data};
        let source = match p["subject_origin"].as_str()? {
            "ordinary_agent_mesh" => 1,
            "live_palette" => 2,
            _ => return None,
        };
        let rt = p["rt_scene_frame"].as_u64()?;
        let stamp = &p["stamp"];
        let stamps = [rt, stamp["epoch"].as_u64()?, stamp["frame"].as_u64()?,
            stamp["upload"].as_u64()?, stamp["palette_upload"].as_u64()?];
        if rt != p["last_tlas_frame"].as_u64()? || stamps[..4].contains(&0)
            || (source == 2 && stamps[4] == 0) { return None; }

        let t = &p["trace"];
        let field = |k: &str| u32::try_from(t[k].as_u64()?).ok();
        let agent = field("agent_index")?;
        let model = field("model")?;
        let lod = field("lod")?;
        let slot = field("slot")?;
        let instance = field("instance_index")?;
        let custom = field("instance_custom_data")?;
        let dynamic = decode_dyn_custom_data(custom)?;
        let geo = field("geo_base")?;
        let triangles = field("triangles")?;
        let indices = field("indices")?;
        let first = field("first_index")?;
        let vertices = field("vertices")?;
        let picks = p["picks"].as_array()?;
        let position = t["position"].as_array()?;
        if picks.len() > crate::rt_match::SKIN_SLOTS || !picks.contains(t)
            || picks.iter().filter(|q| q["agent_index"] == t["agent_index"]
                || q["instance_index"] == t["instance_index"] || q["slot"] == t["slot"]
                || q["instance_custom_data"] == t["instance_custom_data"]).count() != 1
            || ["agent_index", "model", "position"].iter().any(|&k| p["player"][k] != t[k])
            || position.len() != 3 || !position.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
            || lod > 1 || slot as usize >= crate::rt_match::SKIN_SLOTS
            || geo as usize != crate::rt_match::SKIN_GEO_FIRST + slot as usize
            || field("kind")? != RT_DYN_KIND_PERSON || field("geometry_index")? != 0
            || field("live_hero_vertices")? != 0 || instance >= MAX_INSTANCES
            || dynamic as usize >= DYN_INST_CAP || custom != encode_dyn_custom_data(dynamic)
            || instance < dynamic || triangles == 0 || triangles.checked_mul(3)? != indices
            || first.checked_add(indices).is_none() || vertices == 0
            || u64::from(vertices) * 5 + u64::from(indices) > crate::rt_match::SKIN_REGION_WORDS as u64 {
            return None;
        }
        let mut key = [0; EXIT_KEY];
        key[..10].copy_from_slice(&[instance, custom, geo, triangles, source, agent, model, lod, first, vertices]);
        for (pair, stamp) in key[10..].chunks_exact_mut(2).zip(stamps) {
            pair.copy_from_slice(&[stamp as u32, (stamp >> 32) as u32]);
        }
        Some(Self(key))
    }

    fn owns(&self, hit: &[u32]) -> bool {
        hit[0] == 1 && hit[2] == self.0[0] && hit[3] == self.0[1] && hit[4] == 0
            && hit[5] < self.0[3] && hit[6] == self.0[2] && hit[7] == crate::rt_scene::RT_DYN_KIND_PERSON
    }
}

pub(super) fn enabled(record: bool) -> bool {
    record && std::env::var("EO_LF_SUPPORT_SAMPLES").as_deref() == Ok("1")
}

// Reject an unavailable probe without changing the scene or its regular feed.
pub(super) fn unsupported(native: bool, limits: &wgpu::Limits) -> Option<&'static str> {
    if !native { return Some("requires native radiance cache"); }
    if limits.max_storage_buffers_per_shader_stage < 13
        || limits.max_uniform_buffers_per_shader_stage < 6
        || limits.max_bindings_per_bind_group < 7
        || limits.max_buffer_size < BYTES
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
        let player = scene.player_skin_witness();
        let exit = exit_enabled();
        if exit {
            control.bounds[1] = 1;
            if let Some(key) = player.as_ref().and_then(ExitKey::from_submission) {
                control.bounds[1] = 2;
                // Only xy participates in addressing a selected producer.
                for (point, pair) in control.points.iter_mut().zip(key.0.chunks_exact(2)) {
                    point[2..].copy_from_slice(pair);
                }
            }
        }
        queue.write_buffer(&self.control, 0, bytemuck::bytes_of(&control));
        enc.clear_buffer(&self.output, 0, None);
        Samples { uv, unique, indices, player, exit }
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
    exit: bool,
}

fn number(word: u32) -> Result<f32> {
    let value = f32::from_bits(word);
    ensure!(value.is_finite(), "nonfinite LF support value");
    Ok(value)
}

fn xyz(words: &[u32]) -> Result<[f32; 3]> {
    Ok([number(words[0])?, number(words[1])?, number(words[2])?])
}

fn exit_cosine(bits: u32) -> Result<f32> {
    let x = number(bits)?;
    ensure!(x.abs() <= 1.001, "invalid LF exit cosine");
    Ok(x)
}

fn exit_projection(words: &[u32], player: bool, winding: Option<f32>) -> Result<Value> {
    let level = words[6];
    ensure!(level <= 2 && (level != 0) == (player && winding.is_some()), "LF exit normal owner mismatch");
    let mut out = json!({"player_hit":player, "receiver_dot_ray":exit_cosine(words[1])?});
    if level != 0 {
        out["winding_dot_receiver"] = json!(exit_cosine(words[2])?);
        out["winding_dot_ray"] = json!(winding);
    }
    if level == 2 {
        out["posed_dot_receiver"] = json!(exit_cosine(words[3])?);
        out["posed_dot_ray"] = json!(exit_cosine(words[4])?);
        out["winding_dot_posed"] = json!(exit_cosine(words[5])?);
    }
    Ok(out)
}

fn exit_hit(key: ExitKey, hit: &[u32], start: f32, span: f32) -> Result<Value> {
    let t = number(hit[1])?;
    ensure!(if hit[0] == 0 { t == 0. } else { start <= t && t <= span }, "LF exit outside queried segment");
    Ok(match hit[0] {
        0 => Value::Null,
        1 => json!({"kind":"triangle","t_m":t,"instance_index":hit[2],"instance_custom_data":hit[3],
            "geometry_index":hit[4],"primitive_index":hit[5],"geo_base":hit[6],
            "dynamic_kind":hit[7],"player_hit":key.owns(hit)}),
        2 => json!({"kind":"analytic-water","t_m":t}),
        _ => anyhow::bail!("unknown LF exit hit"),
    })
}

fn exit_camera(key: ExitKey, side: &[u32], surface: bool) -> Result<Value> {
    let span = number(side[27])?;
    let camera = &side[28..EXIT_HEAD];
    ensure!(camera[0] <= 1 && span >= 0. && span <= 0.05 && (camera[0] == 1) == (span > 1e-5)
        && (surface || camera[0] == 0), "invalid LF exit camera ray");
    if camera[0] == 0 { return Ok(Value::Null); }
    let hit = &camera[8..];
    let winding = if camera[6] != 0 { Some(exit_cosine(camera[7])?) } else { None };
    let mut out = exit_projection(camera, key.owns(hit), winding)?;
    out["origin"] = json!(xyz(&side[24..27])?);
    out["span_m"] = json!(span);
    out["hit"] = exit_hit(key, hit, 1e-5, span)?;
    Ok(out)
}

fn exit_ray(key: ExitKey, tr: &[u32], extra: &[u32]) -> Result<Value> {
    let actor = key.owns(&[tr[10],tr[8],tr[11],tr[12],tr[13],tr[14],tr[15],tr[16]]);
    let winding = if tr[18] == 1 { Some(exit_cosine(tr[17])?) } else { None };
    let mut out = exit_projection(extra, actor, winding)?;
    let t = number(tr[8])?;
    let span = number(tr[7])?;
    let start = f32::from_bits(t.to_bits().wrapping_add(1));
    let outgoing = actor && t > 0. && t <= 0.05 && exit_cosine(extra[1])? > 0. && start < span;
    ensure!(extra[0] == if outgoing { 2 } else { 1 }, "LF exit retry disagreement");
    if outgoing {
        ensure!(extra[7] == start.to_bits(), "LF exit skipped a segment");
        let h = &extra[8..];
        let second = exit_hit(key, h, start, span)?;
        out["continuation"] = json!({"start_m":start, "hit":second,
            "same_primitive":key.owns(h) && h[5] == tr[14]});
    }
    Ok(out)
}

fn exit_side<'a>(side: &'a [u32], owner: Option<ExitKey>, frame: u32, xy: [u32; 2])
    -> Result<Option<(ExitKey, &'a [u32])>> {
    let mode = if owner.is_some() { 2 } else { 1 };
    ensure!(side[..4] == [frame, xy[0], xy[1], mode], "stale LF exit pixel");
    let Some(key) = owner else { return Ok(None) };
    ensure!(side[4..4 + EXIT_KEY] == key.0, "stale LF exit owner or epoch");
    Ok(Some((key, side)))
}

impl Samples {
    pub fn report(&self, bytes: &[u8], frame: u32, uv: &[[f32; 2]], producer: &Value) -> Result<Value> {
        ensure!(self.uv.as_slice() == uv && bytes.len() == BYTES as usize, "LF support coordinates or buffer changed");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let owner = self.player.as_ref().filter(|_| self.exit).and_then(ExitKey::from_submission);
        let mut rows = Vec::new();
        for (i, xy) in self.unique.iter().enumerate() {
            let row = &words[i * ROW_WORDS..(i + 1) * ROW_WORDS];
            ensure!(row[0] == 1 + (frame & 0xffffff) && row[13] == frame && row[1..3] == xy[..],
                    "stale LF support sample at {xy:?}");
            let exit = if self.exit {
                let b = BASE_WORDS + i * EXIT_ROW;
                exit_side(&words[b..b + EXIT_ROW], owner, frame, *xy)?
            } else { None };
            let status = row[3];
            ensure!(matches!(status, 1 | 2), "missing LF support receiver");
            let depth = number(row[4])?;
            let confidence = number(row[11])?;
            let weight = number(row[12])?;
            ensure!(depth >= 0. && confidence >= 0. && weight >= 0. && (status == 1) == (depth == 0.),
                    "invalid LF support receiver");
            // Per-corner masks in the two spare words preserve the original
            // intersected triangle even when the remainder is unoccluded.
            ensure!(row[14] >> 24 == 0 && row[15] & !row[14] == 0, "invalid LF retry masks");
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
                let inward = number(ch[7])?;
                ensure!(ch[6] < 256 && (0.0..=1.00001).contains(&inward)
                    && (ch[6] == 0) == (inward == 0.) && (ch[6] == 0 || ch[0] == 5),
                    "invalid posed coverage");
                let mut inward_bound = 0.;
                let mut taps = Vec::new();
                let mut counts = [0u32; 5];
                for tap in 0..8 {
                    let b = TAP_BASE + (c * 8 + tap) * TAP_WORDS;
                    let tr = &row[b..b + TAP_WORDS];
                    let bit = 1u32 << (8 * c + tap);
                    let retraced = row[14] & bit != 0;
                    let stopped = row[15] & bit != 0;
                    if matches!(ch[0], 0 | 1 | 2) {
                        ensure!(tr[0] == 0 && !retraced, "unexpected LF support corner");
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
                    let blocked = if retraced { stopped } else { hit != 0 };
                    ensure!(query <= 2 && hit <= 2 && (tr[0] == 1) == (query == 0)
                            && (tr[0] == 2) == blocked && (hit == 0 || query == 1),
                            "inconsistent LF support ray");
                    let span = number(tr[7])?;
                    let t = number(tr[8])?;
                    ensure!(span >= 0. && t >= 0. && (hit == 0 || t <= span), "invalid LF support segment distance");
                    if ch[6] & (1u32 << tap) != 0 {
                        let skins = crate::rt_match::SKIN_GEO_FIRST..crate::rt_scene::DYN_GEO_CAP;
                        let dynamic = crate::rt_scene::decode_dyn_custom_data(tr[12]).is_some_and(|slot|
                            (slot as usize) < crate::rt_scene::DYN_INST_CAP
                                && crate::rt_scene::encode_dyn_custom_data(slot) == tr[12]);
                        ensure!(!retraced && blocked && hit == 1 && dynamic && tr[13] == 0
                            && tr[16] == crate::rt_scene::RT_DYN_KIND_PERSON && skins.contains(&(tr[15] as usize))
                            && tr[18] == 1 && exit_cosine(tr[17])? < 0. && t > 0. && t < 0.048,
                            "posed coverage requires a blocked inward first hit");
                        inward_bound += number(tr[5])?;
                    }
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
                    let mut tap_report = json!({
                        "corner": tap, "toroidal_slot": &tr[1..4], "stage": stage,
                        "published_flag": number(tr[4])?, "trilinear_weight": number(tr[5])?,
                        "admitted_weight": number(tr[6])?, "query": query,
                        "span_m": span, "blocker": blocker,
                    });
                    if retraced {
                        let skins = crate::rt_match::SKIN_GEO_FIRST..crate::rt_scene::DYN_GEO_CAP;
                        let dynamic = crate::rt_scene::decode_dyn_custom_data(tr[12]).is_some_and(|slot| {
                            (slot as usize) < crate::rt_scene::DYN_INST_CAP
                                && crate::rt_scene::encode_dyn_custom_data(slot) == tr[12]
                        });
                        ensure!(hit == 1 && dynamic && tr[13] == 0 && tr[16] == crate::rt_scene::RT_DYN_KIND_PERSON
                            && skins.contains(&(tr[15] as usize)) && t > 0. && t <= 0.012
                            && f32::from_bits(t.to_bits() + 1) < span && tr[18] == 1 && exit_cosine(tr[17])? > 0.,
                            "invalid LF posed receiver retry");
                        let first_hit = tap_report["blocker"].take();
                        tap_report["pose_retry"] = json!({
                            "first_hit": first_hit, "remaining_blocked": stopped,
                            "start_m": f32::from_bits(t.to_bits() + 1)
                        });
                    }
                    if let Some((key, side)) = exit {
                        let b = EXIT_HEAD + (c * 8 + tap) * EXIT_TAP;
                        if query == 1 {
                            let recorded = exit_ray(key, tr, &side[b..b + EXIT_TAP])?;
                            if retraced && recorded["player_hit"] == true {
                                let second = recorded["continuation"].get("hit")
                                    .ok_or_else(|| anyhow::anyhow!("missing LF exit continuation"))?;
                                ensure!(stopped == !second.is_null(), "LF receiver and exit continuation disagree");
                                tap_report["blocker"] = second.clone();
                            }
                            tap_report["exit_probe"] = recorded;
                        } else {
                            ensure!(side[b] == 0, "unexpected LF exit query");
                        }
                    }
                    taps.push(tap_report);
                }
                let cp = counts[1..].iter().sum::<u32>();
                let cc = counts[2..].iter().sum::<u32>();
                published += cp;
                connected += cc;
                admitted += counts[4];
                ensure!(inward <= inward_bound + 1e-5, "posed coverage exceeds blocked weight");
                cascades.push(json!({
                    "cascade":c,"stage":label,"coverage_edge":number(ch[1])?,
                    "total_weight":number(ch[2])?,"valid_trilinear_weight":number(ch[3])?,
                    "confidence":number(ch[4])?,"spacing_m":number(ch[5])?,
                    "posed_inward_mask":ch[6],"posed_inward_weight":inward,
                    "published":cp,"connected":cc,"admitted":counts[4],
                    "outcomes":counts,"taps":taps,
                }));
            }
            if status == 1 { ensure!(cascades.iter().all(|c| c["stage"] == "unvisited"), "sky sampled cache"); }
            let mut sample = json!({
                "ao_pixel":xy,"depth_pixel":[2 * xy[0], 2 * xy[1]],
                "stage":if status == 1 {"sky"} else {"gather"},
                "reverse_z":depth,"world":if status == 1 {None} else {Some(xyz(&row[5..8])?)},
                "normal":if status == 1 {None} else {Some(xyz(&row[8..11])?)},
                "confidence":confidence,"weight":weight,"published":published,"connected":connected,
                "admitted":admitted,"cascades":cascades,
            });
            if let Some((key, side)) = exit {
                sample["exit_camera"] = exit_camera(key, side, status == 2)?;
            }
            rows.push(sample);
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
        let mut report = json!({
            "scope":"Actual forward-cache gather; blocker identities are TLAS custom data, not raster ownership. Winding dot is geometric triangle orientation for person hits; it does not prove receiver self-exit.",
            "cache_frame":frame,"player_skin_witness":self.player,"unique_pixels":self.unique.len(),
            "status":if self.uv.is_empty() {"no_samples"} else {"recorded"},"samples":samples,
        });
        if self.exit {
            report["exit_probe"] = json!({
                "status":if self.uv.is_empty() {"no_samples"} else if owner.is_none() {"no_current_regular_trace"} else {"recorded"},
                "subject_origin":self.player.as_ref().map(|p| &p["subject_origin"]),
                "near_m":0.05,
                "scope":"Current submitted TLAS player only. Outgoing is relative to the depth normal. No raster identity, self-exit, or temporal acceptance inferred.",
            });
        }
        Ok(report)
    }
}

const DIAG_WGSL: &str = include_str!("support.wgsl");

pub(super) fn one(s: &mut String, old: &str, new: &str) {
    assert_eq!(s.matches(old).count(), 1, "LF support shader source drift: {old}");
    *s = s.replacen(old, new, 1);
}

/// Decorate only this assembled diagnostic shader, after the original scene
/// source has expanded the existing visibility ray. No shared consumer changes.
pub(super) fn shader_source(s: String, guard: bool) -> String {
    compose_support(s, guard, exit_enabled())
}

pub(super) fn compose_support(mut s: String, guard: bool, exit: bool) -> String {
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
    if s.contains(super::posed::PRIMARY) {
        one(&mut s, super::posed::PRIMARY, "lf_support_ray(span, blocker);");
        one(&mut s, super::posed::RETRY, r#"if (lf_support_tap != LF_SUPPORT_NO) {
            let i = (lf_support_tap - lf_support_row - LF_SUPPORT_TAP_BASE) / LF_SUPPORT_TAP_WORDS;
            lf_support_output[lf_support_row + 14u] |= 1u << i;
            if (beyond.hit) { lf_support_output[lf_support_row + 15u] |= 1u << i; }
        }"#);
    } else {
        one(&mut s, "return !rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.).hit;",
            "let blocker = rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.); lf_support_ray(span, blocker); return !blocker.hit;");
    }
    one(&mut s, "if (!(os.w>0.)) {return vec4f(0.);}",
        "if (!(os.w>0.)) {lf_support_cascade(c,1u,0.,0.,0.,0.,0.);return vec4f(0.);}");
    one(&mut s, "if (coverage<=0.) {return vec4f(0.);}",
        "if (coverage<=0.) {lf_support_cascade(c,2u,coverage,0.,0.,0.,os.w);return vec4f(0.);}");
    one(&mut s, "if(state.w<.5 && state.w!=-1. && state.w!=-4.){continue;}", "if (lf_support_row != LF_SUPPORT_NO) { lf_support_corner(c,i,slot,state.w,lrc_weight(f,q)); } if(state.w<.5 && state.w!=-1. && state.w!=-4.){continue;}");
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
    let coverage = s.contains(super::POSED_BLEND);
    let blend = if coverage { super::POSED_BLEND } else { super::RAW_BLEND };
    one(&mut s, blend, &format!("{blend} lf_support_finish(e.a,w);"));
    s.push('\n');
    let (support, side) = DIAG_WGSL.split_once("// lf-exit: opt-in sidecar").unwrap();
    s.push_str(support);
    if coverage {
        // The last two words of each 8-word row are reserved. Never
        // attribute an earlier cascade's private state to an empty one.
        let spacing = "lf_support_output[b + 5u] = bitcast<u32>(spacing);";
        one(&mut s, spacing, &format!(r#"{spacing}
    if (stage == 5u) {{
        lf_support_output[b + 6u] = lf_pose_mask;
        lf_support_output[b + 7u] = bitcast<u32>(lf_pose_mass);
    }}"#));
    }
    if exit {
        one(&mut s, "lf_support_facing_valid: bool,",
            "lf_support_facing_valid: bool, lf_exit_align: vec4f, lf_exit_smooth: bool,");
        one(&mut s, "lf_support_row = i * LF_SUPPORT_ROW_WORDS;",
            "lf_support_row = i * LF_SUPPORT_ROW_WORDS; lf_exit_begin(i, hp);");
        one(&mut s, "r.lf_support_facing_valid = true;", r#"r.lf_support_facing_valid = true;
                    if (lf_exit_player(r)) {
                        let ng = geom * inverseSqrt(n2);
                        r.lf_exit_align.x = dot(ng, lf_exit_n);
                        let a = h.barycentrics;
                        let vn = lf_exit_vn(vb + rt_dyn[ia]) * (1. - a.x - a.y)
                            + lf_exit_vn(vb + rt_dyn[ia + 1u]) * a.x
                            + lf_exit_vn(vb + rt_dyn[ia + 2u]) * a.y;
                        if (dot(vn, vn) > 1e-4) {
                            let ns = rt_dynamic_normal(vn, h.object_to_world, h.world_to_object, kind);
                            let ns2 = dot(ns, ns);
                            if (ns2 > 1e-12) {
                                let posed = ns * inverseSqrt(ns2);
                                r.lf_exit_align = vec4f(r.lf_exit_align.x, dot(posed, lf_exit_n), dot(posed, d), dot(ng, posed));
                                r.lf_exit_smooth = true;
                            }
                        }
                    }"#);
        let bias = if guard { "lf_receiver_start()" } else { "0." };
        one(&mut s, "lf_support_surface(c.xyz + lf.cam.xyz,n);",
            &format!("lf_support_surface(c.xyz + lf.cam.xyz,n); lf_exit_surface(c.xyz + lf.cam.xyz,n,{bias});"));
        one(&mut s, "lf_support_ray(span, blocker);",
            "lf_support_ray(span, blocker); lf_exit_ray(origin,delta/span,span,blocker);");
        s.push_str(side);
    }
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
        assert_eq!(BASE_WORDS * 4, 63_488);
        assert_eq!(BYTES, 118_272);
        assert_eq!(crate::radiance_cache::CASCADES, 3);
        let mut l = wgpu::Limits::default();
        l.max_storage_buffers_per_shader_stage = 13;
        l.max_uniform_buffers_per_shader_stage = 6;
        assert!(unsupported(false, &l).is_some());
        assert!(unsupported(true, &l).is_none());
        let original = l.max_storage_buffer_binding_size;
        l.max_storage_buffer_binding_size = BYTES - 1;
        assert!(unsupported(true, &l).is_some());
        l.max_storage_buffer_binding_size = original;
        l.max_storage_buffers_per_shader_stage = 12;
        assert!(unsupported(true, &l).is_some());
    }

    #[test]
    fn support_receipt_checks_stamps_and_distinguishes_visibility() {
        let samples = Samples { uv: vec![[0.5, 0.5]], unique: vec![[8, 4]], indices: vec![0], player: None, exit: false };
        let mut words = vec![0u32; BYTES as usize / 4];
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
        assert!(r.get("exit_probe").is_none());
        let mut retry = words.clone();
        retry[14] = 1 << 1;
        retry[blocked] = 5;
        retry[blocked+8] = 0.001f32.to_bits();
        let dyn_id = crate::rt_scene::encode_dyn_custom_data(0);
        retry[blocked+12] = dyn_id;
        retry[blocked+15] = crate::rt_match::SKIN_GEO_FIRST as u32;
        retry[blocked+16] = crate::rt_scene::RT_DYN_KIND_PERSON;
        retry[blocked+17] = 0.8f32.to_bits();
        retry[blocked+18] = 1;
        let mut inward = words.clone();
        inward[HEAD + 6] = 1 << 1;
        inward[HEAD + 7] = 0.25f32.to_bits();
        inward[blocked + 5] = 0.25f32.to_bits();
        inward[blocked + 8] = 0.004f32.to_bits();
        inward[blocked + 12] = dyn_id;
        inward[blocked + 15] = crate::rt_match::SKIN_GEO_FIRST as u32;
        inward[blocked + 16] = crate::rt_scene::RT_DYN_KIND_PERSON;
        inward[blocked + 17] = (-0.25f32).to_bits();
        inward[blocked + 18] = 1;
        let read = |w: &[u32]| samples.report(&bytes(w), 7, &[[0.5,0.5]], &producer);
        let blocked_report = read(&inward).unwrap();
        assert_eq!(blocked_report["samples"][0]["cascades"][0]["posed_inward_weight"], 0.25);
        assert_eq!(blocked_report["samples"][0]["connected"], 1);
        for (index, bad) in [
            (HEAD + 6, 1 << 2), (HEAD + 7, 0.5f32.to_bits()), (blocked + 12, 0),
            (blocked + 17, 0.1f32.to_bits()), (blocked + 16, 0), (blocked + 8, 0.1f32.to_bits()),
        ] {
            let mut corrupt = inward.clone();
            corrupt[index] = bad;
            assert!(read(&corrupt).is_err(), "bad posed coverage word {index}");
        }
        let clear = samples.report(&bytes(&retry), 7, &[[0.5,0.5]], &producer).unwrap();
        let tap = &clear["samples"][0]["cascades"][0]["taps"][1];
        assert_eq!(tap["pose_retry"]["first_hit"]["instance_index"], 123);
        assert!(tap["blocker"].is_null());
        assert_eq!(clear["samples"][0]["connected"], 2);
        for (offset, bad) in [
            (12, 0), (12, dyn_id | crate::rt_scene::RT_LEAF_BIT),
            (12, dyn_id | crate::rt_scene::DYN_INST_CAP as u32),
            (12, dyn_id | 0x1000000), (17, 1.25f32.to_bits()), (17, (-0.2f32).to_bits()),
        ] {
            let mut broken = retry.clone();
            broken[blocked + offset] = bad;
            assert!(samples.report(&bytes(&broken), 7, &[[0.5,0.5]], &producer).is_err());
        }
        retry[15] = retry[14];
        assert!(samples.report(&bytes(&retry), 7, &[[0.5,0.5]], &producer).is_err());
        retry[blocked] = 2;
        let stopped = samples.report(&bytes(&retry), 7, &[[0.5,0.5]], &producer).unwrap();
        assert_eq!(stopped["samples"][0]["connected"], 1);
        assert_eq!(stopped["samples"][0]["cascades"][0]["taps"][1]["pose_retry"]["remaining_blocked"], true);
        retry[14] = 0;
        assert!(samples.report(&bytes(&retry), 7, &[[0.5,0.5]], &producer).is_err());
        words[blocked + 10] = 0;
        assert!(samples.report(&bytes(&words), 7, &[[0.5,0.5]], &producer).is_err());
    }

    fn player(origin: &str) -> Value {
        let model = if origin == "live_palette" { 59 } else { 21 };
        let t = json!({
            "agent_index":4, "model":model, "position":[1.,2.,3.],
            "slot":5, "lod":1, "vertices":60, "first_index":120, "indices":90,
            "triangles":30, "live_hero_vertices":0, "instance_index":123,
            "instance_custom_data":crate::rt_scene::encode_dyn_custom_data(42),
            "geo_base":crate::rt_match::SKIN_GEO_FIRST + 5,
            "kind":crate::rt_scene::RT_DYN_KIND_PERSON, "geometry_index":0,
        });
        json!({
            "subject_origin":origin, "trace":t, "picks":[t],
            "player":{"agent_index":4,"model":model,"position":[1.,2.,3.]},
            "rt_scene_frame":77,"last_tlas_frame":77,
            "stamp":{"epoch":(1u64 << 33) + 17, "frame":65,"upload":8,"palette_upload":2},
        })
    }

    #[test]
    fn exit_requires_current_unique_regular_trace_and_complete_upload_stamp() {
        let mut ordinary = player("ordinary_agent_mesh");
        ordinary["stamp"]["palette_upload"] = json!(0);
        let key = ExitKey::from_submission(&ordinary).unwrap();
        let live = player("live_palette");
        let live_key = ExitKey::from_submission(&live).unwrap();
        assert_ne!(key, live_key);
        let mut side = [0; EXIT_ROW];
        side[..4].copy_from_slice(&[90, 11, 21, 2]);
        side[4..4 + EXIT_KEY].copy_from_slice(&key.0);
        let decode = |k| exit_side(&side, Some(k), 90, [11, 21]).is_ok();
        assert!(decode(key));
        assert!(!decode(live_key));
        for k in ["epoch","frame","upload","palette_upload"] {
            let mut next = ordinary.clone();
            next["stamp"][k] = json!(ordinary["stamp"][k].as_u64().unwrap() + (1u64 << 32));
            assert!(!decode(ExitKey::from_submission(&next).unwrap()));
        }
        for (k, v) in [("subject_origin",json!("hero_claimed")), ("last_tlas_frame",json!(76)),
            ("picks",json!([ordinary["trace"],ordinary["trace"]])), ("trace",Value::Null)] {
            let mut bad = ordinary.clone();
            bad[k] = v;
            assert!(ExitKey::from_submission(&bad).is_none());
        }
        for (k, v) in [("model",99), ("geometry_index",1), ("slot",32), ("live_hero_vertices",60),
            ("instance_custom_data",42), ("instance_index",8192), ("triangles",31)] {
            let mut bad = ordinary.clone();
            bad["trace"][k] = json!(v);
            bad["picks"][0][k] = json!(v);
            assert!(ExitKey::from_submission(&bad).is_none());
        }
    }

    #[test]
    fn exit_preserves_intervening_hits_and_rejects_wrong_or_retired_owners() {
        let key = ExitKey::from_submission(&player("live_palette")).unwrap();
        let mut tr = [0; TAP_WORDS];
        let t = 0.002f32.to_bits();
        let unit = 1f32.to_bits();
        let person = crate::rt_scene::RT_DYN_KIND_PERSON;
        tr[7..].copy_from_slice(&[unit,t,1,1,key.0[0],key.0[1],0,2,key.0[2],person,unit,1]);
        let mut extra = [0; EXIT_TAP];
        extra[..8].copy_from_slice(&[2,unit,unit,unit,unit,unit,2,t + 1]);
        let clear = exit_ray(key, &tr, &extra).unwrap();
        assert!(clear["continuation"]["hit"].is_null());
        assert_eq!(clear["player_hit"], true);
        // A different part of the same arm or a real adjacent occluder
        // remains visible even a single representable step from hit one.
        extra[8..].copy_from_slice(&[1,t + 1,key.0[0],key.0[1],0,3,key.0[2],person]);
        let arm = exit_ray(key, &tr, &extra).unwrap();
        assert_eq!(arm["continuation"]["hit"]["player_hit"], true);
        assert_eq!(arm["continuation"]["same_primitive"], false);
        extra[10] += 1;
        assert_eq!(exit_ray(key, &tr, &extra).unwrap()["continuation"]["hit"]["player_hit"], false);
        extra[9] = t;
        assert!(exit_ray(key, &tr, &extra).is_err());
        extra[9] = t + 1;
        for field in 11..=16 {
            let mut other = tr;
            other[field] = u32::MAX;
            assert!(exit_ray(key, &other, &extra).is_err());
        }
        extra[1] = (-1f32).to_bits();
        assert!(exit_ray(key, &tr, &extra).is_err());
        extra[0] = 1;
        assert!(exit_ray(key, &tr, &extra).unwrap().get("continuation").is_none());
    }

    #[test]
    fn exit_camera_records_a_real_occluder_and_an_exact_player_gap_separately() {
        let key = ExitKey::from_submission(&player("ordinary_agent_mesh")).unwrap();
        let mut side = [0; EXIT_HEAD];
        let unit = 1f32.to_bits();
        let gap = 0.005f32.to_bits();
        side[27] = 0.05f32.to_bits();
        side[28..36].copy_from_slice(&[1,unit,unit,unit,unit,unit,2,unit]);
        side[36..].copy_from_slice(&[1,gap,key.0[0],key.0[1],0,0,key.0[2],crate::rt_scene::RT_DYN_KIND_PERSON]);
        let shell = exit_camera(key, &side, true).unwrap();
        assert_eq!(shell["player_hit"], true);
        assert_eq!(shell["hit"]["t_m"], json!(0.005f32));
        assert!(exit_camera(key, &side, false).is_err());
        side[38] += 1;
        assert!(exit_camera(key, &side, true).is_err());
        side[34] = 0;
        assert_eq!(exit_camera(key, &side, true).unwrap()["player_hit"], false);
        side[37] = 0.06f32.to_bits();
        assert!(exit_camera(key, &side, true).is_err());
    }

    #[test]
    fn exit_support_validates_guarded_and_original_origins() {
        use crate::look::{with_shader_features, ShaderFeatures};
        use wgpu::naga;
        let features = ShaderFeatures { rt_shadows:true, rt_gi:true, radiance_cache:true, light_field:true,
            dynamic_lighting:true, rt_refine:true, source_lighting:true, interior_pbr:true,
            physical_materials:true, rt_reflect:true, rt_interior_emitters:true, ..ShaderFeatures::NONE };
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            with_shader_features(features, || {
                for guard in [false, true] {
                    let plain = super::super::compose(guard).replace("// lf-proof: ", "");
                    let src = compose_support(plain, guard, true);
                    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    let _info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all()).validate(&module).unwrap();
                    #[cfg(target_os = "macos")]
                    {
                        let options = naga::back::msl::Options { lang_version:(2,4), ..Default::default() };
                        let (_, result) = naga::back::msl::write_string(&module, &_info, &options, &Default::default()).unwrap();
                        let entry = module.entry_points.iter().position(|e| e.name == "lf_feed").unwrap();
                        assert!(result.entry_point_names[entry].is_ok());
                    }
                }
            })
        });
    }
}
