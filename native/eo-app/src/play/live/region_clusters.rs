//! One optional same-encoder regional command receipt for a pending live RPC.
use super::{Camera, Value, json, Result, Context, ensure, wgpu};
use crate::{fly::FlyMode, planet::Flight};
use eo_render::Renderer;
use std::sync::{mpsc, Arc, OnceLock, Weak};

const HEADER_WORDS: usize = 28;
const COMMAND_WORDS: usize = 5;
const LEAF_CAP: usize = 32_768;
const HEADER_BYTES: u64 = (HEADER_WORDS * 4) as u64;
const BLADE_BYTES: u64 = (COMMAND_WORDS * 4) as u64;

#[derive(Clone, Copy)]
pub(super) struct Requests {
    clusters: bool,
    blades: bool,
}

impl Requests {
    pub(super) fn any(self) -> bool { self.clusters || self.blades }
}

pub(super) fn requests() -> Requests {
    static ENABLED: OnceLock<Requests> = OnceLock::new();
    *ENABLED.get_or_init(|| Requests {
        clusters: std::env::var("EO_PLANET_CLUSTER_EVIDENCE").as_deref() == Ok("1"),
        blades: std::env::var("EO_PLANET_BLADE_EVIDENCE").as_deref() == Ok("1"),
    })
}

pub(super) struct Reports {
    pub(super) clusters: Option<Value>,
    pub(super) blades: Option<Value>,
}

impl Reports {
    pub(super) fn unavailable(requests: Requests, error: anyhow::Error) -> Self {
        let report = || json!({"status":"unavailable","reason":error.to_string()});
        Self { clusters: requests.clusters.then(report), blades: requests.blades.then(report) }
    }
}

#[derive(PartialEq)]
struct BladeStamp {
    status: Option<Value>,
    turf: Value,
    source: Value,
}

impl BladeStamp {
    fn read(renderer: &Renderer) -> Self {
        let surface = json!(renderer.planet_surface_status());
        Self {
            status: renderer.planet_blade_status(),
            turf: surface["turf"].clone(),
            source: surface["surveyed_paths"]["turf_grid"].clone(),
        }
    }
    fn encoded(&self) -> bool {
        self.status.as_ref().is_some_and(|s| s["last_draw_encoded"] == true)
    }
}

struct BladeCopy {
    stamp: BladeStamp,
    copied: bool,
}

fn same_scene<T>(a: Option<&Weak<T>>, b: Option<&Weak<T>>) -> bool {
    match (a,b) {
        (Some(a),Some(b)) => a.ptr_eq(b) && a.strong_count() > 0,
        (None,None) => true,
        _ => false,
    }
}


pub(in crate::play) struct Readback {
    buffer: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    frame: u64,
    revision: String,
    camera: Value,
    sampled: Value,
    sampled_matrix: glam::Mat4,
    viewport: [u32; 2],
    planet: Value,
    scene: Option<Weak<eo_render::planet::Scene>>,
    status: Option<Value>,
    copied: bool,
    leaves: Option<usize>,
    cluster_bytes: u64,
    secondary: Option<TerrainCopy>,
    blade: Option<BladeCopy>,
}

fn camera_json(cam: &Camera) -> Value {
    json!({"eye_m":cam.eye.to_array(),"forward":cam.forward().to_array(),"fov_y_deg":cam.fov_y_deg})
}

// The worker assigns a package revision only when the cut includes its
// models. A missing revision cannot tell an empty package from a terrain
// flight. Authenticate the launch choice and the entire stitched draw.
fn settled_region(record: &Value, status: Option<&Value>, triangles: usize) -> Result<()> {
    let hex = |v: &Value, len| v.as_str().is_some_and(|s|
        s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit()));
    ensure!(matches!(record["view"].as_str(), Some("flight" | "walking"))
        && hex(&record["cell"], 16), "regional cut has not settled");
    if record["package_requested"] == true {
        ensure!(hex(&record["package_revision"], 64) && record["objects"].as_u64().is_some_and(|n| n > 0),
            "regional package has no resident revision");
        return Ok(());
    }
    ensure!(record["package_requested"] == false && record.get("package_revision") == Some(&Value::Null)
        && record["view"] == "flight" && record["objects"] == 0 && record["kit_groups"] == 0,
        "unverified regional package selection");
    let cut = status.context("missing terrain draw status")?;
    let terrain = &cut["terrain"];
    let indices = triangles.checked_mul(3).context("regional triangle count overflow")?;
    let indirect = cut["requested"].as_bool().context("missing terrain selection request")?;
    ensure!(indices > 0 && terrain["stitched_indices"] == indices
        && terrain["preview_pieces"] == 0 && cut["routed_objects"] == 0
        && cut["kit"]["active"] == false && cut["kit"]["attached"] == false
        && cut["active"] == indirect && cut["attached"] == indirect
        && terrain["active"] == indirect && terrain["attached"] == indirect,
        "regional draw does not own the complete terrain cut");
    if indirect {
        ensure!(cut["evidence_owner"] == "terrain" && terrain["indices"] == indices
            && terrain["direct_indices"] == 0 && terrain["leaves"].as_u64().is_some_and(|n| n > 0)
            && terrain["submissions"].as_u64().is_some_and(|n| n > 0),
            "missing or duplicated regional terrain selection");
    } else {
        ensure!(cut.get("evidence_owner") == Some(&Value::Null)
            && terrain["indices"] == 0 && terrain["direct_indices"] == indices
            && terrain["leaves"] == 0 && terrain["submissions"] == 0,
            "incomplete direct terrain control");
    }
    ensure!(cut["leaves"] == terrain["leaves"] && cut["submissions"] == terrain["submissions"],
        "regional selection belongs to a different draw");
    Ok(())
}

fn cut(renderer: &Renderer, planet: (&Flight, &FlyMode), cam: &Camera, status: Option<&Value>)
    -> Result<(Value, Option<Weak<eo_render::planet::Scene>>)> {

    let (flight, fly) = planet;
    let record = flight.live_status(fly);
    let view = fly.on.then(|| flight.view(fly, cam.aspect)).flatten();
    let scene = match (view, renderer.planet_scene()) {
        (Some((actual, scene, false)), Some(attached)) => {
            ensure!(std::ptr::eq(scene.as_ref(), attached) && actual.view_proj() == cam.view_proj()
                && actual.eye == cam.eye && actual.forward() == cam.forward()
                && actual.fov_y_deg == cam.fov_y_deg,
                "regional flight cut or camera was not the encoded cut");
            settled_region(&record, status, scene.triangles())?;
            Some(Arc::downgrade(scene))
        }
        (None, None) => {
            ensure!(matches!(record["view"].as_str(), Some("city" | "player")),
                "SF return has not settled");
            None
        }
        _ => anyhow::bail!("no matching surface-level regional or SF camera"),
    };
    Ok((json!({"view":record["view"],"cell":record["cell"],"package_revision":record["package_revision"],
        "package_requested":record["package_requested"],"objects":record["objects"],"kit_groups":record["kit_groups"],
        "eye_llh":record["eye_llh"],"feet_llh":record["feet_llh"]}), scene))
}

fn bytes_for(leaves: usize) -> Option<u64> {
    (leaves <= LEAF_CAP).then_some(HEADER_BYTES + (leaves.min(LEAF_CAP) * COMMAND_WORDS * 4) as u64)
}

fn submission_bytes(leaves: usize) -> Option<u64> {
    bytes_for(leaves).map(|bytes| bytes + (bytes - HEADER_BYTES))
}

// The only blade indirect command is DrawIndexedIndirectArgs, exactly
// 20 bytes. Keep a non-draw distinct from a submitted command with no roots.
fn decode_blades(bytes: &[u8], copied: bool, stamp: &BladeStamp) -> Result<Value> {
    ensure!(bytes.len() as u64 == BLADE_BYTES, "regional blade argument size mismatch");
    let encoded = stamp.encoded();
    ensure!(encoded == copied, "regional blade copy disagrees with draw");
    if !copied {
        ensure!(bytes.iter().all(|&b| b == 0), "unwritten regional blade receipt is nonzero");
        return Ok(json!({"draw_state":"not_encoded", "instance_count":null, "active":false}));
    }
    let status = stamp.status.as_ref().context("regional blade draw status missing")?;
    let count = status["index_count"].as_u64().context("regional blade index count missing")?;
    let cap = status["candidates_max"].as_u64().context("regional blade candidate limit missing")?;
    let generation = status["indirect_commands"].as_u64().context("regional blade draw generation missing")?;
    ensure!(count > 0 && count % 3 == 0 && count <= u64::from(u32::MAX) &&
        cap > 0 && cap <= u64::from(u32::MAX) && generation > 0,
        "invalid regional blade draw contract");
    let words: Vec<u32> = bytes.chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    ensure!(u64::from(words[0]) == count && u64::from(words[1]) <= cap &&
        words[2..] == [0,0,0], "regional blade command differs from encoded layout");
    Ok(json!({
        "draw_state":if words[1] == 0 {"encoded_empty"} else {"encoded_nonempty"},
        "instance_count":words[1], "active":words[1] > 0,
        "draw_generation":generation, "words":words, "words_le_hex":command_hex(bytes),
        "readback_sha256":eo_data::tables::sha256_hex(bytes)
    }))
}

/// The first array preserves the selector's per-leaf evidence. The second
/// array is copied from the only buffer with INDIRECT usage. Before
/// attributing a submission, expand every run back onto the original slots.
fn decode_submission(bytes: &[u8], copied: bool, leaves: usize) -> Result<Value> {
    ensure!(submission_bytes(leaves) == Some(bytes.len() as u64), "regional submission size mismatch");
    let end = bytes_for(leaves).context("regional submission leaf cap")? as usize;
    let (selection, submitted) = bytes.split_at(end);
    let mut report = decode(selection, copied, leaves)?;
    let draws = if copied {
        let words = |b: &[u8]| b.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        let selected = words(&selection[HEADER_BYTES as usize..]);
        let (draws, faces) = crate::planet::cluster_submission::regional_run_expansion(
            &selected, &words(submitted),
        ).map_err(anyhow::Error::msg)?;
        ensure!(report["selected_triangles"] == faces, "submitted regional triangle count changed");
        report["submitted_words_le_hex"] = json!(command_hex(submitted));
        draws
    } else {
        ensure!(submitted.iter().all(|&b| b == 0), "uncopied regional submission retained commands");
        report["submitted_words_le_hex"] = json!("");
        0
    };
    report["submitted_draws"] = json!(draws);
    report["readback_sha256"] = json!(eo_data::tables::sha256_hex(bytes));
    Ok(report)
}

#[derive(Clone, Copy)]
struct TerrainCopy {
    leaves: usize,
    size: u64,
    copied: bool,
}

// Preserve v2's original owner and byte counts. The optional second
// selection follows it in the same mapping, before any blade command.
fn paired_submission(
    bytes: &[u8], leaves: usize, copied: bool, primary_terrain: bool,
    secondary: Option<TerrainCopy>, paths: impl FnOnce(&[u8]) -> Result<Value>,
) -> Result<Value> {
    let end = submission_bytes(leaves).context("regional leaf count")? as usize;
    let (first, next) = bytes.split_at_checked(end).context("short regional command pair")?;
    let mut report = decode_submission(first, copied, leaves)?;
    let terrain = if let Some(t) = secondary {
        ensure!(!primary_terrain && t.leaves > 0 && next.len() as u64 == t.size,
            "duplicate or missing terrain submission");
        let mut extra = decode_submission(next, t.copied, t.leaves)?;
        extra["command_slots"] = json!(t.leaves);
        extra["buffer_bytes"] = json!(t.size);
        extra["copied"] = json!(t.copied);
        report["terrain_submission"] = extra;
        t.copied.then_some((next,t.leaves))
    } else {
        ensure!(next.is_empty(), "unclaimed regional bytes");
        (primary_terrain && copied).then_some((first,leaves))
    };
    if let Some((data,n)) = terrain {
        let last = bytes_for(n).context("terrain leaf count")? as usize;
        report["terrain_paths"] = paths(&data[HEADER_BYTES as usize..last])?;
    }
    Ok(report)
}

fn command_hex(bytes: &[u8]) -> String {
    let digits = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(digits[(b >> 4) as usize]));
        out.push(char::from(digits[(b & 15) as usize]));
    }
    out
}

fn decode(bytes: &[u8], copied: bool, leaves: usize) -> Result<Value> {
    ensure!(bytes_for(leaves) == Some(bytes.len() as u64), "regional readback size mismatch");
    let hash = eo_data::tables::sha256_hex(bytes);
    if !copied {
        ensure!(bytes.iter().all(|&b| b == 0), "failed regional copy changed the cleared witness");
        return Ok(json!({"header":[],"command_words_le_hex":"","readback_sha256":hash,
            "zero_suffix":true,"disabled_slots_zero":true,"selected_leaves":0,"selected_triangles":0}));
    }
    ensure!(leaves > 0, "copied regional selector had no leaves");
    let words: Vec<u32> = bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
    let (header, commands) = words.split_at(HEADER_WORDS);
    let mut count = 0u32;
    let mut triangles = 0u32;
    for row in commands.chunks_exact(COMMAND_WORDS) {
        if row[0] == 0 {
            ensure!(row == [0; COMMAND_WORDS], "disabled regional leaf retained a draw argument");
            continue;
        }
        ensure!(row[0] % 3 == 0 && row[0] <= (3 * eo_render::cluster_geometry::CLUSTER_TRIANGLES) as u32
            && row[1] == 1 && row[2].checked_add(row[0]).is_some(),
            "invalid regional indexed leaf");
        count += 1;
        triangles += row[0] / 3;
    }
    let mut expected = [0; HEADER_WORDS];
    expected[15] = count;
    expected[18] = triangles;
    expected[27] = triangles;
    ensure!(header == expected, "regional selection counters disagree with commands");
    // Compact exact representation; one hex byte pair per original mapped
    // command byte, preserving every disabled slot and signed base bits.
    let commands_hex = command_hex(&bytes[HEADER_BYTES as usize..]);
    Ok(json!({"header":header,"command_words_le_hex":commands_hex,"readback_sha256":hash,
        "disabled_slots_zero":true,"selected_leaves":count,"selected_triangles":triangles}))
}

impl Readback {
    pub(super) fn record(
        device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, renderer: &Renderer,
        frame: u64, revision: String, cam: &Camera, viewport: [u32; 2], planet: (&Flight, &FlyMode),
        requests: Requests,
    ) -> Result<Self> {
        // MetalFX can finish and replace the opaque encoder even when
        // worker splitting is off. Do not certify that as one submission.
        ensure!(requests.any() && !renderer.look.sky.options().metalfx,
            "regional command readback requires a single encoder without MetalFX");
        let status = renderer.planet_cluster_status();
        let (planet, scene) = cut(renderer, planet, cam, status.as_ref())?;
        let jitter = renderer.look.sky.jitter();
        let sampled = Camera { jitter:[cam.jitter[0]+jitter[0],cam.jitter[1]+jitter[1]], ..*cam };
        let sampled_matrix = sampled.view_proj();
        ensure!(renderer.look.current_camera() == Some((sampled_matrix, cam.eye,
            cam.forward(), cam.fov_y_deg.to_radians())), "regional sampled camera changed");
        let (leaves, cluster_bytes) = if requests.clusters {
            let leaves = status.as_ref().filter(|s| s["attached"] == true)
                .map_or(Ok(0), |s| {
                    let n = s["leaves"].as_u64().context("missing regional leaf count")?;
                    usize::try_from(n).context("regional leaf count overflow")
                })?;
            let size = submission_bytes(leaves).context("regional readback leaf cap")?;
            ensure!(renderer.planet_cluster_evidence_bytes(true) == (leaves > 0).then_some(size),
                "regional evidence allocation mismatch");
            (Some(leaves), size)
        } else {
            (None, 0)
        };
        let mut secondary = None;
        if requests.clusters {
            let second = renderer.planet_secondary_terrain_bytes();
            ensure!(second.is_some() == status.as_ref().is_some_and(|s|
                s["kit"]["attached"] == true && s["terrain"]["attached"] == true),
                "terrain attachment differs from receipt owner");
            if let Some(size) = second {
                let s = status.as_ref().context("missing regional status")?;
                let n = s["terrain"]["leaves"].as_u64().context("missing terrain leaf count")?;
                let count = usize::try_from(n).context("terrain leaf count overflow")?;
                ensure!(s["evidence_owner"] == "kit" && s["terrain"]["attached"] == true
                    && count > 0 && submission_bytes(count) == Some(size),
                    "regional terrain evidence allocation mismatch");
                secondary = Some(TerrainCopy { leaves:count, size, copied:false });
            }
        }
        let stamp = requests.blades.then(|| BladeStamp::read(renderer));
        if let Some(stamp) = &stamp {
            ensure!(stamp.turf["blades"] == json!(stamp.status), "regional blade status disagrees with surface");
            if stamp.encoded() {
                ensure!(stamp.turf["last_bound"] == true &&
                    stamp.source["source_sha256"].as_str().is_some_and(|h|
                        h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())) &&
                    stamp.source["areas"].as_array().is_some_and(|a| !a.is_empty()),
                    "regional blade draw lacks the actual surveyed turf surface");
            }
        }
        let blade_bytes = if stamp.is_some() { BLADE_BYTES } else { 0 };
        let cluster_end = cluster_bytes.checked_add(secondary.map_or(0, |t| t.size))
            .context("regional terrain size overflow")?;
        let size = cluster_end.checked_add(blade_bytes).context("regional evidence size overflow")?;
        ensure!(size != 0 && size <= device.limits().max_buffer_size, "regional evidence allocation mismatch");
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen regional evidence receipt"), size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.clear_buffer(&buffer, 0, None);
        let copied = requests.clusters && renderer.copy_planet_cluster_evidence(enc, &buffer, 0, true);
        ensure!(!requests.clusters || copied == status.as_ref().is_some_and(|s| {
            if s["evidence_owner"] == "terrain" { s["terrain"]["active"] == true }
            else { s["kit"]["active"] == true }
        }), "regional copy disagrees with encoded selection");
        if let Some(t) = &mut secondary {
            t.copied = renderer.copy_planet_secondary_terrain(enc, &buffer, cluster_bytes);
            ensure!(t.copied == status.as_ref().is_some_and(|s| s["terrain"]["active"] == true),
                "regional terrain copy disagrees with encoded selection");
        }
        let blade = if let Some(stamp) = stamp {
            let copied = renderer.copy_planet_blade_evidence(enc,&buffer,cluster_end);
            ensure!(copied == stamp.encoded(), "regional blade copy disagrees with draw");
            Some(BladeCopy { stamp,copied })
        } else { None };
        let (send, ready) = mpsc::channel();
        enc.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        Ok(Self { buffer, ready, frame, revision, camera:camera_json(cam),
            sampled:json!({"jitter":sampled.jitter,"view_proj":sampled_matrix.to_cols_array()}),
            sampled_matrix, viewport, planet, scene, status, copied, leaves, cluster_bytes, secondary, blade })
    }

    // Called only after the existing offscreen submission-specific GPU wait.
    pub(super) fn finish(
        self, renderer: &Renderer, frame: u64, revision: &str, cam: &Camera,
        viewport: [u32; 2], planet: Option<(&Flight, &FlyMode)>,
    ) -> Result<Reports> {
        let status = renderer.planet_cluster_status();
        let (end_cut, end_scene) = cut(renderer, planet.context("regional controller disappeared")?, cam, status.as_ref())?;
        ensure!(self.frame == frame && self.revision == revision && self.camera == camera_json(cam)
            && self.viewport == viewport && self.planet == end_cut
            && same_scene(self.scene.as_ref(),end_scene.as_ref())
            && self.status == status
            && renderer.look.current_camera() == Some((self.sampled_matrix,cam.eye,cam.forward(),cam.fov_y_deg.to_radians())),
            "regional readback belongs to a different presented frame");
        if let Some(blade) = &self.blade {
            ensure!(blade.stamp == BladeStamp::read(renderer),
                "regional blade draw or turf changed before readback");
        }
        self.ready.try_recv().context("regional map callback not completed by submission wait")??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        let end = self.cluster_bytes + self.secondary.map_or(0, |t| t.size);
        let (cluster_words, blade_words) = mapped.split_at(end as usize);
        let cluster = self.leaves.map(|leaves| paired_submission(
            cluster_words, leaves, self.copied,
            self.status.as_ref().is_some_and(|s| s["evidence_owner"] == "terrain"),
            self.secondary, |selected| renderer.planet_scene().context("regional terrain detached")?
                .terrain_path_receipt(selected),
        ));
        let blade = self.blade.as_ref().map(|b| decode_blades(blade_words,b.copied,&b.stamp));
        drop(mapped);
        self.buffer.unmap();
        let common = |report: &mut Value| {
            report["status"] = json!("recorded");
            report["presented_frame"] = json!(frame);
            report["presented_revision"] = json!(revision);
            report["camera"] = self.camera.clone();
            report["sampled_camera"] = self.sampled.clone();
            report["viewport"] = json!(viewport);
            stamp_cut(report, &self.planet);
            report["same_encoder"] = json!(true);
            report["submitted"] = json!(true);
            report["copy_attempted"] = json!(true);
        };
        let unavailable = |e: anyhow::Error| json!({"status":"unavailable","reason":e.to_string()});
        let clusters = cluster.map(|result| {
            let mut report = match result { Ok(report) => report, Err(e) => return unavailable(e) };
            common(&mut report);
            report["schema"] = json!("regional-selector-readback-v2");
            report["cluster_status"] = json!(self.status);
            report["buffer_bytes"] = json!(self.cluster_bytes);
            report["command_slots"] = json!(self.leaves.unwrap());
            report["copied"] = json!(self.copied);
            report
        });
        let blades = blade.map(|result| {
            let mut report = match result { Ok(report) => report, Err(e) => return unavailable(e) };
            let b = self.blade.unwrap();
            common(&mut report);
            report["schema"] = json!("regional-blade-readback-v1");
            report["blade_status"] = json!(b.stamp.status);
            report["turf"] = b.stamp.turf;
            report["source"] = b.stamp.source;
            report["buffer_bytes"] = json!(BLADE_BYTES);
            report["copied"] = json!(b.copied);
            report["cut_identity_checked"] = json!(true);
            report["scope"] = json!("Same-submission indirect instance count. Does not establish winning blade pixels, material appearance, shadow visibility, or motion.");
            report
        });
        Ok(Reports { clusters,blades })
    }
}

// Preserve the selector v2 cut identity both at the top level and in the
// complete flight snapshot. Blade and geometry copies share the same stamp.
fn stamp_cut(report: &mut Value, planet: &Value) {
    report["cell"] = planet["cell"].clone();
    report["package_requested"] = planet["package_requested"].clone();
    report["package_revision"] = planet["package_revision"].clone();
    report["planet"] = planet.clone();
}

/// Check the CPU Flight stamp already carried by the pending Status/Frame.
/// Do not attach device evidence to a request from a different route.
fn matches_cut_reply(report: &Value, reply: &Value, input_active: bool) -> bool {
    let planet = &reply["planet"];
    // Play actions can enter this batch after Status without a scene edit.
    planet["input_active"].as_bool() == Some(input_active)
        && report["presented_revision"].is_string()
        && report["presented_revision"] == reply["revision"]
        && report["cell"] == planet["cell"]
        && report["package_requested"] == planet["package_requested"]
        && report["package_revision"] == planet["package_revision"]
        && (matches!(planet["view"].as_str(), Some("city" | "player"))
            || (matches!(planet["view"].as_str(), Some("flight" | "walking"))
                && planet["package_requested"].is_boolean() && planet.get("package_revision").is_some()
                && report.get("package_revision").is_some() && report["planet"].get("package_revision").is_some()))
        && ["view","cell","package_requested","package_revision","objects","kit_groups","eye_llh","feet_llh"].iter()
        .all(|&k| report["planet"][k] == planet[k])
}

pub(super) fn matches_reply(report: &Value, reply: &Value, input_active: bool) -> bool {
    matches_cut_reply(report,reply,input_active)
        && report["cluster_status"] == reply["rendering"]["planet"]["clusters"]
}

pub(super) fn matches_blade_reply(report: &Value, reply: &Value, input_active: bool) -> bool {
    let surface = &reply["rendering"]["planet"]["surface"];
    matches_cut_reply(report,reply,input_active) && report["cut_identity_checked"] == true
        && report["turf"] == surface["turf"]
        && report["blade_status"] == surface["turf"]["blades"]
        && report["source"] == surface["surveyed_paths"]["turf_grid"]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_live_readback_requires_complete_bare_terrain_and_matching_cut() -> Result<()> {
        use crate::planet::{Options, parse_pos, tests as planet_tests};
        use eo_data::{Frame, geo::GeoFrame};
        let grid = planet_tests::grid();
        for (indirect, start) in [(true, "0,179.99,100"), (false, "0,-179.99,100")] {
            let mut fly = FlyMode::default();
            let options = Options {
                on: true, no_cache: true, clusters: indirect, start: Some(parse_pos(start)?),
                ..Default::default()
            };
            let flight = Flight::start(&options, None, GeoFrame::new(Frame::sf(), 1., 1.), &mut fly, &grid)?;
            let mut planet = flight.live_status(&fly);
            planet["input_active"] = json!(false);
            let (_, scene, space) = flight.view(&fly, 1.).context("surface flight")?;
            assert!(!space);
            let triangles = scene.triangles();
            let indices = triangles * 3;
            let leaves = if indirect { 32 } else { 0 };
            let submissions = u32::from(indirect);
            let status = json!({
                "active":indirect, "attached":indirect, "requested":indirect,
                "kit":{"active":false,"attached":false}, "routed_objects":0,
                "evidence_owner":indirect.then_some("terrain"), "leaves":leaves,
                "submissions":submissions, "terrain":{
                    "active":indirect, "attached":indirect, "stitched_indices":indices,
                    "indices":if indirect { indices } else { 0 },
                    "direct_indices":if indirect { 0 } else { indices },
                    "preview_pieces":0, "leaves":leaves, "submissions":submissions
                }
            });
            settled_region(&planet, Some(&status), triangles)?;
            assert!(settled_region(&planet, None, triangles).is_err());
            assert!(settled_region(&planet, Some(&status), triangles + 1).is_err());
            for (key, wrong) in [
                ("/requested", json!(!indirect)), ("/evidence_owner", json!("kit")),
                ("/kit/attached", json!(true)), ("/leaves", json!(leaves + 1)),
                ("/terrain/active", json!(!indirect)), ("/terrain/direct_indices", json!(1)),
                ("/terrain/submissions", json!(2)), ("/terrain/preview_pieces", json!(1)),
            ] {
                let mut stale = status.clone();
                *stale.pointer_mut(key).unwrap() = wrong;
                assert!(settled_region(&planet, Some(&stale), triangles).is_err(), "{key}");
            }
            let mut report = json!({"presented_revision":"r1", "cluster_status":status});
            stamp_cut(&mut report, &planet);
            let mut reply = json!({"planet":planet, "revision":"r1", "rendering":{"planet":{"clusters":status}}});
            assert!(matches_reply(&report, &reply, false));
            for (key, wrong) in [
                ("view", json!("streaming")), ("package_requested", json!(true)),
                ("package_revision", json!("b".repeat(64))), ("objects", json!(1)),
                ("kit_groups", json!(1)), ("cell", json!("")),
            ] {
                let mut stale = reply.clone();
                stale["planet"][key] = wrong;
                assert!(!matches_reply(&report, &stale, false), "{key}");
                assert!(settled_region(&stale["planet"], Some(&status), triangles).is_err(), "{key}");
            }
            reply["planet"].as_object_mut().unwrap().remove("package_revision");
            assert!(!matches_reply(&report, &reply, false));
            assert!(settled_region(&reply["planet"], Some(&status), triangles).is_err());
            planet["package_requested"] = json!(true);
            planet["package_revision"] = json!("malformed");
            assert!(settled_region(&planet, Some(&status), triangles).is_err());
            planet["package_revision"] = json!("b".repeat(64));
            assert!(settled_region(&planet, Some(&status), triangles).is_err());
            planet["objects"] = json!(1);
            settled_region(&planet, Some(&status), triangles)?;
        }
        Ok(())
    }

    #[test]
    fn regional_live_readback_rejects_an_intervening_edit() {
        let mut reply = json!({
            "revision":"a-4", "planet":{"view":"player","input_active":false}, "rendering":{"planet":null}
        });
        let mut report = json!({"planet":{"view":"player"}, "cluster_status":null, "presented_revision":"a-5"});
        assert!(!matches_reply(&report, &reply, false));
        reply["revision"] = json!("a-5");
        assert!(matches_reply(&report, &reply, false));
        assert!(!matches_reply(&report, &reply, true));
        report["planet"]["view"] = json!("streaming");
        assert!(!matches_reply(&report, &reply, false));
    }

    #[test]
    fn regional_blade_evidence_distinguishes_empty_detached_and_current_draw() {
        let empty = BladeStamp { status:None,turf:Value::Null,source:Value::Null };
        let ready = BladeStamp {
            status:Some(json!({"index_count":60,"candidates_max":50176,"indirect_commands":17,"last_draw_encoded":true})),
            turf:Value::Null,source:Value::Null,
        };
        let zero = bytes(&[0;5]);
        let absent = decode_blades(&zero,false,&empty).unwrap();
        assert_eq!(absent["draw_state"],"not_encoded");
        assert!(absent["instance_count"].is_null());
        assert!(decode_blades(&zero,true,&empty).is_err());
        assert!(decode_blades(&zero,false,&ready).is_err());
        let none = decode_blades(&bytes(&[60,0,0,0,0]),true,&ready).unwrap();
        assert_eq!(none["draw_state"],"encoded_empty");
        assert_eq!(none["active"],false);
        let actual = decode_blades(&bytes(&[60,23,0,0,0]),true,&ready).unwrap();
        assert_eq!(actual["instance_count"],23);
        assert_eq!(actual["draw_generation"],17);
        assert_eq!(actual["active"],true);
        for bad in [[0,23,0,0,0],[60,50177,0,0,0],[60,23,1,0,0],[60,23,0,u32::MAX,0],[60,23,0,0,1]] {
            assert!(decode_blades(&bytes(&bad),true,&ready).is_err());
        }
        assert!(decode_blades(&bytes(&[60,23,0,0,0]),false,&empty).is_err());
        assert!(decode_blades(&zero[..16],false,&empty).is_err());
    }

    #[test]
    fn regional_blades_require_same_live_cut_and_rpc_receipt() {
        let a = Arc::new(7);
        let b = Arc::new(7);
        let first = Arc::downgrade(&a);
        let next = Arc::downgrade(&b);
        assert!(same_scene(Some(&first),Some(&Arc::downgrade(&a))));
        assert!(!same_scene(Some(&first),Some(&next)));
        assert!(!same_scene(Some(&first),None));
        drop(a);
        assert!(!same_scene(Some(&first),Some(&first)));

        let source = json!({"source_sha256":"a","areas":[17]});
        let blade = json!({"indirect_commands":3,"last_draw_encoded":true});
        let turf = json!({"last_bound":true,"blades":blade});
        let planet = json!({"view":"walking","cell":"123","package_requested":true,"package_revision":"r",
            "eye_llh":[1,2,3],"feet_llh":[1,2,1],"input_active":false});
        let mut report = json!({"presented_revision":"a-5",
            "source":source,"turf":turf,"blade_status":blade,"cut_identity_checked":true});
        stamp_cut(&mut report, &planet);
        assert_eq!(report["cell"], "123");
        assert_eq!(report["package_revision"], "r");
        let mut reply = json!({"revision":"a-5","planet":planet,"rendering":{"planet":{"surface":{
            "surveyed_paths":{"turf_grid":source},"turf":turf}}}});
        assert!(matches_blade_reply(&report,&reply,false));
        let mut cluster = json!({"presented_revision":"a-5","cluster_status":{"runs":7}});
        stamp_cut(&mut cluster, &planet);
        reply["rendering"]["planet"]["clusters"] = json!({"runs":7});
        assert!(matches_reply(&cluster,&reply,false));
        for key in ["cell", "package_requested", "package_revision"] {
            let mut other = report.clone();
            other[key] = json!("previous");
            let mut previous = cluster.clone();
            previous[key] = other[key].clone();
            assert!(!matches_reply(&previous,&reply,false));
            assert!(!matches_blade_reply(&other,&reply,false));
        }
        reply["rendering"]["planet"]["surface"]["turf"]["blades"]["indirect_commands"] = json!(4);
        assert!(!matches_blade_reply(&report,&reply,false));
        reply["rendering"]["planet"]["surface"]["turf"] = turf;
        reply["rendering"]["planet"]["surface"]["surveyed_paths"]["turf_grid"]["areas"] = json!([18]);
        assert!(!matches_blade_reply(&report,&reply,false));
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w|w.to_le_bytes()).collect()
    }
    #[test]
    fn regional_live_readback_verifies_actual_runs_against_retained_leaves() {
        assert_eq!(submission_bytes(LEAF_CAP), Some(1_310_832));
        assert_eq!(submission_bytes(usize::MAX), None);
        let mut words = vec![0u32; HEADER_WORDS];
        words[15] = 2;
        words[18] = 131;
        words[27] = 131;
        words.extend([384, 1, 36, u32::MAX, 7, 9, 1, 420, u32::MAX, 7]);
        words.extend([393, 1, 36, u32::MAX, 7, 0, 0, 0, 0, 0]);
        let b = bytes(&words);
        let result = decode_submission(&b, true, 2).unwrap();
        assert_eq!(result["submitted_draws"], 1);
        assert_eq!(result["selected_leaves"], 2);
        assert_eq!(result["submitted_words_le_hex"].as_str().unwrap().len(), 80);
        assert_eq!(result["readback_sha256"], eo_data::tables::sha256_hex(&b));
        assert!(decode_submission(&b, true, 1).is_err());
        assert!(decode_submission(&b[..b.len()-40], true, 2).is_err());
        words[HEADER_WORDS + 10 + 4] += 1;
        assert!(decode_submission(&bytes(&words), true, 2).is_err());
        let mut untouched = vec![0u8; b.len()];
        assert_eq!(decode_submission(&untouched, false, 2).unwrap()["submitted_draws"], 0);
        *untouched.last_mut().unwrap() = 1;
        assert!(decode_submission(&untouched, false, 2).is_err());
    }

    #[test]
    fn regional_live_readback_keeps_kit_and_terrain_separate() {
        let packet = |cmd: [u32;5]| {
            let mut words = vec![0;HEADER_WORDS];
            words[15] = 1;
            words[18] = cmd[0]/3;
            words[27] = words[18];
            words.extend(cmd);
            words.extend(cmd);
            bytes(&words)
        };
        let kit = packet([12,1,24,7,3]);
        let terrain = packet([9,1,48,0,0]);
        let pair = [kit.as_slice(),terrain.as_slice()].concat();
        let second = Some(TerrainCopy { leaves:1, size:terrain.len() as u64, copied:true });
        let expect_terrain = |data:&[u8]| -> Result<Value> {
            ensure!(data==bytes(&[9,1,48,0,0]),"selected terrain changed");
            Ok(json!({"selected_bend_leaves":1}))
        };
        let both = paired_submission(&pair,1,true,false,second,expect_terrain).unwrap();
        assert_eq!(both["selected_triangles"],4);
        assert_eq!(both["terrain_submission"]["selected_triangles"],3);
        assert_eq!(both["terrain_paths"]["selected_bend_leaves"],1);
        let single = paired_submission(&terrain,1,true,true,None,expect_terrain).unwrap();
        assert_eq!(single["terrain_paths"],both["terrain_paths"]);
        assert!(single["terrain_submission"].is_null());
        assert!(paired_submission(&pair,1,true,true,second,expect_terrain).is_err());
        assert!(paired_submission(&pair,1,true,false,None,expect_terrain).is_err());
        assert!(paired_submission(&kit,1,true,false,second,expect_terrain).is_err());
        let mut stale = pair;
        let last = stale.len() - 1;
        stale[last] = 1;
        assert!(paired_submission(&stale,1,true,false,second,expect_terrain).is_err());
    }

    #[test]
    fn regional_live_readback_caps_and_checks_disabled_slots() {
        assert_eq!(bytes_for(0), Some(112));
        assert_eq!(bytes_for(32_768), Some(655_472));
        assert!(bytes_for(32_769).is_none() && bytes_for(usize::MAX).is_none());
        let mut words = vec![0;HEADER_WORDS + 2*COMMAND_WORDS];
        words[15] = 1;
        words[18] = 2;
        words[27] = 2;
        words[HEADER_WORDS..HEADER_WORDS+COMMAND_WORDS].copy_from_slice(&[6,1,3,u32::MAX,7]);
        let decoded = decode(&bytes(&words), true, 2).unwrap();
        assert_eq!(decoded["selected_triangles"], 2);
        assert_eq!(decoded["command_words_le_hex"].as_str().unwrap().len(), 80);
        words[HEADER_WORDS+COMMAND_WORDS+3] = 1;
        assert!(decode(&bytes(&words), true, 2).is_err());
        assert!(decode(&[0;112], false, 0).is_ok());
        assert!(decode(&[1;112], false, 0).is_err());
        assert!(decode(&[0;111], false, 0).is_err());
    }
}
