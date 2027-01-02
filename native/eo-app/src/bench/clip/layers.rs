//! Capture the first refresh of explicitly selected secondary views on a saved
//! gameplay tick. A window that saw no refresh is reported as missing.
use anyhow::{Context, Result, ensure};
use eo_render::probe::layers::{self, Layer, Pending, Request};
use eo_render::{GpuContext, Renderer, wgpu};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Sun,
    Probe,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sample {
    kind: Kind,
    view: u32,
    start: usize,
    end: usize,
}

#[derive(Clone, Default)]
pub(super) struct Schedule {
    remaining: Vec<Sample>,
}

impl Schedule {
    pub(super) fn parse(c: &Value, frames: usize, every: usize) -> Result<Self> {
        let Some(requests) = c.get("secondary_layers") else {
            return Ok(Self::default());
        };
        let remaining: Vec<Sample> = serde_json::from_value(requests.clone())?;
        ensure!(
            (1..=12).contains(&remaining.len()),
            "request 1 to 12 secondary layers"
        );
        for (i, q) in remaining.iter().enumerate() {
            let count = match q.kind {
                Kind::Sun => 3,
                Kind::Probe => 6,
            };
            ensure!(
                q.view < count
                    && q.start <= q.end
                    && q.end <= frames
                    && q.start.div_ceil(every) * every <= q.end,
                "invalid secondary view or no saved frame in its interval"
            );
            ensure!(
                !remaining[..i].iter().any(|other| q.kind == other.kind
                    && q.view == other.view
                    && q.start <= other.end
                    && other.start <= q.end),
                "overlapping requests for one secondary layer"
            );
        }
        Ok(Self { remaining })
    }

    pub(super) fn prepare<'a>(
        &self,
        r: &'a Renderer,
        tick: usize,
    ) -> Result<Vec<(Sample, Request<'a>)>> {
        let mut requests = Vec::new();
        for &q in &self.remaining {
            if !(q.start..=q.end).contains(&tick) {
                continue;
            }
            ensure!(
                r.frame_bounds().is_some() && r.cluster_draw.is_some(),
                "secondary layer capture requires a bounded diagnostic city clip"
            );
            let layer = match q.kind {
                Kind::Sun => Layer::Sun(q.view),
                Kind::Probe => Layer::Probe(q.view),
            };
            if let Some(request) = layers::prepare(r, layer)? {
                requests.push((q, request));
            }
        }
        Ok(requests)
    }

    pub(super) fn finish(&self, header: &mut serde_json::Map<String, Value>) {
        if !self.remaining.is_empty() {
            header.insert("missing_secondary_layers".into(), json!(self.remaining));
        }
    }

    pub(super) fn save(
        &mut self,
        ctx: &GpuContext,
        dir: &Path,
        record: &mut Value,
        samples: Vec<(Sample, Pending)>,
    ) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let tick = record["sim_frame"]
            .as_u64()
            .context("missing simulation tick")?;
        let serial = record["cluster_geometry"]["submitted_serial"]
            .as_u64()
            .context("missing cluster serial")?;
        let mut evidence = Vec::new();
        for (q, pending) in samples {
            let image = pending.read(ctx)?;
            let mut m = image.metadata;
            let kind = match q.kind {
                Kind::Sun => "sun",
                Kind::Probe => "probe",
            };
            ensure!(
                m["kind"] == kind
                    && m["view"] == q.view
                    && m["serial"] == serial
                    && m["frame"].as_u64().is_some_and(|f| f > 0)
                    && image.rgba16_float.is_some() == (q.kind == Kind::Probe),
                "misattributed secondary view"
            );
            let write = |channel: &str, bytes: &[u8]| -> Result<Value> {
                let file = format!("layer-{tick:04}-{kind}-{}-{channel}.bin", q.view);
                std::fs::write(dir.join(&file), bytes)?;
                Ok(
                    json!({"file":file,"bytes":bytes.len(),"sha256":eo_assets::glb::sha256_hex(bytes)}),
                )
            };
            m["depth"] = write("depth", &image.depth)?;
            if let Some(color) = image.rgba16_float {
                m["raw"] = write("raw", &color)?;
            }
            m["request"] = json!(q);
            m["sim_frame"] = json!(tick);
            self.remaining.retain(|other| {
                !(q.kind == other.kind && q.view == other.view && q.start == other.start)
            });
            evidence.push(m);
        }
        record["secondary_layers"] = json!(evidence);
        Ok(())
    }
}

pub(super) fn copy(
    ctx: &GpuContext,
    enc: &mut wgpu::CommandEncoder,
    requests: Vec<(Sample, Request<'_>)>,
) -> Result<Vec<(Sample, Pending)>> {
    let mut out = Vec::new();
    for (q, r) in requests {
        if let Some(pending) = r.copy(ctx, enc)? {
            out.push((q, pending));
        }
    }
    Ok(out)
}

#[test]
fn secondary_layers_require_saved_ticks_and_unambiguous_views() {
    let parse = |v| Schedule::parse(&json!({"secondary_layers":v}), 60, 4);
    let sun = json!({"kind":"sun","view":2,"start":3,"end":4});
    let probe = json!({"kind":"probe","view":5,"start":4,"end":60});
    assert!(
        Schedule::parse(&json!({}), 60, 4)
            .unwrap()
            .remaining
            .is_empty()
    );
    let plan = parse(json!([sun, probe])).unwrap();
    let mut header = serde_json::Map::new();
    plan.finish(&mut header);
    assert_eq!(header["missing_secondary_layers"], json!([sun, probe]));
    assert!(parse(json!([sun, sun])).is_err());
    for (k, v) in [
        ("start", 5),
        ("end", 3),
        ("view", 3),
        ("end", 61),
        ("extra", 1),
    ] {
        let mut bad = sun.clone();
        bad[k] = json!(v);
        assert!(parse(json!([bad])).is_err());
    }
    assert!(parse(json!([{"kind":"probe","view":6,"start":0,"end":1}])).is_err());
    assert!(parse(json!([{"kind":"sun","view":0,"start":1,"end":3}])).is_err());
    assert!(
        parse(json!([{"kind":"sun","view":0,"start":0,"end":3},
                         {"kind":"sun","view":0,"start":4,"end":5}]))
        .is_ok()
    );
}
