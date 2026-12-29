//! Independent checks on the published face and drink. All positions
//! include live skinning and facial morphs, including changes after IK.
use super::*;
use eo_agents::{M_ROLE_FACE_SKIN, M_ROLE_LIPS, vertex_role};
use eo_sim::output::HeldPropKind;
use std::io::{BufWriter, Write};

pub(super) struct SipAudit {
    log: BufWriter<std::fs::File>,
    cup: u32,
    tab: Vec3,
    shell: super::digits::Shell,
    sampled: std::collections::HashMap<u32, usize>,
    saved: usize,
    last_close: Option<usize>,
}

impl SipAudit {
    pub fn new(lib: &Library, dir: &Path) -> Result<Self> {
        let slot = eo_agents::props::prop_slot(HeldPropKind::CoffeeCup).context("no cup slot")?;
        let cup = *lib.meta.handheld_prop_models.get(slot).context("no cup in library")?;
        let mesh = lib
            .models
            .get(cup as usize)
            .and_then(|model| model.meshes.first())
            .and_then(|&index| lib.meshes.get(index as usize))
            .context("detailed sip measurements require a cooked cup")?;
        let span = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
        let verts =
            &lib.vertices[mesh.base_vertex as usize..][..=*span.iter().max().context("empty cup")? as usize];
        // The high patch of the original lid is the tab. Locate its outer
        // edge from the actual cooked vertices, without using the IK target.
        let top = verts.iter().map(|v| v.pos[1]).fold(f32::NEG_INFINITY, f32::max);
        let high = verts
            .iter()
            .filter(|v| v.pos[1] >= top - 1e-5)
            .map(|v| Vec3::from(v.pos));
        let first = high.clone().reduce(Vec3::min).context("no lid")?;
        let last = high.reduce(Vec3::max).unwrap();
        let mut tab = 0.5 * (first + last);
        if tab.z.abs() > tab.x.abs() {
            tab.z = if tab.z > 0. { last.z } else { first.z };
        } else {
            tab.x = if tab.x > 0. { last.x } else { first.x };
        }
        ensure!(
            tab.x.hypot(tab.z) > 0.020,
            "the installed cup lacks its raised drinking tab"
        );
        eprintln!("measured drinking tab {tab:?}");
        Ok(Self {
            log: BufWriter::new(std::fs::File::create(dir.join("sips.jsonl"))?),
            cup,
            tab,
            shell: super::digits::Shell::read(lib, cup),
            sampled: Default::default(),
            saved: 0,
            last_close: None,
        })
    }

    pub fn flush(&mut self) -> Result<()> {
        self.log.flush()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &mut self,
        cast: &Cast,
        frame: &HeroFrameOutput,
        instances: &[GpuAgent],
        agent: usize,
        cid: u32,
        centre: Vec3,
        phase: f32,
        tick: usize,
        panel: &Panel,
        dir: &Path,
        follow: bool,
    ) -> Result<()> {
        let lib = &cast.library;
        let actor = frame
            .instances
            .iter()
            .find(|h| h.mesh_slice[3] as usize == agent)
            .context("missing drinking pose")?;
        let body = &instances[agent];
        let cup = instances
            .iter()
            .filter(|p| p.model == self.cup)
            .min_by(|a, b| {
                Vec3::from(a.pos)
                    .distance_squared(centre)
                    .total_cmp(&Vec3::from(b.pos).distance_squared(centre))
            })
            .context("no emitted drink")?;
        let base = Vec3::from(cup.pos);
        ensure!(
            base.distance(centre) < 0.002,
            "wrong emitted drink for {cid} at {tick}"
        );
        let rotation = Quat::from_array(cup.rot);
        let tab = base + rotation * (self.tab * cup.scale);
        let mesh = &lib.meshes[lib.models[body.model as usize].meshes[0] as usize];
        let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
        let start = mesh.base_vertex as usize;
        let count = 1 + *indices.iter().max().context("empty hero")? as usize;
        let origin = Vec3::from_slice(&actor.pos_scale);
        let rot = Quat::from_array(actor.rot);
        let fitted = lib.meta.metahuman_actor.as_ref().is_some_and(|cast| cast.models.contains(&body.model));
        let mut lip_sum = Vec3::ZERO;
        let mut lips = 0u32;
        let mut nearest = f32::INFINITY;
        let mut intrusion = 0.0f32;
        let mut closest = Vec3::ZERO;
        for i in start..start + count {
            let role = vertex_role(lib.vertices[i].tag);
            if !matches!(role, M_ROLE_LIPS | M_ROLE_FACE_SKIN) {
                continue;
            }
            let (p, _) = cast.skin(frame, actor, i);
            let point = origin + rot * (p * actor.pos_scale[3]);
            if role == M_ROLE_LIPS
                || (fitted && lib.hero_extra.get(i).is_some_and(eo_agents::library::metahuman::lip_surface))
            {
                lips += 1;
                lip_sum += point;
                let distance = point.distance(tab);
                if distance < nearest {
                    nearest = distance;
                    closest = point;
                }
            }
            let local = rotation.inverse() * (point - base) / cup.scale;
            // Conservative cylinder enclosing the main lid and sleeve.
            // Tab contact is measured separately at its raised outer edge.
            let radial = local.x.hypot(local.z);
            let under = 0.075 - local.y;
            let side = if local.y >= 0.053 { 0.0455 } else { 0.043 };
            intrusion = intrusion.max(under.min(side - radial).min(local.y + 0.072) * cup.scale);
        }
        ensure!(lips > 0, "no measured lips for {cid}");
        let mouth = lip_sum / lips as f32;
        let inspect = (0.52..0.56).contains(&phase)
            && self.sampled.get(&cid).is_none_or(|previous| tick > previous + 60);
        let hand = if inspect {
            self.sampled.insert(cid, tick);
            Some(self.shell.inspect(cast, frame, actor, body.model, cup, start..start + count)?)
        } else {
            None
        };
        serde_json::to_writer(
            &mut self.log,
            &serde_json::json!({
               "cid":cid,"tick":tick,"phase":phase,"actor":body.model,
               "tab":tab.to_array(),"mouth":mouth.to_array(),"nearest":closest.to_array(),
               "gap_m":nearest,"face_overlap_m":intrusion,
               "centre_m":mouth.distance(tab),"hand":hand,
               "tilt_deg":(rotation*Vec3::Y).angle_between(Vec3::Y).to_degrees()
            }),
        )?;
        writeln!(self.log)?;
        if follow
            && self.saved < 6
            && (0.52..0.56).contains(&phase)
            && self.last_close.is_none_or(|previous| tick > previous + 60)
        {
            let focal = mouth + rot * Vec3::new(0., -0.038, 0.042);
            let eye = focal + rot * Vec3::new(0.59, 0.005, 0.19);
            let mut detail = panel.detail(eye, focal);
            cast.paint(&mut detail, frame, instances);
            detail.image().save_png(&dir.join(format!("sip-{tick:06}.png")))?;
            let eye = base + rot * Vec3::new(-0.49, -0.060, 0.18);
            let mut detail = panel.detail(eye, base);
            cast.paint(&mut detail, frame, instances);
            detail.image().save_png(&dir.join(format!("fingers-{tick:06}.png")))?;
            self.saved += 1;
            self.last_close = Some(tick);
        }
        Ok(())
    }
}
