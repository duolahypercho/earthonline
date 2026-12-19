//! Replace just the rolling stock between two frames of a supervised
//! comparison. Single-set play never enters here. Keep all other dynamic
//! objects in place, including the reserved slots for animated passengers.
use super::*;
use crate::agents::AgentsGpu;
use anyhow::{Context, Result, ensure};

/// A side keeps the other set's binding to its own bones and agent buffers.
/// Once a side has been built, drawing it again reuses that skin pass.
#[derive(Default)]
pub struct RailSwap {
    skin: Option<Box<crate::rt_match::RtSkinGpu>>,
}

/// Half-open spans relative to the start of a dynamic buffer section.
/// Find a span that can hold either side, so restoring is always possible.
fn place(cap: u32, occupied: &mut [(u32, u32)], need: u32) -> Option<u32> {
    occupied.sort_unstable();
    let mut free = 0;
    for &(begin, end) in occupied.iter() {
        if free <= begin && begin - free >= need {
            return Some(free);
        }
        free = free.max(end);
    }
    (free <= cap && cap - free >= need).then_some(free)
}

fn dimensions(models: &[&RtDynModel]) -> Result<[u32; 3]> {
    let mut size = [0_usize; 3];
    for m in models {
        ensure!(
            !m.vertices.is_empty() && !m.parts.is_empty(),
            "empty rolling stock section"
        );
        size[0] += m.parts.len();
        size[1] += m.vertices.len();
        for (ix, _) in &m.parts {
            ensure!(
                ix.len() >= 3 && ix.len() % 3 == 0,
                "invalid train index count"
            );
            size[2] += ix.len();
        }
    }
    Ok([
        size[0].try_into()?,
        size[1].try_into()?,
        size[2].try_into()?,
    ])
}

fn fit(
    models: &HashMap<(u32, u32), DynModelEntry>,
    replace: &HashSet<u32>,
    cap: [u32; 3],
    need: [u32; 3],
) -> Result<[u32; 3]> {
    let mut taken = [Vec::new(), Vec::new(), Vec::new()];
    for (&(kind, id), m) in models {
        if kind == RT_DYN_KIND_VEHICLE && replace.contains(&id) {
            continue;
        }
        taken[0].push((m.geo_base, m.geo_base + m.parts.len() as u32));
        if let Some(&(v, count, ..)) = m.parts.first() {
            let offset = v - DYN_VERT_FIRST;
            taken[1].push((offset, offset + count));
        }
        for &(_, _, i, n, _) in &m.parts {
            let offset = i - DYN_IDX_BASE_W as u32;
            taken[2].push((offset, offset + n));
        }
    }
    let mut at = [0; 3];
    for k in 0..3 {
        at[k] = place(cap[k], &mut taken[k], need[k])
            .with_context(|| format!("no space for both train revisions in RT pool section {k}"))?;
    }
    Ok(at)
}

impl RtScene {
    pub(crate) fn replace_rail(
        &mut self,
        previous: &AgentsGpu,
        incoming: &AgentsGpu,
        other: &mut RailSwap,
    ) -> Result<()> {
        let old = previous.rail_rt_models();
        let new = incoming.rail_rt_models();
        ensure!(
            !old.is_empty() && !new.is_empty(),
            "train ray meshes unavailable for this comparison"
        );
        let ids =
            |models: &[&RtDynModel]| models.iter().map(|m| m.model_id).collect::<HashSet<_>>();
        let replace = ids(&old);
        ensure!(
            replace.len() == old.len() && old.len() == new.len() && replace == ids(&new),
            "the two sets must have matching train and sliding door IDs"
        );
        let a = dimensions(&old)?;
        let b = dimensions(&new)?;
        let need = std::array::from_fn(|k| a[k].max(b[k]));
        let st = self.state.get_mut().unwrap();
        let cap = [
            st.dyn_geo_cap as u32,
            DYN_VERT_CAP as u32,
            DYN_IDX_CAP as u32,
        ];
        let at = fit(&st.dyn_models, &replace, cap, need)?;
        // The raster and ray passes read separate bind groups. The second
        // library's vertices or bones may begin at different offsets.
        if let Some(active) = self.skin.get_mut() {
            if other.skin.is_none() {
                let input = incoming
                    .rt_skin_inputs()
                    .context("missing passenger rig for the new fleet")?;
                let skin = crate::rt_match::RtSkinGpu::new(&self.device, &self.dyn_buf, &input)
                    .context("no traced passenger fits the new fleet")?;
                other.skin = Some(Box::new(skin));
            }
            let incoming_skin = other.skin.as_deref_mut().unwrap();
            ensure!(
                incoming_skin.layout == active.layout,
                "passenger skin slot layout changed"
            );
            std::mem::swap(active, incoming_skin);
        }

        // The renderer is exclusively borrowed here. All bounds and the
        // return path were checked before changing a single pool entry.
        for id in &replace {
            st.dyn_models.remove(&(RT_DYN_KIND_VEHICLE, *id));
        }
        let high = [st.dyn_geo_next, st.dyn_vert_next, st.dyn_idx_next];
        [st.dyn_geo_next, st.dyn_vert_next, st.dyn_idx_next] = at;
        st.tlas_live = false;
        st.skin_active.clear();
        st.people_synced_once = false;
        st.agents_synced_once = false;
        self.register_dyn_library(
            RT_DYN_KIND_VEHICLE,
            RtDynLibrary {
                models: new.into_iter().cloned().collect(),
            },
        );
        let st = self.state.get_mut().unwrap();
        // Keep enough room to put the larger set back, even if new
        // non-train models are registered while this side is visible.
        st.dyn_geo_next = high[0].max(at[0] + need[0]);
        st.dyn_vert_next = high[1].max(at[1] + need[1]);
        st.dyn_idx_next = high[2].max(at[2] + need[2]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(geo: u32, v: u32, i: u32) -> DynModelEntry {
        DynModelEntry {
            geo_base: geo,
            parts: vec![(DYN_VERT_FIRST + v, 8, DYN_IDX_BASE_W as u32 + i, 12, 0)],
            radius: 1.,
            triangles: 4,
            blas: None,
        }
    }

    #[test]
    fn rail_swaps_preserve_overlapping_person_and_prop_ids_and_reuse_the_same_storage() {
        let mut models = HashMap::from([
            ((RT_DYN_KIND_PERSON, 6), entry(0, 0, 0)),
            ((RT_DYN_KIND_VEHICLE, 6), entry(1, 8, 12)),
            ((RT_DYN_KIND_PROP, 6), entry(2, 16, 24)),
        ]);
        let ids = HashSet::from([6]);
        let cap = [5, 40, 60];
        assert_eq!(fit(&models, &ids, cap, [1, 8, 12]).unwrap(), [1, 8, 12]);
        for _ in 0..80 {
            let at = fit(&models, &ids, cap, [2, 16, 24]).unwrap();
            assert_eq!(at, [3, 24, 36]);
            models.insert((RT_DYN_KIND_VEHICLE, 6), entry(at[0], at[1], at[2]));
        }
        for n in [[3, 16, 24], [2, 17, 24], [2, 16, 25]] {
            assert!(fit(&models, &ids, cap, n).is_err());
        }
    }
}
