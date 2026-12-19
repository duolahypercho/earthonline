//! Translate an admitted vegetation view into complete camera brick runs.
//! The original baked material streams and their sample order stay untouched.

use crate::{
    cluster_geometry::{
        MISSING,
        brick::{
            Entry, Page,
            pages::{Cluster, Layout, Resident, Selection},
            registry::{Registry, Role},
        },
        submission::Primitive,
    },
    rigid_vegetation::{
        assembly::voxel::{Brick, material::BakedSurfaces},
        brick_adapter::{Active, FigBricks, PlacedFig},
        draw::BrickView,
        skeleton::Palette,
        source::TREE_ID,
    },
};

const SOURCE: &str = "DataSF:Street_Tree_List";
const SLOT_LIMIT: usize = 16;
const UPLOADS: usize = 2;

pub(super) struct Packet {
    pub(super) producers: Vec<Primitive>,
    /// Hardware work item to run and zero-based brick ordinal.
    pub(super) schedule: Vec<[u32; 2]>,
    /// Role, first chunk attribute, base in attributes, attribute count.
    pub(super) runs: Vec<[u32; 4]>,
    /// Rank order within each run to original baked sample index.
    pub(super) attributes: Vec<u32>,
    pages: Resident,
    models: [u32; 2],
    streams: [usize; 4],
}

// Draw::poses shares the immutable admitted asset. Replacing its GPU input
// streams requires rebuilding the packet even for the same manifest revision.
// These addresses are compared only, never dereferenced or persisted.
fn streams(bricks: &FigBricks, baked: &BakedSurfaces) -> [usize; 4] {
    [
        bricks.runs().as_ptr().addr(),
        baked.surfaces.as_ptr().addr(),
        baked.samples.as_ptr().addr(),
        baked.mapped.as_ptr().addr(),
    ]
}

impl Packet {
    pub(super) fn new(first_id: u32, material_count: u32, view: &BrickView<'_>) -> Option<Self> {
        let placed = view.bricks.at(view.placement)?;
        if view.deformation_key == 0
            || view.model == view.donor
            || [view.model, view.donor].contains(&MISSING)
        {
            return None;
        }
        // The producer validates the rig digest and both matrix banks.
        placed.bounds(0, Active::posed(0, view.deformation_key, 0, view.palette))?;
        Self::build(
            first_id,
            material_count,
            view.bricks,
            view.baked,
            view.materials,
            [view.model, view.donor],
            view.palette.current().len(),
        )
    }

    fn build(
        first_id: u32,
        material_count: u32,
        bricks: &FigBricks,
        baked: &BakedSurfaces,
        materials: [u32; 6],
        models: [u32; 2],
        joint_count: usize,
    ) -> Option<Self> {
        let count = baked.surfaces.len();
        if count == 0
            || baked.samples.len() != count
            || baked.mapped.len() != count
            || materials
                .iter()
                .enumerate()
                .any(|(i, m)| materials[..i].contains(m))
        {
            return None;
        }
        let roles: [Role; 6] = std::array::from_fn(|i| Role {
            part: i as u32,
            // The separate blade mesh has one source material at index zero.
            original_material: if i == 5 { 0 } else { i as u32 },
            resolved_material: materials[i],
            rigid: false,
        });
        let producers = Registry::new(first_id).register(
            SOURCE,
            u64::from(TREE_ID),
            bricks.revision(),
            &roles,
            material_count,
        )?;
        let mut clusters = Vec::with_capacity(bricks.runs().len());
        let mut runs = Vec::with_capacity(bricks.runs().len());
        let mut attributes = Vec::with_capacity(count);
        let mut schedule = Vec::new();
        let mut seen = vec![false; count];
        for (i, run) in bricks.runs().iter().enumerate() {
            let cluster_id = u32::try_from(i).ok()?;
            let role = run.role();
            let primitive = producers.get(role as usize)?;
            let blocks = bricks.blocks(i)?;
            let parents = bricks.parent_samples(i)?;
            let first = run.first_attribute();
            let base = attributes.len();
            for (local, &words) in blocks.iter().enumerate() {
                let block = Brick::unpack(words).ok()?;
                if usize::from(block.first) != first + (attributes.len() - base)
                    || usize::from(block.bone) >= joint_count
                {
                    return None;
                }
                schedule.push([cluster_id, u32::try_from(local).ok()?]);
                for _ in 0..block.occupied.count_ones() {
                    let rank = attributes.len() - base;
                    let parent = *parents.get(rank)?;
                    let index = parent as usize;
                    let s = baked.surfaces.get(index)?;
                    let sample = &baked.samples[index];
                    if std::mem::replace(&mut seen[index], true)
                        || s.cell.material != role
                        || s.cell.bone != block.bone
                        || block.vertex(s.cell.position) != Some(first + rank)
                        || s.source_triangle == MISSING
                        || sample.ids[0] != s.source_triangle
                        || sample.ids[1]
                            != (role | u32::from(s.rank_one) << 6 | u32::from(block.bone) << 16)
                    {
                        return None;
                    }
                    attributes.push(parent);
                }
            }
            if attributes.len() - base != parents.len() {
                return None;
            }
            runs.push([
                role,
                u32::try_from(first).ok()?,
                u32::try_from(base).ok()?,
                u32::try_from(parents.len()).ok()?,
            ]);
            clusters.push(Cluster {
                cluster_id,
                primitive,
                bricks: blocks,
            });
        }
        if attributes.len() != count {
            return None;
        }
        let layout = Layout::pack(&clusters).ok()?;
        if layout.page_count() > SLOT_LIMIT {
            return None;
        }
        Some(Self {
            producers,
            schedule,
            runs,
            attributes,
            pages: Resident::new(layout, SLOT_LIMIT),
            models,
            streams: streams(bricks, baked),
        })
    }

    pub(super) fn resident_pages(&self) -> Vec<crate::cluster_geometry::brick::Page<'_>> {
        self.pages.pages()
    }

    pub(super) fn page_count(&self) -> usize {
        self.pages.slot_count()
    }

    pub(super) fn submit(
        &mut self,
        view: &BrickView<'_>,
        serial: u64,
        write: impl FnMut(u32, Page<'_>) -> usize,
    ) -> Option<Vec<Entry>> {
        if self.models != [view.model, view.donor]
            || self.streams != streams(view.bricks, view.baked)
            || self.attributes.len() != view.baked.surfaces.len()
            || self.attributes.len() != view.baked.samples.len()
            || self.attributes.len() != view.baked.mapped.len()
            || self.runs.len() != view.bricks.runs().len()
            || self
                .producers
                .iter()
                .zip(view.materials)
                .any(|(p, m)| p.resolved_material != m || p.revision != view.bricks.revision())
        {
            return None;
        }
        self.publish(
            view.bricks.at(view.placement)?,
            view.palette,
            view.deformation_key,
            serial,
            write,
        )
    }

    fn publish(
        &mut self,
        placed: PlacedFig<'_>,
        palette: &Palette,
        deformation_key: u64,
        serial: u64,
        write: impl FnMut(u32, Page<'_>) -> usize,
    ) -> Option<Vec<Entry>> {
        if deformation_key == 0 {
            return None;
        }
        let mut selected = Vec::with_capacity(self.runs.len());
        for (i, &[role, ..]) in self.runs.iter().enumerate() {
            let cluster_id = i as u32;
            let active = Active::posed(serial, deformation_key, cluster_id, palette);
            let bounds = placed.bounds(i, active)?;
            if bounds.frame_serial != serial || bounds.deformation_key != deformation_key {
                return None;
            }
            selected.push(Selection {
                cluster_id,
                primitive: self.producers.get(role as usize)?,
                deformation_key,
            });
        }
        self.pages.submit_pages(&selected, serial, UPLOADS, write)
    }
}

#[cfg(test)]
#[test]
fn surveyed_brick_packet_preserves_every_baked_sample() -> anyhow::Result<()> {
    use crate::{
        cluster_geometry::{
            PAGE_INDICES,
            brick::{BRICK_WORDS, Hit, Intersection},
        },
        rigid_vegetation::{
            assembly::voxel::{for_each_triangle, material, sampling::Sampling},
            brick_adapter::Pages,
            skeleton::Skeleton,
            source::{Placement, SURVEY_ROW, VerifiedFig},
        },
    };
    let Some(fig) = VerifiedFig::load()? else {
        eprintln!("Skipping surveyed brick packet test without the optional vegetation set");
        return Ok(());
    };
    let mut triangles = Vec::new();
    for_each_triangle(&fig, |t| {
        triangles.push(t);
        Ok(())
    })?;
    let pitch_m = 0.125;
    let baked = material::bake(
        &fig,
        &triangles,
        Sampling {
            pitch_m,
            rays: 16,
            backup_cells: 0.,
            entry_budget: 8_000_000,
        },
    )?;
    drop(triangles);
    let bricks = FigBricks::from_surfaces(&fig, &baked.surfaces, pitch_m)?;
    let placement = Placement::selected(TREE_ID, SURVEY_ROW, [0.; 3], 0., [1.; 3]).unwrap();
    let placed = bricks.at(&placement).unwrap();
    let palette = Skeleton::new(fig.rig_digest, &fig.joints)?.bind_pose();
    let mut packet = Packet::build(
        700,
        50,
        &bricks,
        &baked,
        [10, 11, 12, 13, 14, 15],
        [81, 80],
        fig.joints.len(),
    )
    .unwrap();
    let mut slots = vec![[0; PAGE_INDICES]; packet.page_count()];
    let mut tags = vec![None; packet.page_count()];
    let mut draws = None;
    let last = packet.page_count().div_ceil(UPLOADS) as u64;
    for serial in 1..=last {
        draws = packet.publish(placed, &palette, 77, serial, |slot, page| {
            assert!(
                tags[slot as usize]
                    .replace((page.page, page.generation))
                    .is_none()
            );
            slots[slot as usize].copy_from_slice(page.words);
            page.words.len()
        });
        assert_eq!(draws.is_some(), serial == last);
    }
    let entries = draws.unwrap();
    let pages = packet.pages.pages();
    let mut seen = vec![false; baked.samples.len()];
    for &[r, local] in &packet.schedule {
        let e = entries[r as usize];
        assert_eq!(tags[e.slot as usize], Some((e.page, e.generation)));
        let [role, first, base, count] = packet.runs[r as usize];
        let start = e.first_word as usize + BRICK_WORDS * local as usize;
        let words: [u32; BRICK_WORDS] = slots[e.slot as usize][start..start + BRICK_WORDS]
            .try_into()
            .unwrap();
        assert_eq!(words, bricks.blocks(r as usize).unwrap()[local as usize]);
        let block = Brick::unpack(words)?;
        let producer = &packet.producers[role as usize];
        assert_eq!(
            (e.cluster_id, e.scene_id, e.material_id),
            (r, 700 + role, 10 + role)
        );
        let mut bits = block.occupied;
        let mut rank = u32::from(block.first) - first;
        while bits != 0 {
            let voxel = bits.trailing_zeros();
            bits &= bits - 1;
            assert!(rank < count);
            let parent = packet.attributes[(base + rank) as usize] as usize;
            assert!(!std::mem::replace(&mut seen[parent], true));
            let position_m = std::array::from_fn(|axis| {
                let offset = ((voxel >> (2 * axis)) & 3) as i32;
                ((block.origin[axis] + offset) as f32 + 0.5) * pitch_m
            });
            let hit = Hit {
                key: &producer.key,
                revision: producer.revision,
                visible_slot: r,
                entry: e,
                local_brick: local as u8,
                position_m,
                reversed_depth: 0.5,
            };
            let resolved = placed
                .resolve_traced(
                    r as usize,
                    Active::posed(last, 77, r, &palette),
                    &hit,
                    producer,
                    Pages {
                        visible: &entries,
                        pinned: &[],
                        resident: &pages,
                    },
                    Intersection { voxel, time: 1.0 },
                )
                .unwrap();
            assert_eq!(resolved.attribute, (first + rank) as usize);
            assert_eq!(resolved.surface, &baked.surfaces[parent]);
            rank += 1;
        }
    }
    assert!(seen.into_iter().all(|x| x));
    Ok(())
}
