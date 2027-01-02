//! Report the heightfield that supplies the ambient visibility uniforms.
//! Plane allocation and an open initialization fill alone are not coverage.
use super::{AmbientGpu, AmbientGround, AmbientInputs, AmbientStats};
use serde_json::{Value, json};

pub(crate) mod receivers;

#[derive(Default)]
pub(super) struct Terrain {
    cell: Option<f64>,
    cuts: usize,
    survey: Option<std::sync::Arc<receivers::Survey>>,
    pub(super) visible: [bool; 2],
}

impl Terrain {
    pub(super) fn inputs(inputs: &AmbientInputs) -> Self {
        let cell = match &inputs.ground {
            AmbientGround::Elevation(grid) => Some(grid.meta.cell_size),
            AmbientGround::Flat(_) => None,
        };
        let cuts = cell.map_or(0, |_| inputs.terrain_cuts().count());
        Self {
            cell,
            cuts,
            survey: receivers::Survey::capture(inputs),
            ..Self::default()
        }
    }

    fn report(&self, stats: &AmbientStats, capacity: usize, bounce: bool) -> Value {
        let volume = self.visible.iter().any(|v| *v);
        let active =
            self.cell.is_some() && stats.plane_ready && (stats.plane_blocks_done > 0 || volume);
        let fallback = if self.cell.is_none() {
            Some("flat_ground")
        } else if !stats.plane_ready {
            Some("waiting_for_ground_plane")
        } else if !active {
            Some("open_fill_only")
        } else if !volume {
            Some("plane_only")
        } else if stats.plane_blocks_done < stats.plane_blocks
            || (stats.tiles_resident as usize) < capacity
        {
            Some("partial_residency")
        } else {
            None
        };
        json!({"active":active,"fallback_reason":fallback,
            "elevation_cell_m":self.cell,"terrain_cuts":self.cuts,
            "plane_blocks":stats.plane_blocks,"plane_blocks_ready":stats.plane_blocks_done,
            "tiles":stats.tiles_resident,"capacity":capacity,
            "published_levels":self.visible,"ground_bounce_available":active && volume && bounce,
            "tiles_from_cache":stats.tiles_cached,"tiles_baked":stats.tiles_baked,
            "scope":"Terrain horizon for sky visibility and optional ground bounce. Residency does not measure direct shadows or visible pixels."})
    }
}

impl AmbientGpu {
    pub fn terrain_status(&self, renderer: &crate::Renderer) -> Value {
        let lighting = &renderer.look.options.lighting;
        let unavailable = |reason: &str| json!({"active":false,"fallback_reason":reason});
        if renderer.planet_scene().is_some() {
            return unavailable("regional_view");
        }
        if lighting.ambient_volume == 0 {
            return unavailable("ambient_volume_disabled");
        }
        let Some(res) = self.res.get() else {
            return unavailable("ambient_volume_unattached");
        };
        let capacity = res.levels.iter().map(|l| l.ring * l.ring).sum();
        let state = res.state.lock().unwrap();
        let stats = AmbientStats {
            plane_ready: state.plane_ready,
            ..state.stats
        };
        state
            .terrain
            .report(&stats, capacity, res.ground && lighting.ground_bounce_on())
    }
}

#[test]
fn lumen_heightfield_status_requires_terrain_coverage_before_claiming_an_active_path() {
    let mut terrain = Terrain {
        cell: Some(2.),
        cuts: 3,
        ..Default::default()
    };
    let mut stats = AmbientStats {
        plane_blocks: 4,
        plane_ready: true,
        ..Default::default()
    };
    let report = |t: &Terrain, s: &AmbientStats| t.report(s, 2, true);
    assert_eq!(report(&terrain, &stats)["active"], false);
    stats.plane_blocks_done = 1;
    let plane = report(&terrain, &stats);
    assert_eq!(plane["fallback_reason"], "plane_only");
    assert_eq!(plane["ground_bounce_available"], false);
    stats.tiles_resident = 1;
    terrain.visible[0] = true;
    assert_eq!(
        report(&terrain, &stats)["fallback_reason"],
        "partial_residency"
    );
    stats.plane_blocks_done = 4;
    stats.tiles_resident = 2;
    let full = report(&terrain, &stats);
    assert_eq!(full["terrain_cuts"], 3);
    assert_eq!(full["ground_bounce_available"], true);
    assert!(full["fallback_reason"].is_null());
    terrain.cell = None;
    assert_eq!(report(&terrain, &stats)["active"], false);
}
