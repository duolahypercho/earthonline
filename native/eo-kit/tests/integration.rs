mod clutter;
mod pcg;
mod pcg_neighborhood;
mod determinism;
mod facade_orders;
mod sheds_roofs;
mod tower_front_share;
mod tower_outlines;
mod tower_records;
mod front_doors;
mod frontage_datum;
mod frontage_levels;
mod garages;
mod ground_level_storeys;
mod kit_relief;
mod lettering;
mod presidio_records;
mod real_doors;
mod row_front_floor;
mod second_interior;
mod storefront_clearance;
mod stucco_storey_heights;
mod stucco_variety;
mod tower_blinds;
mod victorian_basement;
mod victorian_ornament;
mod victorian_post_fix;

static SETTINGS: std::sync::RwLock<()> = std::sync::RwLock::new(());

// These tests share one binary. Leaking kit detail selects Sunset's regional
// palette for both halves of the standard stucco palette comparison.
struct FacadeSettings {
    _guard: std::sync::RwLockWriteGuard<'static, ()>,
    detail: bool,
    clutter: u8,
    relief: bool,
    variety: bool,
    palette_v2: bool,
}

// The kit's settings are the whole process's, and the tests of a process run side by side. A test that
// turns one holds this alone; a test that only plans buildings holds `settings_still` with the others.
fn facade_settings() -> FacadeSettings {
    FacadeSettings {
        _guard: SETTINGS.write().unwrap_or_else(|e| e.into_inner()),
        detail: eo_kit::typology::detail_enabled(),
        clutter: eo_kit::clutter::level(),
        relief: eo_kit::relief::enabled(),
        variety: eo_kit::archetypes::stucco_row::variety(),
        palette_v2: eo_kit::wall_paint::palette_v2(),
    }
}

impl Drop for FacadeSettings {
    fn drop(&mut self) {
        eo_kit::typology::set_detail(self.detail);
        eo_kit::clutter::set_level(self.clutter);
        eo_kit::relief::set_enabled(self.relief);
        eo_kit::archetypes::stucco_row::set_variety(self.variety);
        eo_kit::wall_paint::set_palette_v2(self.palette_v2);
    }
}

fn settings_still() -> std::sync::RwLockReadGuard<'static, ()> {
    SETTINGS.read().unwrap_or_else(|e| e.into_inner())
}
