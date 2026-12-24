mod clutter;
mod pcg;
mod pcg_neighborhood;
mod determinism;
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
mod victorian_basement;
mod victorian_post_fix;

// These tests share one binary. Leaking kit detail selects Sunset's regional
// palette for both halves of the standard stucco palette comparison.
struct FacadeSettings {
    _guard: std::sync::MutexGuard<'static, ()>,
    detail: bool,
    clutter: u8,
    relief: bool,
    variety: bool,
    palette_v2: bool,
}

fn facade_settings() -> FacadeSettings {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    FacadeSettings {
        _guard: LOCK.lock().unwrap_or_else(|e| e.into_inner()),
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
