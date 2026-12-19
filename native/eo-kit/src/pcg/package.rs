//! The v2 region cook reproduces the offline kit settings even when a
//! streaming worker and a high-detail city worker plan at the same time.
//! Keep this scope private and synchronous, like frontage_fit::with_fit.
use super::{Geometry, cook};
use crate::pipeline::{KitWorld, LoadedRecord, plan_building};
use std::cell::Cell;

thread_local! {
    static PACKAGE: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn active() -> bool {
    PACKAGE.get()
}

fn with_rules<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PACKAGE.set(self.0);
        }
    }
    let _restore = Restore(PACKAGE.replace(true));
    f()
}

/// Plan and emit one digest-pinned site at local grade zero. The package
/// supplies the eventual terrain anchor. Keep the survey and neighbourhood
/// as inputs, but never borrow the host's visual tier or frontage chooser.
pub fn cook_package(
    record: &LoadedRecord,
    world: &KitWorld,
    index: u32,
) -> Result<Geometry, &'static str> {
    let site = record.pcg.as_ref().ok_or("missing package site")?;
    with_rules(|| {
        let plan = plan_building(record, world, index, 0.).ok_or("no PCG plan")?;
        cook(&site.feature.source, site.feature.key, &plan)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_package_scope_is_local_nested_and_unwind_safe() {
        assert!(!active());
        with_rules(|| {
            assert!(active());
            with_rules(|| assert!(active()));
            assert!(active());
            assert!(!std::thread::spawn(active).join().unwrap());
        });
        assert!(!active());
        let failed = std::panic::catch_unwind(|| with_rules(|| panic!("abort package")));
        assert!(failed.is_err());
        assert!(!active());
    }
}
