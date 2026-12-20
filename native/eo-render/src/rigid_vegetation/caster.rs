//! Select the existing height rule only after the paged library was admitted.
//! Explicit choices, including the plant-detail group veto, stay with PlantDetail.
//! This never changes a model's native cascade count or its emergent-water policy.

use std::sync::OnceLock;

fn default_allowed(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    !args.into_iter().any(|arg| {
        matches!(
            arg.as_ref(),
            "--no-plant-detail" | "--plant-cast-rule" | "--no-plant-cast-rule"
        )
    })
}

pub(crate) fn height_rule(paged: bool, requested: bool) -> bool {
    static DEFAULT_ALLOWED: OnceLock<bool> = OnceLock::new();
    requested || (paged && *DEFAULT_ALLOWED.get_or_init(|| default_allowed(std::env::args())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_foliage_only_supplies_an_implicit_caster_default() {
        assert!(default_allowed(["--nanite-foliage", "--plant-detail"]));
        for veto in [
            "--no-plant-detail",
            "--plant-cast-rule",
            "--no-plant-cast-rule",
        ] {
            assert!(!default_allowed(["--nanite-foliage", veto]));
        }
        assert!(!height_rule(false, false));
        assert!(height_rule(false, true));
        assert!(height_rule(true, true));
        assert_eq!(height_rule(true, false), default_allowed(std::env::args()));
    }
}
