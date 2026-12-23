//! The finishes a car's paint may have, by the names an edit gives them (`object.<id>.finish`).
//! A whole body's paint is a setting with scope: `car/body.color` and `.finish` (settings.rs).
use super::*;
use eo_agents::automotive::FINISHES;

pub(super) fn finish_names() -> Vec<String> {
    FINISHES.iter().map(|f| f.to_ascii_lowercase()).collect()
}

/// A finish's name as an edit gives it.
pub(super) fn finish(name: &str) -> Result<u8> {
    crate::agents::live_paint::finish(name).with_context(|| format!("finish is one of {}", finish_names().join(", ")))
}
