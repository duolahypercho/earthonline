//! Native animation target and fit parameters for imported MetaHumans.
mod animate;
mod build;

pub use animate::bind;
pub(crate) use animate::{bake, step_path};
pub use build::Build;
