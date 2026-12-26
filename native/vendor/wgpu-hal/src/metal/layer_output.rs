//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the layer a triangle is
//! drawn into, for the modules marked [`LAYER_OUTPUT_LABEL_MARK`](super::LAYER_OUTPUT_LABEL_MARK).

use alloc::string::String;

/// `source` (naga's MSL for one vertex function) with its flat output at location 15 as
/// the layer of the render target; unchanged if it has none.
pub(super) fn mark(source: String) -> String {
    source.replace("[[user(loc15), flat]]", "[[render_target_array_index]]")
}
