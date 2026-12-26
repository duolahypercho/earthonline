//! (`--ao-chain`) The occlusion target's passes without their copies.
//! Without it a frame makes four half-resolution copies: the gather's blend and
//! its view depth into the history, the target into the light field feed's
//! source and again into the contact pass's. With it the gather's two targets
//! swap roles each frame, the filter writes the history's depth beside its own
//! output, and the filter, the feed and the contact fold each write the texture
//! the next one reads; the last writes the occlusion target. The same bytes in
//! the target and in the history.

/// The pair eo-app accepts; this module reads it. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--ao-chain", "--no-ao-chain"];

/// The switch, which the lab toggle `ao_chain` overrides.
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::args()
            .filter_map(|a| SWITCHES.iter().position(|s| *s == a))
            .next_back()
            .is_some_and(|i| i == 0)
    });
    crate::lab::toggle_bool("ao_chain", on)
}

/// One frame's occlusion between its passes (`LookGpu`).
#[derive(Default)]
pub(crate) struct Chain {
    /// The renderer asked the next `encode_ao` to leave its result in a texture of the chain.
    pub(crate) requested: bool,
    /// The contact pass follows the light field feed.
    pub(crate) contact_follows: bool,
    /// Where this frame's occlusion is, while it is not in the occlusion target.
    pub(crate) at: Option<wgpu::TextureView>,
}

#[cfg(test)]
mod tests;
