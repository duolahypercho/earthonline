//! (`--merge-caster-passes`) The sun cascades' casters in one render pass each.
//! Without it a refreshed cascade is drawn by three passes on the same layer:
//! the city and ground cover (clear), then the agents and the props, each
//! loading and storing the whole depth layer again. With it the agents' and
//! props' culls run before the city's pass, and their casters are drawn at its
//! end: the same draws, in the same order, into the same layer.

/// The pair eo-app accepts; this module reads it. The last one given wins.
pub const SWITCHES: [&str; 2] = ["--merge-caster-passes", "--no-merge-caster-passes"];

/// The switch, which the lab toggle `merge_caster_passes` overrides.
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::args()
            .filter_map(|a| SWITCHES.iter().position(|s| *s == a))
            .next_back()
            .is_some_and(|i| i == 0)
    });
    crate::lab::toggle_bool("merge_caster_passes", on)
}
