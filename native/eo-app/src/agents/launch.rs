//! Render choices shared by the title, local, connected and capture paths.
//! Authoritative traffic and player contact stay with the simulation.
use crate::{Args, last_switch_in};
use eo_render::agents;
use std::sync::atomic::Ordering::Relaxed;

/// Each local start has independent display interpolation and contact.
/// Network clients already interpolate authoritative snapshots.
pub(crate) fn local_defaults() {
    super::AGENT_INTERP.store(true, Relaxed);
    super::PLAYER_INTERP.store(true, Relaxed);
    eo_player::people_contact::set_struck_people(true);
}

pub(crate) const VISUAL: &[&str] = &[
    "--npc-fade", "--no-npc-fade", "--people-contact", "--no-people-contact",
    "--people-depth-contact", "--no-people-depth-contact", "--no-hero-motions-cache",
    "--no-agent-occlusion", "--no-agents-relaxed-math",
];

pub(crate) fn apply(args: &mut Args, raw: &[String], fade: bool, capsules: bool) {
    let has = |key: &str| raw.iter().any(|s| s == key);
    agents::set_npc_fade(last_switch_in(raw, "npc-fade").unwrap_or(fade));
    agents::set_people_contact(last_switch_in(raw, "people-contact").unwrap_or(true));
    agents::set_people_capsules(capsules);
    agents::set_people_depth_contact(last_switch_in(raw, "people-depth-contact").unwrap_or(false));
    agents::set_relaxed_math(!has("--no-agents-relaxed-math"));
    eo_agents::cmu_retarget::set_cache_enabled(!has("--no-hero-motions-cache"));
    if has("--no-agent-occlusion") {
        args.look.facade &= !eo_render::facade::RUN_AGENT_HZB;
    }
}

pub(crate) fn values(args: &Args, raw: &[String]) -> [(&'static str, bool); 12] {
    let local = !raw.iter().any(|s| matches!(s.as_str(), "--ui" | "--connect"));
    let agent = local && super::AGENT_INTERP.load(Relaxed);
    let player = local && super::PLAYER_INTERP.load(Relaxed);
    [
        ("agent-interp", agent),
        ("player-interp", player),
        ("motion-interp", agent && player),
        ("struck-people", local && eo_player::people_contact::struck_people()),
        ("npc-fade", agents::npc_fade()),
        ("people-contact", agents::people_contact()),
        ("people-capsules", agents::people_capsules()),
        ("people-depth-contact", agents::people_depth_contact()),
        ("agents-relaxed-math", agents::relaxed_math()),
        ("hero-motions-cache", eo_agents::cmu_retarget::cache_enabled()),
        ("agent-occlusion", args.look.facade & eo_render::facade::RUN_AGENT_HZB != 0),
        ("agent-shaders-by-kind", last_switch_in(raw, "agent-shaders-by-kind").unwrap_or(false)),
    ]
}
