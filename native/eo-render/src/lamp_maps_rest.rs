//! `--idle-lamp-maps-rest`: the lamp and headlight depth passes left out in a frame in which no
//! light that gets a map can be in the frame list (by day in a street: no street lamp burns, no
//! headlight is on, no station lamp is in reach).
//!
//! Such a frame's passes draw nothing: they load the atlas and store it again. The compute pass
//! (the lamps' selection, the culls and `ls_pads`, whose -1 changes how a lamp takes occlusion)
//! runs as always. The answer comes from the same numbers the light gather is given this frame,
//! so the first frame in which a lamp can burn draws its map in that frame. It errs towards
//! drawing: every test here is the gather's own or wider.
use std::sync::OnceLock;

#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--idle-lamp-maps-rest", "--no-idle-lamp-maps-rest"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// The switch (off), or the lab's toggle `idle_lamp_maps_rest` in a running engine.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("idle_lamp_maps_rest", *ON.get_or_init(|| requested(std::env::args())))
}

/// What decides it, as the gather is given it (sky.rs `LtParams`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sources {
    /// `scale.x` and `scale.y`: street lamps and signal lenses, and headlights.
    pub lamps: f32,
    pub headlights: f32,
    /// `counts.w`: the agents are bound.
    pub agents: bool,
    /// `props.x` and `props.w`: the props lamps' scale, and the tunnel bores' pool.
    pub props: f32,
    pub bores: f32,
    pub eye: [f32; 3],
    /// `interior.x`, `.z`, `.w`: the interior practicals' scales, and `.y`, how far they are gathered.
    pub interior: [f32; 3],
    pub interior_reach: f32,
}

/// An interior practical that gets a map: its place and `security` (which scale lights it).
pub(crate) type Practical = ([f32; 3], f32);

/// The records that can become a light with a map (bit 16 of their kind).
pub(crate) fn practicals(lights: &[crate::shop_lights::GpuShopLight]) -> Vec<Practical> {
    lights.iter().filter(|l| l.kind & crate::shop_lights::INTERIOR_SHADOW_FLAG != 0).map(|l| (l.pos, l.security)).collect()
}

/// sky_lights.wgsl `lt_interior_shop`'s gates, with half a metre to spare.
fn gathered(s: &Sources, &(pos, security): &Practical) -> bool {
    let scale = if security > 1.5 { s.interior[2] } else if security > 0.5 { s.interior[0] } else { s.interior[1] };
    if scale <= 0.0 {
        return false;
    }
    let under = pos[1] < 1.5;
    // an eye down there may be handed every lamp indoors (`--listed-lamps-once`)
    if under && s.eye[1] < 1.5 {
        return true;
    }
    if under && (pos[1] - s.eye[1]).abs() > 11.0 {
        return false;
    }
    let reach = if under { s.interior_reach.min(48.0) } else { s.interior_reach };
    glam::Vec3::from(pos).distance(glam::Vec3::from(s.eye)) <= reach + 0.5
}

/// The word for a group that may rest.
pub(crate) const REST: &str = "rest";

/// For [lamps, headlights]: `REST`, or what can give one of them a map this frame.
pub(crate) fn why(s: &Sources, bore_lamps_resident: bool, practicals: &[Practical]) -> [&'static str; 2] {
    let lamps = if s.lamps > 0.0 {
        "street-lamps"
    } else if s.props > 0.0 {
        "props-lamps"
    } else if s.bores > 0.0 && bore_lamps_resident {
        "bore-lamps"
    } else if practicals.iter().any(|p| gathered(s, p)) {
        "practical"
    } else {
        REST
    };
    [lamps, if s.headlights > 0.0 && s.agents { "headlights" } else { REST }]
}

/// Whether [a lamp, a headlight] can get a map this frame.
pub(crate) fn maps_possible(s: &Sources, bore_lamps_resident: bool, practicals: &[Practical]) -> [bool; 2] {
    why(s, bore_lamps_resident, practicals).map(|w| w != REST)
}
