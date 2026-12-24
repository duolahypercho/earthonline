//! `--lamp-kinds`: the local lights' loop built for the lights there are.
//!
//! The loop (sky_light.wgsl `sky_local_lights_ao`) holds every kind of light: street lamps,
//! headlamps, signal lenses, shop windows, neon, garage luminaires, interior tubes. A fragment
//! pays for all of them, whichever its cluster lists. The light list is gathered on the GPU from
//! records the CPU writes, so the CPU can say which kinds it can hold. While that is interior
//! tubes without a shadow map (and garage deck pieces, which the loop takes aside before anything
//! else), the loop is built with those facts written in: the same sums by a smaller shader.
//!
//! One variant only. Any other light in reach, lamps lit, cars' lamps on or shop windows lit
//! keep the shader as it is. A street by night asks for nothing.
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--lamp-kinds", "--no-lamp-kinds"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `lamp_kinds` in a running engine.
pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("lamp_kinds", on())
}

/// What the frame's light gather is given (sky.rs `LtParams`, the same numbers).
pub(crate) struct Sources {
    /// Street lamps and signal lenses, and the scale they are lit by (0: off).
    pub lamps: (u32, f32),
    /// The agents are bound, how many, and their lamps' scale.
    pub agents: (bool, u32, f32),
    /// The props lamps' scale, and the tunnel bores' pool.
    pub props: (f32, f32),
    /// A resident props tile holds a bore's lamp (lit round the clock).
    pub tunnel_lamps: bool,
    /// Shop records handed over, and the windows' and neon signs' scale.
    pub shops: (u32, f32),
    /// The eye, and how far interior practicals are gathered.
    pub eye: [f32; 3],
    pub interior_reach: f32,
}

/// Whether the list can hold only interior tubes without a shadow map (and deck pieces), and at
/// least one such tube is in the gather's reach. It errs towards "no": every range test here is
/// the shader's own or wider.
pub(crate) fn tubes_only(s: &Sources, records: &Records) -> bool {
    let lit = |scale: f32| scale > 0.0;
    if (s.lamps.0 > 0 && lit(s.lamps.1))
        || (s.agents.0 && s.agents.1 > 0 && lit(s.agents.2))
        || lit(s.props.0)
        || (lit(s.props.1) && s.tunnel_lamps)
        || s.shops.0 == 0
        || lit(s.shops.1)
    {
        return false;
    }
    let (tube, other) = records.near(s.eye, s.interior_reach);
    tube && !other
}

/// A record of the shop lights that can put a light in the list by day and night.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Record {
    Tube,
    /// Its own kind (`INTERIOR_SHADOW_LIGHT_KIND`), with a shadow map.
    Shadowed,
    /// A garage luminaire, gathered by its distance across the ground.
    Garage,
}

/// The CPU's copy of where those records stand. Windows and signs are left out: their scale in
/// the gather's constants says whether they are lit.
#[derive(Default)]
pub(crate) struct Records {
    tubes: BTreeMap<u32, [f32; 3]>,
    others: BTreeMap<u32, (Record, [f32; 3])>,
}

fn record(l: &crate::shop_lights::GpuShopLight, source_lighting: bool) -> Option<Record> {
    if l.kind == crate::garage_lights::ENTRY_KIND {
        return Some(Record::Garage);
    }
    // (deck pieces are no lamp of the loop's: it takes them aside before every test)
    if l.kind == crate::garage_lights::DECK_ENTRY_KIND || !crate::shop_lights::gathers_interior(l, source_lighting) {
        return None;
    }
    Some(if l.kind & crate::shop_lights::INTERIOR_SHADOW_FLAG != 0 { Record::Shadowed } else { Record::Tube })
}

impl Records {
    /// All records are these now. Whether one of them is no plain tube.
    pub(crate) fn replace(&mut self, lights: &[crate::shop_lights::GpuShopLight], source_lighting: bool) -> bool {
        self.tubes.clear();
        self.others.clear();
        self.write(0, lights, source_lighting)
    }

    /// Records `first ..` were written over. Whether one of them is no plain tube now: the frame
    /// about to be recorded may gather it, though `tubes_only` was asked before.
    pub(crate) fn write(&mut self, first: u32, lights: &[crate::shop_lights::GpuShopLight], source_lighting: bool) -> bool {
        let mut other_came = false;
        for (i, l) in (first..).zip(lights) {
            self.tubes.remove(&i);
            self.others.remove(&i);
            match record(l, source_lighting) {
                Some(Record::Tube) => drop(self.tubes.insert(i, l.pos)),
                Some(other) => {
                    self.others.insert(i, (other, l.pos));
                    other_came = true;
                }
                None => {}
            }
        }
        other_came
    }

    /// (a tube in reach, another of these lights in reach)
    fn near(&self, eye: [f32; 3], interior_reach: f32) -> (bool, bool) {
        const MARGIN_M: f32 = 1.0;
        let within = |p: &[f32; 3], axes: &[usize], reach: f32| {
            axes.iter().map(|&a| (p[a] - eye[a]) * (p[a] - eye[a])).sum::<f32>() <= (reach + MARGIN_M) * (reach + MARGIN_M)
        };
        let other = self.others.values().any(|(kind, p)| match kind {
            Record::Garage => within(p, &[0, 2], crate::garage_lights::REACH_M as f32),
            _ => within(p, &[0, 1, 2], interior_reach),
        });
        (!other && self.tubes.values().any(|p| within(p, &[0, 1, 2], interior_reach)), other)
    }
}

/// `src` (a composed shader of the city or the glass) with its lights' loop built for interior
/// tubes without a shadow map: their kind, their cone's sign and "no tile" written in. `None`
/// where the text has no such loop.
pub(crate) fn source(src: &str) -> Option<String> {
    let head = src.find("\nfn sky_local_lights_ao(")?;
    let end = head + src[head..].find("\n}\n")?;
    let body = &src[head..end];
    const LOAD: &str = "let li = sky_lights[sky_clusters[base + k]];";
    let mut at = body.find(LOAD)? + LOAD.len();
    // the deck pieces leave the loop first and stay as they are
    let deck = "if (li.kind == GL_DECK_KIND) {";
    if let Some(found) = body[at..].find(deck) {
        let block = at + found;
        let skip = block + body[block..].find("continue;")?;
        at = skip + body[skip..].find('}')? + 1;
    }
    let mut rest = body[at..].to_string();
    let mut changed = 0;
    for (read, known) in [
        ("li.cos_outer >= 0.0", "false"),
        ("li.cos_outer < 0.0", "true"),
        ("li.pad >= 1.0", "false"),
        ("li.kind", "4u"),
    ] {
        let mut out = String::with_capacity(rest.len());
        let mut from = 0;
        for (i, _) in rest.match_indices(read) {
            // (`li.kind` only as its own name)
            if rest[..i].chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
                continue;
            }
            out.push_str(&rest[from..i]);
            out.push_str(known);
            from = i + read.len();
            changed += 1;
        }
        out.push_str(&rest[from..]);
        rest = out;
    }
    (changed > 0).then(|| [&src[..head], &body[..at], &rest, &src[end..]].concat())
}
