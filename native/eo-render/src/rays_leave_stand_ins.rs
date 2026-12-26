//! `--rays-leave-stand-ins`: a light ray that starts inside a tree's simpler traced trunk is let out of it.
//!
//! The rays see a tree's middle mesh while the near one is drawn (`props_lib` `build_rt_library`), so a
//! point drawn on a fork can lie inside the traced wood. Every ray from there hit the inside of that
//! wood at once and brought no light: hard black strips in forks and patches on trunks (Sunset, by day).
//!
//! On, a first hit nearer than 0.3 m on the inner side of a moving-instance mesh (trees, props, cars,
//! people) is passed over, once, and the query goes on behind it. The city's own faces are not touched.
//!
//! Off by default, the traced scene's text is byte for byte the one before; live in the lab as
//! `rays_leave_stand_ins`.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--rays-leave-stand-ins", "--no-rays-leave-stand-ins"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether shaders are built with it: the launch switch, or the lab's toggle over it.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(on) = SCOPED.get() {
        return on;
    }
    crate::lab::toggle_bool("rays_leave_stand_ins", *ON.get_or_init(|| requested(std::env::args())))
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn composite(on: bool) -> String {
        SCOPED.set(Some(on));
        let f = crate::look::ShaderFeatures { rt_reflect: true, glass_rt: true, rt_shadows: true, ..crate::look::ShaderFeatures::NONE };
        let src = crate::look::with_shader_features(f, || crate::look::sf_select(crate::wgsl!("rt_scene.wgsl")));
        SCOPED.set(None);
        src
    }

    #[test]
    fn rays_leave_stand_ins_follows_the_last_switch() {
        assert!(!requested(["--play"].iter()));
        assert!(requested([SWITCHES[0]].iter()));
        assert!(!requested(SWITCHES.iter()));
        assert!(!accepts("--rays-leave"));
    }

    /// Off, nothing of it is in the text; on, one block stands before the query's one answer, so the
    /// ray waves still find where the traversal ends (`rt_waves::split_query`).
    #[test]
    fn the_way_out_is_one_block_before_the_committed_hit() {
        let (off, on) = (composite(false), composite(true));
        let start = on.find("    // (`--rays-leave-stand-ins`)").expect("the block");
        let end = start + on[start..].find("    let h = rayQueryGetCommittedIntersection(&rq);").expect("the answer behind it");
        assert_eq!(off, format!("{}{}", &on[..start], &on[end..]), "nothing else changes");
        assert!(!off.contains("inside_hit"));
        assert_eq!(on.matches("let h = rayQueryGetCommittedIntersection(&rq);").count(), off.matches("let h = rayQueryGetCommittedIntersection(&rq);").count());
    }
}
