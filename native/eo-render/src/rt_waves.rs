//! `--ray-waves`: tracing and hit shading in separate kernels. A ray kernel
//! walks the structure and stores each committed intersection
//! (rt_scene/waves.wgsl); a second kernel shades from that record, so the hit's
//! material and light code and its spill frame stay out of the ray kernel. Both halves are the text of `rt_hit_ex`,
//! cut where it reads the committed intersection, so the rays, the hits and the
//! arithmetic are those of the one kernel.

pub const SWITCHES: [&str; 2] = ["--ray-waves", "--no-ray-waves"];
const TOGGLE: &str = "ray_waves";

/// Bytes of one stored hit and of one moving instance's matrix
/// (rt_scene/waves.wgsl `RtHitRecord`, `RtHitMatrix`).
pub(crate) const RECORD_BYTES: u64 = 32;
pub(crate) const MATRIX_BYTES: u64 = 48;

fn launched(args: &[String]) -> bool {
    args.iter().rev().find_map(|a| SWITCHES.contains(&a.as_str()).then(|| a == SWITCHES[0])).unwrap_or(false)
}

/// The wave pipelines are built when the switch is on, or in the lab, where the
/// toggle can turn them on later. The matrix kept is the one the
/// shading reads with surface lighting; canopy gap stepping (`--photoreal`)
/// retraces from a hit, so it keeps the one kernel.
pub(crate) fn build() -> bool {
    let f = crate::look::shader_features();
    f.surface_lighting && !f.photoreal && (launched(crate::rt_gi::process_args()) || crate::lab::enabled() || forced())
}

pub(crate) fn active() -> bool {
    forced() || crate::lab::toggle_bool(TOGGLE, launched(crate::rt_gi::process_args()))
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn forced() -> bool {
    #[cfg(test)]
    return FORCED.with(std::cell::Cell::get);
    #[cfg(not(test))]
    false
}

/// (tests) Build and run the waves inside `body`.
#[cfg(test)]
pub(crate) fn with_test_waves<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { FORCED.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(FORCED.with(|s| s.replace(true)));
    body()
}

/// Replace the one occurrence of `old`, which the source must have.
pub(crate) fn swap(source: &mut String, old: &str, new: &str) {
    assert_eq!(source.matches(old).count(), 1, "ray wave boundary: {old}");
    *source = source.replacen(old, new, 1);
}

/// `source` (a composed module) with `rt_hit_trace` (the traversal of
/// `rt_hit_ex`), `rt_hit_shade` (the rest of it, from a committed intersection)
/// and the stored hit's form.
pub(crate) fn split_query(mut source: String) -> String {
    const HEAD: &str = "fn rt_hit_ex(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, stop_on_bf: bool, distance_only_before: f32) -> RtHit {";
    const CUT: &str = "    var r: RtHit;\n";
    let at = source.find(HEAD).expect("rt_hit_ex");
    let end = at + source[at..].find("\n}\n").expect("rt_hit_ex end") + 3;
    let body = &source[at + HEAD.len()..end];
    let cut = body.find(CUT).expect("rt_hit_ex shading");
    let (traversal, shading) = body.split_at(cut);
    assert_eq!(traversal.matches("let h = rayQueryGetCommittedIntersection(&rq);").count(), 1,
        "rt_hit_ex traversal commits one intersection");
    let waves = format!(
        "\nfn rt_hit_trace(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32) -> RayIntersection {{{traversal}    return h;\n}}\n\
         \nfn rt_hit_shade(h: RayIntersection, o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, stop_on_bf: bool, distance_only_before: f32) -> RtHit {{\n{shading}"
    );
    source.push_str(&waves);
    source.push_str(crate::wgsl!("rt_scene/waves.wgsl"));
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_waves_are_off_until_named() {
        let [on, off] = SWITCHES.map(str::to_owned);
        assert!(!launched(&["--lumen".into()]));
        assert!(launched(std::slice::from_ref(&on)));
        assert!(launched(&[off.clone(), on.clone()]));
        assert!(!launched(&[on, off]));
    }
}
