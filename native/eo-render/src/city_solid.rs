//! `--city-depth-first`: the opaque city's depth goes in before its colour.
//!
//! A shader that can discard switches off the GPU's own removal of hidden
//! surfaces, and the city's shaders can: Nanite keeps one face per pixel and
//! some materials have holes. So every surface behind the front one ran the
//! whole material. Here each class list is drawn twice, first with a small
//! shader that writes depth only. The depth test then rejects hidden fragments
//! before the material runs.
//!
//! The first draw lies a little behind the surface, and leaves out every
//! material that can have holes. The second draw is the unchanged one: the
//! same fragments win in the same order and write the final depth.
//!
//! Only with `--vt-visible-feedback`. Otherwise hidden fragments count
//! texture pages, and skipping them would change what is streamed.
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::RenderPipeline;

pub const SWITCHES: [&str; 2] = ["--city-depth-first", "--no-city-depth-first"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--city-depth-first" => true,
        "--no-city-depth-first" => false,
        _ => on,
    })
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// How far behind its surface the first draw lies, in steps of the depth format
/// at that depth (reversed: less is farther): microns at street distance. The
/// two draws may round a position differently.
pub(crate) const BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState { constant: -32, slope_scale: 0.0, clamp: 0.0 };

pub(crate) const VERTEX: &str = "vs_solid";
pub(crate) const FRAGMENT: &str = "fs_solid";

/// Adds the first draw's entry points to a class's G-buffer shader. `owned`:
/// the shader keeps only the faces Nanite gave the pixel (`ownership::source`).
pub(crate) fn source(src: String, owned: bool) -> String {
    let (index, test) = if owned {
        (", @builtin(primitive_index) triangle: u32", "!nanite_owns_fragment(in.object, triangle, in.clip.xy) || ")
    } else {
        ("", "")
    };
    format!(
        r#"{src}
// (`--city-depth-first`; city_solid.rs) the depth of what cannot have holes
struct SolidOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) material: u32,
    @location(1) @interpolate(flat) object: u32,
}};
@vertex
fn {VERTEX}(
    @location(0) pos_in: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vidx: u32,
) -> SolidOut {{
    let v = vs(pos_in, normal, color, inst, vidx);
    return SolidOut(v.clip, v.material, v.object);
}}
@fragment
fn {FRAGMENT}(in: SolidOut{index}) {{
    // A cut-out, or a record whose own maps can cut (`pbr_core`).
    let holes = (materials[in.material].flags & {mask}u) != 0u || materials[in.material].emissive.w < 0.0;
    if ({test}holes) {{ discard; }}
}}
"#,
        mask = crate::authored::F_ALPHA_MASK,
    )
}

/// Each class pipeline of the G-buffer pass with its depth twin.
#[derive(Clone, Default)]
pub(crate) struct Pairs(Arc<Mutex<Vec<(RenderPipeline, RenderPipeline)>>>);

impl Pairs {
    pub(crate) fn register(&self, colour: &RenderPipeline, depth: RenderPipeline) {
        self.0.lock().unwrap().push((colour.clone(), depth));
    }

    /// The depth twins of `lists`, or nothing unless every one has a twin: the
    /// lab's other sides, previews and counting shaders have none.
    pub(crate) fn of<'a>(&self, lists: impl Iterator<Item = &'a RenderPipeline>) -> Option<Vec<RenderPipeline>> {
        let pairs = self.0.lock().unwrap();
        lists.map(|p| pairs.iter().find(|(colour, _)| colour == p).map(|(_, depth)| depth.clone())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn city_depth_first_follows_the_last_switch() {
        let [on, off] = SWITCHES;
        assert!(accepts(on) && accepts(off) && !accepts("--city"));
        assert!(!requested(["--play"].iter()));
        assert!(requested([off, on].iter()));
        assert!(!requested([on, off].iter()));
    }
}
