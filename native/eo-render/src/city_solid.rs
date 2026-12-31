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
//! same fragments win in the same order and write the final depth. Both take
//! their positions from one `@invariant` function, so they cover the same
//! pixels.
//!
//! Not while the shaders count texture pages: hidden fragments count too, and
//! skipping them would change what is streamed. So with `--virtual-texturing`
//! it needs `--vt-visible-feedback`.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// Whether the renderers made from now on have the depth draw; by default the command line's.
static ON: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ON.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// How far behind its surface the first draw lies, in steps of the depth format
/// at that depth (reversed: less is farther): microns at street distance. The
/// two draws may round a position differently.
pub(crate) const BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState {
    constant: -32,
    slope_scale: 0.0,
    clamp: 0.0,
};

pub(crate) const VERTEX: &str = "vs_solid";
pub(crate) const FRAGMENT: &str = "fs_solid";

/// Adds the first draw's entry points to a class's G-buffer shader. `owned`:
/// the shader keeps only the faces Nanite gave the pixel (`ownership::source`).
pub(crate) fn source(src: String, owned: bool) -> String {
    let (index, test) = if owned {
        (
            ", @builtin(primitive_index) triangle: u32",
            "!nanite_owns_fragment(in.object, triangle, in.clip.xy) || ",
        )
    } else {
        ("", "")
    };
    // An entry point cannot be called, so the two vertex shaders share a function.
    const POSITION: &str = "struct VOut {\n    @builtin(position) clip: vec4<f32>,";
    const ENTRY: &str = "@vertex\nfn vs(\n    @location(0) pos_in: vec3<f32>,\n    @location(1) normal: vec4<f32>,\n    @location(2) color: vec4<f32>,\n    @builtin(instance_index) inst: u32,\n    @builtin(vertex_index) vidx: u32,\n) -> VOut {";
    assert!(
        src.matches(POSITION).count() == 1 && src.matches(ENTRY).count() == 1,
        "the city's vertex shader has another form"
    );
    let src = src
        .replacen(POSITION, "struct VOut {\n    @builtin(position) @invariant clip: vec4<f32>,", 1)
        .replacen(ENTRY, "fn vs_body(pos_in: vec3<f32>, normal: vec4<f32>, color: vec4<f32>, inst: u32, vidx: u32) -> VOut {", 1);
    format!(
        r#"{src}
{ENTRY}
    return vs_body(pos_in, normal, color, inst, vidx);
}}
// (`--city-depth-first`; city_solid.rs) the depth of what cannot have holes
struct SolidOut {{
    @builtin(position) @invariant clip: vec4<f32>,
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
    let v = vs_body(pos_in, normal, color, inst, vidx);
    return SolidOut(v.clip, v.material, v.object);
}}
@fragment
fn {FRAGMENT}(in: SolidOut{index}) {{
    // A cut-out, or a record whose own maps can cut (`pbr_core`).
    let holes = (materials[in.material].flags & {mask}u) != 0u || materials[in.material].emissive.w < 0.0{panes};
    if ({test}holes) {{ discard; }}
}}
"#,
        mask = crate::authored::F_ALPHA_MASK,
        panes = crate::room_base::pane_holes(),
    )
}

/// Each class pipeline of the G-buffer pass with its depth twin.
#[derive(Clone, Default)]
pub(crate) struct Pairs(
    Arc<Mutex<Vec<(RenderPipeline, RenderPipeline)>>>,
    Arc<AtomicU64>,
);

impl Pairs {
    pub(crate) fn register(&self, colour: &RenderPipeline, depth: RenderPipeline) {
        self.0.lock().unwrap().push((colour.clone(), depth));
    }

    /// The depth twins of `lists`, or nothing unless every one has a twin: the
    /// lab's other sides, previews and counting shaders have none.
    pub(crate) fn of<'a>(
        &self,
        lists: impl Iterator<Item = &'a RenderPipeline>,
    ) -> Option<Vec<RenderPipeline>> {
        let pairs = self.0.lock().unwrap();
        let found = lists
            .map(|p| {
                pairs
                    .iter()
                    .find(|(colour, _)| colour == p)
                    .map(|(_, depth)| depth.clone())
            })
            .collect();
        self.1
            .fetch_add(u64::from(Option::is_some(&found)), Ordering::Relaxed);
        found
    }
}

impl crate::Renderer {
    /// The passes that drew the city's depth first, so far.
    pub fn city_solid_draws(&self) -> u64 {
        self.city_solid
            .as_ref()
            .map_or(0, |p| p.1.load(Ordering::Relaxed))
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
