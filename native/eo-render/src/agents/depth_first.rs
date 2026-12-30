//! `--agents-depth-first`: the depth of the cars' solid part is drawn before they are lit.
//!
//! The agents' colour shaders can `discard` (faded people, cut-outs of an atlas, perforated trim), and a
//! shader that can discard keeps Apple's GPUs from dropping the layers behind the nearest one: the far
//! side of a car, its seats and its engine are lit in full and then covered. So the triangles no fragment
//! of which can be discarded (`ag_holes`, agents_draw.wgsl) first draw their depth alone, a hair behind
//! their surface (`SOLID_DEPTH_BIAS`), and what lies behind them fails the depth test before it is lit.
//! The picture is the same, byte for byte (tests/agent_solid.rs). The two draws are compiled apart, so with the
//! switch the agents' position is `@invariant` in both: far from the city's origin a rounding of the position is
//! more than the bias.
//!
//! A mixed list also includes verified opaque layers of fitted people.
//! With a fitted crowd, do the same for its separate receiver pass. Lab toggle `agent_solid`: 0 off, 1 the cars, 2 the people, 3 both. Any of them turns it on
//! for a list that holds both (a library whose cars and people do not lie apart).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SWITCHES: [&str; 2] = ["--agents-depth-first", "--no-agents-depth-first"];

pub(super) const CARS: u32 = 1;
pub(super) const PEOPLE: u32 = 2;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| if accepts(arg.as_ref()) { arg.as_ref() == SWITCHES[0] } else { on })
}

static ON: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ON.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Whose solid depth this frame draws first (`CARS` | `PEOPLE`).
pub(super) fn whose(fitted_crowd: bool) -> u32 {
    let default = if !cell().load(Ordering::Relaxed) {
        0
    } else if fitted_crowd {
        CARS | PEOPLE
    } else {
        CARS
    };
    crate::lab::toggle_u32("agent_solid", default)
}

/// Whether the pipelines are built: asked for, or a lab may ask.
pub(super) fn wanted() -> bool {
    crate::lab::enabled() || cell().load(Ordering::Relaxed)
}

const POSITION: &str = "struct AgOut {\n    @builtin(position) clip: vec4<f32>,";
const STEADY: &str = "struct AgOut {\n    @builtin(position) @invariant clip: vec4<f32>,";

fn steady(src: String) -> String {
    // (the velocity pass needs it too, so agents_draw.wgsl may declare it itself)
    if src.contains(STEADY) { return src; }
    assert_eq!(src.matches(POSITION).count(), 1, "agents_draw.wgsl declares its position once");
    src.replacen(POSITION, STEADY, 1)
}

/// agents_draw.wgsl for every pipeline that draws with or over the solid depth: `src` itself without the switch.
pub(super) fn position(src: String) -> String {
    if wanted() { steady(src) } else { src }
}

/// `src` drawing only the triangles without holes.
pub(super) fn source(src: &str) -> String {
    assert_eq!(src.matches(STEADY).count(), 1, "both draws place a vertex alike");
    const ALL: &str = "const AG_SOLID: bool = false;";
    assert_eq!(src.matches(ALL).count(), 1, "agents_draw.wgsl names its solid part once");
    src.replacen(ALL, "const AG_SOLID: bool = true;", 1)
}

// A fitted model shares one albedo layer between roles. Verify the actual
// uncompressed texels once per layer. The box filter used to make the mip
// chain preserves a constant alpha. A cut-out, missing or BC layer is unknown.
#[derive(Default)]
pub(super) struct FittedLayers(Vec<Option<bool>>);

impl FittedLayers {
    pub(super) fn layer(&mut self, lib: &eo_agents::library::Library, mesh: u32) -> Option<u32> {
        let m = lib.meshes.get(mesh as usize)?;
        if m.index_count == 0 || !lib.atlases.first()?.bc[0].is_empty() {
            return None;
        }
        // The first indexed vertex proposes a layer, never a property of
        // the whole mesh. The vertex stage checks every material against it.
        let index = *lib.indices.get(m.first_index as usize)? as usize;
        let base = usize::try_from(m.base_vertex).ok()?;
        let v = lib.vertices.get(base.checked_add(index)?)?;
        let mat = lib.materials.get((v.tag & 0xffff) as usize)?;
        let layer = u32::try_from(mat.layer).ok()?;
        let atlas = lib.atlases.get(layer as usize)?;
        if self.0.is_empty() {
            self.0.resize(lib.atlases.len(), None);
        }
        let solid = self.0.get_mut(layer as usize)?.get_or_insert_with(|| {
            let side = atlas.res as usize;
            side > 0 && atlas.res == lib.meta.atlas_res && atlas.bc[0].is_empty()
                && side.checked_mul(side).and_then(|n| n.checked_mul(4)) == Some(atlas.maps[0].len())
                && atlas.maps[0].chunks_exact(4).all(|rgba| rgba[3] == 255)
        });
        solid.then_some(layer)
    }
}

/// The same targets with nothing written to them: the depth is drawn inside the colour pass.
pub(super) fn unwritten(targets: &[Option<wgpu::ColorTargetState>]) -> Vec<Option<wgpu::ColorTargetState>> {
    targets.iter().map(|t| t.clone().map(|t| wgpu::ColorTargetState { blend: None, write_mask: wgpu::ColorWrites::empty(), ..t })).collect()
}

/// `receiver`'s solid part is a valid module that still has both stages, and differs from it in one word.
#[cfg(test)]
pub(super) fn check(receiver: &str) {
    let receiver = steady(receiver.to_owned());
    crate::cache_visibility_test::validate(&receiver);
    let solid = source(&receiver);
    crate::cache_visibility_test::validate(&solid);
    for stage in ["fn agent_vs(", "fn agent_fs_depth("] {
        assert_eq!(solid.matches(stage).count(), 1, "{stage}");
    }
    assert_eq!(solid.len() + 1, receiver.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_depth_accepts_only_complete_opaque_atlas_layers() {
        use eo_agents::{AgentMaterial, AgentVertex, GpuMesh, library::Library, people::Atlas};
        let mut lib = Library::default();
        lib.meta.atlas_res = 2;
        lib.indices = vec![0, 1, 0, 1];
        lib.vertices = vec![AgentVertex::default(); 3];
        lib.vertices[2].tag = (3 << 16) | 1;
        lib.meshes.push(GpuMesh {
            first_index: 1, base_vertex: 1, index_count: 3, ..Default::default()
        });
        lib.materials = vec![AgentMaterial::default(), AgentMaterial { layer: 1, ..Default::default() }];
        lib.atlases = vec![Atlas::default(), Atlas {
            res: 2, maps: [[0, 6, 25, 255].repeat(4), vec![], vec![]], ..Default::default()
        }];
        let read = |lib: &Library| FittedLayers::default().layer(lib, 0);
        assert_eq!(read(&lib), Some(1));
        lib.atlases[1].maps[0][15] = 0;
        assert_eq!(read(&lib), None);
        lib.atlases[1].maps[0][15] = 255;
        lib.atlases[0].bc[0].push(1);
        assert_eq!(read(&lib), None);
        lib.atlases[0].bc[0].clear();
        lib.atlases[1].maps[0].pop();
        assert_eq!(read(&lib), None);
        lib.materials[1].layer = -1;
        assert_eq!(read(&lib), None);
        lib.meshes[0].base_vertex = -4;
        assert_eq!(read(&lib), None);
    }

    #[test]
    fn agents_depth_first_is_off_until_named() {
        for (line, want) in [
            (vec![], false),
            (vec!["--city-depth-first"], false),
            (vec!["--agents-depth-first"], true),
            (vec!["--agents-depth-first", "--no-agents-depth-first"], false),
            (vec!["--no-agents-depth-first", "--agents-depth-first"], true),
        ] {
            assert_eq!(requested(line.iter()), want, "{line:?}");
        }
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--agents-depth"));
    }

    #[test]
    fn the_solid_part_is_named_once_and_writes_no_colour() {
        let raw = crate::wgsl!("../agents_draw.wgsl");
        assert!(position(raw.to_owned()) == raw, "the shader is the same without the switch");
        let src = source(&steady(raw.to_owned()));
        assert!(src.contains("const AG_SOLID: bool = true;") && !src.contains("const AG_SOLID: bool = false;"));
        let traced = crate::look::ShaderFeatures { rt_gi: true, rt_reflect: true, ..crate::look::ShaderFeatures::NONE };
        let targets = crate::look::with_shader_features(traced, || unwritten(&crate::rt_composite::receiver_targets()));
        assert!(targets.len() > 1 && targets.iter().flatten().all(|t| t.write_mask.is_empty() && t.blend.is_none()));
    }
}
