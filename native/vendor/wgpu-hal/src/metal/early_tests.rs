//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md):
//! `[[early_fragment_tests]]` for the modules marked
//! [`EARLY_TESTS_LABEL_MARK`](super::EARLY_TESTS_LABEL_MARK).

use alloc::{format, string::String};
use core::sync::atomic::{AtomicU64, Ordering};

static MARKED: AtomicU64 = AtomicU64::new(0);

/// Fragment functions given the attribute in this process (tests: a mark that
/// no longer applies would otherwise only cost time).
pub fn early_tests_marked() -> u64 {
    MARKED.load(Ordering::Relaxed)
}

/// `source` (naga's MSL for the fragment entry `entry` of `module`) with the
/// attribute in front of its fragment function; unchanged if that function
/// writes depth, where the test must wait for the value it computes.
pub(super) fn mark(source: String, module: &naga::Module, entry: &str) -> String {
    let writes_depth = module.entry_points.iter().any(|ep| {
        ep.stage == naga::ShaderStage::Fragment && ep.name == entry && writes_depth(module, ep)
    });
    if writes_depth {
        return source;
    }
    // naga writes one entry point here, its line starting with the stage.
    let mut found = source.match_indices("\nfragment ");
    let (Some((at, _)), None) = (found.next(), found.next()) else {
        log::warn!("{entry}: no single fragment function to mark for early tests");
        return source;
    };
    MARKED.fetch_add(1, Ordering::Relaxed);
    format!(
        "{}\n[[early_fragment_tests]]{}",
        &source[..at],
        &source[at..]
    )
}

fn writes_depth(module: &naga::Module, ep: &naga::EntryPoint) -> bool {
    let depth = |binding: Option<&naga::Binding>| {
        matches!(
            binding,
            Some(naga::Binding::BuiltIn(naga::BuiltIn::FragDepth))
        )
    };
    ep.function.result.as_ref().is_some_and(|result| {
        depth(result.binding.as_ref())
            || match module.types[result.ty].inner {
                naga::TypeInner::Struct { ref members, .. } => {
                    members.iter().any(|m| depth(m.binding.as_ref()))
                }
                _ => false,
            }
    })
}
