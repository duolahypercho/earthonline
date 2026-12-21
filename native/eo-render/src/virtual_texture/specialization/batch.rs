//! Experimental vote batching in the isolated, output-free writer.
//! The reader and the original feedback pipeline are never rewritten.
use super::{feedback_only, specialize_votes};
use wgpu::naga::{self, Statement};

const WRITES: &str = "        atomicAdd(&vt_materials.counts[vote.id], vote.weight);
        if (vote.entry == 0u) { atomicAdd(&vt_materials.counts[VT_COUNT], vote.weight); }";

pub(crate) fn writer(source: String) -> String {
    instrument(feedback_only(source), "_ = shade(in);")
}

pub(crate) fn instrument(source: String, terminal: &str) -> String {
    let src = specialize_votes(
        source,
        "        if (mip == level) { vt_add_vote(id, entry, level); }",
    );
    assert_eq!(src.matches(terminal).count(), 1, "unknown VT writer exit");
    // Calls that return early to another material function must leave the
    // runs live. A kill, even in a helper, must publish all preceding votes.
    let mut src = src.replace("discard;", "vt_flush_runs(); discard;");
    src = src.replacen(terminal, &format!("{terminal} vt_flush_runs();"), 1);
    src.push('\n');
    src.push_str(crate::wgsl!("batch.wgsl"));
    src
}

pub(super) fn without_writes(source: &str) -> String {
    assert_eq!(source.matches(WRITES).count(), 1, "unexpected batch writer");
    source.replacen(WRITES, "", 1)
}

// Check translated control flow, including the extra Nanite ownership
// rejection inserted during pipeline composition. Any unhandled exit must
// fail before installing a writer, even if WGSL spelling changes.
pub(crate) fn verify_exits(module: &naga::Module, entry: &str) {
    let flush = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some("vt_flush_runs"))
        .expect("batch flush")
        .0;
    fn check(block: &naga::Block, flush: naga::Handle<naga::Function>, terminal: bool) {
        let mut flushed = false;
        for stmt in block.iter() {
            match stmt {
                Statement::Kill => assert!(flushed, "VT discard dropped pending votes"),
                Statement::Return { .. } if terminal => {
                    assert!(flushed, "VT writer returned with pending votes");
                }
                Statement::Block(inner) => check(inner, flush, terminal),
                Statement::If { accept, reject, .. } => {
                    check(accept, flush, terminal);
                    check(reject, flush, terminal);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        check(&case.body, flush, terminal);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    check(body, flush, terminal);
                    check(continuing, flush, terminal);
                }
                _ => {}
            }
            flushed = matches!(stmt, Statement::Call { function, .. } if *function == flush);
        }
    }
    for (_, helper) in module.functions.iter() {
        check(&helper.body, flush, false);
    }
    let ep = module
        .entry_points
        .iter()
        .find(|e| e.name == entry)
        .expect("writer entry");
    assert!(ep.function.result.is_none());
    check(&ep.function.body, flush, true);
    assert!(matches!(
        ep.function.body.last(),
        Some(Statement::Return { value: None })
    ));
}
