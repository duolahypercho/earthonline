//! Grows trees from data with `eo_props::arbor::shape`: the wood and leafy shoots of the
//! `--tree-forms` shapes, for scripts/vegetation/build-survey-forms.py. Every number is in the
//! input, so one build tries new ones.
//!
//!   cargo run --release -p eo-props --example grow_forms -- SHAPES.json GROWN.json
//!
//! SHAPES.json is a list of `Shape`; GROWN.json the list of what each grew, in order.

use anyhow::{Context, Result};
use eo_props::arbor::shape::{Shape, grow};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(from), Some(to)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: grow_forms SHAPES.json GROWN.json");
    };
    let shapes: Vec<Shape> = serde_json::from_slice(&std::fs::read(&from).context(from)?)?;
    let grown: Vec<_> = shapes.iter().map(grow).collect();
    std::fs::write(&to, serde_json::to_vec(&grown)?).context(to)?;
    Ok(())
}
