//! The game's DataSF street tree list (`props-js.json.gz` `trees`, exported
//! 2026-10-20) joined to the current list's records (eo-data `tree_sizes`,
//! `public/data/sf/sf-tree-sizes.json.gz`): each list tree takes the record
//! nearest its point within `JOIN_M` (the game's points are decimetres on the
//! ground-plan scale; the join is in the city data's metres), and from it its
//! full species (`--tree-species`) and its size from the recorded trunk
//! diameter (`--tree-sizes`, the Urban Tree Database allometry). A list tree
//! with no record within `JOIN_M`, no DBH, or a palm keeps what it had.
//!
//! Sizes stay in real metres, as the list's crowns and heights always were:
//! the ground-plan scale (`eo_data::groundscale`) moves a tree's point, never
//! its model (props stay real size).
//!
//! `JoinOptions` (`TreeJoin::new_with`) adds the vegetation plan's V2 corrections,
//! each off by default and off giving the join as before: `allometry_fix`
//! (`--allometry-fix`: eo-data's cited overrides, then each DBH-sized tree's
//! crown over height held to its archetype's range, `arbor::species`) and
//! `young_trees` (`--young-trees`: a placeholder DBH sized from its planting
//! date, its block or a young prior, eo-data `SizeSource`).

mod photoreal;
pub use photoreal::survey_rows;

use crate::PropsWorld;
use eo_data::tree_sizes::{SizeOptions, SizeSource, TreeSizes, hold_form};

/// The corrections a join applies (`TreeJoin::new_with`); the default applies none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JoinOptions {
    /// `--allometry-fix`.
    pub allometry_fix: bool,
    /// `--young-trees`.
    pub young_trees: bool,
}

/// The farthest a list tree's point may be from its record (city data metres).
pub const JOIN_M: f64 = 1.0;

/// The shipped records (`DataPaths::discover`), read once a process for the readers that
/// only look at them (the ground plants' kerb sites, `--inventory-trees`), or why they could
/// not be read.
pub fn shared_records() -> Result<&'static TreeSizes, &'static str> {
    static T: std::sync::OnceLock<Result<TreeSizes, String>> = std::sync::OnceLock::new();
    T.get_or_init(|| eo_data::DataPaths::discover().and_then(|p| TreeSizes::load(&p)).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| e.as_str())
}

pub struct TreeJoin {
    /// Strict survey matches are built only on demand.
    photoreal: photoreal::Matches,
    pub table: TreeSizes,
    /// Per list tree: the record joined (index into `table.trees`).
    pub record: Vec<Option<u32>>,
    /// Per list tree: (crown diameter, height) in metres from its DBH, where sized.
    pub size: Vec<Option<[f32; 2]>>,
    pub joined: usize,
    pub sized: usize,
    /// The corrections applied.
    pub opts: JoinOptions,
    /// Per list tree: where the DBH it is sized from came from (`Dbh` throughout without `young_trees`).
    pub source: Vec<Option<SizeSource>>,
    /// Per list tree: the DBH (inches) it is sized from, where joined (the record's; with
    /// `young_trees`, a placeholder's from its planting date, its block or the young prior).
    pub dbh_in: Vec<Option<f64>>,
    /// List trees whose size the corrections changed (0 without any).
    pub changed: usize,
}

impl TreeJoin {
    pub fn new(w: &PropsWorld, table: TreeSizes) -> Self {
        Self::new_with(w, table, JoinOptions::default())
    }

    /// The join with the corrections `opts` asks for; with the default, `new`'s join exactly.
    pub fn new_with(w: &PropsWorld, table: TreeSizes, opts: JoinOptions) -> Self {
        let t = &w.js.trees;
        let n = t.data.len() / t.stride;
        let gs = eo_data::groundscale::scale();
        let sizer = table.sizer(SizeOptions { overrides: opts.allometry_fix, young: opts.young_trees });
        let species_table = if opts.allometry_fix { crate::arbor::species::SpeciesTable::get().ok() } else { None };
        let mut record = Vec::with_capacity(n);
        let mut size = Vec::with_capacity(n);
        let mut source = Vec::with_capacity(n);
        let mut dbh_in = Vec::with_capacity(n);
        let (mut joined, mut sized, mut changed) = (0, 0, 0);
        for i in 0..n {
            let r = crate::trees::record(w, i as u32);
            let k = table.nearest(r.x / gs, r.z / gs, JOIN_M);
            let (mut s, src) = match k {
                Some(k) => {
                    let (s, src) = sizer.size(k);
                    (s, Some(src))
                }
                None => (None, None),
            };
            // (`allometry_fix`) a tree sized from a measured trunk (its own or its block's), whose
            // species no cited override holds: its crown over height held to its archetype's range.
            if let (Some(k), Some(st), Some((c, h))) = (k, species_table, s) {
                if matches!(src, Some(SizeSource::Dbh | SizeSource::Neighbour)) && !sizer.overridden(k) {
                    let name = &table.species[table.trees[k].species as usize];
                    if let Some([lo, hi]) = st.crown_per_height(name) {
                        s = Some(hold_form(c, h, Some(lo), Some(hi)));
                    }
                }
            }
            if let (Some(k), true) = (k, opts != JoinOptions::default()) {
                changed += (s != table.size(k)) as usize;
            }
            let s = s.map(|(c, h)| [c as f32, h as f32]);
            joined += k.is_some() as usize;
            sized += s.is_some() as usize;
            record.push(k.map(|k| k as u32));
            size.push(s);
            source.push(src);
            dbh_in.push(k.and_then(|k| sizer.dbh(k).0));
        }
        drop(sizer);
        TreeJoin { table, record, size, joined, sized, opts, source, dbh_in, changed, photoreal: photoreal::Matches::new(w) }
    }

    /// The full species of list tree `i` ("Ulmus parvifolia :: Chinese Elm"), where joined.
    pub fn species(&self, i: u32) -> Option<&str> {
        let k = (*self.record.get(i as usize)?)?;
        self.table.species.get(self.table.trees[k as usize].species as usize).map(|s| s.as_str())
    }
}
