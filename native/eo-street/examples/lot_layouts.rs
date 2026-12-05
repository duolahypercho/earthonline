//! (`--lot-surface`) Dump the laid-out car parks as JSON for a plan drawing:
//! every lot whose OSM id is given (all lots with none), its outline, holes,
//! mouths, stalls (corners and kind) and access aisles, on the scaled plan.
//!
//! ```text
//! cargo run --release -p eo-street --example lot_layouts -- OUT.json [way/817076992 ...]
//! ```

use eo_street::lots::{LotSet, StallKind};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = args.next().ok_or_else(|| anyhow::anyhow!("usage: lot_layouts OUT.json [osm ids]"))?;
    let want: Vec<String> = args.collect();
    let paths = eo_data::DataPaths::discover()?;
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf")?;
    let s = eo_data::groundscale::scale();
    let set = LotSet::load(&paths, &rb, s)?;
    let lots: Vec<serde_json::Value> = set
        .lots
        .iter()
        .filter(|l| want.is_empty() || want.contains(&l.osm))
        .map(|l| {
            serde_json::json!({
                "osm": l.osm, "ring": l.ring, "holes": l.holes, "mouths": l.mouths, "angle": l.layout.angle,
                "required": l.layout.required.map(|r| [r.accessible, r.van]),
                "stalls": l.layout.stalls.iter().map(|st| serde_json::json!({"c": st.corners, "k": match st.kind { StallKind::Regular => 0, StallKind::Accessible => 1, StallKind::Van => 2 }})).collect::<Vec<_>>(),
                "aisles": l.layout.access_aisles,
            })
        })
        .collect();
    std::fs::write(&out, serde_json::to_vec(&serde_json::json!({"scale": s, "lots": lots}))?)?;
    eprintln!("{} lots written to {out}", lots.len());
    Ok(())
}
