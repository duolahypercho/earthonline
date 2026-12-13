//! Where a DataSF street tree is lost between the inventory
//! (`public/data/sf/sf-tree-sizes.json.gz`) and the props a street tile draws,
//! stage by stage: the game's list (`props-js.json.gz` `trees`, exported
//! 2026-10-20, joined to the inventory within `tree_survey::JOIN_M`), the ribbon
//! that owns it (`Furniture::tree_owner`, every nearby ribbon's own filter), the
//! furniture walk's seat tests (`TreeFate::why`) and the street tile's props
//! (`PropsWorld::plan_tile`: the structures' clearance, the switchback streets).
//!
//!   cargo run --release -p eo-props --example tree_probe -- [--no-play] [--no-<switch> ...] [treeid ...]
//!   cargo run --release -p eo-props --example tree_probe -- [--no-<switch> ...] --city <out.tsv>
//!
//! With no tree ids: the Valencia Street row between 20th and 21st (DataSF
//! 229174, 235590-235594). The street and street-tree switches are set as the
//! play look sets them (eo-app play.rs: `--street-survey` tapers, bikeways,
//! survey parking, midblock crossings; `--bike-lane-green`, `--market-brick`,
//! `--urban-curb-edges`; `--street-trees`, `--species-table`, `--allometry-fix`,
//! `--young-trees`, `--tree-basins`, `--surveyed-furniture`); `--no-play` leaves
//! every one at its default. The street and tree switches named on the command
//! line (`--no-<name>`) are passed on; `--inventory-trees` (opt-in, not the play
//! look's) appends the inventory's trees the exported list lacks, and `--tree-walk-room`
//! (opt-in) lets a list tree's through route run on over the footway drawn behind the band. `--city` classes every
//! inventory record instead: where it is lost, or placed, in a table and a TSV. A
//! record no list tree is joined to, beside a list tree joined to another record,
//! is counted apart (it shares that tree, whose fate is its own record's), so no
//! list tree's fate is counted twice. A tree refused for `blocks-through-route` is
//! measured as well: what its seat lacks of the through route's clearance, and the
//! drawn footway behind the band's outer edge up to the first footprint, so the
//! refusals the drawn paving would clear are counted.
use std::collections::HashMap;

const VALENCIA: [i64; 6] = [229174, 235590, 235591, 235592, 235593, 235594];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    let play = !has("--no-play");
    if play {
        eo_street::options::set_tapers(!has("--no-street-tapers"));
        eo_street::options::set_bikeways(!has("--no-bikeways"));
        eo_street::options::set_bike_lane_green(true);
        eo_street::options::set_survey_parking(!has("--no-survey-parking"));
        eo_street::options::set_midblock(!has("--no-midblock-crossings"));
        eo_street::options::set_market_brick(true);
        eo_street::options::set_urban_curb_edges(true);
        eo_props::basins::set_tree_basins(true);
        eo_props::furniture::set_surveyed_first(true);
        for (name, f) in [
            ("tree-keep", eo_props::furniture::set_tree_keep as fn(bool)),
            ("tree-sizes", eo_props::furniture::set_tree_sizes),
            ("tree-species", eo_props::furniture::set_tree_species),
            ("species-table", eo_props::furniture::set_species_table),
            ("allometry-fix", eo_props::furniture::set_allometry_fix),
            ("young-trees", eo_props::furniture::set_young_trees),
        ] {
            f(!has(&format!("--no-{name}")));
        }
    }
    // (opt-in in every mode) before the list is loaded; and the walk's room behind the band.
    eo_props::inventory_trees::set_enabled(has("--inventory-trees"));
    eo_props::furniture::set_tree_walk_room(has("--tree-walk-room"));
    let ids: Vec<i64> = {
        let v: Vec<i64> = args.iter().filter_map(|a| a.parse().ok()).collect();
        if v.is_empty() { VALENCIA.to_vec() } else { v }
    };
    let t0 = std::time::Instant::now();
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let w = eo_props::load_world(&paths).unwrap();
    w.install_furniture(&city.buildings).unwrap();
    let f = w.furniture().clone();
    let gs = eo_data::groundscale::scale();
    println!(
        "world {:.1} s; play switches {play}; tree keep {} sizes {} species {} table {} walk room {}; tapers {} bikeways {} survey parking {} midblock {}",
        t0.elapsed().as_secs_f64(),
        f.tree_keep,
        f.tree_sizes,
        f.tree_species,
        f.species_table,
        f.tree_walk_room,
        w.street.o.tapers,
        w.street.o.bikeways,
        w.street.o.survey_parking,
        w.street.o.midblock
    );
    let table = eo_data::tree_sizes::TreeSizes::load(&paths).unwrap();
    let join = f.tree_join.as_ref();
    // the list trees joined to each inventory row
    let mut joined_to: HashMap<u32, Vec<u32>> = HashMap::new();
    if let Some(j) = join {
        for (li, r) in j.record.iter().enumerate() {
            if let Some(k) = r {
                joined_to.entry(*k).or_default().push(li as u32);
            }
        }
    }
    let t = &w.js.trees;
    let n_list = t.data.len() / t.stride;
    if let Some(out) = args.iter().position(|a| a == "--city").and_then(|i| args.get(i + 1)) {
        census(&w, &table, &joined_to, out);
        return;
    }
    for id in ids {
        let Some(k) = table.trees.iter().position(|r| r.treeid == id) else {
            println!("DataSF {id}: not in sf-tree-sizes");
            continue;
        };
        let r = &table.trees[k];
        println!(
            "\nDataSF {id} (row {k}) {} dbh {} planted {} at ({:.1}, {:.1})",
            table.species[r.species as usize],
            r.dbh_in.map(|v| v.to_string()).unwrap_or("-".into()),
            r.planted.map(|v| v.to_string()).unwrap_or("-".into()),
            r.x,
            r.z
        );
        let list: Vec<u32> = joined_to.get(&(k as u32)).cloned().unwrap_or_else(|| {
            // without a join (`--no-tree-sizes` ...): the list tree within JOIN_M
            (0..n_list as u32)
                .filter(|&li| {
                    let q = eo_props::trees::record(&w, li);
                    (q.x / gs - r.x).hypot(q.z / gs - r.z) <= eo_props::tree_survey::JOIN_M
                })
                .collect()
        });
        if list.is_empty() {
            let near = (0..n_list as u32)
                .map(|li| {
                    let q = eo_props::trees::record(&w, li);
                    ((q.x / gs - r.x).hypot(q.z / gs - r.z), li)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "  stage 1 LIST: dropped: no list tree within {} m (the game's list, exported 2026-10-20, does not carry it); nearest list tree {:?}",
                eo_props::tree_survey::JOIN_M,
                near.map(|(d, li)| format!("{li} at {d:.1} m"))
            );
            continue;
        }
        for li in list {
            let q = eo_props::trees::record(&w, li);
            println!("  stage 1 LIST: list tree {li} form {} genus {} crown {:?} height {:?}", q.form, q.genus, q.crown_m, q.height_m);
            // stage 2: every ribbon indexed at its cell, and its own filter.
            let cells = eo_props::signs::entry_cells(&w);
            let key = ((q.x / 32.0).floor() as i32, (q.z / 32.0).floor() as i32);
            for &ei in cells.get(&key).map(|v| v.as_slice()).unwrap_or(&[]) {
                let e = &w.street.plan.entries[ei as usize];
                let seg = w.segment_of(e);
                let Some((st, d, lat)) = eo_props::project(e, q.x, q.z) else { continue };
                let why = match f.tree_take_why(&w, ei as usize, li) {
                    Ok(_) => "takes".to_string(),
                    Err(r) => format!("refuses: {r}"),
                };
                let side = if lat >= 0.0 { 1.0 } else { -1.0 };
                let band = w.band(e, side, f.js.options.through_route);
                println!(
                    "    ribbon {ei} {} {} half {:.2} walks [{:.2},{:.2}] len {:.1} trims [{:.1},{:.1}] | tree at s {st:.1} d {d:.2} lat {lat:.2} | band {} | {why}",
                    seg.street_name,
                    e.highway,
                    e.half,
                    e.walks[0],
                    e.walks[1],
                    e.length,
                    e.trim_start,
                    e.trim_end,
                    band.map(|b| format!("inner {:.2} outer {:.2} usable {:.2} clear {:.2}", b.inner, b.outer, b.usable, b.clear)).unwrap_or("none".into())
                );
            }
            let owner = f.tree_owner(&w, li);
            let Some(ei) = owner else {
                let (why, near) = f.tree_unowned_reason(&w, li);
                println!("  stage 2 OWNER: dropped: no ribbon takes it; nearest ribbon {near:?} refuses: {why}");
                continue;
            };
            println!("  stage 2 OWNER: ribbon {ei}");
            // the cross-section at the tree's station: the footprints' line and the drawn layers.
            {
                let e = &w.street.plan.entries[ei as usize];
                let (st, _, lat) = eo_props::project(e, q.x, q.z).unwrap();
                let fr = eo_props::station_at(e, st, false);
                let side = if lat >= 0.0 { 1.0 } else { -1.0 };
                let at = |l: f64| (fr.x + fr.nx * side * l, fr.z + fr.nz * side * l);
                let wall = (0..600).map(|i| i as f64 * 0.05).find(|&l| {
                    let (x, z) = at(l);
                    w.street.buildings.contains(x, z)
                });
                let mut layers = vec![];
                let mut last = None;
                for i in 0..=320 {
                    let l = i as f64 * 0.05;
                    let (x, z) = at(l);
                    let layer = w.street.paved_layer_at(x, z);
                    if layer != last {
                        layers.push(format!("{l:.2} {layer:?}"));
                        last = layer;
                    }
                }
                println!(
                    "  cross-section at s {st:.1}, tree lateral {:.2}: half {:.2} (drawn {:.2}), walk {:.2}, footprint from lateral {}; drawn layers from the centreline: {}",
                    lat.abs(),
                    e.half,
                    w.street.half_at(ei as usize, st),
                    if side > 0.0 { e.walks[0] } else { e.walks[1] },
                    wall.map(|v| format!("{v:.2}")).unwrap_or("none within 30 m".into()),
                    layers.join(", ")
                );
            }
            // stage 3: the walk.
            let ef = f.entry(&w, ei as usize);
            let Some(fate) = ef.tree_fates.iter().find(|t| t.id == li) else {
                println!("  stage 3 WALK: dropped: the owner's walk never offered it (a side with no footway band, or a ribbon the walk skips)");
                continue;
            };
            if fate.why != "placed" {
                println!("  stage 3 WALK: dropped: {}", fate.why);
                continue;
            }
            println!("  stage 3 WALK: placed at ({:.2}, {:.2}) variant {} scale {:?}", fate.at[0], fate.at[1], fate.variant, fate.scale);
            // stage 4: the street tile's props.
            let tk = eo_street::tile_key(fate.at[0], fate.at[1]);
            let tile = w.plan_tile(tk);
            let drawn = tile.props.iter().any(|p| matches!(p.model, eo_props::Model::Tree | eo_props::Model::Palm) && (p.pos[0] - fate.at[0]).abs() < 1e-6 && (p.pos[2] - fate.at[1]).abs() < 1e-6);
            println!("  stage 4 TILE {tk:?}: {}", if drawn { "drawn" } else { "dropped by the tile (structures' clearance or switchback streets)" });
        }
    }
}

/// (`--city <tsv>`) Every inventory row's stage and reason under the switches set, as a
/// table on stdout and one line per row in `<tsv>`: row, treeid, site, list tree, fate,
/// owner ribbon, its footway on the tree's side (m).
fn census(w: &eo_props::PropsWorld, table: &eo_data::tree_sizes::TreeSizes, joined_to: &HashMap<u32, Vec<u32>>, out: &str) {
    use std::collections::BTreeMap;
    let t0 = std::time::Instant::now();
    let f = w.furniture().clone();
    let gs = eo_data::groundscale::scale();
    let t = &w.js.trees;
    let n_list = t.data.len() / t.stride;
    let threads = 6;
    // the owner of every list tree, then the walk of every owner (its tree fates).
    let owners: Vec<Option<u32>> = std::thread::scope(|s| {
        let chunk = n_list.div_ceil(threads);
        (0..threads)
            .map(|k| {
                let f = f.clone();
                s.spawn(move || (k * chunk..((k + 1) * chunk).min(n_list)).map(|li| f.tree_owner(w, li as u32)).collect::<Vec<_>>())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    eprintln!("census: owners {:.0} s", t0.elapsed().as_secs_f64());
    let mut entries: Vec<u32> = owners.iter().flatten().copied().collect();
    entries.sort_unstable();
    entries.dedup();
    let fates: HashMap<u32, (&'static str, u32)> = std::thread::scope(|s| {
        let chunk = entries.len().div_ceil(threads);
        let entries = &entries;
        (0..threads)
            .map(|k| {
                let f = f.clone();
                s.spawn(move || {
                    let mut v = vec![];
                    for &ei in &entries[(k * chunk).min(entries.len())..((k + 1) * chunk).min(entries.len())] {
                        for tf in &f.entry(w, ei as usize).tree_fates {
                            v.push((tf.id, tf.why, ei));
                        }
                    }
                    v
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .fold(HashMap::new(), |mut m, (id, why, ei)| {
                let e = m.entry(id).or_insert((why, ei));
                if why == "placed" {
                    *e = (why, ei);
                }
                m
            })
    });
    eprintln!("census: walks of {} ribbons {:.0} s", entries.len(), t0.elapsed().as_secs_f64());
    let list_fate = |li: u32| -> (String, Option<u32>) {
        match (owners[li as usize], fates.get(&li)) {
            (Some(ei), Some(&(why, _))) if why == "placed" => ("placed".into(), Some(ei)),
            (Some(ei), Some(&(why, _))) => (format!("walk refused: {why}"), Some(ei)),
            (Some(ei), None) => ("owner's walk never offered it".into(), Some(ei)),
            (None, _) => (format!("no ribbon owns it: nearest refuses {}", f.tree_unowned_reason(w, li).0), None),
        }
    };
    // list trees by cell, for a row no list tree joined.
    let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
    for li in 0..n_list as u32 {
        let q = eo_props::trees::record(w, li);
        cells.entry(((q.x / gs / 4.0).floor() as i32, (q.z / gs / 4.0).floor() as i32)).or_default().push(li);
    }
    let near_list = |x: f64, z: f64| -> Option<u32> {
        let (cx, cz) = ((x / 4.0).floor() as i32, (z / 4.0).floor() as i32);
        let mut best: Option<(f64, u32)> = None;
        for gx in cx - 1..=cx + 1 {
            for gz in cz - 1..=cz + 1 {
                for &li in cells.get(&(gx, gz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let q = eo_props::trees::record(w, li);
                    let d = (q.x / gs - x).hypot(q.z / gs - z);
                    if d <= eo_props::tree_survey::JOIN_M && best.is_none_or(|b| d < b.0) {
                        best = Some((d, li));
                    }
                }
            }
        }
        best.map(|b| b.1)
    };
    // the record each list tree is joined to.
    let joined_by: HashMap<u32, u32> = joined_to.iter().flat_map(|(k, v)| v.iter().map(move |li| (*li, *k))).collect();
    let through = through_route_room(w, &f, &fates, &owners);
    let mut by: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut tsv = String::from("row\ttreeid\tsite\tlist\tfate\towner\twalk_m\tshort_m\tpaved_behind_m\twalk_room_m\n");
    for (k, r) in table.trees.iter().enumerate() {
        let site = r.site.map(|s| table.sites[s as usize].clone()).unwrap_or_default();
        let class = if site.starts_with("Sidewalk: Curb side") {
            "curb side"
        } else if site.starts_with("Sidewalk") {
            "property side"
        } else if site.starts_with("Median") {
            "median"
        } else {
            "yard and other"
        };
        let joined = joined_to.get(&(k as u32)).and_then(|v| v.first().copied());
        let li = joined.or_else(|| near_list(r.x, r.z));
        let (fate, owner) = match li {
            // a list tree within 1 m, joined to another record: that record carries its fate.
            Some(li) if joined.is_none() && joined_by.contains_key(&li) => ("shares a list tree joined to another record (not counted)".to_string(), None),
            Some(li) => list_fate(li),
            None => ("not in the game's list (none within 1 m)".into(), None),
        };
        let walk = owner.zip(li).map(|(ei, li)| {
            let e = &w.street.plan.entries[ei as usize];
            let q = eo_props::trees::record(w, li);
            let lat = eo_props::project(e, q.x, q.z).map(|p| p.2).unwrap_or(0.0);
            if lat >= 0.0 { e.walks[0] } else { e.walks[1] }
        });
        *by.entry((class.to_string(), fate.clone())).or_default() += 1;
        let room = li.filter(|_| owner.is_some()).and_then(|li| through.get(&li));
        tsv.push_str(&format!(
            "{k}\t{}\t{site}\t{}\t{fate}\t{}\t{}\t{}\t{}\t{}\n",
            r.treeid,
            li.map(|v| v.to_string()).unwrap_or_default(),
            owner.map(|v| v.to_string()).unwrap_or_default(),
            walk.map(|v| format!("{v:.2}")).unwrap_or_default(),
            room.map(|v| format!("{:.2}", v.0)).unwrap_or_default(),
            room.map(|v| format!("{:.2}", v.1)).unwrap_or_default(),
            room.map(|v| format!("{:.2}", v.2)).unwrap_or_default()
        ));
    }
    std::fs::write(out, tsv).unwrap();
    let n = table.trees.len();
    println!("\ninventory rows {n} ({:.0} s); by site class and fate:", t0.elapsed().as_secs_f64());
    let mut total: BTreeMap<String, usize> = BTreeMap::new();
    for ((class, fate), v) in &by {
        *total.entry(fate.clone()).or_default() += v;
        println!("  {class:<15} {fate:<60} {v:>7} ({:.2} %)", *v as f64 * 100.0 / n as f64);
    }
    println!("all site classes:");
    let mut tv: Vec<_> = total.into_iter().collect();
    tv.sort_by(|a, b| b.1.cmp(&a.1));
    for (fate, v) in tv {
        println!("  {fate:<60} {v:>7} ({:.2} %)", v as f64 * 100.0 / n as f64);
    }
    // the through-route refusals, by what the drawn footway behind the band would give back.
    let mut rows: Vec<(f64, f64, f64)> = through.values().copied().collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cleared = |m: f64| rows.iter().filter(|(short, behind, _)| *behind >= short + m).count();
    println!(
        "\nblocks-through-route: {} list trees refused; their seats lack {:.2} m of the clearance at the median ({:.2} m at the 90th percentile); the drawn footway behind the band's outer edge, up to the first footprint, would clear {} of them ({} with 0.10 m to spare), none behind it: {}",
        rows.len(),
        rows.get(rows.len() / 2).map_or(f64::NAN, |r| r.0),
        rows.get(rows.len() * 9 / 10).map_or(f64::NAN, |r| r.0),
        cleared(0.0),
        cleared(0.10),
        rows.iter().filter(|r| r.1 < 0.05).count()
    );
    println!(
        "  --tree-walk-room's measure (the street's walk paving alone, Sidewalk or Ramp, to the first footprint across the trunk's span, at most to SF's {:.3} m minimum sidewalk for a street tree) would clear {} of them; none behind: {}",
        w.std.tree_basin[0][0],
        rows.iter().filter(|(short, _, room)| *room + 1e-6 >= *short).count(),
        rows.iter().filter(|r| r.2 < 0.05).count()
    );
}

/// (census) Each list tree refused `blocks-through-route`: (what its seat lacks of the through
/// route's clearance, m; the drawn footway behind its band's outer edge up to the first
/// building footprint, at most 6 m, read at the tree's station on any street layer but the
/// carriageway; `--tree-walk-room`'s measure, `Furniture::drawn_walk_behind`: the street's walk
/// paving alone, across the trunk's span, at most out to SF's minimum sidewalk for a street
/// tree). Its seat as the walk's curb-zone seat puts it (the tree kind's depth from the band's
/// inner edge, 0.06 m off the kerb); the band as the walk's at the ribbon's own half (a taper's
/// narrower half is not read).
fn through_route_room(w: &eo_props::PropsWorld, f: &eo_props::furniture::Furniture, fates: &HashMap<u32, (&'static str, u32)>, owners: &[Option<u32>]) -> HashMap<u32, (f64, f64, f64)> {
    let Some(kind) = f.kinds.iter().find(|k| k.id == "tree") else { return HashMap::new() };
    let through = kind.through.unwrap_or(f.js.options.through_route);
    let refused: Vec<(u32, u32)> = fates.iter().filter(|(li, (why, _))| *why == "blocks-through-route" && owners[**li as usize].is_some()).map(|(li, (_, ei))| (*li, *ei)).collect();
    let threads = 6;
    let chunk = refused.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        refused
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut out = vec![];
                    for &(li, ei) in part {
                        let e = &w.street.plan.entries[ei as usize];
                        let q = eo_props::trees::record(w, li);
                        let Some((st, _, lat)) = eo_props::project(e, q.x, q.z) else { continue };
                        let side = if lat >= 0.0 { 1.0 } else { -1.0 };
                        let Some(band) = w.band(e, side, f.js.options.through_route) else { continue };
                        let short = (band.inner + kind.depth + 0.06 + kind.depth) - (band.outer - through);
                        let fr = eo_props::station_at(e, st, false);
                        let mut behind = 0.0;
                        for i in 1..=120 {
                            let l = band.outer + i as f64 * 0.05;
                            let (x, z) = (fr.x + fr.nx * side * l, fr.z + fr.nz * side * l);
                            let footway = w.street.paved_layer_at(x, z).is_some_and(|layer| layer != eo_street::Layer::Carriageway);
                            if !footway || w.street.buildings.contains(x, z) {
                                break;
                            }
                            behind = i as f64 * 0.05;
                        }
                        let standard = (w.std.tree_basin[0][0] - band.walk).max(0.0);
                        let walk_room = f.drawn_walk_behind(w, ei as usize, side, st, kind.radius, band.outer, standard);
                        out.push((li, (short, behind, walk_room)));
                    }
                    out
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    })
}
