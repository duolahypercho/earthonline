//! An exact, one-to-one match for substituting a surveyed tree's model.
//! The looser nearest-neighbour join remains available for sizes and forms.
use super::TreeJoin;
use crate::{JsProps, PropsWorld, arbor::species::SpeciesTable, data::TreeSurvey};
use eo_data::tree_sizes::TreeSizes;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Match {
    Unknown,
    Vacant,
    Profile(usize),
}

fn classify(st: &SpeciesTable, raw: &str) -> Match {
    let Some(index) = st.row_index(raw) else {
        return Match::Unknown;
    };
    let row = &st.rows[index];
    if row.rank == "special" && row.key == "Site record" {
        return Match::Vacant;
    }
    // A handful of raw labels combine a species and a planting site.
    // They identify neither a standing tree nor a confirmed vacancy.
    let label = raw.to_ascii_lowercase();
    if !matches!(row.rank.as_str(), "species" | "cultivar")
        || label.contains(" site")
        || label.ends_with(" bush")
        || row
            .plant_finder
            .as_ref()
            .is_some_and(|p| p.plant_type.split_whitespace().next() != Some("Tree"))
        || row.archetype == "palm"
        || st.archetype(raw) == Some("palm")
    {
        return Match::Unknown;
    }
    Match::Profile(index)
}

fn compatible(class: &str, key: &str) -> bool {
    // The JS list has just twenty classes. Its catch-all supplies no
    // conflicting information, and both red flowering gums and eucalypts
    // were packed in the Eucalyptus class.
    let genus = key.split_whitespace().next().unwrap_or_default();
    match class {
        "other" => true,
        "Eucalyptus" => matches!(genus, "Eucalyptus" | "Corymbia"),
        "PrunusPurple" => genus == "Prunus",
        _ => !class.is_empty() && class == genus,
    }
}

fn resolve(list: &TreeSurvey, table: &TreeSizes) -> anyhow::Result<Vec<Match>> {
    anyhow::ensure!(
        list.stride >= 6 && list.data.len() % list.stride == 0,
        "invalid tree list stride"
    );
    let st = SpeciesTable::get()?;
    let names: Vec<_> = table.species.iter().map(|s| classify(st, s)).collect();
    let scale = eo_data::groundscale::scale();
    // Recover source decimetres before applying JsProps::load's identical rounding.
    let packed = |x: f64| ((x * 10.0).round() * scale).round() as i32;
    let mut sites = HashMap::with_capacity(table.trees.len());
    for tree in &table.trees {
        let cell = (packed(tree.x), packed(tree.z));
        let candidate = names
            .get(tree.species as usize)
            .copied()
            .unwrap_or(Match::Unknown);
        // Multiple survey records are never a unique tree. Only an entire
        // group of empty basins can safely suppress all its placements.
        sites
            .entry(cell)
            .and_modify(|(found, _)| {
                if *found != Match::Vacant || candidate != Match::Vacant {
                    *found = Match::Unknown;
                }
            })
            .or_insert((candidate, None::<usize>));
    }

    let mut result = vec![Match::Unknown; list.data.len() / list.stride];
    for (i, d) in list.data.chunks_exact(list.stride).enumerate() {
        let Some((found, prev)) = sites.get_mut(&(d[0], d[1])) else {
            continue;
        };
        match *found {
            Match::Vacant => result[i] = Match::Vacant,
            Match::Unknown => {}
            Match::Profile(row) => {
                // A second list entry invalidates the first as well.
                if let Some(other) = prev.replace(i) {
                    result[other] = Match::Unknown;
                    *found = Match::Unknown;
                    continue;
                }
                let form = list.forms.get(d[2] as usize);
                let class = list.species.get(d[5] as usize);
                if form.is_some_and(|f| f != "palm")
                    && class.is_some_and(|c| compatible(c, &st.rows[row].key))
                {
                    result[i] = *found;
                }
            }
        }
    }
    Ok(result)
}

/// Sorted model rows and confirmed empty list IDs for the offline export.
pub fn survey_rows(js: &JsProps, table: &TreeSizes) -> anyhow::Result<(Vec<usize>, Vec<u32>)> {
    let mut rows = BTreeSet::new();
    let mut vacant = Vec::new();
    for (i, m) in resolve(&js.trees, table)?.into_iter().enumerate() {
        match m {
            Match::Profile(row) => {
                rows.insert(row);
            }
            Match::Vacant => vacant.push(i as u32),
            Match::Unknown => {}
        }
    }
    Ok((rows.into_iter().collect(), vacant))
}

pub(super) struct Matches {
    js: Arc<JsProps>,
    by_id: OnceLock<Vec<Match>>,
}

impl Matches {
    pub(super) fn new(w: &PropsWorld) -> Self {
        Self {
            js: w.js.clone(),
            by_id: OnceLock::new(),
        }
    }

    fn get(&self, table: &TreeSizes, id: u32) -> Match {
        let rows = self
            .by_id
            .get_or_init(|| resolve(&self.js.trees, table).unwrap_or_default());
        rows.get(id as usize).copied().unwrap_or(Match::Unknown)
    }
}

impl TreeJoin {
    /// Zero-based row of the shared SF catalogue, only for an unambiguous,
    /// identified, non-palm list tree at its exact survey coordinates.
    pub fn photoreal_row(&self, w: &PropsWorld, id: u32) -> Option<usize> {
        if !Arc::ptr_eq(&w.js, &self.photoreal.js) {
            return None;
        }
        match self.photoreal.get(&self.table, id) {
            Match::Profile(row) => Some(row),
            _ => None,
        }
    }

    /// True only when every survey record at this point is an empty site.
    pub fn vacant(&self, id: u32) -> bool {
        self.photoreal.get(&self.table, id) == Match::Vacant
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree_survey::JoinOptions;
    use eo_data::DataPaths;

    #[test]
    fn mixed_and_unspecified_labels_are_not_vacancies_or_models() {
        let st = SpeciesTable::get().unwrap();
        for label in [
            "Lophostemon confertusting Site",
            "Zelkova 'Village Green' (plant) :: Planting Site (plant)",
            "Tree(s) ::",
            "Ornamental not Tree :: Ornamental Not Tree",
            "Washingtonia robusta :: Mexican Fan Palm",
            "Tecoma stans :: Trumpet bush",
            "Dodonaea viscosa :: Hop Bush",
            "No survey evidence",
        ] {
            assert_eq!(classify(st, label), Match::Unknown, "{label}");
        }
        assert_eq!(classify(st, "Paved Temp ::"), Match::Vacant);
        assert_eq!(classify(st, "Basin(s) ::"), Match::Vacant);
    }

    #[test]
    fn repeated_list_point_or_palm_form_disqualifies_the_tree() -> anyhow::Result<()> {
        let mut js = JsProps::load()?;
        let table = TreeSizes::load(&DataPaths::discover()?)?;
        let list = &mut js.trees;
        list.data.truncate(list.stride);
        assert_eq!(resolve(list, &table)?, [Match::Profile(22)]);
        list.data.extend_from_within(..);
        assert_eq!(resolve(list, &table)?, [Match::Unknown, Match::Unknown]);
        list.data.truncate(list.stride);
        list.data[2] = list.forms.iter().position(|f| f == "palm").unwrap() as i32;
        assert_eq!(resolve(list, &table)?, [Match::Unknown]);
        Ok(())
    }

    #[test]
    fn exact_inventory_matches_and_vacancies_do_not_depend_on_size_options() -> anyhow::Result<()> {
        let paths = DataPaths::discover()?;
        let world = crate::load_world(&paths)?;
        let table = TreeSizes::load(&paths)?;
        let (rows, vacant) = survey_rows(&world.js, &table)?;
        assert_eq!((rows.len(), vacant.len()), (306, 37));
        for opts in [
            JoinOptions::default(),
            JoinOptions {
                allometry_fix: true,
                young_trees: true,
            },
        ] {
            let join = TreeJoin::new_with(&world, TreeSizes::load(&paths)?, opts);
            assert!(join.photoreal.by_id.get().is_none());
            for (id, row) in [(0, 22), (5, 7), (103, 9), (399, 17)] {
                assert_eq!(join.photoreal_row(&world, id), Some(row));
            }
            // Palm form, genus only, duplicate location, palm archetype,
            // unjoined, unknown, genus conflict, mixed planting, near only.
            for id in [
                254,
                320,
                1020,
                1055,
                2446,
                2510,
                9853,
                22535,
                54891,
                u32::MAX,
            ] {
                assert_eq!(join.photoreal_row(&world, id), None, "id {id}");
                assert!(!join.vacant(id), "id {id}");
            }
            // SF Plant Finder shrubs and perennials, and the untyped Trumpet bush.
            for id in [210, 15122, 25768, 40266, 101739, 101038, 14830] {
                assert_eq!(join.photoreal_row(&world, id), None, "id {id}");
                assert!(!join.vacant(id), "id {id}");
            }
            assert!(join.species(54891).is_some(), "retain the old size join");
            assert!(join.vacant(2605) && join.vacant(16367) && join.vacant(51071));
            let mut observed_rows = BTreeSet::new();
            let mut observed_vacant = Vec::new();
            let mut total = 0;
            for id in 0..join.record.len() as u32 {
                if join.vacant(id) {
                    observed_vacant.push(id);
                    assert_eq!(join.photoreal_row(&world, id), None);
                }
                if let Some(row) = join.photoreal_row(&world, id) {
                    assert!(join.species(id).is_some());
                    observed_rows.insert(row);
                    total += 1;
                }
            }
            assert_eq!(total, 113364);
            assert_eq!(rows, observed_rows.into_iter().collect::<Vec<_>>());
            assert_eq!(vacant, observed_vacant);
        }
        Ok(())
    }
}
