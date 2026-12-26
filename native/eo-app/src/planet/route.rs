//! Index small, explicit manifests. The worker opens one local survey at
//! a time, only after at least one of its placement leaves becomes visible.
use super::*;
use std::collections::BTreeSet;

pub(super) struct Route {
    root: PathBuf,
    stops: Vec<Stop>,
}

struct Stop {
    file: PathBuf,
    revision: [u8; 32],
    owners: BTreeSet<CellId>,
    origin: Ecef,
    arrival: GeoPos,
}

impl Route {
    pub(super) fn open(options: &Options, root: PathBuf, terrain: &Terrain) -> Result<Self> {
        ensure!(
            options.more_packages.len() < 4,
            "expected at most four regional packages (keys 6 through 9)"
        );
        let start = std::time::Instant::now();
        let mut stops = Vec::new();
        let mut ids = BTreeSet::new();
        for file in options.package.iter().chain(&options.more_packages) {
            let pkg = Package::open(&root, file)
                .with_context(|| format!("planet package {}", file.display()))?;
            let survey = pkg
                .osm
                .as_ref()
                .context("multiple packages require local v2 OSM regions")?;
            osm::source_file(file)?;
            let center = GeoPos::new(survey.lat, survey.lon, 0.).context("region origin")?;
            let origin = center.ecef();
            let mut owners = BTreeSet::new();
            for (owner, id, _) in pkg.site_index() {
                ensure!(
                    ids.insert(id.clone()),
                    "duplicate regional identity {}/{}",
                    id.source,
                    id.key
                );
                owners.insert(owner);
            }
            // An extract may place every site well outside its survey origin.
            // In that case jump above the nearest actual footprint.
            let cell = focus(center);
            let target = if owners.contains(&cell)
                || Edge::ALL
                    .iter()
                    .any(|e| owners.contains(&cell.across(*e).0))
            {
                center
            } else {
                pkg.site_index()
                    .map(|(_, _, p)| p)
                    .min_by_key(|p| p.ecef().distance(origin).to_bits())
                    .context("empty region")?
            };
            let altitude = terrain.sample_msl(target).max(0.) + terrain.geoid_m() + 100.;
            let arrival =
                GeoPos::new(target.lat(), target.lon(), altitude).context("region height")?;
            eprintln!(
                "planet key {} {} ({})",
                6 + stops.len(),
                pkg.attribution,
                pkg.license
            );
            stops.push(Stop {
                file: file.clone(),
                revision: pkg.revision,
                owners,
                origin,
                arrival,
            });
        }
        crate::startup::phase("planet: regional manifest index", start);
        Ok(Self { root, stops })
    }

    pub(super) fn arrivals(&self) -> Vec<(GeoPos, Revision)> {
        self.stops.iter().map(|s| (s.arrival, s.revision)).collect()
    }

    fn nearest(&self, cell: CellId, stream: &Stream, preferred: Option<Revision>) -> Option<&Stop> {
        if cell.level() != DETAIL_LEVEL {
            return None;
        }
        // The focused leaf is the scheduling unit. Its centre makes ownership
        // independent of the edge used to enter it. ECEF wraps at the date line.
        let eye = cell.point([0.5; 2]).ecef();
        self.stops
            .iter()
            .filter(|s| s.owners.iter().any(|id| stream.patches().contains_key(id)))
            // An explicit key owns overlapping leaves until its last site leaves
            // the cut. Crossing out of coverage restores geographic selection.
            .min_by_key(|s| {
                (
                    Some(s.revision) != preferred,
                    s.origin.distance(eye).to_bits(),
                    s.revision,
                )
            })
    }
}

impl Cook {
    pub(super) fn retire(&mut self) {
        self.models.clear();
        if self.route.is_some() {
            self.package = None;
            self.osm = None;
        }
    }

    /// Reopen the pinned manifest on entry, then verify its sibling extract.
    /// A source changed while away must never inherit stale meshes or collision.
    pub(super) fn select_region(
        &mut self,
        cell: CellId,
        preferred: Option<Revision>,
    ) -> Result<bool> {
        let Some(route) = &self.route else {
            return Ok(false);
        };
        let next = route.nearest(cell, &self.stream, preferred);
        if next.map(|s| s.revision) == self.package.as_ref().map(|p| p.revision) {
            return Ok(false);
        }
        self.models.clear();
        self.package = None;
        self.osm = None;
        self.plants = None;
        if let Some(stop) = next {
            let pkg = Package::open(&route.root, &stop.file)?;
            ensure!(
                pkg.revision == stop.revision,
                "regional manifest changed after indexing"
            );
            let survey = pkg.osm.as_ref().context("missing OSM source")?;
            self.osm = Some(
                osm::Catalog::open_for_surveys_with_turf(
                    &stop.file, survey, self.furniture, self.cover, self.parking,
                    self.turf && survey.footways,
                ).with_context(|| format!("loading region {}", stop.file.display()))?,
            );
            self.plants = super::read_plants(self.trees, &stop.file, survey);
            self.package = Some(pkg);
        }
        Ok(true)
    }
}
