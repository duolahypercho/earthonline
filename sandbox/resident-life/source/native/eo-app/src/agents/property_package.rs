//! Read the same installed property definitions for the simulation builder
//! and the offline authoring tool. Never interpret a floor plan as evidence
//! that a specific live shell is open or that an object has a physical rig.
use super::{property_inventory as items, property_sites as sites, property_market as market};
use anyhow::{Context, Result, ensure};
use eo_kit::house_plans::HousePlan;
use eo_sim::property::{Actor,Document,Node,Registry,Scope};
use serde_json::{Value,json};
use std::{collections::{BTreeSet, BTreeMap},path::Path};

/// Published rules pin an exact population. Standalone rule values can be
/// edited, but they cannot be applied to a different resident/household set.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bound {
    version: u32,
    scope: Scope,
    actors: Vec<Actor>,
    tags: Vec<eo_sim::property::Tag>,
}
impl Bound {
    pub(super) fn new(doc:Document, actors:&[Actor]) -> Self {
        Self {version:doc.version, scope:doc.scope, actors:actors.to_vec(), tags:doc.tags}
    }
    pub(super) fn read(input:&[u8], expected:&[Actor]) -> Result<Document> {
        ensure!(input.len()<=eo_sim::property::MAX_DOCUMENT_BYTES,"oversized property document");
        let d:Self=serde_json::from_slice(input).context("invalid property document or missing population")?;
        let known:BTreeSet<_>=expected.iter().copied().collect();
        ensure!(!known.is_empty() && known.len()==expected.len()
            && d.actors.len()==known.len() && d.actors.iter().copied().collect::<BTreeSet<_>>()==known,
            "property roster has changed, inspect person and household assignments first");
        Ok(Document { version:d.version,scope:d.scope,tags:d.tags })
    }
}
const VARIABLE: &str="EO_NPC_PROPERTY_TAGS";
pub(super) fn requested()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ENABLED.get_or_init(||std::env::var_os(VARIABLE).is_some())
}

fn plans(repo:&Path, scope:&Scope)->Result<BTreeMap<String,HousePlan>> {
    scope.check()?;
    // An alternate map may not inherit SF's numbered buildings. The
    // legacy interiors package is explicitly part of the SF map only.
    let data=repo.join("public/data");
    let mut paths=vec![data.join(&scope.map).join("house-plans.json")];
    if scope.map=="sf" {paths.push(data.join("interiors/house-plans.json"));}
    let mut catalog=BTreeMap::new();
    for path in paths {
        if !path.try_exists()? {continue;}
        let bytes=std::fs::read(&path)?;
        let plans:Vec<HousePlan>=serde_json::from_slice(&bytes)
            .with_context(||format!("property plans {}",path.display()))?;
        for plan in plans {
            let Some(needs)=&plan.needs else {continue};
            if needs.records.is_empty(){continue}
            plan.check().map_err(anyhow::Error::msg)?;
            for key in &needs.records {
                ensure!(catalog.insert(key.clone(),plan.clone()).is_none(),
                    "two plans claim property {key}");
            }
        }
    }
    Ok(catalog)
}

fn proposed(building:&str, plan:&HousePlan, scope:&Scope)->Result<Vec<Node>> {
    let mut nodes=items::plan_nodes(building,plan)?;
    if scope.map=="sf" && plan.id=="cafe-01" {
        items::mark_sit(building,plan,&mut nodes)?;
    }
    Ok(nodes)
}

/// Only read the expensive site geometry when a tag references it. Every
/// other target must have a real anchor in the active district catalog.
pub(super) fn load_nodes(repo:&Path, scope:&Scope, doc:&Document,
    catalog:&eo_data::places::PlaceIndex)->Result<Vec<Node>> {
    ensure!(scope==&doc.scope, "property tags belong to a different map, slot or population");
    let plans=plans(repo,scope)?;
    let mut nodes=Vec::new();
    for key in doc.tags.iter().map(|t|t.at.building.as_str()).collect::<BTreeSet<_>>() {
        if key==sites::BUILDING && scope.map=="sf" {
            nodes.extend(sites::beaver_nodes(repo)?);
        } else if key==market::BUILDING && scope.map=="sf" {
            nodes.extend(market::market_nodes(repo)?);
        } else if let Some(plan)=plans.get(key) {
            nodes.extend(proposed(key,plan,scope)?);
        } else {
            // Building-only declarations are valid without a furnished
            // plan. They have no door, room, or action evidence.
            nodes.push(building_node(catalog,key)?);
        }
    }
    Ok(nodes)
}

pub(super) fn building_node(catalog:&eo_data::places::PlaceIndex, id:&str)->Result<Node> {
    let mut occupants=catalog.by_building(id).iter().filter_map(|&i|catalog.get(i));
    let first=occupants.next().context("building absent from map catalog")?;
    ensure!(first.building_id==id,"noncanonical address");
    let name=if !first.name.trim().is_empty() && occupants.next().is_none() {
        first.name.clone()
    } else {format!("Building {id}")};
    Ok(Node {at:eo_sim::property::Address::building(id),name,kind:"building".into(),
        plan:None,asset:None,possible:Vec::new()})
}

pub(super) fn inventory(repo:&Path, scope:&Scope)->Result<Vec<Value>> {
    let mut buildings=Vec::new();
    if scope.map=="sf" {
        buildings.push(sites::beaver(repo)?);
        buildings.push(market::market(repo)?);
    }
    for (key,plan) in plans(repo,scope)? {
        let nodes=proposed(&key,&plan,scope)?;
        let name=if plan.id=="cafe-01" {format!("Café · {}",key.trim_start_matches("sf-building-"))}
            else {format!("{} · {key}", plan.id)};
        buildings.push(json!({"id":key,"name":name,"source":format!("{} · {}",scope.map,plan.id),
            "nodes":nodes,"geometry":items::plan_geometry(&key,&plan),
            "note":"The authored plan names this building. Placement and use still require the loaded shell, a clear route and a measured contact."}));
    }
    Ok(buildings)
}

/// Activation runs only on the local simulation builder before warm-up.
/// A missing or stale declaration fails the entire opt-in activation.
pub(super) fn install(life:&mut eo_sim::life::LifeSim,repo:&Path,scope:&Scope)->Result<()> {
    let Some(path)=std::env::var_os(VARIABLE).map(std::path::PathBuf::from) else {return Ok(())};
    ensure!(path.is_absolute(),"expected absolute property tag file");
    let meta=std::fs::symlink_metadata(&path)?;
    ensure!(meta.is_file() && meta.len()<=eo_sim::property::MAX_DOCUMENT_BYTES as u64,
        "expected regular property tag file under 4 MiB");
    let actors=life.citizens.iter().filter(|c| c.profile.household_id!=eo_sim::output::ID_NONE)
        .map(|c|Actor{resident:c.id, household:c.profile.household_id}).collect::<Vec<_>>();
    let doc=Bound::read(&std::fs::read(path)?, &actors)?;
    let nodes=load_nodes(repo,scope,&doc,&life.places)?;
    let registry=Registry::compile(doc,scope,nodes,&actors)?;
    life.install_properties(registry,scope)
}
