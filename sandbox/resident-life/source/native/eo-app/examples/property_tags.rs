//! Local, headless inventory and policy verifier. The example links the
//! simulation and installed-asset readers, with no window or simulation loop.
//! property_tags inventory roster.json    > inventory.json
//! property_tags validate inventory.json  < tags.json
//! property_tags trace inventory.json     < tags.json
#[path="../src/agents/property_inventory.rs"] mod property_inventory;
#[path="../src/agents/property_sites.rs"] mod property_sites;
#[path="../src/agents/property_market.rs"] mod property_market;
#[path="../src/agents/property_package.rs"] mod property_package;

use anyhow::{Context,Result,bail,ensure};
use serde::Deserialize;
use serde_json::{Value,json};
use eo_sim::property::{Document,Registry,Scope,Node,Actor,ACTIONS,SCHEMA,MAX_DOCUMENT_BYTES};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Population {
    scope: Scope,
    actors:Vec<Actor>,
    #[serde(default)]
    buildings:Vec<String>,
}
#[derive(Deserialize)]
struct Inventory {
    scope:Scope,
    actors:Vec<Actor>,
    buildings:Vec<Site>,
}
#[derive(Deserialize)]
struct Site { id:String, nodes:Vec<Node> }
fn read<T:serde::de::DeserializeOwned>(path:&Path)->Result<T>{
    ensure!(path.metadata()?.len()<64*1024*1024, "invalid input size");
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}
fn write(y:&impl serde::Serialize)->Result<()> {
    let mut out=BufWriter::new(std::io::stdout().lock());
    serde_json::to_writer(&mut out,y)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn inventory(input:&Path)->Result<Value>{
    let population:Population=read(input)?;
    let paths=eo_data::DataPaths::discover()?;
    let scope=population.scope;
    let document=Document{version:SCHEMA,scope:scope.clone(),tags:Vec::new()};
    let mut buildings=property_package::inventory(&paths.repo_root,&scope)?;
    if !population.buildings.is_empty() {
        ensure!(scope.map=="sf","address-only search currently requires the loaded SF place index");
        let city=eo_data::City::load_at(&paths,1.)?;
        let catalog=eo_data::places::PlaceIndex::load(&paths,&city)?;
        for id in population.buildings {
            if buildings.iter().any(|b|b["id"]==id){continue}
            let node=property_package::building_node(&catalog,&id)?;
            buildings.push(json!({"id":id,"name":node.name,"source":"City place index","nodes":[node],
                "geometry":{"levels":[],"placements":[]},
                "note":"Map address only. A floor, room, door or item needs separate source data."}));
        }
    }
    let result=json!({"scope":scope,"actors":population.actors,"buildings":buildings,"document":property_package::Bound::new(document.clone(),&population.actors)});
    compile(serde_json::from_value(result.clone())?,document)?;
    Ok(result)
}

fn compile(inventory:Inventory,doc:Document)->Result<Registry> {
    let mut nodes=Vec::new();
    for b in inventory.buildings {
        ensure!(b.nodes.iter().all(|n|n.at.building==b.id),"node attached to a different site");
        nodes.extend(b.nodes);
    }
    Registry::compile(doc,&inventory.scope,nodes,&inventory.actors)
}

fn main()->Result<()>{
    let mut args=std::env::args_os().skip(1);
    let operation=args.next().context("expected inventory, validate, or trace")?;
    let source=args.next().context("expected a roster or inventory file")?;
    ensure!(args.next().is_none(),"unexpected argument");
    let path=Path::new(&source);
    if operation=="inventory" {return write(&inventory(path)?);}
    if operation!="validate" && operation!="trace"{bail!("unknown property operation")}
    let inventory:Inventory=read(path)?;
    let mut input=Vec::new();
    std::io::stdin().lock().take((MAX_DOCUMENT_BYTES+1) as u64).read_to_end(&mut input)?;
    let doc=property_package::Bound::read(&input,&inventory.actors)?;
    let bound=property_package::Bound::new(doc.clone(),&inventory.actors);
    let reg=compile(inventory,doc.clone())?;
    if operation=="validate" {return write(&bound)}
    let mut decisions=Vec::new();
    for n in reg.nodes().filter(|n|reg.controls(&n.at)) {
        for actor in reg.actors() {
            for action in ACTIONS {
                if n.possible.contains(&action)
                    || reg.tag(&n.at).and_then(|t|t.actions.as_ref()).is_some_and(|a|a.contains(&action)) {
                    ensure!(decisions.len()<100_000,"too many policy decisions");
                    decisions.push(json!({"at":n.at,"actor":actor,"action":action,
                        "decision":reg.decide(actor,&n.at,action)}));
                }
            }
        }
    }
    write(&json!({"scope":reg.scope(),"decisions":decisions,"tags":doc.tags.len(),
        "evidence":"Native policy only. The loaded scene must still verify reach, pose, mass and collision."}))
}
