//! Map-scoped declarations. These answer "may this person use this target?"
//! The scene must independently prove geometry, support, ownership at the
//! contact, reach and available hands before any physical action can start.
//! No key here is a transient render index, a slot number or a mesh name.
use anyhow::{Result, ensure, Context};
use serde::{Serialize, Deserialize};
use std::collections::{BTreeMap, BTreeSet};

/// The street cook uses a namespaced SF record ID. Its corresponding place
/// record often uses the bare ID. Strip at most one prefix, never a suffix or
/// a partial name, and leave all other spelling and order intact.
pub fn same_building(left:&str,right:&str)->bool {
    let canonical=|id:&str|key(id) && !id.starts_with("sf-building-");
    let l=left.strip_prefix("sf-building-").unwrap_or(left);
    let r=right.strip_prefix("sf-building-").unwrap_or(right);
    canonical(l) && canonical(r) && l==r
}

/// A fitted café authorizes only its unique café tenant. The other
/// businesses and homes in the parcel retain independent destinations.
pub fn cafe_tenant(places:&eo_data::places::PlaceIndex,building:&str)->Option<u32>{
    use eo_data::places::PlaceKind;
    let bare=building.strip_prefix("sf-building-").unwrap_or(building);
    if !same_building(bare,building){return None;}
    let qualified=format!("sf-building-{bare}");
    let mut found=None;
    for &id in places.by_building(bare).iter().chain(places.by_building(&qualified)){
        let p=places.get(id)?;
        if p.id!=id || !same_building(&p.building_id,building){return None;}
        if p.kind==PlaceKind::Cafe {
            if found.is_some_and(|other|id!=other){return None;}
            found=Some(id);
        }
    }
    found
}

pub const SCHEMA: u32 = 1;
pub const MAX_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;
const MAX_NODES: usize = 100_000;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    pub map: String,
    pub world: u32,
    pub seed: u32,
}
impl Scope {
    pub fn check(&self) -> Result<()> {
        let name = &self.map;
        ensure!((1..=64).contains(&name.len()) && self.world <= 999_999
            && !name.starts_with('-') && !name.ends_with('-') && !name.contains("--")
            && name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-'),
            "invalid property map or save slot");
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actor {
    pub resident: u32,
    pub household: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Principal { Resident(u32), Household(u32) }
impl Principal {
    pub fn matches(self, actor: Actor) -> bool {
        match self {
            Self::Resident(id) => actor.resident == id,
            Self::Household(id) => actor.household == id,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Address {
    pub building: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<i16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
}
fn key(s:&str) -> bool {
    (1..=256).contains(&s.len()) && s.trim() == s && s != "." && s != ".."
        && !s.chars().any(char::is_control)
}
impl Address {
    pub fn building(id: impl Into<String>) -> Self {
        Self { building:id.into(), ..Self::default() }
    }
    pub fn check(&self) -> Result<()> {
        ensure!(key(&self.building) && [&self.room,&self.object,&self.part].into_iter()
            .flatten().all(|s|key(s))
            && (self.room.is_none() || self.level.is_some())
            && (self.object.is_none() || self.room.is_some())
            && (self.part.is_none() || self.object.is_some()), "incomplete property path {self:?}");
        Ok(())
    }
    pub fn parent(&self) -> Option<Self> {
        let mut up = self.clone();
        if up.part.take().is_none() && up.object.take().is_none()
            && up.room.take().is_none() && up.level.take().is_none() { return None; }
        Some(up)
    }
    pub fn space(&self) -> bool { self.object.is_none() }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Action { Enter, Sit, Sleep, Work, Eat, Open, Use, Grab, Place, Pay }
pub const ACTIONS: [Action;10] = [Action::Enter,Action::Sit,Action::Sleep,Action::Work,
    Action::Eat,Action::Open,Action::Use,Action::Grab,Action::Place,Action::Pay];
impl Action {
    fn fits(self, at:&Address)->bool {
        if at.space() { return self == Self::Enter; }
        if self == Self::Enter { return false; }
        at.part.is_none() || matches!(self, Self::Open | Self::Use)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub at: Address,
    pub name: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    #[serde(default)]
    pub possible: Vec<Action>,
}
impl Node {
    pub fn witness(&self) -> Witness {
        Witness {kind:self.kind.clone(), asset:self.asset.clone(), plan:self.plan.clone()}
    }
}

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Access { #[default] Inherit, Public, Private, Locked }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pickup {
    pub mass_kg: f32,
    pub hands: u8,
    pub grip_m:[f32;3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tag {
    pub at: Address,
    pub expect: Witness,
    /// Author's semantic label. Never used as evidence of mechanism or rigging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<Principal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residents: Vec<Principal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workers: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow: Vec<Principal>,
    #[serde(default)]
    pub access: Access,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actions: Option<Vec<Action>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup: Option<Pickup>,
}

impl Tag {
    pub fn new(node:&Node) -> Self {
        Self {at:node.at.clone(), expect:node.witness(), category:None, owner:None,
            residents:Vec::new(), workers:Vec::new(), allow:Vec::new(),
            access:Access::Inherit, actions:None, pickup:None}
    }
    pub fn admits(&self, actor:Actor)->bool {
        match self.access {
            Access::Locked=>false,
            Access::Private=>self.owner.is_some_and(|p|p.matches(actor))
                || self.residents.iter().chain(&self.allow).any(|p|p.matches(actor))
                || self.workers.contains(&actor.resident),
            Access::Inherit|Access::Public=>true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub version: u32,
    pub scope: Scope,
    pub tags: Vec<Tag>,
}
impl Document {
    pub fn parse(bytes:&[u8])->Result<Self> {
        ensure!(bytes.len() <= MAX_DOCUMENT_BYTES, "property document exceeds 4 MiB");
        let doc:Self = serde_json::from_slice(bytes).context("invalid property JSON")?;
        ensure!(doc.version == SCHEMA && doc.tags.len() <= MAX_NODES, "unsupported property document");
        doc.scope.check()?;
        Ok(doc)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Allowed, UnknownActor, UnknownTarget, Locked, Private, EntryDisabled, Unsupported, PersonalItem, NoPickup,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Decision { pub allowed:bool, pub reason:Reason }

#[derive(Clone, Debug)]
pub struct Registry {
    scope:Scope,
    actors:BTreeMap<u32,Actor>,
    nodes:Vec<Node>,
    indices:BTreeMap<Address,usize>,
    parents:Vec<Option<usize>>,
    rules:Vec<Option<Tag>>,
    controlled:Vec<bool>,
}

fn unique<T: Ord>(values:&[T]) -> bool {
    values.iter().collect::<BTreeSet<_>>().len() == values.len()
}
fn actions_valid(at:&Address, values:&[Action])->bool {
    unique(values) && values.iter().all(|a|a.fits(at))
}

impl Registry {
    /// Compile the whole declaration before publication. A stale room or
    /// replaced object rejects the revision as a unit. Parents need no tag.
    pub fn compile(doc:Document, scope:&Scope, nodes:Vec<Node>, roster:&[Actor])->Result<Self> {
        scope.check()?;
        ensure!(doc.version == SCHEMA && &doc.scope == scope, "wrong property schema, map, world or seed");
        ensure!(nodes.len() <= MAX_NODES && doc.tags.len() <= nodes.len(), "invalid property node or tag count");
        let mut actors=BTreeMap::new();
        let mut groups=BTreeSet::new();
        for &who in roster {
            ensure!(who.resident < crate::behavior::PLAYER_ACTOR_ID && who.household != crate::output::ID_NONE
                && actors.insert(who.resident,who).is_none(),"duplicate or reserved resident identity");
            groups.insert(who.household);
        }
        let known=|p:&Principal|match p {
            Principal::Resident(id)=>actors.contains_key(id),
            Principal::Household(id)=>groups.contains(id),
        };
        let mut indices=BTreeMap::new();
        let mut spellings=BTreeMap::new();
        for (i,n) in nodes.iter().enumerate() {
            n.at.check()?;
            let bare=n.at.building.strip_prefix("sf-building-").unwrap_or(&n.at.building);
            ensure!(key(bare) && !bare.starts_with("sf-building-")
                && spellings.insert(bare, &n.at.building).is_none_or(|s|s == &n.at.building),
                "ambiguous building identifier {bare}");
            ensure!(key(&n.kind) && key(&n.name) && n.asset.as_deref().is_none_or(key)
                && n.plan.as_deref().is_none_or(key), "invalid property description {:?}",n.at);
            ensure!(indices.insert(n.at.clone(),i).is_none(),"duplicate target {:?}",n.at);
            ensure!(actions_valid(&n.at,&n.possible),"action on incompatible target {:?}",n.at);
        }
        let mut parents=Vec::with_capacity(nodes.len());
        for n in &nodes {
            let parent=if let Some(up)=n.at.parent(){
                let &j=indices.get(&up).with_context(||format!("missing ancestor {up:?}"))?;
                ensure!(nodes[j].plan == n.plan, "different plans in one path {:?}",n.at);
                Some(j)
            }else{None};
            parents.push(parent);
        }
        let mut rules=vec![None;nodes.len()];
        for t in doc.tags {
            let &i=indices.get(&t.at).with_context(||format!("absent property target {:?}",t.at))?;
            let n=&nodes[i];
            ensure!(t.category.as_deref().is_none_or(|s|key(s) && s.len()<=80),
                "invalid property category at {:?}",t.at);
            ensure!(rules[i].is_none(),"duplicate property rule {:?}",t.at);
            ensure!(n.witness()==t.expect,"replaced asset, role or plan at {:?}", t.at);
            ensure!(t.at.space() || (t.residents.is_empty() && t.workers.is_empty()),"an object cannot be a home or employer");
            ensure!(t.residents.is_empty() || n.kind != "retail", "a verified retail room cannot be assigned as a residence");
            ensure!(unique(&t.workers)&&unique(&t.residents)&&unique(&t.allow),
                "duplicate party at {:?}",t.at);
            ensure!(t.workers.iter().all(|id|actors.contains_key(id))
                && t.owner.iter().chain(&t.residents).chain(&t.allow).all(known),
                "absent resident or household at {:?}",t.at);
            let allowed=t.actions.as_deref().unwrap_or(&n.possible);
            ensure!(actions_valid(&t.at,allowed),"unsupported action for {:?}",t.at);
            ensure!(allowed.contains(&Action::Grab)==t.pickup.is_some(),
                "grab needs exactly one physical pickup declaration at {:?}",t.at);
            if let Some(p)=t.pickup {
                ensure!(t.at.object.is_some() && t.at.part.is_none()
                    && (0.001..=200.).contains(&p.mass_kg)
                    && (1..=2).contains(&p.hands) && p.grip_m.iter().all(|x|x.abs()<=10.),
                    "invalid pickup mass, hand count or grip at {:?}",t.at);
            }
            rules[i]=Some(t);
        }
        let controlled=(0..nodes.len()).map(|i| {
            std::iter::successors(Some(i),|&j|parents[j]).any(|j|rules[j].is_some())
        }).collect();
        Ok(Self {scope:doc.scope, actors, nodes, indices, parents, rules, controlled})
    }

    pub fn scope(&self)->&Scope { &self.scope }
    pub fn actors(&self)->impl Iterator<Item=Actor> + '_ { self.actors.values().copied() }
    pub fn known(&self,id:u32)->Option<Actor>{self.actors.get(&id).copied()}
    pub fn nodes(&self)->impl Iterator<Item=&Node> { self.nodes.iter() }
    pub fn node(&self,at:&Address)->Option<&Node>{ self.indices.get(at).map(|&i| &self.nodes[i]) }
    pub fn tag(&self,at:&Address)->Option<&Tag>{self.rules[*self.indices.get(at)?].as_ref()}
    pub fn controls(&self,at:&Address)->bool{ self.indices.get(at).is_some_and(|&i|self.controlled[i]) }
    pub fn tags(&self)->impl Iterator<Item=&Tag>{self.rules.iter().flatten()}

    fn reason(&self, actor:Actor, at:&Address, action:Action)->Reason {
        if self.known(actor.resident)!=Some(actor){return Reason::UnknownActor}
        let Some(&i)=self.indices.get(at) else {return Reason::UnknownTarget};
        for j in std::iter::successors(Some(i),|&j|self.parents[j]){
            if j != i && self.nodes[j].at.space() && !self.nodes[j].possible.contains(&Action::Enter) {
                return Reason::EntryDisabled;
            }
            let Some(t)=&self.rules[j] else {continue};
            if t.access==Access::Locked {return Reason::Locked}
            if !t.admits(actor) {return Reason::Private}
            if j!=i && t.at.space() && t.actions.as_ref().is_some_and(|v|!v.contains(&Action::Enter)){
                return Reason::EntryDisabled;
            }
        }
        let rule=self.rules[i].as_ref();
        let actions=rule.and_then(|t|t.actions.as_deref()).unwrap_or(&self.nodes[i].possible);
        // An author can request a capability while preparing a map. The
        // loaded mechanism must independently attest to it. Keep unsupported
        // proposals visible without letting them widen the actor's authority.
        if !actions.contains(&action) || !self.nodes[i].possible.contains(&action) {
            return Reason::Unsupported;
        }
        if action==Action::Grab {
            let Some(t)=rule.filter(|t|t.pickup.is_some()) else {return Reason::NoPickup};
            if t.owner.is_some_and(|p|!p.matches(actor)) && !t.allow.iter().any(|p|p.matches(actor)){
                return Reason::PersonalItem;
            }
        }
        Reason::Allowed
    }
    pub fn decide(&self,actor:Actor,at:&Address,action:Action)->Decision {
        let reason=self.reason(actor,at,action);
        Decision {allowed:reason==Reason::Allowed,reason}
    }
    pub fn allows(&self,actor:Actor,at:&Address,action:Action)->bool{
        self.reason(actor,at,action)==Reason::Allowed
    }
}
