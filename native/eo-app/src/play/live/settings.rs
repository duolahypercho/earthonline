//! Live settings with scope (eo-data `scoped`) in the live editor. A field `at.<scope>` holds the
//! values set there: one thing, an asset or a material, a place, or the world. Whoever draws a
//! thing reads its settings through the same store; nothing here knows what they are for.
use super::*;
use crate::park_aaa_assets::motion;
use crate::window_screen;
use eo_render::veg_family::catalog::plant_settings::PLACED_MOVES;
use crate::scoped_settings::{self, CITY, in_city, is_climate, store};
use eo_assets::material_live::{self, LiveRecords, Store};
use eo_assets::material_record::{Apply, Param, Reach, Value as Held};
use eo_data::scoped::{self, Edits, Here, Layer, Scope};
use std::path::{Path, PathBuf};

pub(super) const KEY: &str = "at.";
/// The field that writes the edits to a layer file. It changes no scene value.
pub(super) const SAVE: &str = "settings.save";
/// `earth_assets` with this prefix lists the settings, or gives one's value at a scope.
pub(super) const READ: &str = "setting.";
const PAGE: usize = 64;

/// The scene's fields for the edits the run started with.
pub(super) fn fields() -> Patch {
    let s = material_live::store();
    s.layer().at.iter().map(|(scope, e)| (format!("{KEY}{scope}"), json!(e))).collect()
}

/// Every scoped edit of `values` with `patch` over it.
pub(super) fn layer(values: &Patch, patch: &Patch) -> Result<Layer> {
    let mut at = std::collections::BTreeMap::new();
    for (key, v) in values.iter().filter(|(k, _)| !patch.contains_key(*k)).chain(patch) {
        let Some(scope) = key.strip_prefix(KEY).filter(|_| !v.is_null()) else { continue };
        let edits: Edits = serde_json::from_value(v.clone()).with_context(|| format!("{key}: give an object of settings, each a number, numbers, \"#RRGGBB\", a name, true or false"))?;
        at.insert(scope.to_owned(), edits);
    }
    Ok(Layer { at, ..Layer::default() })
}

fn has(patch: &Patch) -> bool {
    patch.keys().any(|k| k.starts_with(KEY))
}

/// An asset the catalogue has the like of (`vehicle/...`) must be in it. Other kinds, such as a
/// plant's species, are their owner's.
fn known(catalog: &editor::Catalog, scope: &str) -> Result<()> {
    if let Some((kind, id)) = Scope::parse(scope)?.of
        && id.starts_with(motion::PREFIX)
    {
        let used = catalog.imported.iter().any(|p| match kind {
            Reach::Asset => p.asset == id,
            Reach::Object => p.object == id,
            _ => false,
        });
        ensure!(used, "{scope}: unavailable placement, list plant/imported/ in earth_assets");
        return Ok(());
    }
    if let Some((Reach::Asset, id)) = Scope::parse(scope)?.of
        && let Some((kind, _)) = id.split_once('/')
        && catalog.models.keys().any(|k| k.strip_prefix(kind).is_some_and(|k| k.starts_with('/')))
    {
        ensure!(catalog.models.contains_key(id), "{scope}: no such asset, check earth_assets with prefix {kind}/");
    }
    if let Some((Reach::Asset, id)) = Scope::parse(scope)?.of
        && id.starts_with("plant/")
        && !catalog.plants.is_empty()
    {
        ensure!(catalog.plants.contains_key(id), "{scope}: no such asset, check earth_assets with prefix plant/");
    }
    Ok(())
}

/// Whether the store would take the scoped edits of `patch` over `values`, all at once.
pub(super) fn check(values: &Patch, patch: &Patch, catalog: &editor::Catalog) -> Result<()> {
    if !has(patch) {
        return Ok(());
    }
    let next = layer(values, patch)?;
    for (scope, edits) in next.at.iter().filter(|(scope, _)| patch.contains_key(&format!("{KEY}{scope}"))) {
        if let Some((Reach::Material, id)) = Scope::parse(scope)?.of
            && edits.values.keys().any(|k| k.starts_with(live_surfaces::RECORD))
        {
            live_surfaces::check(id)?;
        }
    }
    let s = store()?;
    for (scope, edits) in next.at.iter().filter(|(scope, _)| patch.contains_key(&format!("{KEY}{scope}"))) {
        known(catalog, scope)?;
        let target = Scope::parse(scope)?;
        if edits.values.contains_key(window_screen::SETTING)
            || target.of.is_some_and(|(_, id)| id.starts_with(window_screen::PREFIX))
        {
            let p = screen_at(scope, catalog)?;
            ensure!(edits.values.keys().all(|k| k == window_screen::SETTING),
                    "{scope}: only the screen attachment can be set on this pane");
            if edits.values.get(window_screen::SETTING) == Some(&Held::Flag(true))
                && let Some(reason) = p.unavailable
            {
                bail!("{scope}: {reason}");
            }
        }
        if target.of.is_some_and(|(_, id)| id.starts_with(motion::PREFIX)) {
            ensure!(edits.values.keys().all(|k| k == PLACED_MOVES),
                "{scope}: imported plants support only {PLACED_MOVES}");
            ensure!(!matches!(target.place, Some((Reach::Building, _))),
                "{scope}: no building record on an imported plant");
        }
        if let Some((Reach::Climate, class)) = Scope::parse(scope)?.place {
            ensure!(is_climate(class), "{scope}: no such climate: give a Koeppen-Geiger class, such as climate/Csb");
        }
        for name in edits.values.keys() {
            crate::house_settings::check(scope, name)?;
            crate::agents::one_car::check(scope, name)?;
            crate::scoped_settings::check_optics(scope, name)?;
            if let Some((r, p)) = s.setting(name) {
                ensure!(p.apply == Apply::Restart || s.is_drawn(&r.id), "{name} at {scope}: nothing in this run reads {}", r.id);
            }
        }
    }
    eo_render::surface_optics::check_capacity(&next)?;
    s.check_layer(next)
}

pub(super) fn send(patch: &Patch) {
    if !has(patch) {
        return;
    }
    let set = || -> Result<bool> {
        let mut s = store()?;
        let next = layer(&s.layer().at.iter().map(|(scope, e)| (format!("{KEY}{scope}"), json!(e))).collect(), patch)?;
        eo_render::surface_optics::check_capacity(&next)?;
        let changed = s.set_layer(next)?;
        if changed { eo_render::surface_optics::stage(&s); }
        Ok(changed)
    };
    if let Err(e) = set() {
        eprintln!("live settings: {e:#}");
    }
}

/// The restart settings whose value now is not the one this run started with.
fn waiting(s: &Store) -> Vec<String> {
    let none = Layer::default();
    let start = scoped_settings::start().unwrap_or(&none);
    let mut out = vec![];
    let scopes: std::collections::BTreeSet<_> = s.layer().at.keys().chain(start.at.keys()).collect();
    for scope in scopes {
        let of = |l: &Layer| l.at.get(scope).map(|e| e.values.clone()).unwrap_or_default();
        let (now, then) = (of(s.layer()), of(start));
        let names: std::collections::BTreeSet<_> = now.keys().chain(then.keys()).cloned().collect();
        out.extend(names.into_iter().filter(|n| now.get(n) != then.get(n) && s.setting(n).is_some_and(|(_, p)| p.apply == Apply::Restart)).map(|n| format!("{n} at {scope}")));
    }
    out
}

fn describe(s: &LiveRecords, name: &str, record: &str, p: &Param) -> Value {
    let mut v = json!({"name": name, "kind": p.kind(), "default": p.value, "scopes": p.scopes, "apply": p.apply, "read_in_this_run": s.is_drawn(record)});
    let mut put = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            v[key] = value;
        }
    };
    put("range", p.bounds.map(|b| json!(b)));
    put("unit", p.unit.as_ref().map(|u| json!(u)));
    put("count", p.count.map(|c| json!(c)));
    put("choices", (!p.choices.is_empty()).then(|| json!(p.choices)));
    put("note", p.note.as_ref().map(|n| json!(n)));
    v
}

/// `setting.<prefix>`: the settings under it, a page of them. `setting.<name>@<scope>`: its value
/// there, and the scope that gave it.
pub(super) fn page(prefix: &str, offset: usize, scene: Option<&Scene>) -> Result<Value> {
    let records = store()?;
    page_under(&records, prefix, offset, scene)
}

pub(super) fn page_under(s: &LiveRecords, prefix: &str, offset: usize, scene: Option<&Scene>) -> Result<Value> {
    let what = prefix.strip_prefix(READ).unwrap_or(prefix);
    if let Some((name, scope)) = what.split_once('@') {
        // Use the same object context as the dock for placed plants. Other
        // providers still support a scope-only lookup with an explicit note.
        let known = scope.strip_prefix("object/").and_then(|id| {
            scene.filter(|view| view.objects.get(&format!("object.{id}"))
                .is_some_and(|o| o.asset.starts_with("plant/") && view.catalog.plants.contains_key(&o.asset))
                || view.catalog.imported.iter().any(|p| p.object == id)
                || view.catalog.window_screens.iter().any(|p| p.object == id))
        });
        return read(s, name, scope, known);
    }
    let all: Vec<Value> = s.settings().filter(|(n, ..)| n.starts_with(what)).map(|(n, r, p)| describe(s, &n, &r.id, p)).collect();
    let start = offset.min(all.len());
    let end = (start + PAGE).min(all.len());
    Ok(json!({"settings": &all[start..end], "total": all.len(), "next": (end < all.len()).then_some(end)}))
}

fn screen_at<'a>(scope: &str, catalog: &'a editor::Catalog) -> Result<&'a window_screen::Pane> {
    let id = scope.strip_prefix("object/").context("Screen installation needs an opening object")?;
    catalog.window_screens.iter().find(|p| p.object == id)
        .context("No matching fixed pane. List screen/perforated-metal/ in earth_assets.")
}

/// The dock and live API share the selected plant's resolved world position.
/// Retain the unknown-target note when there is no registered scene object.
pub(super) fn read(s: &LiveRecords, name: &str, text: &str, scene: Option<&Scene>) -> Result<Value> {
    use eo_render::veg_family::catalog::plant_settings::PLACED_SCALE;

    let scope = Scope::parse(text)?;
    if eo_data::optics::relevant(name) {
        eo_data::optics::check_scope(&scope, name)?;
    }
    let mut here = Here::default();
    for (kind, id) in scope.of.into_iter().chain(scope.place) {
        match kind {
            Reach::Object => here.object = Some(id),
            Reach::Asset => here.asset = Some(id),
            Reach::Material => here.material = Some(id),
            Reach::Building => here.building = Some(id),
            Reach::City => here.city = Some(id),
            Reach::Climate => here.climate = Some(id),
            Reach::Block => here.at = Some(scoped::block_point(id)?),
            Reach::Area => {
                let outline = s.layer().at.get(&format!("area/{id}")).and_then(|e| e.outline.as_ref()).with_context(|| format!("area/{id} is not drawn"))?;
                here.at = Some(scoped::point_in(outline)?);
            }
            Reach::Place | Reach::World => {}
        }
    }
    let car_wear = here.object.is_some_and(|id| id.starts_with("car/")) && name.starts_with("car/wear.");
    let local_asset = here.asset.is_some_and(|id| id.starts_with("plant/") || id.starts_with("vehicle/"));
    if (scope.place.is_none() && (car_wear || local_asset))
        || matches!(scope.place, Some((Reach::Building | Reach::Block, _) | (Reach::City, CITY)))
    {
        let city = in_city(s);
        (here.city, here.climate) = (city.city, city.climate);
    }
    if name == window_screen::SETTING || here.object.is_some_and(|id| id.starts_with(window_screen::PREFIX)) {
        ensure!(name == window_screen::SETTING, "Select the screen installation setting");
        let p = screen_at(text, &scene.context("No matching screen opening")?.catalog)?;
        let got = s.resolve(name, &here, &Held::Flag(false))?;
        return Ok(json!({
            "setting": name, "at": text, "value": got.value, "blended": false,
            "from": got.from.as_deref().unwrap_or("table"), "apply":"restart",
            "installed": p.row.is_some(), "screen_row": p.row, "locked": p.unavailable,
        }));
    }
    if let Some((kind, id)) = scope.of && id.starts_with(motion::PREFIX) {
        ensure!(name == PLACED_MOVES, "{text}: imported plants support only {PLACED_MOVES}");
        let value = if kind == Reach::Object {
            let p = scene.and_then(|scene| scene.catalog.imported.iter().find(|p| p.object == id))
                .context("Imported plant unavailable. Select another record.")?;
            p.moves(s)
        } else {
            motion::opt_in(s, here)
        };
        let (on, from) = value.unwrap_or_else(|| (false, "sheltered".to_owned()));
        return Ok(json!({"setting": name, "at": text, "value": on, "from": from, "blended": false}));
    }
    let mut wind = None;
    if let (Some(scene), Some(id), PLACED_SCALE | PLACED_MOVES) = (scene, here.object, name) {
        let obj = scene.objects.get(&format!("object.{id}"))
            .filter(|o| o.asset.starts_with("plant/") && scene.catalog.plants.contains_key(&o.asset))
            .context("Plant unavailable. Select another record.")?;
        let pos = scene.plant_position(obj).context("Plant holder unavailable.")?;
        here = obj.plant_here(s, Some(id), pos);
        wind = obj.wind;
    }
    let own = if name == PLACED_SCALE && scene.is_some() { Held::Number(1.0) } else { Held::Own };
    let got = s.resolve(name, &here, &own)?;
    let fallback = if got.value == Held::Own || own != Held::Own { "each thing's own" } else { "table" };
    let mut v = json!({
        "setting": name, "at": text, "value": got.value, "blended": got.blended,
        "from": got.from.as_deref().unwrap_or(fallback),
    });
    if name == PLACED_MOVES && let Some(on) = wind {
        v["value"] = json!(on);
        v["from"] = json!("object wind");
        v["locked"] = json!("The object's wind field takes precedence. Clear it before changing this setting.");
    }
    if here.object.is_some() && here.asset.is_none() && !car_wear && got.from.as_deref() != Some(text) {
        v["note"] = json!("Nothing is set on this object itself. Its asset, material and place are not known here, so an edit to one of those may give it another value: read the setting there too.");
    }
    Ok(v)
}

pub(super) fn descriptors() -> Result<Vec<Value>> {
    let s = store()?;
    Ok(list(&s))
}

pub(super) fn list(s: &LiveRecords) -> Vec<Value> {
    s.settings().map(|(n, r, p)| describe(s, &n, &r.id, p)).collect()
}

/// What `earth_features` says: every setting, how to set and read one, and what waits for a restart.
pub(super) fn features() -> Value {
    let s = match store() {
        Ok(s) => s,
        Err(e) => return json!({"unavailable": format!("{e:#}")}),
    };
    let list = list(&s);
    json!({
        "list": list,
        "at.<scope>": "object of settings, e.g. at.building/<id> {\"wall/weather.wear\":0.9}. A null setting, or null for the scope, clears it: the next wider scope's value shows.",
        "scopes": ["object/<id>", "asset/<id>", "material/<id>", "building/<id>", "block/<lat>,<lon>, any point in it", "area/<name>", "city/<id>", "climate/<id>", "world", "asset/<id>@<place> or material/<id>@<place>: its use in that place only"],
        "order": "first match wins: object; asset or material in a place, the smallest place first; asset; material; places, the smallest first; world; the table",
        "assets": "an asset's id is its earth_assets key, e.g. at.asset/vehicle/sedan {\"car/body.color\":\"#205087\",\"car/body.finish\":\"metallic\"}",
        "imported_plants": {
            "list": "earth_assets with prefix plant/imported/ lists installed placement and asset scopes, draw rows and motion status",
            "setting": PLACED_MOVES,
            "requires": "An installed masked plant and enabled prop wind",
            "default": false,
            "scope": "Only explicit object or asset edits override shelter, including asset edits within a place"
        },
        "surface_optics": {
            "enabled": eo_render::surface_optics::enabled(),
            "disable_at_launch": "--no-surface-optics",
            "additional_detail": eo_render::surface_optics::enhanced(),
            "detail_at_launch": "--surface-optics",
            "sides": ["both","front","back","none"],
            "film": "Opacity and frost are independent of sides. Use a tight world box on fixed glazing or surface/optics.uv on a car part.",
            "window_example": {"at.object/window/12345":{"window/glass.sides":"front","window/glass.frost":0.5}},
            "patch_example": {"at.object/car/player/front-left":{"surface/optics.uv":[0.1,0.2,0.3,0.4],"surface/optics.opacity":1}},
            "profiles": eo_data::optics::GLASS,
            "car_parts": eo_data::optics::PARTS,
            "targets": ["at.object/window/<decimal key>", "at.object/car/<player or player.cars id>/<part>", "at.object/surface/x,y,z/hx,hy,hz"],
            "box": "World centre and positive half sizes in metres. A window key or car part wins over a box. Smaller boxes win over larger ones.",
            "example": {"at.object/car/player/left":{"surface/optics.roughness":0.03}},
            "clear": "Set an individual value to null to inherit again."
        },
        "one_car": "at.object/car/player is the player's car, at.object/car/<id> another (earth_status player.cars), e.g. {\"car/wear.dirt\":3,\"car/wear.age\":0}",
        "area": "at.area/<name> {\"outline\":[[lat,lon],...], \"blend_m\":5, settings}: a drawn area. Numbers ease in over blend_m metres inside its edge.",
        "read": "earth_assets with prefix setting.<name>@<scope> gives the value there and the scope it came from; prefix setting. lists the settings",
        "save": {SAVE: {"worktree": "absolute path of a registered checkout", "file": "tmp/<name>.json"}, "how": "the only change in an earth_apply; writes every scoped edit as one file, which --settings-layer <file> starts a game with"},
        "city": format!("city/{CITY}"),
        "climate": "climate/<class>: a Koeppen-Geiger class, read once for a whole city. A class is broad: climate/Csb is San Francisco and Seattle, so an edit there reaches every city of its class. For one city use city/<id>.",
        "scopes_set": s.layer().at.len(),
        "waiting_restart": waiting(&s),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SaveTo {
    worktree: PathBuf,
    file: String,
}

/// Write every scoped edit to the file `request` names (`preview`: only say so). A file that is
/// not a layer is left alone.
pub(super) fn save(host: &Path, managed: &Path, request: &Patch, preview: bool) -> Result<Value> {
    ensure!(request.len() == 1, "{SAVE} is a change of its own");
    let to: SaveTo = serde_json::from_value(request[SAVE].clone()).with_context(|| format!("{SAVE} needs {{\"worktree\": \"/absolute/path\", \"file\": \"tmp/<name>.json\"}}"))?;
    let root = hot::trusted_root(host, &to.worktree)?;
    ensure!(
        managed.canonicalize().ok().is_none_or(|m| !root.starts_with(m)),
        "that is the engine's managed checkout, which the next sync replaces: name your own worktree"
    );
    let name = Path::new(&to.file);
    ensure!(name.extension().is_some_and(|e| e == "json"), "{SAVE}: the file is a .json");
    let folder = name.parent().and_then(Path::to_str).with_context(|| format!("{SAVE}: {}", to.file))?;
    let path = hot::file(&root, folder)?.join(name.file_name().context("a file name")?);
    match std::fs::symlink_metadata(&path) {
        Ok(m) => {
            ensure!(m.is_file(), "{} is not a plain file", path.display());
            Layer::parse(&std::fs::read_to_string(&path)?).with_context(|| format!("{} holds something else, name another file", path.display()))?;
        }
        Err(e) => ensure!(e.kind() == std::io::ErrorKind::NotFound, "{}: {e}", path.display()),
    }
    let s = store()?;
    let scopes: Vec<_> = s.layer().at.keys().collect();
    if preview {
        return Ok(json!({"valid": true, "would_save": scopes, "file": path}));
    }
    let part = path.with_extension("json.part");
    std::fs::write(&part, s.layer().text()?).and_then(|()| std::fs::rename(&part, &path)).with_context(|| path.display().to_string())?;
    eprintln!("live settings: saved {} scopes to {}", scopes.len(), path.display());
    Ok(json!({"saved": scopes, "file": path}))
}
