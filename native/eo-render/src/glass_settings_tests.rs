//! Live glass by building and place: what is written to the facades' table, read back by the
//! shader's own functions on the CPU (wgsl_cpu.rs). No graphics card.
use super::*;
use crate::wgsl_cpu::{Shader, V};
use eo_data::scoped::Layer;

const AT: LatLon = [52.52, 13.40];

/// Building `b<i>` at group `i`, 0.001 degrees of longitude (68 m) apart.
fn street(n: u32) -> Arc<[Owner]> {
    (0..n).map(|i| Owner { group: i, id: format!("b{i}").into(), at: [AT[0], AT[1] + f64::from(i) * 0.001] }).collect()
}

fn settings(at: &str) -> LiveRecords {
    let mut s = LiveRecords::default();
    assert!(ready(&mut s));
    set(&mut s, at);
    s
}

fn set(s: &mut LiveRecords, at: &str) {
    s.set_layer(Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() }).unwrap();
}

/// A table as the renderer makes it: the buildings' own rows, then the tail.
struct Table {
    rows: Vec<[f32; 4]>,
    glass: BuildingGlass,
    writes: usize,
}

impl Table {
    fn new(groups: u32) -> Self {
        let mut rows = vec![[7.5, 300.25, 12.0, 524_800.0]; groups as usize];
        rows.resize((groups + tail_rows(groups)) as usize, [0.0; 4]);
        Self { rows, glass: BuildingGlass::new(groups), writes: 0 }
    }

    /// As many frames as an edit takes.
    fn frames(&mut self, s: &mut LiveRecords, city: fn(&LiveRecords) -> Here<'static>, owners: &Arc<[Owner]>, block: Block) {
        for _ in 0..100_000 {
            let own = self.glass.groups as usize;
            self.glass.update(s, city, &|| owners.clone(), block, |row, rows| {
                assert!(row as usize >= own, "a building's own row is written over");
                self.rows[row as usize..][..rows.len()].copy_from_slice(rows);
                self.writes += 1;
            });
            if self.glass.before.is_empty() && self.glass.next == usize::MAX {
                return;
            }
        }
        panic!("the edit never ends");
    }
}

fn berlin(_: &LiveRecords) -> Here<'static> {
    Here { city: Some("berlin"), ..Here::default() }
}

/// The glass part of rooms.wgsl by itself, over a table and everyone's rows.
fn shader(t: &Table, all: &Rows) -> Shader {
    let text = include_str!("rooms.wgsl");
    let part = |from: &str, to: &str| {
        let a = text.find(from).unwrap_or_else(|| panic!("no {from}"));
        &text[a..a + text[a..].find(to).unwrap_or_else(|| panic!("no {to}"))]
    };
    let src = format!(
        "struct Look {{ lx: array<vec4<f32>, {len}> }};\n@group(0) @binding(0) var<uniform> look: Look;\n@group(0) @binding(1) var<storage, read> fa_ages: array<vec4<f32>>;\nconst TW_ROWS: u32 = 0u;\n{}{}",
        part("const RW_GT_ROW", "// what this fragment's pane mirrors"),
        part("fn rw_glass_set(", "// sf:WINDOW_SUNLIGHT+"),
        len = crate::look::LX_LEN,
    );
    let common = include_str!("look_common.wgsl");
    let optics = common.split_once("const OP_ON: bool = false;").unwrap().1.split_once("// Unlike feature switches").unwrap().0;
    let src = format!("{src}\nconst OP_ON: bool = true;\n{optics}\n{}", part("fn rw_local(", "// Which set of glass"));
    let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
    let mut lx = vec![[0.0; 4]; crate::look::LX_LEN];
    let first = s.named("RW_GT_ROW").u() as usize;
    lx[first..first + ROWS].copy_from_slice(all);
    let rows = |r: &[[f32; 4]]| V::L(r.iter().map(|r| V::vec(r)).collect());
    s.store(&s.global("look"), V::L(vec![rows(&lx)]));
    s.store(&s.global("fa_ages"), rows(&t.rows));
    assert_eq!(s.named("RW_GLASS_SETS").u() as usize, SETS);
    s
}

/// What the shader has for a pane of `kind` on the building at `group`: tv, reflect, dirt, tint.
fn pane(s: &Shader, kind: &str, group: u32) -> [f32; 6] {
    let kind = TYPES.iter().position(|t| *t == kind).unwrap() as u32;
    let g = s.call("rw_glass", vec![V::U(kind), V::U(group)]).unwrap();
    let of = |name: &str| g.list()[s.member("RwGlass", name)].clone();
    let tint = of("tint").floats();
    [of("tv").f(), of("refl").f(), of("dirt").f(), tint[0], tint[1], tint[2]]
}

fn near(a: [f32; 6], b: [f32; 6]) {
    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} is not {b:?}");
}

#[test]
fn the_shader_finds_every_buildings_set_and_no_other() {
    for groups in (1..=41).chain([255, 256, 257, 1000, 4097]) {
        let mut t = Table::new(groups);
        let all = crate::glass_types::of(&settings("{}"));
        for g in 0..groups {
            // (numbers of sets that are not there: only the reading of the number is asked for)
            let row = (groups + number_rows(groups) - 1 - g / 4) as usize;
            t.rows[row][g as usize % 4] = (g % 255 + 1) as f32;
        }
        let s = shader(&t, &all);
        let number = |g: u32| s.call("rw_glass_set", vec![V::U(g)]).unwrap().u();
        for g in 0..groups {
            assert_eq!(number(g), g % 255 + 1, "building {g} of {groups}");
        }
        for g in [groups, groups + 1, groups + 3, groups * 2, 1 << 20, crate::scene::NO_GROUP] {
            assert_eq!(number(g), 0, "{g} is none of {groups} buildings");
        }
    }
    // a table some other pass binds, too short for a tail
    let mut short = Table::new(1);
    short.rows.truncate(3);
    let s = shader(&short, &[[0.5; 4]; ROWS]);
    assert_eq!(s.call("rw_glass_set", vec![V::U(0)]).unwrap().u(), 0);
}

#[test]
fn individual_pane_uses_its_building_then_returns_to_it() {
    let mut s = settings(r#"{"building/b1":{"window/glass.dirt":2},"object/window/4294967295":{"window/glass.reflect":0.8,"window/glass.tv":0.9,"window/glass.tint":[0.5,0.4,0.3]}}"#);
    let mut t = Table::new(2);
    t.frames(&mut s, berlin, &street(2), |_| None);
    let w = shader(&t, &crate::glass_types::of(&s));
    let V::Ptr(slot, _) = w.global("look") else { panic!() };
    let write = |rows: Vec<[f32;4]>| {
        w.store(&V::Ptr(slot,vec![0, crate::look::LX_OPTICS]), V::vec(&rows[0]));
        w.store(&w.global("op_data"), V::L(rows.iter().map(|row|V::vec(row)).collect()));
    };
    let read = |key, cosine| {
        let g = w.call("rw_local", vec![V::U(0), V::U(1), V::F(cosine), V::vec(&[0.;3]), V::U(key)]).unwrap();
        let v = |name| g.list()[w.member("RwGlass",name)].clone();
        [v("tv").f(), v("refl").f(), v("dirt").f(), v("tint").floats()[0], v("inside").f()]
    };
    let old = read(1,1.);
    write(crate::surface_optics::pack(s.layer(), &[]));
    assert_eq!(read(1,1.), old);
    for c in [1.,0.5,0.02] {
        let [tv, refl, dirt, tint, inside] = read(u32::MAX,c);
        assert!((tv-0.2).abs() < 1e-5 && refl >= 0.8 && refl <= 1.);
        assert_eq!((dirt,tint), (2.,0.5));
        assert!((0.0..=1.0).contains(&inside));
    }
    write(vec![[0.;4]]);
    assert_eq!(read(u32::MAX,1.), old);
}

#[test]
fn a_car_patch_stays_in_its_own_uv_rectangle() {
    let s = settings(r#"{"object/car/player/windshield":{"surface/optics.uv":[0.2,0.3,0.4,0.5],"surface/optics.opacity":1}}"#);
    let w = shader(&Table::new(1), &crate::glass_types::of(&s));
    let rows = crate::surface_optics::pack(s.layer(), &[("player".into(),9)]);
    let V::Ptr(slot, _) = w.global("look") else { panic!() };
    w.store(&V::Ptr(slot,vec![0,crate::look::LX_OPTICS]),V::vec(&rows[0]));
    w.store(&w.global("op_data"), V::L(rows.iter().map(|r|V::vec(r)).collect()));
    for (uv, car, part, active) in [([0.3,0.4],10,4,true), ([0.1,0.4],10,4,false), ([0.3,0.6],10,4,false), ([0.3,0.4],9,4,false), ([0.3,0.4],10,5,false)] {
        w.store(&w.global("op_uv"),V::vec(&uv));
        let row = w.call("op_at", vec![V::vec(&[0.,0.,0.]), V::U(0), V::L(vec![V::U(car), V::U(part)]), V::B(true)]).unwrap();
        assert_eq!(row.u() != 0, active);
    }
}

#[test]
fn face_policy_is_independent_on_both_sides_and_beyond_the_old_table() {
    let mut at=serde_json::Map::new();
    for i in 1..=1024u32 {
        let side=["both","front","back","none"][i as usize%4];
        at.insert(format!("object/window/{i}"),serde_json::json!({"window/glass.sides":side}));
        at.insert(format!("object/surface/{i},0,0/0.49,1,1"),serde_json::json!({"surface/optics.sides":side}));
    }
    at.insert("object/surface/0,0,0/2048,2,2".into(),serde_json::json!({"surface/optics.sides":"none"}));
    let s = settings(&serde_json::Value::Object(at).to_string());
    let w = shader(&Table::new(1), &crate::glass_types::of(&s));
    let V::Ptr(slot, _) = w.global("look") else { panic!() };
    let rows=crate::surface_optics::pack(s.layer(), &[]);
    w.store(&V::Ptr(slot,vec![0,crate::look::LX_OPTICS]),V::vec(&rows[0]));
    w.store(&w.global("op_data"), V::L(rows.iter().map(|r|V::vec(r)).collect()));
    for id in [1u32,2,3,4,65,66,67,68,1021,1022,1023,1024] {
        for front in [true,false] {
            let expect = match id % 4 { 0=>true,1=>front,2=>!front,_=>false };
            for (x,key) in [(id as f32,0),(3.,id)] {
                let g=w.call("rw_local",vec![V::U(0),V::U(0),V::F(if front {0.6} else {-0.6}),V::vec(&[x,0.,0.]),V::U(key)]).unwrap();
                let get=|name| g.list()[w.member("RwGlass",name)].f();
                assert_eq!(get("refl")>0.,expect,"window {id}, front={front}, key={key}");
                assert_eq!(get("f0")>0.,expect);
                assert!(get("inside")>0. && get("tv")>0.);
            }
        }
    }
}

#[test]
fn an_edit_reaches_its_building_its_kind_and_no_other() {
    let owners = street(9);
    let mut s = settings(r#"{"building/b3": {"window/glass.tv": 0.2, "window/glass.dirt": 3, "window/glass.tint": [0.7, 0.8, 0.9]}, "material/glass/office@building/b5": {"window/glass.reflect": 0.6}}"#);
    let mut t = Table::new(9);
    t.frames(&mut s, berlin, &owners, |_| None);
    let all = crate::glass_types::of(&s);
    let w = shader(&t, &all);
    let plain = shader(&Table::new(9), &all);
    for (g, kind) in (0..9).flat_map(|g| TYPES.map(|k| (g, k))) {
        let before = pane(&plain, kind, g);
        let mut want = before;
        if g == 3 {
            want = [0.2, before[1], 3.0, 0.7, 0.8, 0.9];
        } else if g == 5 && kind == "office" {
            // what it passes gives way where the two would give more light than comes in
            want[1] = 0.6;
            want[0] = before[0].min(0.4);
            assert!(before[0] > 0.4, "the case is there: {before:?}");
        }
        near(pane(&w, kind, g), want);
    }

    // the same again writes nothing, and cleared the table is as it came
    let writes = t.writes;
    set(&mut s, r#"{"building/b3": {"window/glass.tv": 0.2, "window/glass.dirt": 3, "window/glass.tint": [0.7, 0.8, 0.9]}, "material/glass/office@building/b5": {"window/glass.reflect": 0.6}, "building/b0": {"wall/weather.wear": 1}}"#);
    t.frames(&mut s, berlin, &owners, |_| None);
    assert_eq!(t.writes, writes);
    set(&mut s, "{}");
    t.frames(&mut s, berlin, &owners, |_| None);
    assert!(t.glass.number.iter().all(|n| *n == 0) && t.glass.with_own.is_empty() && t.glass.sets.iter().all(|s| s.1 == 0));
    let w = shader(&t, &all);
    (0..9).for_each(|g| near(pane(&w, "home", g), pane(&plain, "home", g)));
}

#[test]
fn a_city_the_world_and_a_kind_cost_no_set() {
    let owners = street(6);
    let mut s = settings(r#"{"world": {"window/glass.dirt": 2}, "city/berlin": {"window/glass.tv": 0.5}, "material/glass/home": {"window/glass.reflect": 0.2}}"#);
    let mut t = Table::new(6);
    t.frames(&mut s, berlin, &owners, |_| None);
    assert_eq!(t.writes, 0, "it goes with everyone's rows");
    let base = crate::glass_types::of(&s);
    let here = rows_at(&s, &berlin(&s), &base);
    assert_eq!((here[0], here[1][0]), ([0.5, 0.5, 0.2, 0.2], 2.0));
    let elsewhere = everywhere(&mut s, true, &base);
    // the city's 0.5 is not there; the kind's mirror of 0.2, set everywhere, leaves its clearer product 0.8 to pass
    assert_eq!((elsewhere[0], elsewhere[1][0]), ([0.8, base[0][1], 0.2, 0.2], 2.0), "a region is no part of the city");
    // a building in it, set to what everyone has, needs none either
    set(&mut s, r#"{"city/berlin": {"window/glass.tv": 0.5}, "building/b2": {"window/glass.tv": 0.5}}"#);
    t.frames(&mut s, berlin, &owners, |_| None);
    assert_eq!(t.writes, 0);
}

#[test]
fn an_area_eases_in_and_a_block_is_asked_for_once() {
    static ASKED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let ring = |from: f64, to: f64| vec![[52.519, 13.4 + from], [52.519, 13.4 + to], [52.521, 13.4 + to], [52.521, 13.4 + from]];
    let owners = street(12);
    let edit = |tv: f64| format!(r#"{{"area/yard": {{"outline": {}, "blend_m": 100, "window/glass.tv": {tv}}}}}"#, serde_json::to_string(&ring(0.0025, 0.0085)).unwrap());
    let mut s = settings(&edit(0.1));
    let mut t = Table::new(12);
    t.frames(&mut s, berlin, &owners, |_| None);
    let base = crate::glass_types::of(&s);
    let tv: Vec<f32> = { let w = shader(&t, &base); (0..12).map(|g| pane(&w, "market", g)[0]).collect() };
    let out = |g: usize| tv[g] > 0.9;
    assert!((0..3).chain(9..12).all(out), "{tv:?}");
    assert!((tv[5] - 0.1).abs() < 1e-5 && tv[3] < 0.9 && tv[3] > tv[4] && tv[4] >= tv[5] && tv[8] > tv[7], "eased from the edge in: {tv:?}");

    let block: Block = |id| {
        ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (id == "52.52,13.401").then(|| vec![[52.519, 13.3995], [52.519, 13.4015], [52.521, 13.4015], [52.521, 13.3995]])
    };
    s.set_find(Box::new(move |_, id| block(id)));
    for tv in [0.3, 0.4] {
        set(&mut s, &format!(r#"{{"block/52.52,13.401": {{"window/glass.tv": {tv}}}}}"#));
        let asked = ASKED.load(std::sync::atomic::Ordering::Relaxed);
        t.frames(&mut s, berlin, &owners, block);
        assert_eq!(ASKED.load(std::sync::atomic::Ordering::Relaxed) - asked, u32::from(tv == 0.3), "its outline is kept");
        let w = shader(&t, &base);
        let got: Vec<bool> = (0..12).map(|g| (pane(&w, "shop", g)[0] - tv as f32).abs() < 1e-5).collect();
        assert_eq!(got.iter().filter(|x| **x).count(), 2, "{got:?}");
        assert!(got[0] && got[1]);
    }
}

#[test]
fn a_kinds_record_moves_under_a_buildings_own_dirt() {
    let owners = street(4);
    let mut s = settings(r#"{"building/b1": {"window/glass.dirt": 0}}"#);
    let mut t = Table::new(4);
    t.frames(&mut s, berlin, &owners, |_| None);
    s.set("glass/home", &[("tv_a".to_owned(), Value::Number(0.6)), ("tv_b".to_owned(), Value::Number(0.6))].into()).unwrap();
    t.frames(&mut s, berlin, &owners, |_| None);
    let w = shader(&t, &crate::glass_types::of(&s));
    assert!((pane(&w, "home", 1)[0] - 0.6).abs() < 1e-5 && pane(&w, "home", 1)[2] == 0.0 && pane(&w, "home", 2)[2] == 1.0);
}

/// More glasses than a table holds: every building still has a real one, near its own.
#[test]
fn past_the_last_set_a_building_has_the_nearest() {
    let owners = street(300);
    let at: Vec<String> = (0..300).map(|i| format!(r#""building/b{i}": {{"window/glass.tv": {}}}"#, 0.1 + 0.002 * f64::from(i))).collect();
    let mut s = settings(&format!("{{{}}}", at.join(",")));
    let mut t = Table::new(300);
    t.frames(&mut s, berlin, &owners, |_| None);
    assert!(t.glass.full && t.glass.sets.len() == SETS);
    let w = shader(&t, &crate::glass_types::of(&s));
    for g in 0..300 {
        let got = pane(&w, "market", g)[0];
        assert!((0.1..0.75).contains(&got), "building {g}: {got}");
    }
    // and with fewer again, each has its own
    set(&mut s, &format!("{{{}}}", at[..200].join(",")));
    t.frames(&mut s, berlin, &owners, |_| None);
    let w = shader(&t, &crate::glass_types::of(&s));
    (0..200).for_each(|g| assert!((pane(&w, "market", g)[0] - (0.1 + 0.002 * g as f32)).abs() < 1e-4, "building {g}"));
}

/// An edit while the one before is still on its way through a large city, then none.
#[test]
fn an_edit_cut_short_leaves_nothing_behind() {
    let owners = street(60_000);
    let area = r#"{"area/all": {"outline": [[52, 13], [52, 80], [53, 80], [53, 13]], "window/glass.tv": 0.3}}"#;
    let mut s = settings(area);
    let mut t = Table::new(60_000);
    let one = |t: &mut Table, s: &mut LiveRecords| t.glass.update(s, berlin, &|| owners.clone(), |_| None, |_, _| ());
    one(&mut t, &mut s);
    let some = t.glass.with_own.len();
    assert!(some > 0 && some < 60_000, "{some}: a frame does a part");
    set(&mut s, &area.replace("0.3", "0.4"));
    one(&mut t, &mut s);
    set(&mut s, "{}");
    for _ in 0..100_000 {
        one(&mut t, &mut s);
    }
    assert!(t.glass.number.iter().all(|n| *n == 0) && t.glass.before.is_empty() && t.glass.with_own.is_empty());
}
