//! `eo-hot start` (before the program runs), `eo-hot link` (after a build) and `eo-hot snapshot` (the
//! build whose code the program has from then on): see lib.rs. `tools/earth_perf/ab.py` runs both.

use anyhow::{Context, Result, bail, ensure};
use eo_hot::{guard, link, macho};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(PathBuf::from);
    let need = |k: &str| opt(k).with_context(|| format!("{k} is missing"));
    let r = match a.first().map(String::as_str) {
        Some("start") => (|| {
            let (dir, program) = (need("--dir")?, need("--program")?);
            for f in ["names.json", "room.json", "swap.json"] {
                let _ = std::fs::remove_file(dir.join(f));
            }
            snapshot(&program, &need("--native")?, &dir.join("base"))?;
            Ok(std::fs::copy(&program, dir.join("running")).map(|_| ())?)
        })(),
        Some("snapshot") => (|| snapshot(&need("--program")?, &need("--native")?, &need("--to")?))(),
        Some("check") => (|| {
            let p = macho::program(&need("--program")?)?;
            let mut all = vec![];
            for f in files(&p).iter().filter(|f| ours(&key(f))) {
                all.extend(macho::objects(f)?);
            }
            let (at, _) = places(&p);
            let many = link::repeated(&all).into_iter().chain(at.iter().filter(|(_, a)| a.len() > 1).map(|(n, _)| n.clone())).collect();
            let (good, bad) = link::check(&link::Pool::new(all, &std::rc::Rc::new(many))?, &p, &at);
            println!("{}", serde_json::to_string_pretty(&json!({ "references": good, "differ": bad }))?);
            Ok(())
        })(),
        Some("link") => (|| make(&need("--dir")?, &need("--program")?, &need("--native")?, opt("--side").as_deref()))(),
        _ => Err(anyhow::anyhow!("eo-hot start --dir DIR --program EXE --native DIR | eo-hot snapshot --program EXE --native DIR --to DIR | eo-hot link --dir DIR --program EXE --native DIR [--side DIR]")),
    };
    if let Err(e) = r {
        eprintln!("eo-hot: {e:#}");
        std::process::exit(1);
    }
}

/// `lib.rlib(member.o)` or `x.o`: the file.
fn file_of(object: &str) -> &str {
    object.strip_suffix(')').and_then(|o| o.rsplit_once('(')).map_or(object, |o| o.0)
}

fn files(p: &macho::Program) -> BTreeSet<PathBuf> {
    p.objects.iter().map(|o| PathBuf::from(file_of(o))).filter(|p| p.is_file()).collect()
}

/// Keep what a program was built from: its object files, the program and the source (clones on APFS: no space, no time).
fn snapshot(program: &Path, native: &Path, to: &Path) -> Result<()> {
    if to.exists() {
        std::fs::remove_dir_all(to)?;
    }
    std::fs::create_dir_all(to.join("objects"))?;
    let p = macho::program(program)?;
    ensure!(!p.objects.is_empty(), "{} names no object files: build it with debug = 1", program.display());
    let mut kept = BTreeMap::new();
    for (i, f) in files(&p).iter().enumerate() {
        let name = format!("{i:03}-{}", f.file_name().unwrap().to_string_lossy());
        std::fs::copy(f, to.join("objects").join(&name))?;
        kept.insert(f.display().to_string(), name);
    }
    for f in guard::sources(native)?.into_iter().chain(guard::manifests(native)?) {
        let d = to.join("source").join(&f);
        std::fs::create_dir_all(d.parent().unwrap())?;
        std::fs::copy(native.join(&f), d)?;
    }
    std::fs::write(to.join("objects.json"), serde_json::to_string_pretty(&kept)?)?;
    Ok(())
}

fn same(a: &Path, b: &Path) -> bool {
    let (Ok(x), Ok(y)) = (a.metadata(), b.metadata()) else { return false };
    x.len() == y.len() && std::fs::read(a).ok() == std::fs::read(b).ok()
}

/// Where a program has its names, all of them and those that several of its files knew. Each place once.
fn places(p: &macho::Program) -> (link::Names, link::Names) {
    let (mut all, mut shared) = (link::Names::new(), link::Names::new());
    for (n, a, s) in &p.symbols {
        for m in [Some(&mut all), s.then_some(&mut shared)].into_iter().flatten() {
            let l = m.entry(link::plain(n).to_string()).or_default();
            if !l.contains(a) {
                l.push(*a);
            }
        }
    }
    (all, shared)
}

/// The name of a build product without what differs per build (`crate.part.1dnsxn9.rcgu.o`).
fn key(p: &Path) -> String {
    let n = p.file_name().unwrap().to_string_lossy().into_owned();
    match n.strip_suffix(".rcgu.o").and_then(|n| n.rsplit_once('.')) {
        Some((part, run)) if part.contains('.') && !run.bytes().all(|b| b.is_ascii_digit()) => part.to_string(),
        _ => n,
    }
}

/// The workspace's own code (all of it is compared: whoever refers to a changed piece must be known).
fn ours(key: &str) -> bool {
    key.starts_with("eo_") || key.starts_with("libeo_") || !key.ends_with(".rlib")
}

/// Changed functions that by their names make or load something: what they made stays as it was.
fn starts_up(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = names.iter().map(|n| link::pretty(n)).filter(|n| n.rsplit("::").next().is_some_and(|l| ["new", "load", "cook", "bake", "build", "create"].iter().any(|k| l == *k || l.starts_with(&format!("{k}_"))))).collect();
    out.dedup();
    out
}

/// The shared checkout journals the complete set of inputs before it writes
/// any files. Unknown callers, missing journals and mixed shader saves use
/// the full GPU rebuild. This never overrides the layout guard.
fn reuse_pipelines(dir: &Path, native: &Path) -> bool {
    let Some(home) = dir.parent() else { return false };
    if native != home.join("sync/engine/native") {
        return false;
    }
    let Some(record) = std::fs::read(home.join("sync/transaction.json")).ok()
        .and_then(|s| serde_json::from_slice::<Value>(&s).ok()) else { return false };
    let Some(paths) = record["paths"].as_object() else { return false };
    // Only crates outside eo-render's dependency graph can opt out.
    !paths.is_empty() && paths.keys().all(|path| {
        let mut parts = path.split('/');
        parts.next() == Some("native")
            && matches!(parts.next(), Some("eo-app" | "eo-player" | "eo-audio" | "eo-net" | "eo-server" | "eo-ui"))
            && parts.next() == Some("src")
            && !path.starts_with("native/eo-app/src/bench")
            && !parts.any(|p| matches!(p, "" | "." | ".."))
            && path.ends_with(".rs")
    })
}

/// `<dir>/running` is the program file the process was started from (its addresses), `<dir>/base` the
/// build its code is at now, `<dir>/room.json` the memory it reserved, `<dir>/names.json` where
/// earlier swaps put things. Writes `<dir>/swap.bin` and `<dir>/swap.json`, or says why not.
/// With `side` they go to that folder and the program's own code stays as it is: one side of an A/B.
fn make(dir: &Path, program: &Path, native: &Path, side: Option<&Path>) -> Result<()> {
    let t = std::time::Instant::now();
    let say = |v: Value| println!("{v}");
    let base = dir.join("base");
    let read = |p: PathBuf| -> Result<Value> { Ok(serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| p.display().to_string())?)?) };
    let room = read(dir.join("room.json"))?;
    let why = guard::host_reasons(&base.join("source"), native, room["resident"] == true)?;
    if !why.is_empty() {
        say(json!({ "state": "needs a restart", "why": why }));
        return Ok(());
    }
    let n = |k: &str| room[k].as_u64().with_context(|| format!("room.json: {k}"));
    let slide = room["slide"].as_i64().context("room.json: slide")?;
    let place = link::Room { at: n("at")?, len: n("len")?, used: n("used")?, island: n("island")?, island_len: n("island_len")?, island_used: n("island_used")? };

    let (was, now) = (macho::program(&dir.join("running"))?, macho::program(program)?);
    let kept: BTreeMap<String, String> = serde_json::from_value(read(base.join("objects.json"))?)?;
    let kept: BTreeMap<String, PathBuf> = kept.into_iter().map(|(k, v)| (key(Path::new(&k)), base.join("objects").join(v))).collect();
    let (mut old, mut new, mut rest) = (vec![], vec![], vec![]);
    let mut differ = false;
    let mut left: BTreeSet<&String> = kept.keys().collect();
    for f in files(&now) {
        let k = key(&f);
        left.remove(&k);
        match kept.get(&k) {
            None if k.ends_with(".rlib") => {
                say(json!({ "state": "needs a restart", "why": [format!("a new library: {k}")] }));
                return Ok(());
            }
            // (a new part of the program)
            None => {
                differ = true;
                new.extend(macho::objects(&f)?);
            }
            Some(was) => {
                let same = same(was, &f);
                differ |= !same;
                if same && !ours(&k) {
                    rest.push(f);
                } else {
                    old.extend(macho::objects(was)?);
                    new.extend(macho::objects(&f)?);
                }
            }
        }
    }
    for k in left {
        old.extend(macho::objects(&kept[k])?);
    }
    if !differ {
        say(json!({ "state": "nothing changed" }));
        return Ok(());
    }
    let kept_names = read(dir.join("names.json")).unwrap_or(json!({}));
    let list = |k: &str| -> BTreeSet<String> { kept_names[k].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect() };
    let mut gone = list("~gone");
    let moved = link::realign(&old, &mut new);
    // names that stand for several things, here or in an earlier swap: never looked up
    let mut many = list("~many");
    many.extend(link::repeated(&old).into_iter().chain(link::repeated(&new)));
    let (mut names, shared) = places(&was);
    many.extend(names.iter().filter(|(_, a)| a.len() > 1).map(|(n, _)| n.clone()));
    for (n, a) in kept_names.as_object().into_iter().flatten().filter(|(n, _)| !n.starts_with('~')) {
        names.entry(n.clone()).or_default().extend(a.as_array().into_iter().flatten().filter_map(Value::as_u64).map(|a| a.wrapping_add_signed(-slide)));
    }
    let crowd = many.iter().filter_map(|n| names.get(n)).flatten().map(|a| a.wrapping_add_signed(slide)).collect();
    // (but for the one other files knew: that is the one a file without its own means)
    for n in &many {
        match shared.get(n).map(Vec::as_slice) {
            Some([a]) => names.insert(n.clone(), vec![*a]),
            _ => names.remove(n),
        };
    }
    names.values_mut().flatten().for_each(|a| *a = a.wrapping_add_signed(slide));
    let imports: BTreeSet<String> = now.imports.iter().cloned().collect();
    let index: std::cell::OnceCell<(Vec<PathBuf>, HashMap<String, (usize, usize)>)> = Default::default();
    let libs = |name: &str| -> Option<macho::Object> {
        if imports.contains(name) {
            return None;
        }
        let (files, at) = index.get_or_init(|| {
            let mut files = rest.clone();
            let root = Command::new("rustc").args(["--print", "target-libdir"]).current_dir(native).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
            files.extend(std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rlib")));
            let mut at = HashMap::new();
            for (i, f) in files.iter().enumerate() {
                for (k, o) in macho::objects(f).into_iter().flatten().enumerate() {
                    for s in o.symbols.iter().filter(|s| s.kind & 0xe0 == 0 && s.defined() && s.external()) {
                        at.entry(link::plain(&s.name).to_string()).or_insert((i, k));
                    }
                }
            }
            (files, at)
        });
        let (f, k) = at.get(name)?;
        macho::objects(&files[*f]).ok()?.into_iter().nth(*k)
    };
    let rc: link::Many = std::rc::Rc::new(many.iter().cloned().collect());
    let (mut old, mut new) = (link::Pool::new(old, &rc)?, link::Pool::new(new, &rc)?);
    let Some(swap) = link::link(&mut old, &mut new, &libs, &names, &crowd, &gone, &place)? else {
        say(json!({ "state": "nothing changed" }));
        return Ok(());
    };

    let mut bytes = vec![];
    let mut blocks = vec![];
    for (at, b, exec) in &swap.blocks {
        blocks.push(json!([at, bytes.len(), b.len(), exec]));
        bytes.extend(b);
    }
    let island = json!([[swap.island.0, bytes.len(), swap.island.1.len()]]);
    bytes.extend(&swap.island.1);
    let after = swap.room.context("no room")?;
    let mut room_next = room.clone();
    room_next["used"] = json!(after.used);
    room_next["island_used"] = json!(after.island_used);
    let mut names_next = kept_names;
    for (n, a) in &swap.names {
        match names_next.get_mut(n).and_then(Value::as_array_mut) {
            Some(l) => l.push(json!(a)),
            None => names_next[n.as_str()] = json!([a]),
        }
    }
    // (the next build knows a moved name by its new one)
    for (n, o) in &moved {
        let mut at = names.get(o).cloned().unwrap_or_default();
        at.extend(swap.names.iter().filter(|(x, _)| x == o).map(|x| x.1));
        if many.contains(o) {
            many.insert(n.clone());
        } else if !at.is_empty() {
            names_next[n.as_str()] = json!(at);
        }
        gone.remove(n);
        gone.insert(o.clone());
    }
    names_next["~gone"] = json!(gone);
    names_next["~many"] = json!(many);
    let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64;
    let what = link::summary(&swap.branched, 12);
    let put = |f: PathBuf, b: &[u8]| -> Result<()> {
        let tmp = f.with_extension("tmp");
        std::fs::write(&tmp, b)?;
        Ok(std::fs::rename(&tmp, f)?)
    };
    if swap.branches.is_empty() {
        bail!("the change reaches no function the running program calls");
    }
    let to = side.unwrap_or(dir);
    std::fs::create_dir_all(to)?;
    put(to.join("swap.bin"), &bytes)?;
    if side.is_some() {
        // (its memory is taken from now on; its names are its own)
        put(dir.join("room.json"), serde_json::to_string(&room_next)?.as_bytes())?;
    } else {
        put(dir.join("room.next.json"), serde_json::to_string(&room_next)?.as_bytes())?;
        put(dir.join("names.next.json"), serde_json::to_string(&names_next)?.as_bytes())?;
    }
    // what each old function starts with, so the loader can tell a wrong address before it writes
    let branches: Vec<Value> = swap.branches.iter().map(|(at, to, k)| json!([at, to, was.word(at.wrapping_add_signed(-slide)), k])).collect();
    let v = json!({
        "reuse_pipelines": reuse_pipelines(dir, native),
        "id": id, "pid": room["pid"], "bytes": "swap.bin", "blocks": blocks, "island": island, "imports": swap.imports, "branches": branches,
        "frames": [swap.code.0, swap.code.1, swap.frames.0, swap.frames.1], "what": what,
        "marks": swap.marks, "functions": swap.branched.iter().map(|n| link::pretty(n)).collect::<Vec<_>>(),
    });
    put(to.join("swap.json"), serde_json::to_string(&v)?.as_bytes())?;
    say(json!({
        "state": "ready", "id": id, "functions": swap.branched.len(), "starts_up": starts_up(&swap.branched), "loaded": swap.names.len(), "bytes": bytes.len(),
        "what": what, "notes": swap.notes, "seconds": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    }));
    Ok(())
}

#[test]
fn only_a_complete_cpu_transaction_can_keep_pipelines() {
    let home = std::env::temp_dir().join(format!("eo-cpu-transaction-{}", std::process::id()));
    let dir = home.join("hot");
    let native = home.join("sync/engine/native");
    let journal = home.join("sync/transaction.json");
    std::fs::create_dir_all(&native).unwrap();
    assert!(!reuse_pipelines(&dir, &native));
    let write = |record: Value| std::fs::write(&journal, record.to_string()).unwrap();
    write(json!({"paths": {}}));
    assert!(!reuse_pipelines(&dir, &native));
    let cpu = "native/eo-app/src/play/live.rs";
    write(json!({"paths": {cpu: ["a","b"], "native/eo-player/src/input.rs": ["x","y"]}}));
    assert!(reuse_pipelines(&dir, &native));
    assert!(!reuse_pipelines(&dir, &home.join("other/native")));
    for file in ["native/eo-render/src/lib.rs", "native/eo-render/src/look_post.wgsl",
                 "native/eo-app/src/bench/lab.rs", "native/eo-app/src/test.wgsl",
                 "native/eo-sim/src/lib.rs", "native/eo-app/Cargo.toml", "native/new/src/lib.rs"] {
        write(json!({"paths": {cpu: ["a","b"], file: ["c","d"]}}));
        assert!(!reuse_pipelines(&dir, &native), "{file}");
    }
    std::fs::remove_dir_all(home).unwrap();
}
