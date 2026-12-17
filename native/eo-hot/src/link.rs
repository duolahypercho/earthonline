//! What changed between two builds of the program, and the new code laid out for the process that
//! runs the older one.
//!
//! Both builds' object files are cut into atoms (a function, a constant, a static). An atom's hash
//! covers its bytes and what it refers to: names for functions and statics, the content itself for
//! constants without a name. A function whose hash changed is loaded from the new build and the old
//! one's first instruction becomes a branch to it. Everything else the new code refers to is the
//! running program's own: its functions, and its statics with the values they have now.
//!
//! A name counts only when it stands for one thing ([`Many`]). The compiler gives each part of the
//! program its own copy of small functions (`format` has 93) and fits a copy to its few callers, so
//! one copy may not do for another. Of those the content counts, as for a constant without a name:
//! the new code brings its own copy, and a changed copy changes the functions that call it.
//!
//! When a branch is not safe, whoever refers to the changed atom is loaded anew as well, up to a
//! function that can be branched:
//! - a closure whose parent changed too (the closure's captures may be laid out differently, and
//!   the program may still hold old ones);
//! - a constant (nothing can be branched);
//! - a function whose code the linker shares with another function.
//!
//! A function that only changed code calls gets no branch: its arguments may have changed, and
//! an old caller that is still running then goes on with the old one.

use crate::macho::{self, *};
use crate::unwind::Frame;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::rc::Rc;

const PAGE: u64 = 16384;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Code,
    Const,
    /// a static the program writes
    Data,
    ThreadLocal,
    Other,
}

pub struct Atom {
    pub obj: u32,
    pub sect: u16,
    pub start: u64,
    pub end: u64,
    pub kind: Kind,
    /// the names other objects know it by
    pub names: Vec<String>,
}

/// Names that stand for several things in the program or in a build: none of them is found by name.
pub type Many = Rc<HashSet<String>>;

/// The names several symbols of a build have.
pub fn repeated(objects: &[Object]) -> HashSet<String> {
    let (mut one, mut many) = (HashSet::new(), HashSet::new());
    for s in objects.iter().flat_map(|o| &o.symbols).filter(|s| s.kind & 0xe0 == 0 && s.defined()) {
        let n = plain(&s.name);
        if !numbered(n) && !one.insert(n) {
            many.insert(n.to_string());
        }
    }
    many
}

/// The objects of one build, cut into atoms.
pub struct Pool {
    many: Many,
    pub objects: Vec<Object>,
    pub atoms: Vec<Atom>,
    /// object, then symbol: the atom that defines it and the offset in it
    defs: Vec<Vec<Option<(u32, u64)>>>,
    pub named: HashMap<String, Vec<u32>>,
    hashes: Vec<Option<u128>>,
    /// per object: how its functions unwind
    frames: Vec<HashMap<u32, Frame>>,
}

/// `name.llvm.123` (a private function another part of the crate uses) without the part that differs per build.
pub fn plain(name: &str) -> &str {
    name.split(".llvm.").next().unwrap_or(name)
}

/// Names the compiler numbers (constants, jump tables): the content stands for them.
fn numbered(name: &str) -> bool {
    !name.starts_with('_') || ["_anon.", "_alloc_", "_vtable.", "_switch.", "_str."].iter().any(|p| name.starts_with(p))
}

fn kind(s: &Section) -> Kind {
    match (s.segment.as_str(), s.name.as_str()) {
        _ if s.flags & 0x8000_0000 != 0 => Kind::Code,
        ("__TEXT", _) | ("__DATA", "__const") => Kind::Const,
        ("__DATA", "__data" | "__bss" | "__common") => Kind::Data,
        ("__DATA", n) if n.starts_with("__thread") => Kind::ThreadLocal,
        _ => Kind::Other,
    }
}

/// Names that only moved: the compiler numbers the `impl` blocks of a module, so one block more
/// renames everything after it. The new objects get the names the old ones had (new name → old name
/// is returned), or old tables of methods would go on with old code.
pub fn realign(old: &[Object], new: &mut [Object]) -> HashMap<String, String> {
    let all = |objects: &[Object]| -> BTreeSet<String> {
        objects.iter().flat_map(|o| &o.symbols).filter(|s| s.kind & 0xe0 == 0 && s.defined()).map(|s| plain(&s.name)).filter(|n| !numbered(n)).map(str::to_string).collect()
    };
    let (a, b) = (all(old), all(new));
    let by = |names: Vec<&String>| {
        let mut m: HashMap<String, Vec<String>> = HashMap::new();
        for n in names {
            if let Some(k) = crate::names::key(n) {
                m.entry(k).or_default().push(n.clone());
            }
        }
        m
    };
    let (gone, came) = (by(a.difference(&b).collect()), by(b.difference(&a).collect()));
    let map: HashMap<String, String> = came
        .into_iter()
        .filter_map(|(k, n)| match (n.as_slice(), gone.get(&k).map(Vec::as_slice)) {
            ([n], Some([o])) => Some((n.clone(), o.clone())),
            _ => None,
        })
        .collect();
    if !map.is_empty() {
        for s in new.iter_mut().flat_map(|o| &mut o.symbols) {
            let n = plain(&s.name).len();
            if let Some(o) = map.get(&s.name[..n]) {
                s.name = format!("{o}{}", &s.name[n..]);
            }
        }
    }
    map
}

impl Pool {
    pub fn new(objects: Vec<Object>, many: &Many) -> Result<Self> {
        let (mut atoms, mut defs): (Vec<Atom>, Vec<_>) = (vec![], vec![]);
        let mut named: HashMap<String, Vec<u32>> = HashMap::new();
        for (oi, o) in objects.iter().enumerate() {
            let split = u32_at(&o.bytes[o.start..], 24) & 0x2000 != 0;
            let mut by_section: Vec<Vec<(u64, usize)>> = vec![vec![]; o.sections.len()];
            for (i, s) in o.symbols.iter().enumerate() {
                if s.kind & 0xe0 == 0 && s.defined() && s.section > 0 {
                    by_section[s.section as usize - 1].push((s.value, i));
                }
            }
            let mut def = vec![None; o.symbols.len()];
            for (si, s) in o.sections.iter().enumerate() {
                if s.debug() {
                    continue;
                }
                let syms = &mut by_section[si];
                syms.sort();
                let mut starts: Vec<u64> = if split { syms.iter().map(|s| s.0).collect() } else { vec![] };
                starts.push(s.addr);
                starts.sort();
                starts.dedup();
                let first = atoms.len();
                for (k, at) in starts.iter().enumerate() {
                    let end = starts.get(k + 1).copied().unwrap_or(s.addr + s.size);
                    atoms.push(Atom { obj: oi as u32, sect: si as u16, start: *at, end, kind: kind(s), names: vec![] });
                }
                for (at, i) in syms.iter() {
                    let a = first + starts.partition_point(|x| x <= at) - 1;
                    def[*i] = Some((a as u32, at - atoms[a].start));
                    let name = plain(&o.symbols[*i].name);
                    if !numbered(name) && *at == atoms[a].start && !(many.contains(name) && matches!(atoms[a].kind, Kind::Code | Kind::Const)) {
                        atoms[a].names.push(name.to_string());
                        named.entry(name.to_string()).or_default().push(a as u32);
                    }
                }
            }
            defs.push(def);
        }
        // (a numbered constant, or one of many functions, that another part of the crate defines: found by its whole name)
        let whole = |s: &macho::Symbol| s.external() && (numbered(plain(&s.name)) || many.contains(plain(&s.name)));
        let mut shared: HashMap<&str, (u32, u64)> = HashMap::new();
        for (o, d) in objects.iter().zip(&defs) {
            for (s, d) in o.symbols.iter().zip(d) {
                if let (Some(d), true) = (d, whole(s)) {
                    shared.insert(&s.name, *d);
                }
            }
        }
        for (o, d) in objects.iter().zip(&mut defs) {
            for (s, d) in o.symbols.iter().zip(d) {
                if d.is_none() && s.kind & 0xe0 == 0 && whole(s) {
                    *d = shared.get(s.name.as_str()).copied();
                }
            }
        }
        let hashes = vec![None; atoms.len()];
        let mut p = Pool { many: many.clone(), objects, atoms, defs, named, hashes, frames: vec![] };
        p.frames = (0..p.objects.len() as u32).map(|o| crate::unwind::records(&p, o).with_context(|| p.objects[o as usize].name.clone())).collect::<Result<_>>()?;
        Ok(p)
    }

    pub fn frame(&self, atom: u32) -> Option<Frame> {
        self.frames[self.atoms[atom as usize].obj as usize].get(&atom).copied()
    }

    fn section(&self, a: &Atom) -> &Section {
        &self.objects[a.obj as usize].sections[a.sect as usize]
    }

    pub fn bytes(&self, a: &Atom) -> &[u8] {
        let (o, s) = (&self.objects[a.obj as usize], self.section(a));
        if s.zero() { &[] } else { &o.data(s)[(a.start - s.addr) as usize..(a.end - s.addr) as usize] }
    }

    /// The atom's relocations and where in the atom they are.
    pub fn relocs<'a>(&'a self, a: &'a Atom) -> impl Iterator<Item = (u64, &'a Reloc)> {
        let s = self.section(a);
        let (lo, hi) = (a.start - s.addr, a.end - s.addr);
        let from = s.relocs.partition_point(|r| (r.at as u64) < lo);
        s.relocs[from..].iter().take_while(move |r| (r.at as u64) < hi).map(move |r| (r.at as u64 - lo, r))
    }

    /// The name a symbol of an object is known by everywhere, or None when only its content counts.
    fn name_of(&self, obj: u32, sym: u32) -> Option<&str> {
        let n = plain(&self.objects[obj as usize].symbols[sym as usize].name);
        let own = || self.defs[obj as usize][sym as usize].is_some_and(|(a, _)| matches!(self.atoms[a as usize].kind, Kind::Code | Kind::Const));
        (!numbered(n) && !(self.many.contains(n) && own())).then_some(n)
    }

    /// The atom an address of an object is in.
    fn at(&self, obj: u32, addr: u64) -> Option<(u32, u64)> {
        // (atoms are in order of object, then section, then address)
        let from = self.atoms.partition_point(|a| a.obj < obj);
        self.atoms[from..].iter().enumerate().take_while(|(_, a)| a.obj == obj).find(|(_, a)| a.start <= addr && (addr < a.end || (a.start == a.end && addr == a.start))).map(|(i, a)| ((from + i) as u32, addr - a.start))
    }

    pub fn def(&self, obj: u32, t: Target) -> Option<(u32, u64)> {
        match t {
            Target::Symbol(s) => self.defs[obj as usize][s as usize],
            Target::Address(a) => self.at(obj, a),
        }
    }

    /// (a panic's place in the source: file, line, column) an edit further up moves every line below it
    fn is_source_place(&self, a: &Atom) -> bool {
        let b = self.bytes(a);
        if b.len() < 24 || b[24..].iter().any(|b| *b != 0) || a.kind != Kind::Const {
            return false;
        }
        let mut r = self.relocs(a);
        let (Some((0, first)), None) = (r.next(), r.next()) else { return false };
        self.def(a.obj, first.target).is_some_and(|(t, _)| {
            let b = self.bytes(&self.atoms[t as usize]);
            b.strip_suffix(b"\0").unwrap_or(b).ends_with(b".rs")
        })
    }

    /// The atoms an atom refers to that no name stands for.
    fn parts(&self, i: u32) -> Vec<u32> {
        let a = &self.atoms[i as usize];
        let mut out: Vec<u32> = vec![];
        for (_, r) in self.relocs(a) {
            for t in [Some(r.target), r.minus.map(Target::Symbol)].into_iter().flatten() {
                if let (None, Some((d, _))) = (self.target_name(a.obj, t), self.def(a.obj, t)) {
                    out.push(d);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn target_name(&self, obj: u32, t: Target) -> Option<&str> {
        match t {
            Target::Symbol(s) => self.name_of(obj, s),
            Target::Address(_) => None,
        }
    }

    /// What an atom is: its bytes, the names it refers to and the hashes of what has no name.
    pub fn hash(&mut self, i: u32) -> u128 {
        if let Some(h) = self.hashes[i as usize] {
            return h;
        }
        // atoms without a name can refer to each other in a ring: such a ring is found as a whole (Tarjan),
        // and each of its atoms gets the hash of the ring as seen from it
        let (mut low, mut open): (HashMap<u32, (usize, usize)>, Vec<u32>) = (HashMap::from([(i, (0, 0))]), vec![i]);
        let mut walk = vec![(i, self.parts(i), 0)];
        while let Some((a, parts, next)) = walk.last_mut() {
            let a = *a;
            if let Some(d) = parts.get(*next).copied() {
                *next += 1;
                if self.hashes[d as usize].is_some() {
                    continue;
                }
                match low.get(&d).map(|l| l.0) {
                    Some(at) => {
                        let l = low.get_mut(&a).unwrap();
                        l.1 = l.1.min(at);
                    }
                    None => {
                        low.insert(d, (low.len(), low.len()));
                        open.push(d);
                        walk.push((d, self.parts(d), 0));
                    }
                }
                continue;
            }
            walk.pop();
            let (at, lowest) = low[&a];
            if let Some((up, ..)) = walk.last() {
                let l = low.get_mut(up).unwrap();
                l.1 = l.1.min(lowest);
            }
            if at == lowest {
                let ring = open.split_off(open.iter().rposition(|x| *x == a).unwrap());
                let inside: HashSet<u32> = ring.iter().copied().collect();
                let hashes: Vec<u128> = ring.iter().map(|m| self.seen_from(*m, &inside)).collect();
                for (m, h) in ring.into_iter().zip(hashes) {
                    self.hashes[m as usize] = Some(h);
                }
            }
        }
        self.hashes[i as usize].unwrap()
    }

    /// The hash of an atom whose parts outside its own ring have theirs.
    fn seen_from(&self, i: u32, ring: &HashSet<u32>) -> u128 {
        let (mut h1, mut h2) = (std::hash::DefaultHasher::new(), std::hash::DefaultHasher::new());
        h2.write_u64(0x9e37_79b9_7f4a_7c15);
        let mut put = |x: &[u8]| {
            x.hash(&mut h1);
            x.hash(&mut h2);
        };
        let (mut met, mut k) = (vec![i], 0);
        while let Some(m) = met.get(k).copied() {
            k += 1;
            let a = &self.atoms[m as usize];
            let bytes = self.bytes(a);
            // (data ends where the next piece starts: the gap between them is not part of it)
            let used = if a.kind == Kind::Code { bytes.len() } else { bytes.len() - bytes.iter().rev().take_while(|b| **b == 0).count() };
            put(if self.is_source_place(a) { &bytes[..16] } else { &bytes[..used] });
            for (o, r) in self.relocs(a) {
                put(&o.to_le_bytes());
                put(&[r.kind, r.len]);
                put(&r.addend.to_le_bytes());
                for t in [Some(r.target), r.minus.map(Target::Symbol)].into_iter().flatten() {
                    match (self.target_name(a.obj, t), self.def(a.obj, t)) {
                        (Some(n), _) => put(n.as_bytes()),
                        (None, Some((d, off))) if ring.contains(&d) => {
                            let at = met.iter().position(|x| *x == d).unwrap_or_else(|| {
                                met.push(d);
                                met.len() - 1
                            });
                            put(&at.to_le_bytes());
                            put(&off.to_le_bytes());
                        }
                        (None, Some((d, off))) => {
                            put(&self.hashes[d as usize].expect("a part is hashed before what refers to it").to_le_bytes());
                            put(&off.to_le_bytes());
                        }
                        (None, None) => put(b"?"),
                    }
                }
            }
        }
        (h1.finish() as u128) << 64 | h2.finish() as u128
    }

    /// The names an atom refers to, also through constants without a name.
    fn refers(&self, i: u32) -> BTreeSet<&str> {
        let (mut out, mut seen, mut todo) = (BTreeSet::new(), HashSet::from([i]), vec![i]);
        while let Some(i) = todo.pop() {
            let a = &self.atoms[i as usize];
            for (_, r) in self.relocs(a) {
                for t in [Some(r.target), r.minus.map(Target::Symbol)].into_iter().flatten() {
                    let name = match t {
                        Target::Symbol(s) => self.name_of(a.obj, s),
                        _ => None,
                    };
                    match (name, self.def(a.obj, t)) {
                        (Some(n), _) => {
                            out.insert(n);
                        }
                        (None, Some((d, _))) if seen.insert(d) => todo.push(d),
                        _ => {}
                    }
                }
            }
        }
        out
    }
}

/// Where the running program has its names: the program file's symbols (with the slide added) and
/// what earlier swaps loaded. The newest address is last.
pub type Names = HashMap<String, Vec<u64>>;

/// The memory the running program reserved (runtime.rs, `room.json`).
#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub at: u64,
    pub len: u64,
    pub used: u64,
    /// inside the program's code: the far branches the old functions jump through
    pub island: u64,
    pub island_len: u64,
    pub island_used: u64,
}

/// One swap, ready to load.
#[derive(Default)]
pub struct Swap {
    /// (address, bytes, executable)
    pub blocks: Vec<(u64, Vec<u8>, bool)>,
    /// slots to fill with the address of a system function: (slot, name, addend)
    pub imports: Vec<(u64, String, i64)>,
    /// old functions, the far branch each one jumps to, and which of `branched` it is
    pub branches: Vec<(u64, u64, usize)>,
    /// a byte per function of `branched`, 1 until its new code is called
    pub marks: u64,
    /// `__eh_frame` for the new code: (address, length), and the code it covers
    pub frames: (u64, u64),
    pub code: (u64, u64),
    /// where each loaded name is now
    pub names: Vec<(String, u64)>,
    pub branched: Vec<String>,
    pub notes: Vec<String>,
    /// the far branches: (address, bytes)
    pub island: (u64, Vec<u8>),
    /// the room after this swap
    pub room: Option<Room>,
}

/// Compare the instructions this module writes for a reference with the ones the system's linker wrote
/// into the finished program: every reference from a function to a name. And that the program's function
/// of a name is the one in the object file, instruction by instruction, or a name would stand for another copy.
/// How many of each kind agree, and the first that do not.
pub fn check(pool: &Pool, program: &macho::Program, at: &Names) -> (BTreeMap<String, usize>, Vec<String>) {
    let one = |n: &str| at.get(n).filter(|l| l.len() == 1 && !pool.many.contains(n)).map(|l| l[0]);
    let (mut good, mut bad) = (BTreeMap::new(), vec![]);
    for a in pool.atoms.iter().filter(|a| a.kind == Kind::Code) {
        let Some(base) = a.names.iter().find_map(|n| one(n)) else { continue };
        let filled: HashSet<u64> = pool.relocs(a).map(|(o, _)| o).collect();
        // (data between functions, and what the linker made shorter beside a reference, are not compared)
        let off = pool.bytes(a).chunks_exact(4).enumerate().filter(|(i, w)| {
            let o = *i as u64 * 4;
            !filled.contains(&o) && program.word(base + o).is_some_and(|is| is != u32_at(w, 0) && is != 0xd503_201f && is & 0x9f00_0000 != 0x1000_0000)
        });
        let n = off.count();
        *good.entry(if n == 0 { "functions, whole".to_string() } else { "functions that DIFFER".to_string() }).or_default() += 1;
        if n > 0 && bad.len() < 12 {
            bad.push(format!("{}: {n} instructions are not the object file's", a.names[0]));
        }
        for (o, r) in pool.relocs(a) {
            let Target::Symbol(s) = r.target else { continue };
            let Some(to) = pool.name_of(a.obj, s).and_then(one) else { continue };
            let to = to.wrapping_add_signed(r.addend);
            let (here, i) = (base + o, u32_at(&pool.bytes(a)[o as usize..], 0));
            let Some(is) = program.word(here) else { continue };
            let mine = match r.kind {
                R_BRANCH26 => {
                    // (the linker may go through a stub of its own when the place is far)
                    let d = (to as i64 - here as i64) >> 2;
                    if d.unsigned_abs() >= 1 << 25 {
                        continue;
                    }
                    i & 0xfc00_0000 | d as u32 & 0x03ff_ffff
                }
                R_PAGE21 => match adrp(i, here, to) {
                    Ok(x) => x,
                    Err(_) => continue,
                },
                R_PAGEOFF12 => low12(i, to),
                _ => continue,
            };
            // (adrp + add of something near becomes nop + adr)
            let eased = is == 0xd503_201f || is & 0x9f00_0000 == 0x1000_0000;
            let kind = format!("kind {} on {:#010x}{}", r.kind, i & 0xffc0_0000, if mine == is { "" } else if eased { " (made shorter by the linker)" } else { " DIFFERS" });
            if mine != is && !eased && bad.len() < 12 {
                bad.push(format!("{} + {o:#x}: {i:#010x} becomes {mine:#010x}, the linker wrote {is:#010x}", pretty(&a.names[0])));
            }
            *good.entry(kind).or_default() += 1;
        }
    }
    (good, bad)
}

/// The first thing that differs between two builds of one atom (for a look at what a change reached).
fn why(old: &Pool, o: u32, new: &Pool, n: u32) -> String {
    let (a, b) = (&old.atoms[o as usize], &new.atoms[n as usize]);
    let (x, y) = (old.bytes(a), new.bytes(b));
    if x.len() != y.len() {
        return format!("{} bytes were {}", y.len(), x.len());
    }
    let (r, q): (Vec<_>, Vec<_>) = (old.relocs(a).collect(), new.relocs(b).collect());
    if r.len() != q.len() {
        return format!("{} references were {}", q.len(), r.len());
    }
    for ((ao, r), (bo, q)) in r.into_iter().zip(q) {
        let name = |p: &Pool, obj: u32, t: Target| match t {
            Target::Symbol(s) => p.name_of(obj, s).map(str::to_string),
            _ => None,
        };
        let (m, k) = (name(old, a.obj, r.target), name(new, b.obj, q.target));
        if ao != bo || r.kind != q.kind || r.addend != q.addend || m != k {
            return format!("at {bo}: refers to {k:?}, was {m:?} at {ao}");
        }
        if let (None, Some((d, _)), Some((e, _))) = (m, old.def(a.obj, r.target), new.def(b.obj, q.target)) {
            if old.hashes[d as usize] != new.hashes[e as usize] && d != o {
                let show = |p: &Pool, i: u32| String::from_utf8_lossy(&p.bytes(&p.atoms[i as usize])[..p.bytes(&p.atoms[i as usize]).len().min(60)]).into_owned();
                return format!("at {bo}: a constant, {:?} was {:?}; {}", show(new, e), show(old, d), why(old, d, new, e));
            }
        }
    }
    match x.iter().zip(y).position(|(x, y)| x != y) {
        Some(i) => format!("the byte at {i} of {} ({:?})", x.len(), b.kind),
        None => "the same, so another copy of it".to_string(),
    }
}

fn closure(name: &str) -> bool {
    name.contains("NC")
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Place {
    /// an atom this swap loads: (pool, atom), offset
    New(u8, u32, u64),
    Host(u64),
    /// index in the list of imports
    Import(u32),
}

/// Lay out what changed from `old` to `new`. `libs` are the other libraries of the program, for
/// functions the running one left out because nothing called them. `gone` are names that moved
/// ([`realign`]): the same functions, known by another name since.
/// `crowd`: where the running program has the functions whose names say nothing ([`Many`]).
pub fn link(old: &mut Pool, new: &mut Pool, libs: &dyn Fn(&str) -> Option<macho::Object>, host: &Names, crowd: &HashSet<u64>, gone: &BTreeSet<String>, room: &Room) -> Result<Option<Swap>> {
    let mut notes = vec![];
    // what changed
    let mut changed: BTreeSet<String> = BTreeSet::new();
    let names: Vec<String> = new.named.keys().cloned().collect();
    let hash: HashMap<String, u128> = names.iter().map(|n| (n.clone(), new.hash(new.named[n][0]))).collect();
    for n in &names {
        let defs = new.named[n].clone();
        let Some(was) = old.named.get(n).cloned() else { continue };
        if !host.contains_key(n) {
            continue;
        }
        let set = |p: &mut Pool, d: &[u32]| d.iter().map(|i| p.hash(*i)).collect::<BTreeSet<_>>();
        if set(new, &defs) == set(old, &was) {
            continue;
        }
        let a = &new.atoms[defs[0] as usize];
        match a.kind {
            Kind::Code | Kind::Const => {
                changed.insert(n.clone());
            }
            Kind::Data => {
                // (a static of another type is refused before this: guard.rs)
                notes.push(format!("{} keeps the value it has now (its first value changed)", pretty(n)));
            }
            Kind::ThreadLocal => notes.push(format!("{} keeps the value each thread has now", pretty(n))),
            Kind::Other => bail!("{} is in {}, which cannot be swapped", pretty(n), new.section(a).name),
        }
    }
    if changed.is_empty() {
        return Ok(None);
    }
    if std::env::var_os("EO_HOT_WHY").is_some() {
        for n in &changed {
            eprintln!("{} {}: {}", pretty(n), n, why(old, old.named[n][0], new, new.named[n][0]));
        }
    }
    // who refers to whom, in the new build
    let mut referrers: HashMap<&str, Vec<&str>> = HashMap::new();
    for (n, defs) in &new.named {
        for d in defs {
            for r in new.refers(*d) {
                if r != n {
                    referrers.entry(r).or_default().push(n);
                }
            }
        }
    }
    let mut at: HashMap<u64, Vec<&str>> = HashMap::new();
    for (n, addrs) in host.iter().filter(|(n, _)| !gone.contains(*n)) {
        for a in addrs {
            at.entry(*a).or_default().push(n);
        }
    }
    let none: Vec<&str> = vec![];
    let code = |n: &str| new.named.get(n).is_some_and(|d| new.atoms[d[0] as usize].kind == Kind::Code);
    // a branch is safe: the function, the names changed so far
    let safe = |n: &str, changed: &BTreeSet<String>| {
        code(n)
            && !(closure(n) && referrers.get(n).unwrap_or(&none).iter().any(|r| changed.contains(*r)))
            && host[n].iter().all(|a| !crowd.contains(a) && at[a].iter().all(|o| *o == n || (changed.contains(*o) && hash.get(*o) == hash.get(n))))
    };
    let mut up: HashSet<String> = HashSet::new();
    loop {
        let more: Vec<String> = changed.iter().filter(|n| !up.contains(*n) && !safe(n, &changed)).cloned().collect();
        if more.is_empty() {
            break;
        }
        for n in more {
            for r in referrers.get(n.as_str()).unwrap_or(&none) {
                if host.contains_key(*r) && new.atoms[new.named[*r][0] as usize].kind != Kind::Data {
                    changed.insert(r.to_string());
                }
            }
            up.insert(n);
        }
    }
    let branched: Vec<String> = changed.iter().filter(|n| !up.contains(*n) && referrers.get(n.as_str()).is_none_or(|r| r.iter().any(|r| !changed.contains(*r)))).cloned().collect();

    // everything the branched functions need
    let mut lib_pool = Pool::new(vec![], &new.many)?;
    let mut imports: Vec<String> = vec![];
    let mut import_at: HashMap<String, u32> = HashMap::new();
    let mut load: Vec<(u8, u32)> = vec![];
    let mut seen: HashSet<(u8, u32)> = HashSet::new();
    let mut todo: VecDeque<(u8, u32)> = branched.iter().map(|n| (0, new.named[n][0])).collect();
    seen.extend(todo.iter().copied());
    let mut places: HashMap<(u8, u32, Target), Place> = HashMap::new();
    while let Some((pool, i)) = todo.pop_front() {
        load.push((pool, i));
        let (obj, refs) = {
            let p = if pool == 0 { &*new } else { &lib_pool };
            let a = &p.atoms[i as usize];
            if a.kind == Kind::ThreadLocal {
                bail!("{} is a new thread-local variable", a.names.first().map(|n| pretty(n)).unwrap_or_default());
            }
            if a.kind == Kind::Other {
                bail!("{} is in {}, which cannot be loaded", a.names.first().map(|n| pretty(n)).unwrap_or_default(), p.section(a).name);
            }
            if let Some(l) = p.frame(i).filter(|_| a.kind == Kind::Code).and_then(|f| f.lsda) {
                if seen.insert((pool, l)) {
                    todo.push_back((pool, l));
                }
            }
            let refs: Vec<Target> = p.relocs(a).flat_map(|(_, r)| [Some(r.target), r.minus.map(Target::Symbol)]).flatten().collect();
            (a.obj, refs)
        };
        for t in refs {
            if places.contains_key(&(pool, obj, t)) {
                continue;
            }
            let p = if pool == 0 { &*new } else { &lib_pool };
            let name = match t {
                Target::Symbol(s) => p.name_of(obj, s).map(str::to_string),
                _ => None,
            };
            let own = p.def(obj, t);
            let place = match (name, own) {
                (None, Some((d, off))) => Place::New(pool, d, off),
                (None, None) => {
                    let o = &p.objects[obj as usize];
                    let what = match t {
                        Target::Symbol(s) => o.symbols[s as usize].name.clone(),
                        Target::Address(a) => format!("{a:#x}"),
                    };
                    bail!("{} refers to {what}, which is nowhere", o.name)
                }
                (Some(n), Some((d, _))) if p.many.contains(&n) => {
                    bail!("the program has several statics called {}, and {} uses one", pretty(&n), p.atoms[i as usize].names.first().map(|n| pretty(n)).unwrap_or_else(|| p.objects[p.atoms[d as usize].obj as usize].name.clone()))
                }
                (Some(n), own) => {
                    if let (true, Some(d)) = (changed.contains(&n), new.named.get(&n)) {
                        // (a jump table refers into its own function: the copy that is loaded)
                        match own {
                            Some((d, off)) if pool == 0 && seen.contains(&(0, d)) => Place::New(0, d, off),
                            _ => Place::New(0, d[0], 0),
                        }
                    } else if let Some(a) = host.get(&n) {
                        Place::Host(*a.last().unwrap())
                    } else if let Some((d, off)) = own {
                        Place::New(pool, d, off)
                    } else if let Some(d) = new.named.get(&n) {
                        Place::New(0, d[0], 0)
                    } else if let Some(d) = lib_pool.named.get(&n) {
                        Place::New(1, d[0], 0)
                    } else if let Some(o) = libs(&n) {
                        lib_pool.add(o)?;
                        Place::New(1, lib_pool.named.get(&n).with_context(|| format!("{n}: not in the library that lists it"))?[0], 0)
                    } else {
                        Place::Import(*import_at.entry(n.clone()).or_insert_with(|| {
                            imports.push(n.clone());
                            imports.len() as u32 - 1
                        }))
                    }
                }
            };
            places.insert((pool, obj, t), place);
            if let Place::New(p, d, _) = place {
                if seen.insert((p, d)) {
                    todo.push_back((p, d));
                }
            }
        }
    }
    let pool = |p: u8| if p == 0 { &*new } else { &lib_pool };
    let atom = |(p, i): (u8, u32)| &pool(p).atoms[i as usize];
    ensure!(load.len() < 200_000, "too much changed ({} pieces)", load.len());

    // the layout: code, constants (with the table of addresses), statics, each from a new page
    let mut addr: HashMap<(u8, u32), u64> = HashMap::new();
    let up_to = |x: u64, a: u64| x.next_multiple_of(a);
    let base = room.at + room.used;
    let mut end = base;
    let mut parts = [(0u64, 0u64); 3];
    let (mut swap_marks, mut near) = (0, 0);
    let in_room = |a: u64| (room.at..room.at + room.len).contains(&a);
    let mut slots: HashMap<Place, u64> = HashMap::new();
    let mut far: HashMap<Place, u64> = HashMap::new();
    for (pi, k) in [Kind::Code, Kind::Const, Kind::Data].into_iter().enumerate() {
        let from = end;
        for id in &load {
            let a = atom(*id);
            if a.kind != k {
                continue;
            }
            let s = pool(id.0).section(a);
            let align = 1u64 << s.align;
            // (the atom keeps its place relative to the alignment of its section)
            end = up_to(end, align) + (a.start - s.addr) % align;
            addr.insert(*id, end);
            end += a.end - a.start;
        }
        let place = |id: &(u8, u32), t: Target| places[&(id.0, atom(*id).obj, t)];
        for id in &load {
            for (_, r) in pool(id.0).relocs(atom(*id)) {
                let p = place(id, r.target);
                match (k, r.kind) {
                    (Kind::Const, R_GOT_PAGE21 | R_GOT_PAGEOFF12 | R_POINTER_TO_GOT | R_TLVP_PAGE21 | R_TLVP_PAGEOFF12) => {
                        slots.entry(p).or_insert_with(|| {
                            end = up_to(end, 8) + 8;
                            end - 8
                        });
                    }
                    (Kind::Code, R_BRANCH26) if !matches!(p, Place::New(..)) => {
                        far.entry(p).or_insert_with(|| {
                            end = up_to(end, 4) + 12;
                            end - 12
                        });
                        // (a system function is reached through its slot)
                    }
                    _ => {}
                }
            }
        }
        if k == Kind::Const {
            for p in far.keys().filter(|p| matches!(p, Place::Import(_))) {
                slots.entry(*p).or_insert_with(|| {
                    end = up_to(end, 8) + 8;
                    end - 8
                });
            }
        }
        if k == Kind::Code {
            // (old code that a swap brought is too far from the island: its far branches are here)
            end = up_to(end, 4);
            near = end;
            end += 20 * branched.iter().flat_map(|n| &host[n]).filter(|a| in_room(**a)).count() as u64;
        }
        if k == Kind::Data {
            swap_marks = end;
            end += branched.len() as u64;
        }
        parts[pi] = (from, end - from);
        end = up_to(end, PAGE);
    }
    let value = |p: Place| match p {
        Place::New(p, i, off) => Some(addr[&(p, i)] + off),
        Place::Host(a) => Some(a),
        Place::Import(_) => None,
    };

    // the bytes
    let mut blocks: Vec<Vec<u8>> = parts.iter().map(|(_, n)| vec![0u8; *n as usize]).collect();
    let mut swap = Swap { notes, marks: swap_marks, ..Default::default() };
    let off = (swap_marks - parts[2].0) as usize;
    blocks[2][off..].fill(1);
    let part = |k: Kind| match k {
        Kind::Code => 0,
        Kind::Const => 1,
        _ => 2,
    };
    for id in &load {
        let a = atom(*id);
        let (pi, at) = (part(a.kind), addr[id]);
        let off = (at - parts[pi].0) as usize;
        let b = pool(id.0).bytes(a);
        blocks[pi][off..off + b.len()].copy_from_slice(b);
        for (o, r) in pool(id.0).relocs(a) {
            let here = at + o;
            let p = places[&(id.0, a.obj, r.target)];
            let field = &mut blocks[pi][off + o as usize..];
            match r.kind {
                R_UNSIGNED => {
                    let v = match value(p) {
                        Some(v) => v,
                        None => {
                            let Place::Import(n) = p else { unreachable!() };
                            ensure!(r.len == 8 && r.minus.is_none(), "a short reference to {}", imports[n as usize]);
                            swap.imports.push((here, imports[n as usize].clone(), r.addend));
                            0
                        }
                    };
                    let v = match r.minus {
                        Some(m) => v as i64 - value(places[&(id.0, a.obj, Target::Symbol(m))]).context("a difference with a system symbol")? as i64,
                        None => v as i64,
                    } + r.addend;
                    if r.len == 8 {
                        field[..8].copy_from_slice(&v.to_le_bytes());
                    } else {
                        let v = i32::try_from(v).map_err(|_| anyhow::anyhow!("a 32-bit difference out of reach"))?;
                        field[..4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                R_BRANCH26 => {
                    let to = match p {
                        Place::New(..) => value(p).unwrap() as i64 + r.addend,
                        _ => far[&p] as i64,
                    };
                    let d = to - here as i64;
                    ensure!(d.unsigned_abs() < 128 << 20, "a call out of reach");
                    let i = u32_at(field, 0) & 0xfc00_0000 | (d >> 2) as u32 & 0x03ff_ffff;
                    field[..4].copy_from_slice(&i.to_le_bytes());
                }
                R_PAGE21 | R_GOT_PAGE21 | R_TLVP_PAGE21 | R_PAGEOFF12 | R_GOT_PAGEOFF12 | R_TLVP_PAGEOFF12 => {
                    let direct = matches!(r.kind, R_PAGE21 | R_PAGEOFF12);
                    let to = if direct {
                        value(p).with_context(|| format!("{}: a direct reference to a system symbol", pool(id.0).objects[a.obj as usize].name))?.wrapping_add_signed(r.addend)
                    } else {
                        slots[&p]
                    };
                    let i = u32_at(field, 0);
                    let i = if matches!(r.kind, R_PAGE21 | R_GOT_PAGE21 | R_TLVP_PAGE21) { adrp(i, here, to)? } else { low12(i, to) };
                    field[..4].copy_from_slice(&i.to_le_bytes());
                }
                R_POINTER_TO_GOT => {
                    let d = if r.pcrel { slots[&p] as i64 - here as i64 } else { slots[&p] as i64 } + r.addend;
                    ensure!(r.len == 4, "a long pointer to a slot");
                    field[..4].copy_from_slice(&i32::try_from(d).map_err(|_| anyhow::anyhow!("a slot out of reach"))?.to_le_bytes());
                }
                k => bail!("relocation kind {k}"),
            }
        }
    }
    for (p, at) in &slots {
        let off = (at - parts[1].0) as usize;
        match value(*p) {
            Some(v) => blocks[1][off..off + 8].copy_from_slice(&v.to_le_bytes()),
            None => {
                let Place::Import(n) = p else { unreachable!() };
                swap.imports.push((*at, imports[*n as usize].clone(), 0));
            }
        }
    }
    for (p, at) in &far {
        let off = (at - parts[0].0) as usize;
        let code = match value(*p) {
            Some(v) => jump(*at, v)?,
            // adrp x16, slot; ldr x16, [x16, slot]; br x16
            None => [adrp(0x9000_0010, *at, slots[p])?, low12(0xf940_0210, slots[p]), 0xd61f_0200],
        };
        for (k, i) in code.iter().enumerate() {
            blocks[0][off + 4 * k..off + 4 * k + 4].copy_from_slice(&i.to_le_bytes());
        }
    }

    // how to unwind the new code
    let (frames, frames_len) = crate::unwind::frames(&load, &pool, &addr, end, &|name| host.get(name).map(|a| *a.last().unwrap()))?;
    swap.frames = (end, frames_len as u64);
    swap.code = parts[0];
    let frames_at = end;
    end = up_to(end + frames.len() as u64, PAGE);

    // the branches from the old functions
    let mut jumps = vec![];
    let mut jump_at = room.island + room.island_used;
    let code_at = parts[0].0;
    for (k, n) in branched.iter().enumerate() {
        let to = addr[&(0, new.named[n][0])];
        for old in &host[n] {
            // adrp x17, mark; strb wzr, [x17, mark]: this one was called (x16 and x17 are free at a function's start)
            let mark = swap.marks + k as u64;
            let here = if in_room(*old) { near } else { jump_at };
            let code = [adrp(0x9000_0011, here, mark)?, low12(0x3900_023f, mark)];
            let code: Vec<u8> = code.into_iter().chain(jump(here + 8, to)?).flat_map(|i| i.to_le_bytes()).collect();
            if in_room(*old) {
                let o = (near - code_at) as usize;
                blocks[0][o..o + 20].copy_from_slice(&code);
                near += 20;
            } else {
                jumps.extend(code);
                jump_at += 20;
            }
            swap.branches.push((*old, here, k));
        }
    }
    swap.branches.sort();
    swap.branches.dedup_by_key(|b| b.0);
    ensure!(jump_at <= room.island + room.island_len && end - room.at <= room.len, "the memory for swapped code is full: restart the engine");

    for id in &load {
        let a = atom(*id);
        for n in &a.names {
            swap.names.push((n.clone(), addr[id]));
        }
    }
    let [code, consts, data] = <[Vec<u8>; 3]>::try_from(blocks).unwrap();
    swap.island = (room.island + room.island_used, jumps);
    swap.blocks = vec![(parts[0].0, code, true), (parts[1].0, consts, false), (parts[2].0, data, false), (frames_at, frames, false)];
    swap.blocks.retain(|b| !b.1.is_empty());
    swap.branched = branched;
    swap.room = Some(Room { used: end - room.at, island_used: jump_at - room.island, ..*room });
    Ok(Some(swap))
}

impl Pool {
    fn add(&mut self, o: Object) -> Result<()> {
        let mut one = Pool::new(vec![o], &self.many)?;
        let (obj, first) = (self.objects.len() as u32, self.atoms.len() as u32);
        for a in &mut one.atoms {
            a.obj = obj;
        }
        for d in one.defs[0].iter_mut().flatten() {
            d.0 += first;
        }
        for (n, d) in one.named {
            self.named.entry(n).or_default().extend(d.iter().map(|i| i + first));
        }
        self.objects.append(&mut one.objects);
        self.atoms.append(&mut one.atoms);
        self.defs.append(&mut one.defs);
        self.hashes.append(&mut one.hashes);
        self.frames.extend(one.frames.into_iter().map(|f| f.into_iter().map(|(i, f)| (i + first, Frame { lsda: f.lsda.map(|l| l + first), ..f })).collect()));
        Ok(())
    }
}

fn adrp(i: u32, here: u64, to: u64) -> Result<u32> {
    let d = (to >> 12) as i64 - (here >> 12) as i64;
    ensure!(d.unsigned_abs() < 1 << 20, "an address out of reach (4 GB)");
    Ok(i & 0x9f00_001f | (d as u32 & 3) << 29 | (d as u32 >> 2 & 0x7_ffff) << 5)
}

/// The low 12 bits of an address in an `add` or in a load or store (which counts in its own size).
fn low12(i: u32, to: u64) -> u32 {
    let low = (to & 0xfff) as u32;
    let shift = if i & 0x3b00_0000 == 0x3900_0000 {
        // (a 128-bit vector load has size 0 and the top opc bit)
        if i & 0xc480_0000 == 0x0480_0000 { 4 } else { i >> 30 }
    } else {
        0
    };
    i & !(0xfff << 10) | (low >> shift) << 10
}

/// adrp x16; add x16; br x16: reaches 4 GB.
fn jump(here: u64, to: u64) -> Result<[u32; 3]> {
    Ok([adrp(0x9000_0010, here, to)?, low12(0x9100_0210, to), 0xd61f_0200])
}

/// A compiler's name, for a message.
pub fn pretty(name: &str) -> String {
    crate::names::short(name)
}

/// Names grouped for a message.
pub fn summary(names: &[String], most: usize) -> String {
    let mut by: BTreeMap<String, usize> = BTreeMap::new();
    for n in names {
        *by.entry(pretty(n)).or_default() += 1;
    }
    let shown: Vec<String> = by.iter().take(most).map(|(n, _)| n.clone()).collect();
    if by.len() > most { format!("{} and {} more", shown.join(", "), by.len() - most) } else { shown.join(", ") }
}
