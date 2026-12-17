//! Unwind tables (`__eh_frame`) for the code a swap loads, so a panic in it is caught as before.
//! The compiler describes most functions there already; the few it describes only in Apple's
//! compact form get a record written from that.

use crate::link::Pool;
use crate::macho::{Target, u32_at, u64_at};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub enum Form {
    /// offsets of the function's record and of its common record in the object's `__eh_frame`
    Dwarf { fde: usize, cie: usize },
    Compact(u32),
}

/// How one function unwinds.
#[derive(Clone, Copy)]
pub struct Frame {
    pub form: Form,
    /// the atom of its table of landing pads
    pub lsda: Option<u32>,
}

fn uleb(d: &[u8], o: &mut usize) -> u64 {
    let (mut v, mut s) = (0, 0);
    loop {
        let b = d[*o];
        *o += 1;
        v |= ((b & 0x7f) as u64) << s;
        s += 7;
        if b & 0x80 == 0 {
            return v;
        }
    }
}

struct Common {
    /// where its pointer to the personality function is
    personality: Option<usize>,
    lsda: bool,
}

fn common(d: &[u8], cie: usize) -> Result<Common> {
    let mut o = cie + 9;
    let aug = &d[o..o + d[o..].iter().position(|b| *b == 0).context("a broken __eh_frame")?];
    o += aug.len() + 1;
    uleb(d, &mut o);
    uleb(d, &mut o); // (signed: the same length)
    uleb(d, &mut o);
    let mut c = Common { personality: None, lsda: false };
    if aug.first() == Some(&b'z') {
        uleb(d, &mut o);
        for a in &aug[1..] {
            match a {
                b'P' => {
                    ensure!(d[o] == 0x9b, "a personality pointer of form {:#x}", d[o]);
                    c.personality = Some(o + 1);
                    o += 5;
                }
                b'L' => {
                    ensure!(d[o] == 0x10, "a landing pad pointer of form {:#x}", d[o]);
                    c.lsda = true;
                    o += 1;
                }
                b'R' => {
                    ensure!(d[o] == 0x10, "a code pointer of form {:#x}", d[o]);
                    o += 1;
                }
                _ => {}
            }
        }
    }
    Ok(c)
}

/// The unwind records of every function of object `obj`, by atom.
pub fn records(p: &Pool, obj: u32) -> Result<HashMap<u32, Frame>> {
    let o = &p.objects[obj as usize];
    let mut out = HashMap::new();
    if let Some(s) = o.sections.iter().find(|s| s.name == "__compact_unwind") {
        let d = o.data(s);
        let at: HashMap<u32, Target> = s.relocs.iter().map(|r| (r.at, r.target)).collect();
        for e in (0..d.len()).step_by(32) {
            let enc = u32_at(d, e + 12);
            let Some((f, 0)) = at.get(&(e as u32)).and_then(|t| p.def(obj, *t)) else { continue };
            let lsda = at.get(&(e as u32 + 24)).and_then(|t| p.def(obj, *t)).map(|l| l.0);
            out.insert(f, Frame { form: Form::Compact(enc), lsda });
        }
    }
    if let Some(s) = o.sections.iter().find(|s| s.name == "__eh_frame") {
        let d = o.data(s);
        let at: HashMap<u32, Target> = s.relocs.iter().map(|r| (r.at, r.target)).collect();
        let mut e = 0;
        while e + 8 <= d.len() {
            let len = u32_at(d, e) as usize;
            if len == 0 {
                break;
            }
            let id = u32_at(d, e + 4) as usize;
            if id != 0 {
                let cie = e + 4 - id;
                if let Some((f, 0)) = at.get(&(e as u32 + 8)).and_then(|t| p.def(obj, *t)) {
                    let mut lsda = None;
                    if common(d, cie)?.lsda {
                        let mut a = e + 24;
                        uleb(d, &mut a);
                        lsda = at.get(&(a as u32)).and_then(|t| p.def(obj, *t)).map(|l| l.0);
                    }
                    out.insert(f, Frame { form: Form::Dwarf { fde: e, cie }, lsda });
                }
            }
            e += 4 + len;
        }
    }
    Ok(out)
}

/// The register rules of Apple's compact "frame" form (x29 and x30 at the top, then pairs below).
fn compact_rules(enc: u32) -> Vec<u8> {
    let mut r = vec![0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2];
    let mut slot = 3;
    for (bit, reg) in [(0x1, 19u8), (0x2, 21), (0x4, 23), (0x8, 25), (0x10, 27), (0x100, 72), (0x200, 74), (0x400, 76), (0x800, 78)] {
        if enc & bit != 0 {
            for reg in [reg, reg + 1] {
                if reg < 64 { r.extend([0x80 | reg, slot]) } else { r.extend([0x05, reg, slot]) }
                slot += 1;
            }
        }
    }
    r
}

/// The `__eh_frame` at `at` for the code atoms in `load` (its length first), then the slots it points at.
pub fn frames<'a>(load: &[(u8, u32)], pool: &dyn Fn(u8) -> &'a Pool, addr: &HashMap<(u8, u32), u64>, at: u64, host: &dyn Fn(&str) -> Option<u64>) -> Result<(Vec<u8>, usize)> {
    let mut out: Vec<u8> = vec![];
    // common records written so far: (pool, object, offset), or (whether it has landing pads) for our own
    let mut commons: HashMap<(u8, u32, usize), usize> = HashMap::new();
    let mut slots: Vec<usize> = vec![]; // places that hold the distance to the personality's slot
    let personality = host("_rust_eh_personality");
    let pad = |v: &mut Vec<u8>, from: usize| {
        while (v.len() - from) % 8 != 0 {
            v.push(0);
        }
        let n = (v.len() - from - 4) as u32;
        v[from..from + 4].copy_from_slice(&n.to_le_bytes());
    };
    for id in load {
        let p = pool(id.0);
        let Some(f) = p.frame(id.1) else { continue };
        let a = &p.atoms[id.1 as usize];
        let (code, len) = (addr[id], a.end - a.start);
        let lsda = f.lsda.and_then(|l| addr.get(&(id.0, l)).copied());
        let (key, rules, has_lsda) = match f.form {
            Form::Compact(enc) if enc & 0x0f00_0000 == 0x0400_0000 => ((u8::MAX, 0, lsda.is_some() as usize), compact_rules(enc), lsda.is_some()),
            Form::Compact(_) => continue, // (a leaf: nothing in it unwinds)
            Form::Dwarf { fde, cie } => {
                let o = &p.objects[a.obj as usize];
                let d = o.data(o.sections.iter().find(|s| s.name == "__eh_frame").unwrap());
                let c = common(d, cie)?;
                let key = (id.0, a.obj, cie);
                if !commons.contains_key(&key) {
                    let from = out.len();
                    out.extend(&d[cie..cie + 4 + u32_at(d, cie) as usize]);
                    if let Some(at) = c.personality {
                        slots.push(from + at - cie);
                    }
                    pad(&mut out, from);
                    commons.insert(key, from);
                }
                let mut r = fde + 24;
                let n = uleb(d, &mut r) as usize;
                (key, d[r + n..fde + 4 + u32_at(d, fde) as usize].to_vec(), c.lsda)
            }
        };
        if key.0 == u8::MAX && !commons.contains_key(&key) {
            let from = out.len();
            out.extend([0; 8]);
            out.push(1);
            if has_lsda {
                out.extend(b"zPLR\0\x01\x78\x1e\x07\x9b\0\0\0\0\x10\x10");
                slots.push(out.len() - 6);
            } else {
                out.extend(b"zR\0\x01\x78\x1e\x01\x10");
            }
            out.extend([0x0c, 31, 0]);
            pad(&mut out, from);
            commons.insert(key, from);
        }
        let from = out.len();
        out.extend([0; 4]);
        out.extend(((from + 4 - commons[&key]) as u32).to_le_bytes());
        out.extend((code.wrapping_sub(at + from as u64 + 8)).to_le_bytes());
        out.extend(len.to_le_bytes());
        if has_lsda {
            out.push(8);
            let here = at + out.len() as u64;
            out.extend(lsda.map_or(0, |l| l.wrapping_sub(here)).to_le_bytes());
        } else {
            out.push(0);
        }
        out.extend(rules);
        pad(&mut out, from);
    }
    out.extend([0; 8]); // (a record of length 0 ends it)
    let len = out.len() - 8;
    if !slots.is_empty() {
        let slot = out.len();
        out.extend(personality.context("the program has no rust_eh_personality")?.to_le_bytes());
        for s in slots {
            out[s..s + 4].copy_from_slice(&((slot - s) as u32).to_le_bytes());
        }
    }
    debug_assert!(out.len() < 8 || u64_at(&out, 0) != 0 || len == 0);
    Ok((out, len))
}
