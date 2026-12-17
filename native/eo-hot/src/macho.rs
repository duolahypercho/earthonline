//! The parts of Mach-O (arm64) a hot swap reads: object files, Rust libraries (archives of
//! objects) and the running program's own symbol table. No dependency, no writing.

use anyhow::{Context, Result, anyhow, bail, ensure};
use std::path::Path;
use std::sync::Arc;

pub const R_UNSIGNED: u8 = 0;
pub const R_SUBTRACTOR: u8 = 1;
pub const R_BRANCH26: u8 = 2;
pub const R_PAGE21: u8 = 3;
pub const R_PAGEOFF12: u8 = 4;
pub const R_GOT_PAGE21: u8 = 5;
pub const R_GOT_PAGEOFF12: u8 = 6;
pub const R_POINTER_TO_GOT: u8 = 7;
pub const R_TLVP_PAGE21: u8 = 8;
pub const R_TLVP_PAGEOFF12: u8 = 9;
pub const R_ADDEND: u8 = 10;

pub fn u16_at(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(d[o..o + 2].try_into().unwrap())
}
pub fn u32_at(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}
pub fn u64_at(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(d[o..o + 8].try_into().unwrap())
}
fn text(d: &[u8]) -> String {
    String::from_utf8_lossy(&d[..d.iter().position(|b| *b == 0).unwrap_or(d.len())]).into_owned()
}

/// What a relocation points at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Target {
    /// index into `Object::symbols`
    Symbol(u32),
    /// an address in the object (a relocation against a section)
    Address(u64),
}

/// One relocation, with its pair (`ADDEND`, `SUBTRACTOR`) folded in.
#[derive(Clone, Copy, Debug)]
pub struct Reloc {
    /// from the section's start
    pub at: u32,
    pub kind: u8,
    pub pcrel: bool,
    /// bytes: 4 or 8
    pub len: u8,
    pub target: Target,
    pub addend: i64,
    /// (`target - minus`) the symbol a `SUBTRACTOR` takes away
    pub minus: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct Section {
    pub segment: String,
    pub name: String,
    pub addr: u64,
    pub size: u64,
    pub align: u32,
    pub flags: u32,
    /// empty for zero-filled sections
    pub data: std::ops::Range<usize>,
    pub relocs: Vec<Reloc>,
}

impl Section {
    /// Zero-filled, thread-local zero-filled.
    pub fn zero(&self) -> bool {
        matches!(self.flags & 0xff, 0x1 | 0xc | 0x12)
    }
    pub fn is(&self, segment: &str, name: &str) -> bool {
        self.segment == segment && self.name == name
    }
    pub fn debug(&self) -> bool {
        self.segment == "__DWARF" || self.segment == "__LD" || self.name == "__eh_frame"
    }
}

#[derive(Clone, Debug)]
pub struct Symbol {
    pub name: String,
    /// 1-based section, 0 for none
    pub section: u8,
    pub value: u64,
    pub kind: u8,
    pub desc: u16,
}

impl Symbol {
    pub fn defined(&self) -> bool {
        self.kind & 0x0e == 0x0e
    }
    pub fn external(&self) -> bool {
        self.kind & 0x01 != 0
    }
}

pub struct Object {
    /// the file (and member) it came from, for messages
    pub name: String,
    pub bytes: Arc<[u8]>,
    /// where the object starts in `bytes`
    pub start: usize,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
}

impl Object {
    pub fn data(&self, s: &Section) -> &[u8] {
        &self.bytes[self.start + s.data.start..self.start + s.data.end]
    }

    pub fn parse(name: String, bytes: Arc<[u8]>, start: usize, end: usize) -> Result<Self> {
        let d = &bytes[start..end];
        ensure!(d.len() > 32 && u32_at(d, 0) == 0xfeed_facf && u32_at(d, 4) == 0x0100_000c, "{name}: not a 64-bit arm64 Mach-O");
        let (mut sections, mut symbols) = (vec![], vec![]);
        let mut rel: Vec<(usize, usize)> = vec![];
        let mut o = 32;
        for _ in 0..u32_at(d, 16) {
            let (cmd, size) = (u32_at(d, o), u32_at(d, o + 4) as usize);
            match cmd {
                0x19 => {
                    for i in 0..u32_at(d, o + 64) as usize {
                        let s = o + 72 + 80 * i;
                        let (off, size, flags) = (u32_at(d, s + 48) as usize, u64_at(d, s + 40), u32_at(d, s + 64));
                        let zero = matches!(flags & 0xff, 0x1 | 0xc | 0x12);
                        sections.push(Section {
                            name: text(&d[s..s + 16]),
                            segment: text(&d[s + 16..s + 32]),
                            addr: u64_at(d, s + 32),
                            size,
                            align: u32_at(d, s + 52),
                            flags,
                            data: if zero { 0..0 } else { off..off + size as usize },
                            relocs: vec![],
                        });
                        rel.push((u32_at(d, s + 56) as usize, u32_at(d, s + 60) as usize));
                    }
                }
                0x2 => {
                    let (sym, n, strings) = (u32_at(d, o + 8) as usize, u32_at(d, o + 12) as usize, u32_at(d, o + 16) as usize);
                    symbols.reserve(n);
                    for i in 0..n {
                        let s = sym + 16 * i;
                        let at = strings + u32_at(d, s) as usize;
                        let end = at + d[at..].iter().position(|b| *b == 0).unwrap_or(0);
                        symbols.push(Symbol { name: String::from_utf8_lossy(&d[at..end]).into_owned(), kind: d[s + 4], section: d[s + 5], desc: u16_at(d, s + 6), value: u64_at(d, s + 8) });
                    }
                }
                _ => {}
            }
            o += size;
        }
        for (s, (off, n)) in sections.iter_mut().zip(rel) {
            if s.segment == "__DWARF" {
                continue;
            }
            let data = &d[s.data.clone()];
            s.relocs = relocs(&d[off..off + 8 * n], data).with_context(|| format!("{name}: {},{}", s.segment, s.name))?;
        }
        Ok(Object { name, bytes: bytes.clone(), start, sections, symbols })
    }
}

fn relocs(d: &[u8], data: &[u8]) -> Result<Vec<Reloc>> {
    let mut out: Vec<Reloc> = Vec::with_capacity(d.len() / 8);
    let (mut addend, mut minus) = (None, None);
    for r in d.chunks_exact(8) {
        let (at, info) = (u32_at(r, 0), u32_at(r, 4));
        let (num, pcrel, len, ext, kind) = (info & 0xff_ffff, info >> 24 & 1 == 1, 1u8 << (info >> 25 & 3), info >> 27 & 1 == 1, (info >> 28) as u8);
        if at >> 31 == 1 {
            bail!("a scattered relocation");
        }
        match kind {
            R_ADDEND => {
                addend = Some((((num << 8) as i32) >> 8) as i64);
                continue;
            }
            R_SUBTRACTOR => {
                ensure!(ext, "a subtractor against a section");
                minus = Some(num);
                continue;
            }
            _ => {}
        }
        let held = match (kind, len) {
            (R_UNSIGNED, 8) => u64_at(data, at as usize) as i64,
            (R_UNSIGNED, 4) => u32_at(data, at as usize) as i32 as i64,
            (R_POINTER_TO_GOT, 4) => u32_at(data, at as usize) as i32 as i64,
            _ => 0,
        };
        let (target, add) = if ext { (Target::Symbol(num), held) } else { (Target::Address(held as u64), 0) };
        if !ext && kind != R_UNSIGNED {
            bail!("relocation kind {kind} against a section");
        }
        out.push(Reloc { at, kind, pcrel, len, target, addend: addend.take().unwrap_or(0) + add, minus: minus.take() });
    }
    out.sort_by_key(|r| r.at);
    Ok(out)
}

/// The objects in a file: one `.o`, or the members of an `.rlib` / `.a`.
pub fn objects(path: &Path) -> Result<Vec<Object>> {
    let bytes: Arc<[u8]> = std::fs::read(path).with_context(|| path.display().to_string())?.into();
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if !bytes.starts_with(b"!<arch>\n") {
        let end = bytes.len();
        return Ok(vec![Object::parse(name, bytes, 0, end)?]);
    }
    let mut out = vec![];
    let mut o = 8;
    while o + 60 <= bytes.len() {
        let field = |a: usize, b: usize| String::from_utf8_lossy(&bytes[o + a..o + b]).trim().to_string();
        let (id, size) = (field(0, 16), field(48, 58).parse::<usize>().map_err(|_| anyhow!("{name}: a broken archive"))?);
        let (mut from, to) = (o + 60, o + 60 + size);
        let mut member = id.trim_end_matches('/').to_string();
        if let Some(n) = id.strip_prefix("#1/") {
            let n: usize = n.parse()?;
            member = text(&bytes[from..from + n]);
            from += n;
        }
        if to - from > 32 && u32_at(&bytes, from) == 0xfeed_facf {
            out.push(Object::parse(format!("{name}({member})"), bytes.clone(), from, to)?);
        }
        o = to + (to & 1);
    }
    Ok(out)
}

/// The addresses (before the slide) of the program's own symbols, and the object files it was linked from.
pub struct Program {
    /// (name, link address, whether other files knew it too)
    pub symbols: Vec<(String, u64, bool)>,
    pub objects: Vec<String>,
    /// what it takes from system libraries
    pub imports: Vec<String>,
    /// its code: (link address, bytes)
    pub code: (u64, Vec<u8>),
    /// the link address of its header
    pub base: u64,
    /// the size of its image in memory, from `base`
    pub size: u64,
}

pub fn program(path: &Path) -> Result<Program> {
    let bytes: Arc<[u8]> = std::fs::read(path).with_context(|| path.display().to_string())?.into();
    let end = bytes.len();
    let d = bytes.clone();
    let mut segments = vec![];
    let mut o = 32;
    for _ in 0..u32_at(&d, 16) {
        if u32_at(&d, o) == 0x19 {
            segments.push((text(&d[o + 8..o + 24]), u64_at(&d, o + 24), u64_at(&d, o + 32)));
        }
        o += u32_at(&d, o + 4) as usize;
    }
    let base = segments.iter().find(|s| s.0 == "__TEXT").context("no __TEXT")?.1;
    let size = segments.iter().filter(|s| s.0 != "__PAGEZERO").map(|s| s.1 + s.2).max().unwrap_or(base) - base;
    let p = Object::parse(path.display().to_string(), bytes, 0, end)?;
    let s = p.sections.iter().find(|s| s.is("__TEXT", "__text")).context("no code")?;
    let code = (s.addr, p.data(s).to_vec());
    let (mut symbols, mut objects, mut imports) = (vec![], vec![], vec![]);
    for s in p.symbols {
        if s.kind & 0xe0 != 0 {
            if s.kind == 0x66 {
                objects.push(s.name);
            }
        } else if s.defined() {
            // (what the linker made private to the program was shared between its files)
            let shared = s.kind & 0x11 != 0;
            symbols.push((s.name, s.value, shared));
        } else {
            imports.push(s.name);
        }
    }
    Ok(Program { symbols, objects, imports, code, base, size })
}

impl Program {
    /// The instruction at a link address.
    pub fn word(&self, at: u64) -> Option<u32> {
        let o = at.checked_sub(self.code.0)? as usize;
        self.code.1.get(o..o + 4).map(|b| u32_at(b, 0))
    }
}
