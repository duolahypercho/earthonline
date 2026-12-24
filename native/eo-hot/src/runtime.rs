//! The loader inside the game: puts a swap the tool laid out into memory and branches the old
//! functions to it. Call [`Loader::poll`] between two frames.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const PAGE: usize = 16384;
/// Memory kept free for swapped code and constants, near enough for the code to reach the program.
const ROOM: usize = 256 << 20;
/// Room for far branches inside the program's own code, where every function reaches it (12 bytes each).
const ISLAND: usize = 2 << 20;

#[repr(C, align(16384))]
struct Island([u32; ISLAND / 4]);
#[used]
#[unsafe(link_section = "__TEXT,__hot")]
static ISLAND_AT: Island = Island([0xd420_0000; ISLAND / 4]); // (brk)

#[allow(non_camel_case_types)]
type kern_return_t = c_int;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_remap(target: u32, at: *mut u64, size: u64, mask: u64, flags: c_int, src: u32, from: u64, copy: c_int, cur: *mut c_int, max: *mut c_int, inherit: u32) -> kern_return_t;
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
    fn _dyld_get_image_vmaddr_slide(i: u32) -> isize;
    fn _dyld_get_image_header(i: u32) -> *const c_void;
}

/// The unwind tables of the code loaded so far: (code, its length, `__eh_frame`, its length).
static FRAMES: Mutex<Vec<(usize, usize, usize, usize)>> = Mutex::new(vec![]);

#[repr(C)]
struct UnwindSections {
    base: usize,
    dwarf: usize,
    dwarf_len: usize,
    compact: usize,
    compact_len: usize,
}

unsafe extern "C" fn find_frames(addr: usize, out: *mut UnwindSections) -> c_int {
    let Ok(all) = FRAMES.lock() else { return 0 };
    match all.iter().find(|(c, n, ..)| (*c..*c + *n).contains(&addr)) {
        Some((c, _, d, n)) => {
            // SAFETY: libunwind passes a valid place for the answer.
            unsafe { *out = UnwindSections { base: *c, dwarf: *d, dwarf_len: *n, compact: 0, compact_len: 0 } };
            1
        }
        None => 0,
    }
}

/// Replace bytes of code that other threads may run: each page is written as a copy, then put in
/// the old one's place in one step.
fn write_code(writes: &[(usize, Vec<u8>)]) -> Result<()> {
    let mut pages: std::collections::BTreeMap<usize, Vec<(usize, &[u8])>> = Default::default();
    for (at, bytes) in writes {
        let mut done = 0;
        while done < bytes.len() {
            let a = at + done;
            let n = (PAGE - a % PAGE).min(bytes.len() - done);
            pages.entry(a / PAGE * PAGE).or_default().push((a % PAGE, &bytes[done..done + n]));
            done += n;
        }
    }
    for (page, parts) in pages {
        // SAFETY: a fresh page gets the old one's bytes and the changes, and then takes its address.
        unsafe {
            let copy = libc::mmap(std::ptr::null_mut(), PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0);
            ensure!(copy != libc::MAP_FAILED, "no memory for a page of code");
            std::ptr::copy_nonoverlapping(page as *const u8, copy as *mut u8, PAGE);
            for (o, b) in parts {
                std::ptr::copy_nonoverlapping(b.as_ptr(), (copy as *mut u8).add(o), b.len());
            }
            ensure!(libc::mprotect(copy, PAGE, libc::PROT_READ | libc::PROT_EXEC) == 0, "the page cannot become code: {}", std::io::Error::last_os_error());
            sys_icache_invalidate(copy, PAGE);
            let (mut at, mut cur, mut max) = (page as u64, 0, 0);
            // VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, VM_INHERIT_COPY
            let k = mach_vm_remap(mach_task_self_, &mut at, PAGE as u64, 0, 0x4000, mach_task_self_, copy as u64, 0, &mut cur, &mut max, 1);
            libc::munmap(copy, PAGE);
            ensure!(k == 0 && cur & libc::PROT_EXEC != 0, "the page of code was not taken (mach error {k}, protection {cur})");
            sys_icache_invalidate(page as *mut c_void, PAGE);
        }
    }
    Ok(())
}

/// A swap that is in memory: what each old function's first instruction becomes.
struct Code {
    entries: Vec<(usize, u32)>,
    marks: usize,
    functions: Vec<String>,
    /// those called ahead of a job ([`Loader::unmark`]): what built the side's pipelines
    earlier: std::collections::BTreeSet<String>,
}

impl Code {
    /// The functions called since the marks were set, and the others.
    fn called(&self) -> (Vec<String>, Vec<String>) {
        // SAFETY: the code's own marks, one byte a function; other threads may write them.
        let mark = |k: usize| unsafe { ((self.marks + k) as *const u8).read_volatile() };
        let (a, b): (Vec<_>, Vec<_>) = self.functions.iter().enumerate().partition(|(k, _)| mark(*k) == 0);
        (a.into_iter().map(|x| x.1.clone()).collect(), b.into_iter().map(|x| x.1.clone()).collect())
    }

    fn unmark(&mut self) {
        // SAFETY: the code's own marks, one byte a function.
        unsafe { std::ptr::write_bytes(self.marks as *mut u8, 1, self.functions.len()) };
    }
}

pub struct Loader {
    dir: PathBuf,
    room: usize,
    last: u64,
    loaded: bool,
    /// sides of A/B jobs, by the folder they came from
    sides: HashMap<PathBuf, Code>,
    side: Option<PathBuf>,
    /// the program's own first instructions where a side in force has another
    own: Vec<(usize, u32)>,
    /// the last swap, until `<dir>/called.json` says what of it the program has called
    fresh: Option<(Code, Instant)>,
}

/// How long a swap's functions have to be called before the answer says which were not.
const CALLED_AFTER: Duration = Duration::from_millis(1500);

/// What a swap did, for the log.
pub struct Done {
    pub functions: usize,
    pub bytes: usize,
    pub what: String,
}

/// Reserve the memory new code goes to. Call it first thing in `main`: code reaches 4 GB, and a loaded
/// world fills all of that. `None` when there is no place near enough.
pub fn reserve() -> Option<usize> {
    static AT: OnceLock<Option<usize>> = OnceLock::new();
    *AT.get_or_init(|| {
        // SAFETY: the program's own image is the first; the reserved memory is ours.
        let header = unsafe { _dyld_get_image_header(0) as usize };
        // (code reaches 4 GB; the system puts the memory elsewhere when a place is taken)
        for step in 1..24 {
            let at = unsafe { libc::mmap((header + step * (128 << 20)) as *mut c_void, ROOM, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
            if at == libc::MAP_FAILED {
                return None;
            }
            if (at as usize).abs_diff(header) + ROOM < 4 << 30 {
                return Some(at as usize);
            }
            unsafe { libc::munmap(at, ROOM) };
        }
        None
    })
}

impl Loader {
    /// Take the reserved memory and write `<dir>/room.json` for the tool.
    pub fn new(dir: &Path) -> Result<Self> {
        Self::for_host(dir, false)
    }

    /// Set only by the host that excludes the independent gameplay library
    /// from its own compilation. An ordinary engine still checks every type.
    pub fn for_host(dir: &Path, resident: bool) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        // SAFETY: the program's own image is the first.
        let slide = unsafe { _dyld_get_image_vmaddr_slide(0) };
        let room = reserve().context("no free memory near the program")?;
        // SAFETY: libunwind's documented way to describe code made at run time; the function lives as long as the program.
        unsafe {
            let add = libc::dlsym(libc::RTLD_DEFAULT, c"__unw_add_find_dynamic_unwind_sections".as_ptr());
            ensure!(!add.is_null(), "this macOS has no __unw_add_find_dynamic_unwind_sections");
            let add: unsafe extern "C" fn(unsafe extern "C" fn(usize, *mut UnwindSections) -> c_int) -> c_int = std::mem::transmute(add);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                add(find_frames);
            });
        }
        let _ = std::fs::remove_file(dir.join("swap.json"));
        let island = (&raw const ISLAND_AT) as usize;
        let v = json!({ "pid": std::process::id(), "resident": resident, "slide": slide, "at": room, "len": ROOM, "used": 0, "island": island, "island_len": ISLAND, "island_used": 0 });
        write(&dir.join("room.json"), &v)?;
        Ok(Loader { dir: dir.to_path_buf(), room, last: 0, loaded: false, sides: HashMap::new(), side: None, own: vec![], fresh: None })
    }

    /// Install the pending code. A CPU-only patch completes here. Return the
    /// work that needs the renderer to rebuild or report a failure.
    pub fn poll(&mut self) -> Option<Result<Done>> {
        if let Some((code, _)) = self.fresh.take_if(|(_, since)| since.elapsed() > CALLED_AFTER) {
            let (called, not) = code.called();
            let _ = write(&self.dir.join("called.json"), &json!({ "id": self.last, "called": called, "not_called": not }));
        }
        let file = self.dir.join("swap.json");
        if !file.exists() {
            return None;
        }
        self.loaded = false;
        let dir = self.dir.clone();
        let r = self.show(None).and_then(|_| self.load_plan(&dir)).and_then(|(code, done, reuse)| {
            self.loaded = true;
            put(&code.entries)?;
            self.fresh = Some((code, Instant::now()));
            Ok((done, reuse))
        });
        let _ = std::fs::remove_file(&file);
        match r {
            Ok((done, true)) => {
                eprintln!("live swap: {} functions, GPU pipelines retained: {}", done.functions, done.what);
                self.receipt(&Ok(done), true);
                None
            }
            other => Some(other.map(|(done, _)| done)),
        }
    }

    /// Put a side's code in force (`eo-hot link --side`), or the program's own with `None`.
    pub fn show(&mut self, side: Option<&Path>) -> Result<()> {
        if self.side.as_deref() == side {
            return Ok(());
        }
        put(&std::mem::take(&mut self.own))?;
        self.side = None;
        let Some(dir) = side else { return Ok(()) };
        if !self.sides.contains_key(dir) {
            let (code, _, _) = self.load_plan(dir)?;
            self.sides.insert(dir.to_path_buf(), code);
        }
        let code = &self.sides[dir];
        // SAFETY: functions of the program (`load` looked at each).
        self.own = code.entries.iter().map(|(at, _)| (*at, unsafe { (*at as *const u32).read() })).collect();
        self.side = Some(dir.to_path_buf());
        put(&code.entries)
    }

    /// Start counting a side's calls for a job; those since the last job ended built its pipelines.
    pub fn unmark(&mut self, side: &Path) {
        if let Some(c) = self.sides.get_mut(side) {
            let ahead = c.called().0;
            c.earlier.extend(ahead);
            c.unmark();
        }
    }

    /// A side's functions at the end of a job: those called since [`Loader::unmark`], those that
    /// only built its pipelines, and those that never ran. The next job counts from here.
    pub fn take_called(&mut self, side: &Path) -> [Vec<String>; 3] {
        let Some(c) = self.sides.get_mut(side) else { return Default::default() };
        let (called, not) = c.called();
        let (built, never) = not.into_iter().partition(|f| c.earlier.contains(f));
        c.unmark();
        [called, built, never]
    }

    /// Tell the tool (`<dir>/applied.json`). `loaded`: whether the new code is in, also when something after it failed.
    pub fn answer(&self, r: &Result<Done>) {
        self.receipt(r, false)
    }

    fn receipt(&self, r: &Result<Done>, reused_pipelines: bool) {
        let v = match r {
            Ok(d) => json!({ "id": self.last, "ok": true, "functions": d.functions, "bytes": d.bytes, "reused_pipelines": reused_pipelines }),
            Err(e) => json!({ "id": self.last, "ok": false, "loaded": self.loaded, "error": format!("{e:#}") }),
        };
        let _ = write(&self.dir.join("applied.json"), &v);
    }

    /// Put a swap into memory. Nothing calls it yet.
    fn load_plan(&mut self, dir: &Path) -> Result<(Code, Done, bool)> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("swap.json"))?)?;
        let num = |v: &Value| v.as_u64().context("a broken swap.json");
        self.last = num(&v["id"])?;
        ensure!(v["pid"] == json!(std::process::id()), "this swap was made for another process");
        let bytes = std::fs::read(dir.join(v["bytes"].as_str().context("bytes")?))?;
        let list = |k: &str| v[k].as_array().cloned().unwrap_or_default();

        // the imports first: a missing one must leave nothing half done
        let mut fills = vec![];
        for i in list("imports") {
            let name = i[1].as_str().context("an import")?;
            let c = CString::new(name.strip_prefix('_').unwrap_or(name))?;
            // SAFETY: a plain lookup.
            let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c.as_ptr() as *const c_char) } as usize;
            ensure!(p != 0, "{name} is in no library the program has loaded");
            fills.push((num(&i[0])? as usize, p.wrapping_add_signed(i[2].as_i64().unwrap_or(0) as isize)));
        }
        let (mut code, mut total) = (vec![], 0);
        for b in list("blocks") {
            let (at, from, len, exec) = (num(&b[0])? as usize, num(&b[1])? as usize, num(&b[2])? as usize, b[3] == json!(true));
            ensure!(at >= self.room && at + len <= self.room + ROOM && at % PAGE == 0, "a block outside the reserved memory");
            let n = len.next_multiple_of(PAGE);
            // SAFETY: inside the memory reserved in `new`, in pages no earlier swap used.
            unsafe {
                ensure!(libc::mprotect(at as *mut c_void, n, libc::PROT_READ | libc::PROT_WRITE) == 0, "{}", std::io::Error::last_os_error());
                std::ptr::copy_nonoverlapping(bytes.get(from..from + len).context("swap.bin is short")?.as_ptr(), at as *mut u8, len);
                for (slot, p) in fills.iter().filter(|(s, _)| (at..at + len).contains(s)) {
                    (*slot as *mut usize).write_unaligned(*p);
                }
            }
            if exec {
                code.push((at, n));
            }
            total += len;
        }
        for (at, n) in code {
            // SAFETY: as above; from here on the pages are read and run only.
            unsafe {
                ensure!(libc::mprotect(at as *mut c_void, n, libc::PROT_READ | libc::PROT_EXEC) == 0, "{}", std::io::Error::last_os_error());
                sys_icache_invalidate(at as *mut c_void, n);
            }
        }
        let f = &v["frames"];
        if f.is_null() {
            // (only shader texts changed: nothing to load)
            return Ok((Code { entries: vec![], marks: 0, functions: vec![], earlier: Default::default() }, Done { functions: 0, bytes: 0, what: v["what"].as_str().unwrap_or("").to_string() }, false));
        }
        FRAMES.lock().unwrap().push((num(&f[0])? as usize, num(&f[1])? as usize, num(&f[2])? as usize, num(&f[3])? as usize));

        // the far branches, then every old function's first instruction
        let mut far = vec![];
        for b in list("island") {
            let (at, from, len) = (num(&b[0])? as usize, num(&b[1])? as usize, num(&b[2])? as usize);
            let island = (&raw const ISLAND_AT) as usize;
            ensure!(at >= island && at + len <= island + ISLAND, "a far branch outside its place");
            far.push((at, bytes.get(from..from + len).context("swap.bin is short")?.to_vec()));
        }
        let mut entries = vec![];
        for b in list("branches") {
            let (at, to) = (num(&b[0])? as usize, num(&b[1])? as usize);
            let d = to as i64 - at as i64;
            if d.unsigned_abs() >= 128 << 20 {
                bail!("a function out of the far branches' reach");
            }
            // (an old function starts as the program file says, or with the branch of an earlier swap)
            // SAFETY: the address is in the program's code, or in code a swap loaded.
            let has = match b[2].as_u64() {
                Some(_) => unsafe { (at as *const u32).read() },
                None => {
                    ensure!((self.room..self.room + ROOM).contains(&at), "a function that is nowhere");
                    0
                }
            };
            let island = (&raw const ISLAND_AT) as usize;
            let jumps_to = at.wrapping_add_signed(((((has & 0x03ff_ffff) << 6) as i32) >> 4) as isize);
            let branched = has >> 26 == 5 && (island..island + ISLAND).contains(&jumps_to);
            ensure!(b[2].as_u64().is_none_or(|w| w == has as u64 || branched), "the function at {at:#x} is not the one the swap was made for; nothing was changed");
            entries.push((at, 0x1400_0000u32 | (d >> 2) as u32 & 0x03ff_ffff));
        }
        write_code(&far)?;
        let functions: Vec<String> = list("functions").iter().filter_map(|n| n.as_str().map(str::to_string)).collect();
        let done = Done { functions: functions.len(), bytes: total, what: v["what"].as_str().unwrap_or("").to_string() };
        Ok((Code { entries, marks: num(&v["marks"])? as usize, functions, earlier: Default::default() }, done, v["reuse_pipelines"] == true))
    }
}

fn put(entries: &[(usize, u32)]) -> Result<()> {
    write_code(&entries.iter().map(|(at, i)| (*at, i.to_le_bytes().to_vec())).collect::<Vec<_>>())
}

fn write(path: &Path, v: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)?)?;
    Ok(std::fs::rename(&tmp, path)?)
}
