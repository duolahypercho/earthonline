// Earth Online change. Apple's compiler runs in a process of its own, one for this
// process. It goes away in two cases: it runs out of memory with several large texts in
// it ("Failed to allocate segment from range group - out of space"), or it aborts on a
// large fragment shader (macOS 27.2: a fatal error while it writes the machine code;
// which ones hangs on chance, most of them discard). Either way every build in flight
// fails with the same "interrupted connection": the words do not say which it was.
//
// So (`Care`):
// - large texts share a budget of bytes, so that the compiler is less likely to run out;
//   small ones build beside them.
// - a build that was interrupted is built again, a few at a time (`AGAIN_AT_ONCE`).
// - one that is interrupted again is built with every other build kept out, up to twice.
//   The second of those meets a compiler that started after the first went away, with
//   nothing else in it. Only when that one goes away too is it this shader the compiler
//   refuses: it is then built optimised for size, which takes another way through the
//   same compiler, and its label is remembered. A memory failure never gets there.
//
// `EO_COMPILER_CARE=0` goes back to what was here before (no budget, one retry alone
// and then for size), `EO_COMPILE_BUDGET_MB` sets the budget (0: no budget).
//
// Metal remembers the failure with the function object and answers the same
// one again without compiling, so each further attempt needs function objects
// of its own (`fresh`): otherwise every bystander looks refused. A new library
// is not enough: from the same text Metal hands out the same function object
// (seen on macOS 27.2: it fails again in 0.0 s). So a `fresh` attempt compiles
// a text no attempt has had before, the shader plus a comment (`as_compiled`):
// the code is the same, and Apple's own cache still knows it.
use core::{
    cell::{Cell, RefCell},
    sync::atomic::{AtomicU64, Ordering},
};
use std::{
    borrow::Cow,
    collections::HashSet,
    format,
    string::{String, ToString as _},
    sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock},
    time::{Duration, Instant},
    vec::Vec,
};

/// Metal text from this many bytes on counts against the budget.
const LARGE: usize = 1 << 20;
/// Bytes of large Metal text that compile at once, by default: six of the city's largest
/// draw shaders (4.5 MB). One text larger than the budget compiles with no other large one.
const BUDGET: usize = 27 << 20;
/// Interrupted builds that are built again at once.
const AGAIN_AT_ONCE: usize = 3;
/// Shaders the compiler takes once these functions of theirs are not inlined (label and
/// functions, the smallest set found): the same code, at the price of a call. For the
/// fragment stage of these labels and no other. `EO_COMPILER_NOINLINE=0` leaves their text
/// as naga wrote it.
const NOINLINE: [(&str, &[&str]); 4] = [
    // Keep the ordered shader's radiance computation separate from Metal's
    // source-over epilogue, as in the replay of a stored strand texel.
    ("hero-strands-ordered", &["strand_fringe_eval"]),
    ("agent-people-receiver", &["lk_shadow"]),
    ("prop-receiver-fade", &["look_light"]),
    ("city-old-light-landmark", &["look_light"]),
];
/// The label a variant was made from: the text of a settled, near or lamps build of a shader
/// takes the shader's `NOINLINE` rule.
fn base(label: &str) -> &str {
    [" settled", "-lamps", "-near"].iter().fold(label, |label, end| label.strip_suffix(end).unwrap_or(label))
}
/// Shaders that end the compiler every time as naga wrote them ("Failed to encode.", macOS
/// 27.2; each compiled by itself outside the game) and build for size: with `NOINLINE`
/// switched off they are built for size from the first try, so that they take no build down
/// with them. `EO_COMPILER_KNOWN=0` asks for them as written then (a later macOS).
const KNOWN: [&str; 2] = ["agent-people-receiver", "prop-receiver-fade"];
/// Waited before each build that runs alone, so that the compiler is up again and Metal's own
/// repeats of what failed before are over (it repeats a request: deaths 0.4 to 2.4 s apart).
const SETTLE: Duration = Duration::from_secs(3);

/// A count shared between threads: taken up to a limit, and given back.
struct Gate {
    held: Mutex<usize>,
    /// Builds that wait in `take`: `take_last` lets them all go first.
    waiting: core::sync::atomic::AtomicUsize,
    freed: Condvar,
    limit: usize,
}

impl Gate {
    fn new(limit: usize) -> Self {
        Self { held: Mutex::new(0), waiting: Default::default(), freed: Condvar::new(), limit }
    }

    /// Wait until `n` more fits, or nothing is held, and take it.
    fn take(&self, n: usize) {
        let mut held = lock(&self.held);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        while *held > 0 && *held + n > self.limit {
            held = self.freed.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        *held += n;
        self.freed.notify_all();
    }

    /// `take` of the lowest rank: after every build that waits for room.
    fn take_last(&self, n: usize) {
        let mut held = lock(&self.held);
        while self.waiting.load(Ordering::Relaxed) > 0 || (*held > 0 && *held + n > self.limit) {
            held = self.freed.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
        *held += n;
    }

    /// Take `n` whatever is held.
    fn add(&self, n: usize) {
        *lock(&self.held) += n;
    }

    fn give(&self, n: usize) {
        *lock(&self.held) -= n;
        self.freed.notify_all();
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One attempt that runs: its number, label and bytes of large text.
struct Flight {
    id: u64,
    label: String,
    bytes: usize,
}

struct Care {
    /// `false`: as before `Care`.
    on: bool,
    /// Built for size from the first try (`KNOWN`).
    known: &'static [&'static str],
    settle: Duration,
    builds: RwLock<()>,
    again: Gate,
    /// `None`: no budget.
    large: Option<Gate>,
    refused: Mutex<Option<HashSet<String>>>,
    flights: Mutex<(u64, Vec<Flight>)>,
    /// When the last attempt ended.
    ended: Mutex<Instant>,
}

/// The attempt on this thread; drops with it and gives its bytes back.
struct Attempt {
    care: &'static Care,
    id: u64,
    before: Option<(&'static Care, u64, usize)>,
}

std::thread_local! {
    static FOR_SIZE: Cell<bool> = const { Cell::new(false) };
    static FRESH: Cell<bool> = const { Cell::new(false) };
    /// Whether the last pipeline built on this thread was built for size.
    static BUILT_SMALL: Cell<bool> = const { Cell::new(false) };
    /// The attempt that runs here: its `Care`, its number and the bytes it holds.
    static HERE: RefCell<Option<(&'static Care, u64, usize)>> = const { RefCell::new(None) };
}

impl Drop for Attempt {
    fn drop(&mut self) {
        let here = HERE.with(|h| h.replace(self.before));
        if let (Some((_, _, bytes)), Some(large)) = (here, &self.care.large) {
            if bytes > 0 {
                large.give(bytes);
            }
        }
        lock(&self.care.flights).1.retain(|f| f.id != self.id);
        *lock(&self.care.ended) = Instant::now();
    }
}

/// The build on this thread has a Metal text of `bytes` to compile. Waits while the large
/// texts in flight fill the budget; a build that already holds one never waits (so no two
/// builds wait for each other).
pub(super) fn text(bytes: usize) {
    if bytes < LARGE {
        return;
    }
    let Some((care, id, held)) = HERE.with(|h| *h.borrow()) else {
        return;
    };
    let Some(large) = &care.large else {
        return;
    };
    if held == 0 {
        large.take(bytes);
    } else {
        large.add(bytes);
    }
    HERE.with(|h| *h.borrow_mut() = Some((care, id, held + bytes)));
    if let Some(flight) = lock(&care.flights).1.iter_mut().find(|f| f.id == id) {
        flight.bytes += bytes;
    }
}

/// Whether the build on this thread asks for small code (its fragment or
/// compute stage; vertex stages stay as they are, for equal positions).
pub(super) fn for_size() -> bool {
    FOR_SIZE.get()
}

/// Whether the build on this thread follows an interrupted one: no library
/// kept from before may serve it.
pub(super) fn fresh() -> bool {
    FRESH.get()
}

/// The Metal text to hand to the compiler for `source` on this thread: as it is, and in a
/// `fresh` attempt with a comment of its own at the end. Keys and kept files take `source`.
pub(super) fn as_compiled(source: &str) -> Cow<'_, str> {
    static AGAIN: AtomicU64 = AtomicU64::new(0);
    if !fresh() {
        return Cow::Borrowed(source);
    }
    Cow::Owned(format!("{source}\n// again {}\n", AGAIN.fetch_add(1, Ordering::Relaxed)))
}

fn noinline_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_COMPILER_NOINLINE").map_or(true, |v| v.trim() != "0"))
}

/// The fragment stage's Metal text of `label` with `NOINLINE` applied.
pub(super) fn noinline(label: Option<&str>, source: String) -> String {
    // These full material variants can lose the compiler even on the last
    // isolated retry. Keep the ordinary fragment and every vertex unchanged.
    if let Some(name @ ("agent-opaque" | "agent-car-receiver" | "agent-opaque-car-rt" | "draw-opaque-special" | "draw-opaque-rt-special")) = label {
        if for_size() && noinline_on() {
            return keep_out(name, source, &["look_light"]);
        }
    }
    let rule = NOINLINE.iter().find(|(l, _)| label.map(base) == Some(*l) && noinline_on());
    match rule {
        Some((label, names)) => keep_out(label, source, names),
        None => source,
    }
}

/// `source` with the definition of each of `names` marked never to be inlined. naga writes a
/// definition's first line unindented and ending in the name and `(`.
fn keep_out(label: &str, mut source: String, names: &[&str]) -> String {
    for name in names {
        let head = format!(" {name}(\n");
        let at = source.match_indices(&head).map(|(i, _)| source[..i].rfind('\n').map_or(0, |n| n + 1)).find(|&start| !source[start..].starts_with(' '));
        match at {
            Some(start) => source.insert_str(start, "__attribute__((noinline)) "),
            None => std::eprintln!("shader {label:?}: no function {name} to keep out of line"),
        }
    }
    source
}

fn with<T>(flag: &'static std::thread::LocalKey<Cell<bool>>, build: impl FnOnce() -> T) -> T {
    struct Restore(&'static std::thread::LocalKey<Cell<bool>>, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(flag, flag.replace(true));
    build()
}

impl Care {
    fn new(on: bool, budget: usize) -> Self {
        Self {
            on,
            known: &[],
            settle: SETTLE,
            builds: RwLock::new(()),
            again: Gate::new(AGAIN_AT_ONCE),
            large: (on && budget > 0).then(|| Gate::new(budget)),
            refused: Mutex::new(None),
            flights: Mutex::new((0, Vec::new())),
            ended: Mutex::new(Instant::now()),
        }
    }

    fn from_launch() -> Self {
        let on = std::env::var("EO_COMPILER_CARE").map_or(true, |v| v.trim() != "0");
        let budget = std::env::var("EO_COMPILE_BUDGET_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let known = on && std::env::var("EO_COMPILER_KNOWN").map_or(true, |v| v.trim() != "0");
        let known: &[&str] = if known && !noinline_on() { &KNOWN } else { &[] };
        Self { known, ..Self::new(on, budget.map_or(BUDGET, |mb| mb << 20)) }
    }

    fn attempt<R>(&'static self, label: &str, build: impl FnOnce() -> R) -> R {
        let id = {
            let mut flights = lock(&self.flights);
            flights.0 += 1;
            let id = flights.0;
            flights.1.push(Flight { id, label: label.to_string(), bytes: 0 });
            id
        };
        let before = HERE.with(|h| h.replace(Some((self, id, 0))));
        let _attempt = Attempt { care: self, id, before };
        build()
    }

    fn aside<R>(&self, bytes: usize, work: impl FnOnce() -> R) -> R {
        // (the order of a build, so that no two wait for each other)
        let _shared = self.builds.read().unwrap_or_else(PoisonError::into_inner);
        let large = self.large.as_ref().filter(|_| bytes >= LARGE);
        if let Some(large) = large {
            large.take_last(bytes);
        }
        let done = work();
        if let Some(large) = large {
            large.give(bytes);
        }
        done
    }

    /// The large texts in flight, largest first, for the log.
    fn in_flight(&self) -> String {
        let flights = lock(&self.flights);
        let mut large: Vec<_> = flights.1.iter().filter(|f| f.bytes > 0).collect();
        large.sort_by(|a, b| b.bytes.cmp(&a.bytes));
        let total: usize = large.iter().map(|f| f.bytes).sum();
        let names: Vec<_> = large.iter().map(|f| format!("{:?} {:.1}", f.label, f.bytes as f64 / 1e6)).collect();
        format!("{} builds, {} with large text ({:.1} MB): {}", flights.1.len(), large.len(), total as f64 / 1e6, names.join(", "))
    }

    /// Whether nothing has been in flight for `long`.
    fn quiet(&self, long: Duration) -> bool {
        lock(&self.flights).1.is_empty() && lock(&self.ended).elapsed() >= long
    }

    /// The next build of `label` is made as asked again.
    fn forgive(&self, label: &str) {
        if let Some(refused) = lock(&self.refused).as_mut() {
            refused.remove(label);
        }
    }

    fn compile<T, E>(
        &'static self,
        label: &str,
        mut build: impl FnMut() -> Result<T, E>,
        message: impl Fn(&E) -> Option<&str>,
    ) -> Result<T, E> {
        let interrupted = |result: &Result<T, E>| {
            result.as_ref().err().and_then(&message).is_some_and(|s| {
                s.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || s.contains("interrupted connection")
            })
        };
        let small = self.known.contains(&label)
            || !label.is_empty() && lock(&self.refused).as_ref().is_some_and(|r| r.contains(label));
        BUILT_SMALL.set(small);
        let mut run = |care: &'static Care, again: bool, size: bool| {
            care.attempt(label, || match (again, size) {
                (false, false) => build(),
                (false, true) => with(&FOR_SIZE, &mut build),
                (true, false) => with(&FRESH, &mut build),
                (true, true) => with(&FRESH, || with(&FOR_SIZE, &mut build)),
            })
        };
        // (the list of what was in flight is read before this attempt leaves it)
        let mut seen = String::new();
        let first = {
            let _shared = self.builds.read().unwrap_or_else(PoisonError::into_inner);
            let first = run(self, false, small);
            if interrupted(&first) {
                seen = self.in_flight();
            }
            first
        };
        if !interrupted(&first) {
            return first;
        }
        if self.on {
            std::eprintln!("shader {label:?}: the compiler went away while it was built; then in flight: {seen}");
            self.again.take(1);
            let second = {
                let _shared = self.builds.read().unwrap_or_else(PoisonError::into_inner);
                run(self, true, small)
            };
            self.again.give(1);
            if !interrupted(&second) {
                std::eprintln!("shader {label:?}: a bystander, built as asked on the second try");
                return second;
            }
        }

        let _alone = self.builds.write().unwrap_or_else(PoisonError::into_inner);
        // As before `Care`: once alone. With it: twice in a row, the second in a fresh compiler.
        let tries = if self.on { 2 } else { usize::from(!small) };
        for n in 1..=tries {
            if self.on {
                std::thread::sleep(self.settle);
            }
            let begun = Instant::now();
            let result = run(self, true, small);
            if self.on && interrupted(&result) {
                // (a try that fails at once did not compile this text)
                std::eprintln!("shader {label:?}: alone, try {n}: the compiler went away after {:.1} s", begun.elapsed().as_secs_f64());
            }
            if !interrupted(&result) {
                if self.on {
                    std::eprintln!("shader {label:?}: a bystander, built as asked once alone");
                }
                return result;
            }
        }
        let last = run(self, true, true);
        BUILT_SMALL.set(last.is_ok());
        if last.is_ok() && !small {
            if self.on {
                std::eprintln!("shader {label:?}: Apple's compiler refuses it (gone twice in a row with this one alone in it), built for size instead");
            } else {
                std::eprintln!("shader {label:?}: Apple's compiler refuses it, built for size instead");
            }
            if !label.is_empty() {
                lock(&self.refused).get_or_insert_default().insert(label.to_string());
            }
        }
        last
    }
}

/// Whether the last pipeline built on this thread was built for size.
pub(super) fn built_small() -> bool {
    BUILT_SMALL.get()
}

/// Whether nothing has been in the compiler for `long`.
pub(super) fn quiet(long: Duration) -> bool {
    care().quiet(long)
}

/// Build `label` as asked again the next time (`settled.rs`, its one more try).
pub(super) fn forgive(label: &str) {
    care().forgive(label)
}

/// The bytes of large text the build on this thread holds.
pub(super) fn held() -> usize {
    HERE.with(|h| h.borrow().map_or(0, |(_, _, bytes)| bytes))
}

/// Work that may call the compiler and nothing waits for (the archives' writer): never beside
/// a build that runs alone, and its `bytes` of large text within the budget, behind every build.
pub(super) fn aside<R>(bytes: usize, work: impl FnOnce() -> R) -> R {
    care().aside(bytes, work)
}

fn care() -> &'static Care {
    static CARE: OnceLock<Care> = OnceLock::new();
    CARE.get_or_init(Care::from_launch)
}

/// The labels built for size because the compiler refuses them (now, or `KNOWN`), in order.
pub fn built_for_size() -> Vec<String> {
    let refused = lock(&care().refused);
    let mut labels: Vec<_> = refused.iter().flatten().cloned().collect();
    labels.extend(care().known.iter().map(|label| label.to_string()));
    labels.sort();
    labels.dedup();
    labels
}

pub(super) fn compile<T, E>(
    label: &str,
    build: impl FnMut() -> Result<T, E>,
    message: impl Fn(&E) -> Option<&str>,
) -> Result<T, E> {
    care().compile(label, build, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, vec};

    const GONE: &str = "Metal: Error Domain=MTLLibraryErrorDomain Code=3 \"Compiler encountered XPC_ERROR_CONNECTION_INTERRUPTED\"";
    const GONE_TOO: &str = "Metal: Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED";
    const BAD: &str = "Metal: program_source:12:7: error: use of undeclared identifier";

    fn care(on: bool, budget: usize) -> &'static Care {
        let mut care = Care::new(on, budget);
        care.settle = Duration::ZERO;
        std::boxed::Box::leak(std::boxed::Box::new(care))
    }

    /// What a build that answers `answers` in turn ends with, and how each attempt was made:
    /// (for size, alone).
    fn run(care: &'static Care, label: &str, answers: &[Result<i32, &'static str>]) -> (Result<i32, &'static str>, Vec<(bool, bool)>) {
        let mut made = vec![];
        let result = care.compile(
            label,
            || {
                assert_eq!(fresh(), !made.is_empty(), "only the first build may use kept libraries");
                made.push((for_size(), care.builds.try_read().is_err()));
                answers[made.len() - 1]
            },
            |e| Some(*e),
        );
        assert!(!for_size() && !fresh());
        assert!(lock(&care.flights).1.is_empty(), "no attempt stays listed");
        (result, made)
    }

    const AS_ASKED: (bool, bool) = (false, false);
    const ALONE: (bool, bool) = (false, true);
    const SIZE: (bool, bool) = (true, true);

    #[test]
    fn a_compiler_that_ran_out_never_makes_a_shader_small() {
        let c = care(true, BUDGET);
        for (answers, made) in [
            (&[Ok(1)][..], vec![AS_ASKED]),
            (&[Err(GONE), Ok(1)][..], vec![AS_ASKED, AS_ASKED]),
            (&[Err(GONE), Err(GONE_TOO), Ok(1)][..], vec![AS_ASKED, AS_ASKED, ALONE]),
            (&[Err(GONE), Err(GONE), Err(GONE), Ok(1)][..], vec![AS_ASKED, AS_ASKED, ALONE, ALONE]),
        ] {
            assert_eq!(run(c, "bystander", answers), (Ok(1), made));
        }
        assert!(lock(&c.refused).is_none(), "nothing was marked");
    }

    #[test]
    fn a_shader_the_compiler_refuses_alone_twice_is_built_for_size_from_then_on() {
        let c = care(true, BUDGET);
        let gone = [Err(GONE), Err(GONE), Err(GONE), Err(GONE), Ok(1)];
        assert_eq!(run(c, "refused", &gone), (Ok(1), vec![AS_ASKED, AS_ASKED, ALONE, ALONE, SIZE]));
        assert_eq!(run(c, "refused", &[Ok(2)]), (Ok(2), vec![(true, false)]));
        assert_eq!(run(c, "another", &[Ok(3)]), (Ok(3), vec![AS_ASKED]));
        let marked: Vec<_> = lock(&c.refused).iter().flatten().cloned().collect();
        assert_eq!(marked, ["refused"]);
    }

    #[test]
    fn a_known_shader_is_built_for_size_from_the_first_try_and_stays_so() {
        let mut c = Care::new(true, BUDGET);
        c.settle = Duration::ZERO;
        c.known = &["known"];
        let c: &'static Care = std::boxed::Box::leak(std::boxed::Box::new(c));
        let first_for_size = vec![(true, false)];
        assert_eq!(run(c, "known", &[Ok(1)]), (Ok(1), first_for_size.clone()));
        assert!(built_small());
        c.forgive("known");
        assert_eq!(run(c, "known", &[Ok(2)]), (Ok(2), first_for_size));
        assert_eq!(run(c, "another", &[Ok(3)]), (Ok(3), vec![AS_ASKED]));
    }

    #[test]
    fn a_definition_is_kept_out_of_line_and_nothing_else_is() {
        let text = "float f_ex(\n) {\n    return 1.0;\n}\nfloat f(\n) {\n    float a = f(\n    );\n}\n";
        let marked = keep_out("t", text.to_string(), &["f", "absent"]);
        assert_eq!(marked, text.replace("\nfloat f(\n", "\n__attribute__((noinline)) float f(\n"));
        assert_eq!(noinline(Some("another"), text.to_string()), text);
        for label in ["a", "a settled", "a-near", "a-near-lamps", "a-near settled"] {
            assert_eq!(base(label), "a", "{label}");
        }
        assert_eq!(base("a-nearer"), "a-nearer");
        for label in KNOWN {
            assert!(NOINLINE.iter().any(|(l, _)| *l == label), "{label} has a rule");
        }
    }

    #[test]
    fn full_material_recovery_is_scoped_to_size_builds_and_exact_labels() {
        let src = "float3 look_light(\n) {\n    return float3(1.);\n}\n";
        for label in ["agent-opaque", "agent-car-receiver", "agent-opaque-car-rt", "draw-opaque-special", "draw-opaque-rt-special"] {
            let build = || noinline(Some(label), src.to_string());
            assert_eq!(build(), src);
            assert_eq!(with(&FRESH, build), src);
            let recovery = with(&FOR_SIZE, build);
            if noinline_on() {
                assert_eq!(recovery, format!("__attribute__((noinline)) {src}"));
            } else {
                assert_eq!(recovery, src);
            }
            assert_eq!(build(), src);
        }
        for label in [None, Some("other"), Some("agent-opaque-depth"), Some("agent-opaque-near")] {
            assert_eq!(with(&FOR_SIZE, || noinline(label, src.to_string())), src);
        }
    }

    #[test]
    fn every_fresh_attempt_compiles_a_text_of_its_own() {
        let c = care(true, BUDGET);
        let mut texts = vec![];
        let result: Result<(), &str> = c.compile(
            "bystander",
            || {
                texts.push(as_compiled("kernel").into_owned());
                Err(GONE)
            },
            |e| Some(*e),
        );
        assert_eq!(result, Err(GONE));
        assert_eq!(texts[0], "kernel", "the first build is as naga wrote it");
        assert!(texts[1..].iter().all(|t| t.starts_with("kernel\n// again ")), "{texts:?}");
        let mut own = texts.clone();
        own.sort();
        own.dedup();
        assert_eq!(own.len(), texts.len(), "no two attempts had the same text");
        assert_eq!(as_compiled("kernel"), "kernel");
    }

    #[test]
    fn other_errors_are_final_and_mark_nothing() {
        let c = care(true, BUDGET);
        assert_eq!(run(c, "wrong", &[Err(BAD)]), (Err(BAD), vec![AS_ASKED]));
        assert_eq!(run(c, "wrong", &[Err(GONE), Err(BAD)]), (Err(BAD), vec![AS_ASKED, AS_ASKED]));
        let never = [Err(GONE); 5];
        assert_eq!(run(c, "hopeless", &never).0, Err(GONE));
        assert!(lock(&c.refused).is_none());
    }

    #[test]
    fn a_shader_built_for_size_can_be_tried_as_asked_once_more_when_it_is_quiet() {
        let c = care(true, BUDGET);
        let gone = [Err(GONE), Err(GONE), Err(GONE), Err(GONE), Ok(1)];
        assert_eq!(run(c, "later", &gone).0, Ok(1));
        assert!(built_small());
        c.attempt("busy", || assert!(!c.quiet(Duration::ZERO), "one is in flight"));
        assert!(!c.quiet(Duration::from_secs(60)) && c.quiet(Duration::ZERO));
        c.forgive("later");
        assert_eq!(run(c, "later", &[Ok(2)]), (Ok(2), vec![AS_ASKED]));
        assert!(!built_small());
    }

    #[test]
    fn switched_off_it_is_as_before() {
        let c = care(false, BUDGET);
        assert!(c.large.is_none());
        assert_eq!(run(c, "old", &[Err(GONE), Err(GONE), Ok(1)]), (Ok(1), vec![AS_ASKED, ALONE, SIZE]));
        assert_eq!(run(c, "old", &[Err(GONE), Ok(2)]), (Ok(2), vec![(true, false), SIZE]));
    }

    /// Whether a build with texts of `sizes` gets them all within a moment, on a thread of its own.
    fn builds(c: &'static Care, sizes: &'static [usize]) -> mpsc::Receiver<()> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            c.attempt("other", || {
                sizes.iter().for_each(|&n| text(n));
                let _ = tx.send(());
            })
        });
        rx
    }

    #[test]
    fn work_nothing_waits_for_goes_behind_every_build_and_stays_in_the_budget() {
        let c = care(true, 10 * LARGE);
        let (soon, later) = (Duration::from_millis(100), Duration::from_secs(20));
        let (tx, rx) = mpsc::channel();
        let (build, aside) = c.attempt("holder", || {
            text(8 * LARGE);
            let build = builds(c, &[4 * LARGE]);
            assert!(build.recv_timeout(soon).is_err(), "no room yet");
            let tx = tx.clone();
            let aside = std::thread::spawn(move || c.aside(2 * LARGE, || tx.send(()).unwrap()));
            // it fits, but a build waits
            assert!(rx.recv_timeout(soon).is_err(), "behind the build that waits");
            (build, aside)
        });
        build.recv_timeout(later).expect("the build first");
        rx.recv_timeout(later).expect("then the other");
        aside.join().unwrap();
        assert_eq!(c.aside(1, || 7), 7);
        assert_eq!(*lock(&c.large.as_ref().unwrap().held), 0);
    }

    #[test]
    fn large_texts_share_the_budget_and_small_ones_go_past() {
        let c = care(true, 10 * LARGE);
        let soon = Duration::from_millis(100);
        let later = Duration::from_secs(20);
        let waiting = c.attempt("holder", || {
            text(4 * LARGE);
            // a second stage never waits, though it takes the total past the budget
            text(8 * LARGE);
            builds(c, &[LARGE - 1, 100]).recv_timeout(later).expect("small texts do not wait");
            let waiting = builds(c, &[2 * LARGE]);
            assert!(waiting.recv_timeout(soon).is_err(), "the budget is full");
            assert!(c.in_flight().contains("\"holder\" 12.6"), "{}", c.in_flight());
            waiting
        });
        waiting.recv_timeout(later).expect("room once the first has ended");
        // one text larger than the whole budget still builds, with no other large one
        builds(c, &[40 * LARGE]).recv_timeout(later).expect("alone it goes");
    }
}
