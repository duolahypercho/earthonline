//! GPU turns between processes, so benches, captures, and GPU tests can share a machine cleanly.
//!
//! Two benches (or a bench and a concurrent `--shots` capture / GPU test) drawing at once add
//! 1.1 to 1.9 ms to each other's GPU frame (measured 2026-12-08).
//!
//! Two opt-in coordination mechanisms (both 100% no-op when unset):
//! 1. `EO_GPU_GATE=<program>`: external turn script (`run-eo.sh`). Benches defer opening the GPU,
//!    load on CPU, take an exclusive turn for each path (`take`), and hand it back between paths
//!    (`release` / `pass`).
//! 2. `EO_GPU_LOCK_FILE=<path>` (or `EO_GPU_GATE_RW=1` alongside `EO_GPU_GATE`, which derives
//!    `<gate_dir>/.gpu-rw`): kernel-managed POSIX `flock` writer-priority readers-writer lock
//!    (`<path>.turn` + `<path>.rw`).
//!    - `perf` benches acquire an **exclusive** (`LOCK_EX`) turn per measured path (~10-25 s),
//!      never during CPU world loading or inter-path settles.
//!    - `free` captures (`--shots`, `--capture-park`) acquire a **shared** (`LOCK_SH`) lease only
//!      around each shot's GPU render loop (~2-15 s), so multiple `free` captures run concurrently
//!      with each other while yielding cleanly whenever a `perf` path is actively timing.
//!    - Short GPU utilities and `cargo test` GPU tests (via `GpuContext::new` / `Drop`) acquire a
//!      `SharedLease` automatically and release it on drop (or instantly on process exit/crash).

use anyhow::{anyhow, Result};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

static DEFERRED: AtomicBool = AtomicBool::new(false);
static WAIT_MS: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Held {
    exclusive: bool,
    shared_depth: u32,
    #[cfg(unix)]
    turn_file: Option<std::fs::File>,
    #[cfg(unix)]
    rw_file: Option<std::fs::File>,
}

static HELD: Mutex<Held> = Mutex::new(Held {
    exclusive: false,
    shared_depth: 0,
    #[cfg(unix)]
    turn_file: None,
    #[cfg(unix)]
    rw_file: None,
});

/// RAII shared GPU lease held by `GpuContext` for non-deferred callers (e.g. GPU `cargo test`).
pub struct SharedLease {
    #[cfg(unix)]
    _rw_file: Option<std::fs::File>,
}

fn program() -> Option<OsString> {
    std::env::var_os("EO_GPU_GATE").filter(|p| !p.is_empty())
}

fn rw_lock_prefix() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("EO_GPU_LOCK_FILE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let rw_opt = matches!(std::env::var("EO_GPU_GATE_RW").as_deref(), Ok("1" | "true" | "TRUE" | "yes"));
    if rw_opt {
        if let Some(p) = program() {
            let parent = Path::new(&p).parent().unwrap_or_else(|| Path::new("."));
            return Some(parent.join(".gpu-rw"));
        }
    }
    None
}

/// True when any GPU coordination (`EO_GPU_GATE` or `EO_GPU_LOCK_FILE`) is configured.
pub fn active() -> bool {
    program().is_some() || rw_lock_prefix().is_some()
}

/// Opening the GPU takes no turn: the caller takes its turns itself ([`take`], [`pass`], [`take_shared`]).
pub fn defer() {
    DEFERRED.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
fn open_lock_file(path: &Path) -> Result<std::fs::File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| anyhow!("gpu_turn open {}: {e}", path.display()))
}

#[cfg(unix)]
fn flock_blocking(file: &std::fs::File, op: libc::c_int) -> Result<()> {
    use std::os::unix::io::AsRawFd;
    loop {
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(anyhow!("gpu_turn flock failed: {err}"));
    }
}

#[cfg(unix)]
fn rw_paths(prefix: &Path) -> (PathBuf, PathBuf) {
    let mut turn = prefix.as_os_str().to_os_string();
    turn.push(".turn");
    let mut rw = prefix.as_os_str().to_os_string();
    rw.push(".rw");
    (PathBuf::from(turn), PathBuf::from(rw))
}

#[cfg(unix)]
fn acquire_rw_exclusive(prefix: &Path) -> Result<(std::fs::File, std::fs::File, f64)> {
    let t = Instant::now();
    let (turn_p, rw_p) = rw_paths(prefix);
    let turn = open_lock_file(&turn_p)?;
    flock_blocking(&turn, libc::LOCK_EX)?;
    let rw = open_lock_file(&rw_p)?;
    flock_blocking(&rw, libc::LOCK_EX)?;
    Ok((turn, rw, t.elapsed().as_secs_f64()))
}

#[cfg(unix)]
fn acquire_rw_shared(prefix: &Path) -> Result<(std::fs::File, f64)> {
    let t = Instant::now();
    let (turn_p, rw_p) = rw_paths(prefix);
    let turn = open_lock_file(&turn_p)?;
    flock_blocking(&turn, libc::LOCK_SH)?;
    let rw = open_lock_file(&rw_p)?;
    flock_blocking(&rw, libc::LOCK_SH)?;
    // Drop `.turn` right away so an arriving exclusive writer can block subsequent readers
    // without starving behind continuous shared bursts.
    drop(turn);
    Ok((rw, t.elapsed().as_secs_f64()))
}

/// Called by `GpuContext::new` before it asks for an adapter.
/// Non-deferred callers (e.g. `cargo test` GPU tests) take a shared lease when `EO_GPU_LOCK_FILE`
/// is configured without an exclusive `EO_GPU_GATE`, or fall back to legacy `take()` with `EO_GPU_GATE`.
pub(crate) fn on_open() -> Result<Option<SharedLease>> {
    if DEFERRED.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let gate_shared = matches!(std::env::var("EO_GPU_GATE_SHARED").as_deref(), Ok("1" | "true" | "TRUE" | "yes"));
    if let Some(prefix) = rw_lock_prefix() {
        if program().is_none() || gate_shared {
            #[cfg(unix)]
            {
                let (rw, waited) = acquire_rw_shared(&prefix)?;
                WAIT_MS.fetch_add((waited * 1e3) as u64, Ordering::Relaxed);
                return Ok(Some(SharedLease { _rw_file: Some(rw) }));
            }
            #[cfg(not(unix))]
            {
                let _ = prefix;
                return Ok(Some(SharedLease {}));
            }
        }
    }
    take()?;
    Ok(None)
}

/// Wait for this process's exclusive (`perf`) turn on the GPU (at once when unconfigured, or when held).
pub fn take() -> Result<()> {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if held.exclusive {
        return Ok(());
    }
    let prog = program();
    let rw_prefix = rw_lock_prefix();
    if prog.is_none() && rw_prefix.is_none() {
        return Ok(());
    }
    let mut waited_total = 0.0;
    if let Some(p) = prog {
        // native/tools/bench_ab.py reads this line.
        eprintln!("gpu gate: asking for the GPU slot");
        let waited = run(&p, None)?;
        waited_total += waited;
        eprintln!("gpu gate: {waited:.1} s waiting for the GPU slot");
    }
    #[cfg(unix)]
    if let Some(prefix) = rw_prefix {
        // Upgrade from any shared lease cleanly before taking exclusive turn.
        held.rw_file = None;
        let (turn, rw, w) = acquire_rw_exclusive(&prefix)?;
        held.turn_file = Some(turn);
        held.rw_file = Some(rw);
        waited_total += w;
        if w >= 0.05 {
            eprintln!("gpu rw-gate: {w:.1} s waiting for in-flight shared GPU leases");
        }
    }
    WAIT_MS.fetch_add((waited_total * 1e3) as u64, Ordering::Relaxed);
    held.exclusive = true;
    Ok(())
}

/// Let the GPU finish this process's work, then hand the exclusive (`perf`) turn back.
pub fn release(device: &wgpu::Device) -> Result<()> {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if !held.exclusive {
        return Ok(());
    }
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    #[cfg(unix)]
    {
        held.rw_file = None;
        held.turn_file = None;
    }
    if let Some(p) = program() {
        run(&p, Some("--release"))?;
    }
    held.exclusive = false;
    Ok(())
}

/// Between two pieces of measured work: let another process (bench or waiting capture) have a turn,
/// then take the next exclusive turn.
pub fn pass(device: &wgpu::Device) -> Result<()> {
    release(device)?;
    take()
}

/// Acquire a shared (`free`) GPU lease for non-timed work (`--shots`, `--clip`, `--capture-park`).
/// Multiple shared callers proceed concurrently when no exclusive `perf` path is active, and pause
/// only for the active path's ~10-25 s turn when a `perf` bench holds or requests the GPU.
pub fn take_shared() -> Result<()> {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if held.exclusive {
        return Ok(());
    }
    if held.shared_depth > 0 {
        held.shared_depth += 1;
        return Ok(());
    }
    let Some(prefix) = rw_lock_prefix() else {
        return Ok(());
    };
    #[cfg(unix)]
    {
        let (rw, waited) = acquire_rw_shared(&prefix)?;
        WAIT_MS.fetch_add((waited * 1e3) as u64, Ordering::Relaxed);
        if waited >= 0.2 {
            eprintln!("gpu rw-gate (shared): {waited:.1} s waiting for active perf turn");
        }
        held.rw_file = Some(rw);
    }
    #[cfg(not(unix))]
    {
        let _ = prefix;
    }
    held.shared_depth = 1;
    Ok(())
}

/// Drain the GPU and release a shared (`free`) GPU lease acquired via [`take_shared`].
pub fn release_shared(device: &wgpu::Device) -> Result<()> {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    if held.exclusive || held.shared_depth == 0 {
        return Ok(());
    }
    held.shared_depth -= 1;
    if held.shared_depth > 0 {
        return Ok(());
    }
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    #[cfg(unix)]
    {
        held.rw_file = None;
    }
    Ok(())
}

/// Milliseconds this process has waited for turns (0 without `EO_GPU_GATE` / `EO_GPU_LOCK_FILE`).
pub fn wait_ms() -> f64 {
    WAIT_MS.load(Ordering::Relaxed) as f64
}

/// Run the turn program; seconds it took.
fn run(program: &OsString, arg: Option<&str>) -> Result<f64> {
    let t = Instant::now();
    let mut c = std::process::Command::new(program);
    c.args(arg);
    let status = c.status().map_err(|e| anyhow!("EO_GPU_GATE {program:?}: {e}"))?;
    anyhow::ensure!(status.success(), "EO_GPU_GATE {program:?} {} failed ({status})", arg.unwrap_or("(take a turn)"));
    Ok(t.elapsed().as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::run;

    #[test]
    fn a_program_that_exits_0_gives_the_turn() {
        assert!(run(&"/usr/bin/true".into(), None).is_ok());
        assert!(run(&"/usr/bin/true".into(), Some("--release")).is_ok());
    }

    #[test]
    fn a_program_that_fails_or_is_missing_stops_the_run() {
        assert!(run(&"/usr/bin/false".into(), None).unwrap_err().to_string().contains("failed"));
        assert!(run(&"/nonexistent/gate".into(), None).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rw_lock_allows_concurrent_readers_and_serializes_exclusive_writer() {
        use super::{acquire_rw_exclusive, acquire_rw_shared};
        use std::sync::{Arc, Barrier};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("eo-gpu-turn-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prefix = dir.join("gate");

        // 1. Two concurrent shared readers must hold the lock simultaneously (verified by barrier
        //    including the main thread so the writer never starts before both readers release `.turn`).
        let both_in = Arc::new(Barrier::new(3));
        let release_readers = Arc::new(AtomicBool::new(false));
        let mut readers = vec![];
        for _ in 0..2 {
            let p = prefix.clone();
            let b = both_in.clone();
            let rel = release_readers.clone();
            readers.push(std::thread::spawn(move || {
                let (rw, _) = acquire_rw_shared(&p).expect("shared acquire");
                b.wait();
                while !rel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                drop(rw);
            }));
        }

        // Wait until both readers hold `.rw` and have dropped `.turn` before spawning the writer.
        both_in.wait();

        // 2. Exclusive writer starts and must block while readers hold `.rw`.
        let writer_acquired = Arc::new(AtomicBool::new(false));
        let writer_release = Arc::new(AtomicBool::new(false));
        let wp = prefix.clone();
        let wa = writer_acquired.clone();
        let wr = writer_release.clone();
        let writer = std::thread::spawn(move || {
            let (turn, rw, _) = acquire_rw_exclusive(&wp).expect("exclusive acquire");
            wa.store(true, Ordering::Release);
            while !wr.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(rw);
            drop(turn);
        });

        std::thread::sleep(Duration::from_millis(40));
        assert!(!writer_acquired.load(Ordering::Acquire), "writer must wait for active shared readers");

        // 3. Releasing readers unblocks the exclusive writer.
        release_readers.store(true, Ordering::Release);
        for r in readers {
            r.join().unwrap();
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !writer_acquired.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(writer_acquired.load(Ordering::Acquire), "writer must acquire after readers release");

        // 4. A third shared reader arriving while writer holds must block until writer releases.
        let late_reader_acquired = Arc::new(AtomicBool::new(false));
        let lp = prefix.clone();
        let la = late_reader_acquired.clone();
        let late_reader = std::thread::spawn(move || {
            let (rw, _) = acquire_rw_shared(&lp).expect("late shared acquire");
            la.store(true, Ordering::Release);
            drop(rw);
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(!late_reader_acquired.load(Ordering::Acquire), "new reader must wait while writer holds lock");

        writer_release.store(true, Ordering::Release);
        writer.join().unwrap();
        late_reader.join().unwrap();
        assert!(late_reader_acquired.load(Ordering::Acquire), "late reader must unblock after writer releases");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
