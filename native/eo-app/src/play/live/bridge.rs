//! One bounded local request per connection. A separate stdio adapter for each
//! harness means a client exit never ends the game or another client's session.
use super::{Command, Reply, Request};
use anyhow::{Context, Result, ensure};
use eo_render::devlog;
use serde_json::json;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, Instant};

const CLIENTS: usize = 80;
const REQUEST_BYTES: u64 = 65536;
const FRAME_TIMEOUT: Duration = Duration::from_secs(4);

pub(super) struct Server {
    path: PathBuf,
    _lease: fs::File,
    stop: Arc<AtomicBool>,
}

impl Server {
    pub(super) fn bind(dir: &Path) -> Result<(Self, mpsc::Receiver<Request>)> {
        ensure!(dir.is_absolute(), "EO_LIVE_DIR must be an absolute path");
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(dir)?;
        let info = dir.symlink_metadata()?;
        ensure!(
            info.is_dir() && info.mode() & 0o077 == 0,
            "use a private directory (0700) for EO_LIVE_DIR"
        );
        let lease = fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("game.lock"))?;
        lease
            .try_lock()
            .context("a shared game or benchmark already owns this workspace")?;
        let path = dir.join("game.sock");
        if let Ok(existing) = path.symlink_metadata() {
            ensure!(
                existing.file_type().is_socket() && existing.uid() == info.uid(),
                "game.sock is not a stale game socket"
            );
            fs::remove_file(&path)?;
        }
        let listener = UnixListener::bind(&path).with_context(|| {
            format!(
                "bind {} (set a shorter EO_LIVE_DIR for long paths)",
                path.display()
            )
        })?;
        let stop = Arc::new(AtomicBool::new(false));
        let server = Self {
            path,
            _lease: lease,
            stop: stop.clone(),
        };
        ensure!(
            server.path.symlink_metadata()?.uid() == info.uid(),
            "live directory belongs to a different user"
        );
        let (tx, rx) = mpsc::sync_channel(CLIENTS);
        thread::Builder::new()
            .name("earth-live".into())
            .spawn(move || {
                let clients = Arc::new(());
                let preview = Arc::new(Mutex::new(None));
                for incoming in listener.incoming() {
                    let Ok(stream) = incoming else { break };
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    if Arc::strong_count(&clients) > CLIENTS {
                        continue;
                    }
                    let client = clients.clone();
                    let tx = tx.clone();
                    let preview = preview.clone();
                    let _ = thread::Builder::new()
                        .name("earth-client".into())
                        .spawn(move || {
                            let _client = client;
                            let _ = serve(stream, &tx, &preview);
                        });
                }
            })?;
        eprintln!("Earth live session at {}", server.path.display());
        Ok((server, rx))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.path); // wake accept
        let _ = fs::remove_file(&self.path);
    }
}

// Slow readers of one frame share its encoded bytes. A native request
// never upgrades a subsequent ordinary frame or a supervisor restore.
type Payload = (serde_json::Value, Arc<Vec<u8>>);
type Preview = Mutex<Option<(Instant, Payload)>>;

fn matches_frame(command: &Command, data: &serde_json::Value) -> bool {
    let Command::Frame { revision, native_frame, lamp_edit: None } = command else {
        return false;
    };
    // Private lamp sequences compare independent submissions at the same revision.
    data["rendering"].get("lamp_series").is_none()
        && *native_frame == (data["native_frame"] == true)
        && revision.as_ref().is_none_or(|r| data["revision"] == *r)
}

#[test]
fn shared_frame_cache_separates_native_and_ordinary_requests() {
    let ordinary = json!({"revision":"ab-7"});
    let native = json!({"revision":"ab-7","native_frame":true});
    for (args, standard, full) in [
        (json!({"op":"frame"}), true, false),
        (json!({"op":"frame","native_frame":true}), false, true),
        (json!({"op":"frame","native_frame":false}), true, false),
        (json!({"op":"frame","native_frame":true,"revision":"ab-7"}), false, true),
        (json!({"op":"frame","native_frame":true,"revision":"ab-6"}), false, false),
        (json!({"op":"frame","revision":"ab-6"}), false, false),
        (json!({"op":"reload","actor":"alice","action":"preview_frame"}), false, false),
    ] {
        let cmd: Command = serde_json::from_value(args).unwrap();
        assert_eq!(matches_frame(&cmd, &ordinary), standard);
        assert_eq!(matches_frame(&cmd, &native), full);
        let mut sampled = native.clone();
        sampled["rendering"]["lamp_series"] = json!({"frame":23});
        assert!(!matches_frame(&cmd, &sampled));
    }
    assert!(serde_json::from_value::<Command>(json!({
        "op":"reload", "actor":"alice", "action":"preview_frame", "native_frame":true
    })).is_err());
}

#[test]
fn lamp_first_frame_bypasses_shared_preview_in_both_directions() {
    let (mut client, server) = UnixStream::pair().unwrap();
    writeln!(client, "{}", json!({
        "op":"frame", "revision":"ab-7", "native_frame":true,
        "lamp_edit":{"actor":"editor", "request":"edit", "changes":{"object.receiver":null}}
    })).unwrap();
    let (tx, rx) = mpsc::sync_channel::<Request>(1);
    let original = json!({"revision":"ab-7", "native_frame":true});
    let cache = Mutex::new(Some((Instant::now(), (original.clone(), Arc::default()))));
    let worker = thread::spawn(move || {
        let req = rx.recv().unwrap();
        assert!(matches!(req.command, Command::Frame { lamp_edit: Some(_), .. }));
        req.reply.send(Ok(Reply {
            data: json!({"revision":"ab-8", "native_frame":true}), image: None,
        })).unwrap();
    });
    let (reply, _) = execute(&server, &tx, &cache).unwrap();
    drop(tx);
    worker.join().unwrap();
    assert_eq!(reply["revision"], "ab-8");
    assert_eq!(cache.lock().unwrap().as_ref().unwrap().1.0, original);
}

fn serve(mut stream: UnixStream, tx: &mpsc::SyncSender<Request>, preview: &Preview) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(FRAME_TIMEOUT))?;
    let (header, image) = match execute(&stream, tx, preview) {
        Ok((result, png)) => (json!({"result": result, "png_bytes": png.len()}), png),
        Err(e) => (json!({"error": e.to_string()}), Arc::default()),
    };
    writeln!(stream, "{header}")?;
    stream.write_all(&image)?;
    Ok(())
}

fn execute(
    stream: &UnixStream,
    tx: &mpsc::SyncSender<Request>,
    preview: &Preview,
) -> Result<Payload> {
    let mut line = String::new();
    BufReader::new(stream.take(REQUEST_BYTES)).read_line(&mut line)?;
    ensure!(
        line.ends_with('\n'),
        "expected a short newline-terminated command"
    );
    let command = serde_json::from_str::<Command>(&line)?;
    if let Command::Logs { after, limit } = command {
        return Ok((logs(after, limit.unwrap_or(30))?, Arc::default()));
    }
    if let Command::Memory {} = command {
        let (a, b, c) = crate::bench::process_memory();
        return Ok((
            json!({"rss_bytes":a,"peak_bytes":b,"footprint_bytes":c}),
            Arc::default(),
        ));
    }
    // A first-frame edit must reach the render thread exactly once. Its
    // response must not become the settled frame for the new revision.
    let mut cached = if matches!(command, Command::Frame { lamp_edit: None, .. }) {
        let guard = preview
            .lock()
            .map_err(|_| anyhow::anyhow!("preview unavailable"))?;
        if let Some((time, payload)) = guard.as_ref()
            && time.elapsed() < Duration::from_millis(180)
            && matches_frame(&command, &payload.0)
        {
            return Ok(payload.clone());
        }
        Some(guard)
    } else {
        None
    };
    let (reply, rx) = mpsc::channel();
    tx.try_send(Request {
        command,
        deadline: Instant::now() + FRAME_TIMEOUT,
        reply,
    })
    .map_err(|_| anyhow::anyhow!("game busy or closed"))?;
    let Reply { data, image } = rx.recv_timeout(FRAME_TIMEOUT).context(
        "no presented frame, check whether the game has finished loading and the window is visible",
    )??;
    let png = image
        .map(|readback| readback.png())
        .transpose()?
        .unwrap_or_default();
    let payload = (data, Arc::new(png));
    if let Some(c) = cached.as_mut() {
        **c = Some((Instant::now(), payload.clone()));
    }
    Ok(payload)
}

fn logs(after: Option<u64>, limit: usize) -> Result<serde_json::Value> {
    ensure!((1..=100).contains(&limit), "limit must be 1 to 100");
    let (_, entries) = devlog::recent(devlog::RING_CAPACITY);
    let end = entries.last().map_or_else(devlog::total_entries, |e| e.seq);
    let start = entries.first().map_or(end, |e| e.seq - 1);
    let cursor = after
        .filter(|n| *n <= end)
        .unwrap_or_else(|| end.saturating_sub(limit as u64));
    let mut next = cursor.max(start);
    let mut lines = Vec::new();
    for entry in entries.iter().filter(|e| e.seq > cursor).take(limit) {
        lines.push(json!({
            "seq": entry.seq, "time_s": entry.time_s, "level": entry.level.as_str(),
            "tag": entry.tag, "message": entry.message,
        }));
        next = entry.seq;
    }
    Ok(json!({
        "enabled": devlog::enabled(), "lines": lines, "next": next, "more": next < end,
        "gap": after.is_some_and(|n| n < start || n > end),
    }))
}
