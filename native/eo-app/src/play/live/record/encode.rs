//! GPU mapping and video encoding stay off the render thread. Only the host
//! chooses the encoder. Clients cannot supply paths or FFmpeg arguments.
use super::*;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Mutex, atomic::{AtomicBool, Ordering}};

pub(super) enum Packet {
    Frame(u32, frame::Readback),
    Finish(u32),
}

pub(super) struct Encoder {
    pub input: mpsc::Sender<Packet>,
    pub recycled: mpsc::Receiver<wgpu::Buffer>,
    pub result: mpsc::Receiver<Result<()>>,
    pub process: Arc<EncodingProcess>,
}

/// The render thread can cancel the exact encoder even if its worker is
/// blocked writing a frame. Keep the Child handle until it is reaped.
#[derive(Default)]
pub(super) struct EncodingProcess {
    child: Mutex<Option<Child>>,
    cancelled: AtomicBool,
}

impl EncodingProcess {
    fn register(&self, mut child: Child) -> Result<()> {
        let mut slot = self.child.lock().map_err(|_| anyhow::anyhow!("encoder process lock"))?;
        if self.cancelled.load(Ordering::Acquire) {
            drop(slot);
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("recording cancelled before encoding started");
        }
        *slot = Some(child);
        Ok(())
    }

    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Ok(mut slot) = self.child.lock() {
            if let Some(child) = slot.as_mut() {
                let _ = child.kill();
            }
        }
    }

    fn wait(&self) -> Result<ExitStatus> {
        loop {
            {
                let mut slot = self.child.lock().map_err(|_| anyhow::anyhow!("encoder process lock"))?;
                let child = slot.as_mut().context("missing recording encoder")?;
                if let Some(status) = child.try_wait()? {
                    slot.take();
                    return Ok(status);
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Encoder {
    pub fn start(path: PathBuf, width: u32, height: u32, bgra: bool) -> Result<Self> {
        // The producer is bounded by the GPU staging pool. Finish always fits,
        // even when all buffers are being read by the encoder.
        let (input, packets) = mpsc::channel();
        let (buffers, recycled) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let process = Arc::new(EncodingProcess::default());
        let worker_process = process.clone();
        std::thread::Builder::new()
            .name("earth-record".into())
            .spawn(move || {
                let partial = path.with_extension("partial");
                let outcome = write(&partial, width, height, bgra, packets, buffers, &worker_process)
                    .and_then(|()| Ok(fs::rename(&partial, &path)?));
                if outcome.is_err() {
                    let _ = fs::remove_file(partial);
                }
                let _ = done.send(outcome);
            })?;
        Ok(Self {
            input,
            recycled,
            result,
            process,
        })
    }
}

fn write(
    path: &std::path::Path,
    w: u32,
    h: u32,
    bgra: bool,
    packets: mpsc::Receiver<Packet>,
    buffers: mpsc::Sender<wgpu::Buffer>,
    process: &EncodingProcess,
) -> Result<()> {
    let dir = path.parent().context("no recording directory")?;
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    ensure!(
        dir.symlink_metadata()?.is_dir(),
        "invalid recording directory"
    );
    let stride = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) / 4;
    let mut child = Command::new(std::env::var_os("EO_FFMPEG").unwrap_or_else(|| "ffmpeg".into()))
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            if bgra { "bgra" } else { "rgba" },
            "-video_size",
            &format!("{stride}x{h}"),
            "-framerate",
            "60",
            "-i",
            "pipe:0",
            "-an",
            "-filter_threads",
            "2",
            "-vf",
            &format!("crop={w}:{h}:0:0:exact=1,pad=ceil(iw/2)*2:ceil(ih/2)*2"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "17",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "60",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .context("start FFmpeg with libx264 (set EO_FFMPEG on the game host)")?;
    let mut pipe = child.stdin.take().context("no FFmpeg input")?;
    process.register(child)?;
    let result = (|| -> Result<()> {
        // The next timestamp determines how many 60 Hz slots the last
        // image occupies. Frame-step mode always sends consecutive slots.
        let mut previous: Option<(u32, frame::Readback)> = None;
        loop {
            let packet = packets
                .recv_timeout(Duration::from_secs(15))
                .context("recording cancelled or game stopped presenting")?;
            let next = match &packet {
                Packet::Frame(n, _) | Packet::Finish(n) => *n,
            };
            if let Some((index, frame)) = previous.take() {
                ensure!(next > index, "invalid frame order");
                let buffer = frame.stream(&mut pipe, next - index)?;
                buffers
                    .send(buffer)
                    .map_err(|_| anyhow::anyhow!("recording cancelled"))?;
            } else {
                ensure!(next == 0, "recording must begin at frame zero");
            }
            match packet {
                Packet::Frame(n, frame) => previous = Some((n, frame)),
                Packet::Finish(n) => {
                    ensure!(n > 0, "recording stopped before first frame");
                    return Ok(());
                }
            }
        }
    })();
    drop(pipe);
    if result.is_err() {
        process.cancel();
    }
    let code = process.wait()?;
    result?;
    ensure!(
        code.success() && path.metadata()?.len() > 0,
        "FFmpeg failed ({code}), check libx264 and available disk space"
    );
    Ok(())
}
