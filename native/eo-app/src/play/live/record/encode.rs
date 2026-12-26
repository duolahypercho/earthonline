//! GPU mapping and video encoding stay off the render thread. Only the host
//! chooses the encoder. Clients cannot supply paths or FFmpeg arguments.
use super::*;
use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::process::{Command, Stdio};

pub(super) enum Packet {
    Frame(u32, frame::Readback, Option<SpeechFrame>),
    Finish(u32),
}

pub(super) struct Encoder {
    pub input: mpsc::Sender<Packet>,
    pub recycled: mpsc::Receiver<wgpu::Buffer>,
    pub result: mpsc::Receiver<Result<()>>,
    pub speech: Option<Arc<speech::Progress>>,
}

impl Encoder {
    pub fn start(
        path: PathBuf,
        width: u32,
        height: u32,
        bgra: bool,
        max_bytes: Option<u64>,
        speech: bool,
    ) -> Result<Self> {
        // The producer is bounded by the GPU staging pool. Finish always fits,
        // even when all buffers are being read by the encoder.
        let (input, packets) = mpsc::channel();
        let (buffers, recycled) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let speech = speech.then(|| Arc::new(speech::Progress::default()));
        let progress = speech.clone();
        std::thread::Builder::new()
            .name("earth-record".into())
            .spawn(move || {
                let outcome = encode(
                    &path, width, height, bgra, packets, buffers, max_bytes, progress,
                );
                let _ = done.send(outcome);
            })?;
        Ok(Self {
            input,
            recycled,
            result,
            speech,
        })
    }
}

fn encode(
    path: &std::path::Path,
    w: u32,
    h: u32,
    bgra: bool,
    packets: mpsc::Receiver<Packet>,
    buffers: mpsc::Sender<wgpu::Buffer>,
    max_bytes: Option<u64>,
    progress: Option<Arc<speech::Progress>>,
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
    if let Some(progress) = progress {
        let mut track = speech::Track::create(path, progress)?;
        write(
            &track.video(),
            w,
            h,
            bgra,
            packets,
            buffers,
            max_bytes,
            Some(&mut track),
        )?;
        return track.mux(
            path,
            max_bytes.context("speech requires a bounded observation")?,
        );
    }
    let partial = path.with_extension("partial");
    let result = write(&partial, w, h, bgra, packets, buffers, max_bytes, None)
        .and_then(|()| Ok(fs::rename(&partial, path)?));
    if result.is_err() {
        let _ = fs::remove_file(partial);
    }
    result
}

fn write(
    path: &std::path::Path,
    w: u32,
    h: u32,
    bgra: bool,
    packets: mpsc::Receiver<Packet>,
    buffers: mpsc::Sender<wgpu::Buffer>,
    max_bytes: Option<u64>,
    mut track: Option<&mut speech::Track>,
) -> Result<()> {
    let stride = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) / 4;
    let mut command =
        Command::new(std::env::var_os("EO_FFMPEG").unwrap_or_else(|| "ffmpeg".into()));
    command.args([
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
        "-f",
        "mp4",
    ]);
    if track.is_none() {
        command.args(["-movflags", "+faststart"]);
    }
    if let Some(bytes) = max_bytes {
        command.arg("-fs").arg(bytes.to_string());
    }
    let mut child = command
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .context("start FFmpeg with libx264 (set EO_FFMPEG on the game host)")?;
    let result = (|| -> Result<()> {
        let mut pipe = child.stdin.take().context("no FFmpeg input")?;
        // The next timestamp determines how many 60 Hz slots the last
        // image occupies. Frame-step mode always sends consecutive slots.
        let mut previous: Option<(u32, frame::Readback, Option<SpeechFrame>)> = None;
        loop {
            let packet = packets
                .recv_timeout(Duration::from_secs(15))
                .context("recording cancelled or game stopped presenting")?;
            let next = match &packet {
                Packet::Frame(n, ..) | Packet::Finish(n) => *n,
            };
            if let Some((index, frame, snapshot)) = previous.take() {
                ensure!(next > index, "invalid frame order");
                let slots = next - index;
                let buffer = frame.stream(&mut pipe, slots)?;
                if let Some(track) = track.as_deref_mut() {
                    track.append(&snapshot.unwrap_or_default(), slots)?;
                }
                buffers
                    .send(buffer)
                    .map_err(|_| anyhow::anyhow!("recording cancelled"))?;
            } else {
                ensure!(next == 0, "recording must begin at frame zero");
            }
            match packet {
                Packet::Frame(n, frame, speech) => previous = Some((n, frame, speech)),
                Packet::Finish(n) => {
                    ensure!(n > 0, "recording stopped before first frame");
                    return Ok(());
                }
            }
        }
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let code = child.wait()?;
    result?;
    let size = path.metadata()?.len();
    ensure!(
        max_bytes.is_none_or(|limit| size < limit),
        "observation reached its file size limit"
    );
    ensure!(
        code.success() && size > 0,
        "FFmpeg failed ({code}), check libx264 and available disk space"
    );
    Ok(())
}
