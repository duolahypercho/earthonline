# Real-Time Spatialized Neural NPC Voice Engine (`eo-audio`)

Earth Online's opt-in spatial NPC voice and lip-sync pipeline (`native/eo-audio/src/npc_voice.rs` + `native/tools/npc_voice_worker.py`) synthesizes distinct, context-grounded spoken dialogue on the fly with **zero pre-generated multi-gigabyte voice packs** and **zero main-thread or audio-callback blocking**.

It is **OFF by default** (`NpcVoiceConfig::default().enabled == false`). When disabled, no worker thread spawns, no voice slots run, and `eo-audio` output is bit-for-bit identical to baseline.

## Architecture

1. **Non-blocking submission (`NpcVoiceRuntime::submit`):**
   Accepts `VoiceRequest` records (mirroring `eo-sim`'s `DialogueEvent` and `NpcVoiceProfile`). Lookahead pre-buffer requests (`lookahead_prebuffer: true`, within `34 m`) synthesize asynchronously into an in-RAM 32-clip LRU cache so nearby banter starts with **0 ms latency** the instant a turn begins.
2. **Dedicated synthesis worker (`eo-npc-voice` thread) with 3-tier fallback:**
   - **Tier A — Local Neural VoiceDesign TTS (`native/tools/npc_voice_worker.py`):** Persistent JSON-lines Python daemon keeping `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit` (or any configured `mlx-audio` TTS model) warm in unified memory, generating unique expressive voices directly from text persona descriptions (`VoiceSpec::persona_desc`) and emotion tags. Optionally rewrites lines via any local OpenAI-compatible SLM endpoint (`EO_NPC_LLM_URL`, e.g. `llama-server`) with instant fallback to the built-in line on timeout or offline mode.
   - **Tier B — macOS Expressive Speech Bridge:** Uses native macOS `say` (dynamically probing installed voices across age/gender pools, 48 kHz mono 16-bit PCM WAV) conditioned through a pure-Rust outdoor vocal DSP chain (85 Hz high-pass, chest warmth & clarity EQ, de-essing, exertion breath texture, soft-knee compressor, and broadcast RMS/peak calibration).
   - **Tier C — Pure-Rust Deterministic Vocal Fallback:** Zero-external-process English phoneme-driven 3-formant biquad + fricative/plosive synthesizer with expressive intonation contours for CI, Linux, and deterministic tests.
3. **Lock-free 3D street-scale mixing (`eo-audio::Mixer`):**
   Synthesized 48 kHz mono `Arc<[f32]>` clips enter `Mixer` through wait-free `rtrb` rings (`VoiceSlotMsg`), and spent buffers return on a wait-free retire ring so the audio callback thread never locks, allocates, or frees memory. Each active slot applies:
   - Stereo equal-power panning + subtle binaural interaural time difference (ITD up to 0.62 ms)
   - Street-scale inverse-distance rolloff (`1.5 m .. 26 m`)
   - **Speaker head-orientation directional cone low-pass** (clear up to 16 kHz when facing the listener, smoothly muffled to ~2.2 kHz and -5 dB when talking away)
   - Air absorption & listener rear head-shadowing
   - **Outdoor street-canyon early reflections** (18–35 ms decorrelated L/R facade taps damped at 2.5–3.4 kHz)
   - **Concurrency cap & barge-in:** Max 3 simultaneous active spatial NPC voices (priority + proximity arbitration) and smooth **40 ms ramp cuts** on mid-sentence barge-in interruptions (`interrupt_speaker: true`).
4. **Sample-accurate 60 Hz 15-viseme lip-sync (`SpeechVisemeFrame`):**
   Fuses English grapheme-to-viseme rules, word timing spans, and real synthesized PCM acoustics (Hann RMS energy, zero-crossing sibilance, spectral tilt, syllable onset stress beats, co-articulation anticipation, and crisp bilabial `VI_PP` mouth closures). Indexed identically to `eo-agents::morphs` (`VI_SIL = 0` .. `VI_U = 14`) and synchronized to `Mixer`'s atomic playback cursor via `NpcVoiceRuntime::active_viseme_frame(citizen_id, sim_time_s)`.

## Environment Variables

All tool discovery is via `PATH` or environment variables (never hardcoded paths):

| Variable | Purpose | Default |
| --- | --- | --- |
| `EO_NPC_TTS_BACKEND` | Force backend: `auto`, `neural`, `say`, or `rust` | `auto` |
| `EO_NPC_VOICE_WORKER` | Path to `npc_voice_worker.py` | auto-discovered from repo `native/tools/npc_voice_worker.py` |
| `EO_NPC_TTS_PYTHON` | Python binary with `mlx_audio` installed | `python3` on `PATH` (if `mlx_audio` importable) |
| `EO_NPC_TTS_USE_UV` | Set to `1` to launch via `uv run --with mlx-audio python` | `0` |
| `EO_NPC_TTS_MODEL` | HuggingFace repo or local model directory | `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit` |
| `EO_NPC_TTS_ALLOW_DOWNLOAD` | Set to `1` to allow downloading uncached HF weights in `--stdio` mode | `0` (offline-safe fallback) |
| `EO_NPC_LLM_URL` | Optional local OpenAI-compatible SLM URL (`llama-server`, etc.) | unset (disabled) |
| `EO_NPC_LLM_MODEL` | Model name sent to `EO_NPC_LLM_URL` | `local` |

## Testing & Audio Proof Demo

Run the `eo-audio` release test suite:

```sh
cargo test --manifest-path native/Cargo.toml --release -p eo-audio
```

Render the 4 matched A/B blind-listening scenarios (`V1..V4`, both `*_baseline.wav` procedural formants and `*_candidate.wav` spatialized spoken voices, plus 60 Hz `*_visemes.json` timelines and `summary.json`):

```sh
# Tier B (macOS expressive speech bridge)
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo --backend say

# Tier C (deterministic pure-Rust fallback, runs on any OS/CI)
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo-rust --backend rust

# Tier A (local MLX neural VoiceDesign TTS when mlx_audio + model weights are present)
EO_NPC_TTS_PYTHON=/path/to/venv/bin/python \
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo-neural --backend neural
```

Standalone worker self-test & benchmark:

```sh
python3 native/tools/npc_voice_worker.py --self-test --allow-download --out-dir /tmp/eo-voice-selftest
```

### Scenarios in `npc_voice_demo`

| ID | Scenario | Verifies |
| --- | --- | --- |
| `V1` | 2-NPC sidewalk cafe banter (`A <-> B`) while listener walks `16 m -> 2 m -> 12 m` | Lookahead 0 ms cache hits, stereo panning sweep, distance rolloff, head-cone off-axis muffling, street reflections |
| `V2` | Sidewalk bump + heated argument + bystander witness gossip | Distinct personas, emotional intensity, spatial separation, witness gossip delivery |
| `V3` | Sudden rain onset & umbrella scramble (3 close + 1 distant speaker) | Simultaneous voices, max-3 concurrency cap, priority/proximity arbitration |
| `V4` | Mid-sentence barge-in interruption | Smooth 40 ms fade-out cut with zero click + immediate urgent reactive exclamation & synced viseme handoff |

## Measured Local Synthesis Benchmarks (Apple M5 Ultra, macOS)

Measured via `npc_voice_demo` across all 4 scenarios (`V1..V4`, 14 lines total, persistent warm worker):

| Backend Tier | Avg Synthesis Latency / Line | Avg Real-Time Factor (RTF) | Notes |
| --- | --- | --- | --- |
| **Tier A (`tier_a_neural`, `Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit`)** | **620–892 ms** (warm: **533 ms**) | **0.204–0.249** (4.0x–4.9x real-time) | Expressive voice design from text persona + emotion; zero pre-recorded packs |
| **Tier B (`tier_b_macos_say`)** | **414–660 ms** | **0.141–0.281** (3.6x–7.1x real-time) | Native macOS `say` 48 kHz + pure-Rust outdoor vocal EQ/dynamics DSP |
| **Tier C (`tier_c_rust_fallback`)** | **4.1–6.6 ms** | **0.001–0.002** | Zero external processes, 100% deterministic for Linux/CI/tests |

With lookahead pre-buffering enabled (`lookahead_prebuffer: true`), cached dialogue turns start playback with **0 ms latency** on the frame the line triggers.
