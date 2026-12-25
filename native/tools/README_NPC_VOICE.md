# Real-Time Spatialized Neural NPC Voice Engine (`eo-audio`)

Earth Online's opt-in spatial NPC voice and lip-sync pipeline (`native/eo-audio/src/npc_voice.rs` + `native/tools/npc_voice_worker.py`) synthesizes distinct, context-grounded spoken dialogue on the fly with **zero pre-generated multi-gigabyte voice packs** and **zero main-thread or audio-callback blocking**.

It is **OFF by default** (`NpcVoiceConfig::default().enabled == false`). When disabled, no worker thread spawns, no voice slots run, and `eo-audio` output is bit-for-bit identical to baseline.

## Architecture

1. **Non-blocking submission, lookahead & frequent-bark RAM cache (`NpcVoiceRuntime::submit`):**
   - Accepts `VoiceRequest` records (mirroring `eo-sim`'s `DialogueEvent` and `NpcVoiceProfile`).
   - **Lookahead pre-buffer cache:** Pre-buffer requests (`lookahead_prebuffer: true`, within `34 m`) synthesize asynchronously into an in-RAM 32-clip LRU cache so nearby banter starts with **0.0 ms latency** the instant a turn begins.
   - **Frequent-Bark RAM Cache:** Short, high-frequency street reactions (`<= 5 words`, e.g. *"Watch it!"*, *"Hey!"*, *"Hands up!"*, *"Whoa!"*) are keyed by `(voice_persona_bucket, emotion_tag, normalized_text)` across 16 acoustic persona buckets (`gender × age_band × pitch_bin`). Repeat crowd barks hit RAM directly at **0.0 ms CPU/GPU** with zero worker bursts.
2. **Dedicated synthesis worker (`eo-npc-voice` thread) with 3-tier fallback:**
   - **Tier A — Local Neural VoiceDesign TTS (`native/tools/npc_voice_worker.py`):** Persistent JSON-lines Python daemon keeping `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit` (or any configured `mlx-audio` TTS model) warm in unified memory, generating unique expressive voices directly from text persona descriptions (`VoiceSpec::persona_desc`) and emotion tags. Optionally rewrites lines via any local OpenAI-compatible SLM endpoint (`EO_NPC_LLM_URL`, e.g. CPU-only `llama-server -ngl 0`) with instant fallback to the built-in line on timeout or offline mode.
   - **Tier B — macOS Expressive Speech Bridge:** Uses native macOS `say` (dynamically probing installed voices across age/gender pools, 48 kHz mono 16-bit PCM WAV) conditioned through the pure-Rust outdoor vocal DSP chain.
   - **Tier C — Pure-Rust Deterministic Vocal Fallback:** Zero-external-process English phoneme-driven 3-formant biquad + fricative/plosive synthesizer with expressive intonation contours (including breathy whisper synthesis for `whispered_911`) for CI, Linux, and deterministic tests.
3. **Per-utterance RMS loudness leveling & outdoor vocal conditioning (`condition_outdoor_voice` / `level_utterance_rms`):**
   - Applies an 85 Hz high-pass, chest warmth (`220 Hz`) + clarity presence (`2.7 kHz`) EQ, gentle `7.4 kHz` outdoor de-ess smoothing, exertion/whisper breath texture, and soft-knee compression.
   - **Active-speech gated RMS leveling:** Normalizes incoming TTS PCM softly toward a consistent `-18 dBFS` speech reference RMS ± emotion offset (`-23 dBFS` covert hushed 911 whispers, `-18 dBFS` calm/conversational, `-15.5 dBFS` terrified robbery/startled, `-14 dBFS` furious shove/brawl/carjack shouts) with a $C^1$-smooth `-1.5 dBFS` (`0.8414`) soft-clip ceiling so quiet lines never sit below peers and loud shouts never clip.
4. **Lock-free 3D street-scale mixing (`eo-audio::Mixer`):**
   Synthesized 48 kHz mono `Arc<[f32]>` clips enter `Mixer` through wait-free `rtrb` rings (`VoiceSlotMsg`), and spent buffers return on a wait-free retire ring so the audio callback thread never locks, allocates, or frees memory. Each active slot applies:
   - Stereo equal-power panning + subtle binaural interaural time difference (ITD up to `0.62 ms`)
   - Street-scale inverse-distance rolloff (`1.5 m .. 26 m`, steepened beyond `9 m`)
   - **Speaker head-orientation directional cone low-pass** (clear up to `16 kHz` when facing the listener, smoothly muffled to `~1.75 kHz` and `-7.5 dB` when facing away)
   - Air absorption & listener rear head-shadowing
   - **Outdoor pavement/facade early reflections:** Stereo reflection pair (`~14 ms` left-biased pavement/near-facade bounce and `~27 ms` right-biased opposite-facade bounce with inverted polarity to avoid mono comb coloration, gentle `~3.5 kHz` low-pass, `-19 to -16 dB` scaled by `street_density` and distance) so close-range `2 m` voices sit genuinely outdoors on a real sidewalk
   - **Concurrency cap, onset ducking & barge-in:** Max 3 simultaneous active spatial NPC voices (priority + proximity arbitration), priority-weighted overlap ducking with a `0.65 s` newcomer onset boost so opening syllables cut through cleanly, and smooth **40 ms ramp cuts** on mid-sentence barge-in interruptions (`interrupt_speaker: true`).
5. **Sample-accurate 60 Hz 15-viseme lip-sync (`SpeechVisemeFrame`):**
   Fuses English grapheme-to-viseme rules, word timing spans, and real synthesized PCM acoustics (Hann RMS energy, zero-crossing sibilance, spectral tilt, syllable onset stress beats, co-articulation anticipation, and crisp bilabial `VI_PP` mouth closures). Indexed identically to `eo-agents::morphs` (`VI_SIL = 0` .. `VI_U = 14`) and synchronized to `Mixer`'s atomic playback cursor via `NpcVoiceRuntime::active_viseme_frame(citizen_id, sim_time_s)`.

## VoiceDesign Emotion Profiles

`native/tools/npc_voice_worker.py` maps each `VoiceRequest.emotion_tag` to acoustic acting directions (paired with matching RMS targets in `npc_voice.rs`):

| `emotion_tag` | Target RMS (dBFS) | VoiceDesign Direction Summary |
| --- | --- | --- |
| `calm` / `wet_miserable` | `-18.0` | Steady relaxed outdoor cadence / weary damp exasperated sigh |
| `warm` / `amused` / `relaxed_corner_laugh` | `-17.6` | Genuine warm smile / playful chuckle / laid-back airy laugh & amused exhale |
| `rushed` | `-17.0` | Hurried brisk commuter slightly out of breath |
| `annoyed` | `-16.6 .. -15.2` | Irritated clipped defensive edge, elevated volume |
| `startled` / `panicked` | `-15.8 .. -14.8` | Sudden sharp surprised reaction / fast urgent high-tension alarm |
| `terrified_robbery` | `-15.5` | Shaking, trembling fearful voice on verge of tears, pleading compliance |
| `shove_furious` | `-14.0` | Angry elevated warning voice, firm urgent confrontation, raised volume |
| `brawl_aggressive` | `-14.0` | Raw adrenaline street brawl shout, forceful urgent vocal intensity |
| `carjack_panic` | `-14.0` | Urgent loud frantic shouting, high-adrenaline fear, clear forceful projection |
| `whispered_911` | `-23.0` | Hushed covert stealth whisper close to phone mic (never shouts even at high arousal) |

## Zero-GPU-Contention CPU-Only SLM Setup (`llama-server -ngl 0`)

To enable optional live contextual dialogue rewriting (`slm_context_json`) **without stealing a single millisecond of Metal/wgpu GPU frame budget** from Earth Online's renderer or MLX neural TTS, launch `llama-server` strictly on CPU cores (`-ngl 0 --device none`, `0/29` GPU layers, **0.00% GPU impact**) using the bundled zero-dependency launcher `native/tools/run_npc_llm.sh`:

```sh
# 1. Cache an Apache-2.0 quantized Qwen3 GGUF strictly OUTSIDE the repository:
mkdir -p "$HOME/.cache/earth-online/llm"
curl -fL -o "$HOME/.cache/earth-online/llm/Qwen3-1.7B-Q4_K_M.gguf" \
  "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf"

# 2. Start CPU-only llama-server (0 GPU layers, thinking disabled, default 127.0.0.1:8088):
./native/tools/run_npc_llm.sh

# 3. Point Earth Online / npc_voice_worker.py at the local OpenAI-compatible endpoint:
export EO_NPC_LLM_URL="http://127.0.0.1:8088/v1/chat/completions"
export EO_NPC_LLM_MODEL="local"
```

- **Strict CPU isolation (`-ngl 0 --device none`):** Verified in `llama-server` startup logs (`offloaded 0/29 layers to GPU`, `CPU_REPACK` weights `1049.96 MiB`, `CPU KV` `224.00 MiB`, `CPU compute` `57.02 MiB`), keeping GPU queues at **0.00%** utilization during live gameplay and GPU frame benches.
- **Deterministic spoken-dialogue & neural TTS hardening:** `npc_voice_worker.py` sends both `chat_template_kwargs: {"enable_thinking": false}` and `/no_think` with strictly zero scene-specific few-shot examples (preventing cross-scene leakage), supports per-turn `avoid_openers`, `avoid_phrases`, and a 4-word contiguous n-gram anti-echo guard (`_shares_contiguous_ngram`) across adjacent turns plus `must_reply` turn-to-turn Q&A grounding, and deterministically strips any `<think>...</think>` blocks, quotes, speaker labels, stage directions (`*laughs*`, `(whispers)`), markdown, third-person narration, archaic/corrupt openers, and mid-clause truncations on dangling function words into complete 4–16 word modern spoken sentences. It normalizes em-dashes/en-dashes to natural commas/periods and `911` → `Nine-one-one` **both before and after** LLM rewriting. On the MLX TTS side, it locks per-`(citizen_id, emotion_family)` VoiceDesign conditioning (`_citizen_instruct_cache`) + deterministic per-citizen RNG seeding + stabilized sampling (`temperature=0.62`, `top_p=0.90`, `top_k=35`) for multi-turn vocal continuity (never mutating `instruct` on retries), reserves generous `max_tokens` headroom (`max(120, min(260, words * 12 + 48))`) paired with active end-clip cutoff detection (`is_end_clipped`), choppy-pause/sluggish-pacing detection (`has_choppy_pauses`), and a 1-retry guard, protects soft unstressed opening syllables (`trim_leading_silence_and_sigh` with `-46 dBFS` floor, `60 ms` pre-onset safety pad, strict `>10 dB` quieter isolated-sigh threshold, and `soft_tame_peaks` transient control), and trims isolated trailing post-silence breath/gasp bursts (`trim_isolated_tail_burst`) with smooth 15 ms cosine fades.
- **Hard telemetry & fail-safe offline parity:** Every JSON-lines response includes `llm_used`, `llm_ms`, `llm_model`, `llm_text`, `llm_tok_s`, `tts_synth_ms`, `synth_ms`, `total_ms`, and `rtf`. When `EO_NPC_LLM_URL` is unset, unreachable, or times out (`--llm-timeout`, default `4.0 s`), `npc_voice_worker.py` immediately falls back to the built-in line with `llm_used: false`.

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
| `EO_NPC_LLM_URL` | Optional local OpenAI-compatible SLM URL (`llama-server -ngl 0`, etc.) | unset (disabled) |
| `EO_NPC_LLM_MODEL` | Model name sent to `EO_NPC_LLM_URL` (or GGUF path in `run_npc_llm.sh`) | `local` (`$HOME/.cache/earth-online/llm/Qwen3-1.7B-Q4_K_M.gguf`) |
| `EO_NPC_LLM_TIMEOUT` | HTTP timeout in seconds for local SLM rewrite requests | `4.0` |
| `EO_NPC_VOICE_TELEMETRY_LOG` | Optional JSONL file path to append per-request LLM/TTS telemetry | unset (disabled) |

## Testing & Audio Proof Demo

Run the `eo-audio` release test suite (includes outdoor 14 ms/27 ms reflection, per-utterance RMS leveling & `-1.5 dBFS` soft-clip, and frequent-bark RAM cache unit tests):

```sh
cargo test --manifest-path native/Cargo.toml --release -p eo-audio
```

Render all 8 matched A/B stereo scenarios (`V1..V8`, both `*_baseline.wav` procedural formants and `*_candidate.wav` spatialized spoken voices, plus 60 Hz `*_visemes.json` timelines and `summary.json`, or anonymized `--blind-pack --seed <u64>`):

```sh
# Tier A (local MLX neural VoiceDesign TTS via uv or EO_NPC_TTS_PYTHON)
EO_NPC_TTS_USE_UV=1 \
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo-neural --backend neural

# Tier B (macOS expressive speech bridge)
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo --backend say

# Tier C (deterministic pure-Rust fallback, runs on any OS/CI)
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --out /tmp/eo-npc-voice-demo-rust --backend rust
```

Standalone worker self-test & benchmark:

```sh
python3 native/tools/npc_voice_worker.py --self-test --allow-download --out-dir /tmp/eo-voice-selftest
```

Live end-to-end CPU Qwen3 LLM → MLX neural stereo showcase (`L1–L5`, writes `L1_live.wav..L5_live.wav` + `live_llm_report.json`):

```sh
# Terminal 1: start CPU-only llama-server (-ngl 0, 0.00% GPU usage)
./native/tools/run_npc_llm.sh

# Terminal 2: run live LLM -> neural VoiceDesign spatial stereo showcase
EO_NPC_LLM_URL="http://127.0.0.1:8088/v1/chat/completions" \
cargo run --manifest-path native/Cargo.toml --release -p eo-audio --example npc_voice_demo -- \
  --live-llm-showcase --out /tmp/eo-live-qwen3-showcase
```

### Live LLM → Neural TTS Showcase Scenarios (`L1–L5`)

| ID | Scene | Verifies |
| --- | --- | --- |
| `L1` | Player Greets Sidewalk Stranger | Live contextual greeting banter, passing dog-walker chime-in, listener walk-up spatialization |
| `L2` | Escalating Shove Confrontation | Multi-stage escalation (`startled -> shove_furious -> brawl_aggressive -> panicked`), dynamic clash movement |
| `L3` | Occupied Carjacking + Witness 911 | High-adrenaline `carjack_panic` driver/passenger split, peripheral Market Street witness `911` → `Nine-one-one` articulation |
| `L4` | Bay Market Store Robbery + Covert 911 Whisper | Trembling cashier compliance, bolting shopper pan, `-23 dBFS` covert `whispered_911` call with `Nine-one-one` articulation |
| `L5` | 3-Person Corner Hangout Smoke Break | 3-way wide L/C/R `relaxed_corner_laugh` banter + Left → Center → Right passing neighbor sweep |

### Scenarios in `npc_voice_demo` (`V1–V8`)

| ID | Scenario | Verifies |
| --- | --- | --- |
| `V1` | 2-NPC sidewalk cafe banter (`A <-> B`) while listener walks `16 m -> 2 m -> 12 m` (15.0 s) | Lookahead 0 ms cache hits, stereo panning sweep, distance rolloff, head-cone muffling, 14/27 ms outdoor sidewalk reflections |
| `V2` | Sidewalk bump + heated argument + bystander witness gossip (11.0 s) | Distinct personas, emotional intensity, wide foreground L/R separation, peripheral witness depth |
| `V3` | Sudden rain onset & umbrella scramble (3 close wide L/C/R + 1 distant speaker, 7.5 s) | Wide L/C/R stereo spread, staggered crowd clarity, onset ducking, max-3 concurrency cap |
| `V4` | Mid-sentence barge-in interruption (4.5 s) | Smooth 40 ms fade-out cut with zero click, RMS loudness parity, head-snap directivity, synced viseme handoff |
| `V5` | Escalating shove -> street brawl + two distinct bystanders (12.0 s) | 3-stage escalation (`startled -> shove_furious -> brawl_aggressive`), dynamic clash movement, opposite-side bystanders |
| `V6` | Occupied carjacking + opposite-side passenger bail + peripheral witness 911 (12.5 s) | `carjack_panic` L/R crisis contrast, moving passenger sprint Doppler/pan, 9.2 m peripheral Market St 911 depth |
| `V7` | Bay Market store robbery (13.0 s) | `terrified_robbery` trembling cashier, bolting shopper pan, `-23 dBFS` covert hushed `whispered_911` dynamic contrast |
| `V8` | 3-person corner hangout & smoke break + passing neighbor walk-by (14.5 s) | `relaxed_corner_laugh` warm 3-way overlapping laughs/backchannels across L/C/R, smooth Left -> Center -> Right neighbor walk-by sweep |

## Measured Local Synthesis Benchmarks (Apple M5 Ultra, macOS)

Measured via `npc_voice_demo` across all 8 scenarios (`V1..V8`, 34 lines total, persistent warm worker):

| Backend Tier | Avg Synthesis Latency / Line | Avg Real-Time Factor (RTF) | Notes |
| --- | --- | --- | --- |
| **Tier A (`tier_a_neural`, `Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit`)** | **628.6–1005.3 ms** warm (**1128.5 ms** overall mean incl. cold start) | **0.256–0.360** warm (**0.343** overall mean, ~3x–4x real-time) | Expressive VoiceDesign from text persona + 14 emotion directions; zero pre-recorded packs; `0` limited frames across all 16 V1–V8 WAVs |
| **Tier B (`tier_b_macos_say`)** | **414–660 ms** | **0.141–0.281** (3.6x–7.1x real-time) | Native macOS `say` 48 kHz + pure-Rust outdoor vocal EQ/dynamics DSP |
| **Tier C (`tier_c_rust_fallback`)** | **4.1–6.6 ms** | **0.001–0.002** | Zero external processes, 100% deterministic for Linux/CI/tests |

With lookahead pre-buffering (`lookahead_prebuffer: true`) and the frequent-bark RAM cache (`<= 5 words`), cached turns and repeat street barks play with **0.0 ms synthesis latency** and zero worker GPU bursts.

### Measured Live CPU-Only Qwen3 LLM → MLX Neural TTS End-to-End Benchmarks (`L1–L5`, Apple Silicon macOS)

Measured across all 5 interactive showcase scenes (`L1–L5`, 20 live turns total, `20/20 llm_used: true`, `20/20 mlx_qwen3_tts`, `0` `<think>` residues, `0` em-dashes, `100%` clean `Nine-one-one` articulation, `0` limited frames, `-180.0 dBFS` clean silence tails on all 5 WAVs) using `Qwen3-1.7B-Q4_K_M.gguf` (1.11 GB Apache-2.0 GGUF) on `llama-server -ngl 0 --device none -t 8 -c 2048 -np 2`:

| Metric | Measured Value | Notes |
| --- | --- | --- |
| **GPU Impact (LLM)** | **0.00% (`0/29` layers offloaded to GPU)** | Verified via `llama-server` (`CPU_REPACK` + `CPU KV` + `CPU compute`, zero Metal buffers) |
| **LLM Latency / Line (CPU-only)** | **505.6 ms** mean (**283.2 ms** min, **896.2 ms** max) | Includes prompt eval + decode over HTTP loopback (`0` fallbacks, `20/20` complete sentences) |
| **LLM Decode Throughput (CPU-only)** | **115.0 tok/s** mean (up to **132.4 tok/s**) | 8 CPU threads (`CPU_REPACK` ARM64 kernels) |
| **LLM RAM Footprint (`llama-server`)** | **2.41–2.85 GiB RSS** (`2464–2920 MiB`) | `1050 MiB` repacked weights + `224 MiB` KV (2 slots × 1024 ctx) + `57 MiB` compute + mapped buffers |
| **Neural TTS Latency (`Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit`)** | **1570.5 ms** mean (**RTF = 0.381**, ~2.6× real-time; 19/20 turns **0.185–0.629 RTF**) | Per-`(citizen_id, emotion_family)` locked VoiceDesign conditioning (`temp=0.62`) + `is_end_clipped`/`has_choppy_pauses` 1-retry guard + `-46 dBFS`/`60 ms` soft-onset protection & trailing gasp trim (`2.77–5.97 s` crisp clips, `0` mid-word cutoffs) |
| **Combined End-to-End (LLM + TTS)** | **2076.0 ms** mean | Pre-buffered ahead of conversational turns via lookahead cache |
