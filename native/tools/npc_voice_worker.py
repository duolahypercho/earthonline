#!/usr/bin/env python3
"""Persistent JSON-lines neural NPC voice synthesis worker for Earth Online (`eo-audio`).

Protocol (`--stdio`):
  Startup stdout line:
    {"type":"ready","ok":true,"backend":"mlx_qwen3_tts","model":"...","sample_rate":48000,"llm_enabled":false}
  Request stdin line (one JSON object per line):
    {"id":42,"citizen_id":7,"text":"Watch where you're going!","persona":"warm hurried young woman","emotion":"annoyed","arousal":0.7,"anger":0.6,"valence":-0.4,"exertion":0.2,"speaking_rate":1.05,"slm_context":null}
  Response stdout line:
    {"id":42,"ok":true,"text":"Watch where you're going!","wav_path":"/tmp/eo-npc-tts-42.wav","sample_rate":48000,"duration_s":1.42,"synth_ms":310.4,"rtf":0.218,"backend":"mlx_qwen3_tts","word_spans":[...]}
  Shutdown stdin line:
    {"cmd":"quit"}

Environment variables (zero hardcoded paths):
  EO_NPC_TTS_MODEL          HuggingFace repo or local dir (default: mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit)
  EO_NPC_TTS_ALLOW_DOWNLOAD Set to 1 to allow downloading uncached model weights (default: 0 in --stdio)
  EO_NPC_LLM_URL            Optional OpenAI-compatible chat completions URL (e.g. http://127.0.0.1:8080/v1/chat/completions)
  EO_NPC_LLM_MODEL          Optional model id for the local SLM endpoint (default: local)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
TARGET_RATE = 48_000

EMOTION_DIRECTIONS: dict[str, str] = {
    "calm": "relaxed, natural conversational outdoor voice, steady breath",
    "warm": "friendly, genuine warm smile in the voice, casual upbeat street tone",
    "annoyed": "irritated, clipped, defensive edge, elevated volume",
    "startled": "sudden sharp surprised gasp and reactive urgent tone",
    "panicked": "breathless, urgent, high tension, quick alarmed delivery",
    "amused": "light chuckle in the voice, bright playful cadence",
    "rushed": "hurried, brisk pace, slightly out of breath commuter",
    "wet_miserable": "shivering, exasperated, slightly damp weary sighing delivery",
    "shove_furious": "explosive street anger, harsh chesty warning snarl, clipped aggressive projection, clenched jaw tension",
    "brawl_aggressive": "raw adrenaline-fueled street brawl shout, strained rough vocal cords, rapid confrontational energy",
    "terrified_robbery": "shaking, trembling fearful voice on the verge of tears, uneven shaky breaths, pleading hurried compliance",
    "carjack_panic": "frantic terrified shouting mid-struggle, adrenaline-spiked strained voice, breathless urgent terror",
    "whispered_911": "hushed urgent covert whisper, very quiet breathy voice close to a phone mic, trembling stealthy desperation trying not to be overheard",
    "relaxed_corner_laugh": "warm laid-back street corner banter with a genuine airy laugh and amused exhale, effortless smiling Bay Area cadence",
}


def emit_json(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(msg: str) -> None:
    sys.stderr.write(f"[npc_voice_worker] {msg}\n")
    sys.stderr.flush()


_RE_911 = re.compile(r"\b911\b")


def normalize_tts_text(text: str) -> str:
    """Expand ambiguous short digit sequences so neural TTS articulates every digit cleanly."""
    def _repl_911(match: re.Match[str]) -> str:
        prefix = text[: match.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?", "—", "-", ":", "\"", "'")):
            return "Nine-one-one"
        return "nine-one-one"

    return _RE_911.sub(_repl_911, text)


def resolve_local_model_dir(model_id: str) -> Path | None:
    p = Path(model_id)
    if p.is_dir() and (p / "config.json").is_file():
        return p
    if "/" not in model_id:
        return None
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        hub_root = Path(hub_cache)
    else:
        hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        hub_root = hf_home / "hub"
    repo_dir = hub_root / f"models--{model_id.replace('/', '--')}"
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        return None
    candidates: list[Path] = []
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if rev:
            candidates.append(snaps_dir / rev)
    candidates.extend(sorted(snaps_dir.iterdir(), reverse=True))
    for cand in candidates:
        if cand.is_dir() and (cand / "config.json").is_file() and any(cand.rglob("*.safetensors")):
            return cand
    return None


def build_voice_instruct(req: dict[str, Any]) -> str:
    persona = str(req.get("persona") or "").strip()
    gender = str(req.get("gender") or "").strip()
    age_band = str(req.get("age_band") or "").strip()
    emotion = str(req.get("emotion") or "calm").strip().lower()
    arousal = float(req.get("arousal") or 0.3)
    anger = float(req.get("anger") or 0.0)
    exertion = float(req.get("exertion") or 0.0)
    rate = float(req.get("speaking_rate") or 1.0)

    parts: list[str] = []
    if persona:
        parts.append(persona)
    else:
        desc = " ".join(x for x in (age_band, gender, "San Francisco street resident") if x)
        parts.append(desc)

    emo_desc = EMOTION_DIRECTIONS.get(emotion, EMOTION_DIRECTIONS["calm"])
    parts.append(emo_desc)
    is_whisper = emotion in ("whispered_911", "whisper", "hushed")
    if is_whisper:
        parts.append("strictly low whispered volume, soft breathy voice, never shouting")
    else:
        if anger > 0.55:
            parts.append("sharp confrontational intensity")
        elif arousal > 0.72:
            parts.append("high vocal energy")
    if exertion > 0.45 and not is_whisper:
        parts.append("slightly out of breath")
    if rate > 1.12:
        parts.append("speaking quickly")
    elif rate < 0.88:
        parts.append("measured slower pace")
    return ", ".join(parts) + "."


def maybe_rewrite_with_slm(
    base_text: str,
    slm_context: Any,
    llm_url: str | None,
    llm_model: str,
    timeout_s: float,
) -> str:
    if not llm_url or not slm_context:
        return base_text
    endpoint = llm_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint = endpoint + "/chat/completions"
        else:
            endpoint = endpoint + "/v1/chat/completions"

    system_prompt = (
        "You write ONE ultra-natural spoken San Francisco street dialogue line (3 to 13 words). "
        "Return ONLY the spoken words with natural contractions and punctuation, no quotes, no speaker labels."
    )
    user_prompt = json.dumps(
        {"fallback_line": base_text, "context": slm_context},
        ensure_ascii=False,
    )
    payload = json.dumps(
        {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 32,
            "temperature": 0.7,
            "stream": False,
        }
    ).encode("utf-8")

    try:
        http_req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        content = content.strip("\"' \n\r\t")
        words = content.split()
        if 1 <= len(words) <= 18 and len(content) <= 140:
            return content
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        log(f"SLM rewrite skipped ({exc}); using built-in line")
    return base_text


def estimate_word_spans(text: str, samples: list[float], sample_rate: int) -> list[dict[str, Any]]:
    words = text.split()
    if not words or not samples:
        return []
    dur = len(samples) / float(sample_rate)
    peak = max((abs(x) for x in samples), default=0.0)
    s0, s1 = 0.0, dur
    if peak > 1e-5:
        thr = peak * 0.05
        first = next((i for i, x in enumerate(samples) if abs(x) >= thr), 0)
        last = next((i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) >= thr), len(samples) - 1)
        if last > first + int(0.05 * sample_rate):
            s0 = first / float(sample_rate)
            s1 = (last + 1) / float(sample_rate)
    active_dur = max(0.08, s1 - s0)
    weights = []
    for w in words:
        alpha = max(1, sum(1 for c in w if c.isalpha()))
        punct = 2.0 if w[-1:] in ".!?" else (1.2 if w[-1:] in ",;—" else 0.4)
        weights.append(alpha + punct)
    total_w = max(1.0, sum(weights))
    spans = []
    cur = s0
    for w, wt in zip(words, weights):
        span_len = active_dur * (wt / total_w)
        spans.append({"word": w, "start_s": round(cur, 4), "end_s": round(min(s1, cur + span_len), 4)})
        cur += span_len
    return spans


def write_wav_mono_i16(path: Path, samples: list[float], sample_rate: int) -> None:
    peak = max((abs(x) for x in samples), default=0.0)
    scale = (0.89 / peak) if peak > 0.89 else 1.0
    pcm = bytearray(len(samples) * 2)
    pack_into = struct.pack_into
    for i, x in enumerate(samples):
        v = int(max(-32767, min(32767, round(x * scale * 32767.0))))
        pack_into("<h", pcm, i * 2, v)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


class MlxNeuralSynthesizer:
    def __init__(self, model_id: str, allow_download: bool) -> None:
        self.model_id = model_id
        self.backend_name = "mlx_qwen3_tts"
        local_dir = resolve_local_model_dir(model_id)
        if local_dir is None and not allow_download:
            raise FileNotFoundError(
                f"Model '{model_id}' is not cached locally (set EO_NPC_TTS_ALLOW_DOWNLOAD=1 or --allow-download)."
            )
        load_target = str(local_dir) if local_dir is not None else model_id
        with contextlib.redirect_stdout(sys.stderr):
            import mlx.core as mx  # type: ignore
            import numpy as np  # type: ignore
            from mlx_audio.tts.utils import load_model  # type: ignore

            self.mx = mx
            self.np = np
            t0 = time.perf_counter()
            self.model = load_model(load_target)
            load_ms = (time.perf_counter() - t0) * 1000.0
            log(f"Loaded {load_target} in {load_ms:.1f} ms")
        self.native_rate = int(getattr(self.model, "sample_rate", 24_000) or 24_000)
        cfg = getattr(self.model, "config", None)
        self.tts_model_type = getattr(cfg, "tts_model_type", "")

    def synthesize(self, text: str, req: dict[str, Any]) -> tuple[list[float], int]:
        np = self.np
        instruct = build_voice_instruct(req)
        rate = float(req.get("speaking_rate") or 1.0)
        # Keep token budget tight for snappy street lines (12 Hz codec -> ~12 tokens/sec),
        # with comfortable headroom for expressive laughs, sighs, and trembling pauses.
        est_tokens = max(56, min(300, len(text.split()) * 15 + 36))
        chunks = []
        sr = self.native_rate
        with contextlib.redirect_stdout(sys.stderr):
            if self.tts_model_type == "voice_design" and hasattr(self.model, "generate_voice_design"):
                gen = self.model.generate_voice_design(
                    text=text,
                    instruct=instruct,
                    language="English",
                    max_tokens=est_tokens,
                    verbose=False,
                )
            else:
                gen = self.model.generate(
                    text=text,
                    instruct=instruct,
                    speed=max(0.75, min(1.35, rate)),
                    lang_code="en",
                    max_tokens=est_tokens,
                    verbose=False,
                )
            for result in gen:
                if getattr(result, "sample_rate", None):
                    sr = int(result.sample_rate)
                arr = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)
        if not chunks:
            return [], TARGET_RATE
        mono = np.concatenate(chunks)
        if sr != TARGET_RATE and mono.size > 1:
            dst_len = max(1, int(round(mono.size * (TARGET_RATE / float(sr)))))
            src_x = np.linspace(0.0, 1.0, mono.size, dtype=np.float64)
            dst_x = np.linspace(0.0, 1.0, dst_len, dtype=np.float64)
            mono = np.interp(dst_x, src_x, mono).astype(np.float32)
            sr = TARGET_RATE
        return mono.tolist(), sr


class MockSynthesizer:
    """Zero-dependency pure-Python synthesizer used strictly for protocol self-tests."""

    def __init__(self) -> None:
        self.backend_name = "mock_protocol"
        self.native_rate = TARGET_RATE

    def synthesize(self, text: str, req: dict[str, Any]) -> tuple[list[float], int]:
        words = max(1, len(text.split()))
        dur = min(3.0, max(0.35, words * 0.22))
        n = int(dur * TARGET_RATE)
        f0 = 155.0 + (int(req.get("citizen_id") or 1) % 7) * 18.0
        out = []
        for i in range(n):
            t = i / float(TARGET_RATE)
            env = min(1.0, t / 0.03) * min(1.0, (dur - t) / 0.04)
            syll = 0.5 + 0.5 * math.sin(2.0 * math.pi * 4.5 * t)
            sig = (0.55 * math.sin(2.0 * math.pi * f0 * t) + 0.25 * math.sin(2.0 * math.pi * f0 * 2.0 * t)) * env * syll
            out.append(sig * 0.35)
        return out, TARGET_RATE


def run_stdio_loop(synth: Any, model_id: str, llm_url: str | None, llm_model: str, llm_timeout: float) -> int:
    emit_json(
        {
            "type": "ready",
            "ok": True,
            "backend": synth.backend_name,
            "model": model_id,
            "sample_rate": TARGET_RATE,
            "llm_enabled": bool(llm_url),
        }
    )
    tmp_dir = Path(tempfile.gettempdir())
    pid = os.getpid()
    seq = 0
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            emit_json({"id": 0, "ok": False, "error": f"invalid_json: {exc}"})
            continue
        if req.get("cmd") == "quit":
            break
        req_id = req.get("id", 0)
        base_text = str(req.get("text") or "").strip()
        if not base_text:
            emit_json({"id": req_id, "ok": False, "error": "empty_text"})
            continue

        t0 = time.perf_counter()
        try:
            final_text = maybe_rewrite_with_slm(
                base_text, req.get("slm_context"), llm_url, llm_model, llm_timeout
            )
            spoken_text = normalize_tts_text(final_text)
            samples, sr = synth.synthesize(spoken_text, req)
            if not samples:
                emit_json({"id": req_id, "ok": False, "error": "empty_audio"})
                continue
            seq += 1
            wav_path = tmp_dir / f"eo-npc-tts-{pid}-{req_id}-{seq}.wav"
            write_wav_mono_i16(wav_path, samples, sr)
            duration_s = len(samples) / float(sr)
            synth_ms = (time.perf_counter() - t0) * 1000.0
            rtf = (synth_ms * 1e-3) / duration_s if duration_s > 0.01 else 0.0
            word_spans = estimate_word_spans(spoken_text, samples, sr)
            emit_json(
                {
                    "id": req_id,
                    "ok": True,
                    "text": spoken_text,
                    "wav_path": str(wav_path),
                    "sample_rate": sr,
                    "duration_s": round(duration_s, 4),
                    "synth_ms": round(synth_ms, 2),
                    "rtf": round(rtf, 4),
                    "backend": synth.backend_name,
                    "word_spans": word_spans,
                }
            )
        except Exception as exc:
            log(f"synthesis error for id={req_id}: {exc}")
            emit_json({"id": req_id, "ok": False, "error": str(exc)})
    return 0


def run_self_test(synth: Any, out_dir: Path | None) -> int:
    test_lines = [
        {
            "id": 1,
            "citizen_id": 11,
            "text": "Hey, did you grab a coffee before the fog rolled in?",
            "persona": "warm hurried young woman, light breathy cadence",
            "emotion": "warm",
            "arousal": 0.45,
            "anger": 0.0,
            "speaking_rate": 1.02,
        },
        {
            "id": 2,
            "citizen_id": 22,
            "text": "Whoa—watch where you're going!",
            "persona": "gravelly middle-aged man, brisk San Francisco accent",
            "emotion": "annoyed",
            "arousal": 0.82,
            "anger": 0.75,
            "speaking_rate": 1.08,
        },
    ]
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for req in test_lines:
        t0 = time.perf_counter()
        samples, sr = synth.synthesize(normalize_tts_text(req["text"]), req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dur = len(samples) / float(sr) if samples else 0.0
        rtf = (elapsed_ms * 1e-3) / dur if dur > 0.01 else 0.0
        wav_info = ""
        if out_dir and samples:
            p = out_dir / f"selftest_{req['id']}.wav"
            write_wav_mono_i16(p, samples, sr)
            wav_info = f" -> {p}"
        print(
            f"id={req['id']} backend={synth.backend_name} dur={dur:.2f}s "
            f"synth={elapsed_ms:.1f}ms RTF={rtf:.3f}{wav_info}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Earth Online persistent neural NPC voice worker")
    parser.add_argument("--stdio", action="store_true", help="Run JSON-lines stdin/stdout worker daemon")
    parser.add_argument("--self-test", action="store_true", help="Synthesize two benchmark lines and print RTF")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to save --self-test WAVs")
    parser.add_argument("--model", default=os.environ.get("EO_NPC_TTS_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--allow-download",
        action="store_true",
        default=os.environ.get("EO_NPC_TTS_ALLOW_DOWNLOAD", "0") in ("1", "true", "TRUE"),
    )
    parser.add_argument("--llm-url", default=os.environ.get("EO_NPC_LLM_URL", ""))
    parser.add_argument("--llm-model", default=os.environ.get("EO_NPC_LLM_MODEL", "local"))
    parser.add_argument("--llm-timeout", type=float, default=1.2)
    parser.add_argument(
        "--mock",
        action="store_true",
        default=os.environ.get("EO_NPC_TTS_MOCK", "0") in ("1", "true", "TRUE"),
        help="Use pure-Python mock backend for IPC tests",
    )
    args = parser.parse_args()

    llm_url = args.llm_url.strip() or None
    try:
        if args.mock:
            synth: Any = MockSynthesizer()
        else:
            synth = MlxNeuralSynthesizer(args.model, allow_download=args.allow_download)
    except Exception as exc:
        log(f"Neural TTS backend unavailable: {exc}")
        if args.stdio:
            emit_json({"type": "ready", "ok": False, "error": str(exc)})
            return 0
        return 1

    if args.self_test:
        return run_self_test(synth, args.out_dir)
    return run_stdio_loop(synth, args.model, llm_url, args.llm_model, args.llm_timeout)


if __name__ == "__main__":
    raise SystemExit(main())
