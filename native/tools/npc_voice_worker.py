#!/usr/bin/env python3
"""Persistent JSON-lines neural NPC voice synthesis worker for Earth Online (`eo-audio`).

Protocol (`--stdio`):
  Startup stdout line:
    {"type":"ready","ok":true,"backend":"mlx_qwen3_tts","model":"...","sample_rate":48000,"llm_enabled":false}
  Request stdin line (one JSON object per line):
    {"id":42,"citizen_id":7,"text":"Watch where you're going!","persona":"warm hurried young woman","emotion":"annoyed","arousal":0.7,"anger":0.6,"valence":-0.4,"exertion":0.2,"speaking_rate":1.05,"slm_context":null}
  Response stdout line:
    {"id":42,"ok":true,"text":"Watch where you're going!","wav_path":"/tmp/eo-npc-tts-42.wav","sample_rate":48000,"duration_s":1.42,"synth_ms":310.4,"tts_synth_ms":310.4,"total_ms":310.4,"rtf":0.218,"backend":"mlx_qwen3_tts","llm_used":false,"llm_ms":0.0,"llm_model":"","llm_text":null,"word_spans":[...]}
  Shutdown stdin line:
    {"cmd":"quit"}

Environment variables (zero hardcoded paths):
  EO_NPC_TTS_MODEL          HuggingFace repo or local dir (default: mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit)
  EO_NPC_TTS_ALLOW_DOWNLOAD Set to 1 to allow downloading uncached model weights (default: 0 in --stdio)
  EO_NPC_LLM_URL            Optional OpenAI-compatible chat completions URL (e.g. http://127.0.0.1:8088/v1/chat/completions)
  EO_NPC_LLM_MODEL          Optional model id for the local SLM endpoint (default: local)
  EO_NPC_LLM_TIMEOUT        Optional HTTP timeout in seconds for local SLM requests (default: 4.0)
  EO_NPC_VOICE_TELEMETRY_LOG Optional JSONL file path to append per-request LLM/TTS telemetry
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
    "startled": "sudden sharp surprised reaction, alert urgent tone",
    "panicked": "urgent, high tension, fast alarmed delivery",
    "amused": "light chuckle in the voice, bright playful cadence",
    "rushed": "hurried, brisk pace, slightly out of breath commuter",
    "wet_miserable": "shivering, exasperated, slightly damp weary delivery",
    "shove_furious": "angry elevated warning voice, firm urgent confrontation, tense raised volume",
    "brawl_aggressive": "raw adrenaline-fueled street brawl shout, forceful urgent vocal intensity, rapid confrontational energy",
    "terrified_robbery": "shaking, trembling fearful voice on the verge of tears, uneven shaky breaths, pleading hurried compliance",
    "carjack_panic": "urgent loud frantic shouting, high-adrenaline fear, clear forceful projection",
    "whispered_911": "hushed urgent covert whisper, very quiet breathy voice close to a phone mic, trembling stealthy desperation trying not to be overheard",
    "relaxed_corner_laugh": "warm laid-back street corner banter, genuine smiling tone, crisp natural Bay Area cadence",
}


def emit_json(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(msg: str) -> None:
    sys.stderr.write(f"[npc_voice_worker] {msg}\n")
    sys.stderr.flush()


_RE_911 = re.compile(r"\b9-?1-?1\b")
_RE_DASH_SPLIT = re.compile(r"\s*(?:—|–|--+)\s*")
_RE_SPACED_HYPHEN = re.compile(r"\s+-\s+")
_RE_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_RE_THINK_UNCLOSED = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_RE_THINK_TAG = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_RE_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*")
_RE_BOLD_STAR = re.compile(r"\*\*([^*]+)\*\*")
_RE_BOLD_UNDER = re.compile(r"__([^_]+)__")
_RE_STAGE_STAR = re.compile(r"\*[^*]{1,56}\*")
_RE_STAGE_BRACKET = re.compile(r"\[[^\]]{1,56}\]")
_RE_STAGE_PAREN = re.compile(r"\([^)]{1,56}\)")
_RE_SPEAKER_PREFIX = re.compile(
    r"^(?:spoken|speaker\s*\d*|npc|cashier|witness|driver|passenger|shopper|stranger|bystander|"
    r"caller|man|woman|friend\s*\d*|neighbor|local|commuter|clerk|line|dialogue|response|output)"
    r"\s*:\s*",
    re.IGNORECASE,
)
_RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_RE_NARRATION = re.compile(
    r"(?:\bI\s+(?:said|begged|yelled|shouted|whispered|pleaded|murmured|replied|answered|laughed|smiled|grinned|sipped|waved|laugh|smile|grin|sip|wave)\b|"
    r"\b(?:you|he|she)\s+(?:grin|grinned|smile|smiled|sip|sipped|wave|waved|turns around|steps|ducks|blames)\b|"
    r"^(?:a|the)\s+(?:frightened|panicked|alarmed|angry|mellow|friendly|passing|crouched|terrified|men|coworker|dog-walker|bystander|shopper|cashier|driver|passenger|pedestrian|stranger|neighbor|local|friend|man|woman|worker|thief|robber)\b|"
    r"\band say\s*:|\bturns around\b|\bechoes across\b|\bsigh,\b|\bwrap up the chat\b|\bgonna get angry\b|\bwant to greet\b)",
    re.IGNORECASE,
)
_RE_ARCHAIC_OR_CORRUPT = re.compile(
    r"(?:\b(?:blast|bitchin'?|ridin'?)\b|^(?:bump|ride|crash|shelves|sunshine is bright)\b|"
    r"^hold (?:on|up)[,\s]+(?:nine-one-one|9-?1-?1)\b)",
    re.IGNORECASE,
)
_RE_DANGLING_PAIR = re.compile(
    r"\b(?:when|if|that|while|because|before|after|until|unless|though|although)\s+"
    r"(?:you|i|he|she|they|we|it)[.!?]*$",
    re.IGNORECASE,
)
_DANGLING_END_WORDS = {
    "to", "the", "a", "an", "when", "and", "or", "if", "with", "for",
    "of", "at", "but", "so", "as", "by", "from", "into", "while",
    "because", "before", "after", "my", "your", "his", "their", "our",
    "these", "those", "he", "she", "they", "we", "i", "is", "are", "was",
    "were", "be", "have", "has", "had", "will", "would", "could", "should",
    "can", "very", "just", "than", "then", "about", "what", "who",
    "where", "which",
}

LLM_MIN_WORDS = 4
LLM_MAX_WORDS = 16
LLM_MAX_CHARS = 140


def normalize_dashes_for_tts(text: str) -> str:
    """Replace em-dashes/en-dashes with natural commas or periods so TTS never fuses clauses."""
    def _repl(match: re.Match[str]) -> str:
        after = text[match.end():].lstrip()
        if after and after[0].isupper() and not after.startswith("I ") and not after.startswith("I'"):
            return ". "
        return ", "

    out = _RE_DASH_SPLIT.sub(_repl, text)
    out = _RE_SPACED_HYPHEN.sub(", ", out)
    out = re.sub(r"\s+([,.;!?])", r"\1", out)
    out = re.sub(r",\s*([.!?])", r"\1", out)
    return " ".join(out.split())


def normalize_tts_text(text: str) -> str:
    """Normalize dashes and expand 911 so neural TTS articulates every digit & clause cleanly."""
    clean = normalize_dashes_for_tts(text)

    def _repl_911(match: re.Match[str]) -> str:
        prefix = clean[: match.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?", "—", "-", ":", "\"", "'")):
            return "Nine-one-one"
        return "nine-one-one"

    out = _RE_911.sub(_repl_911, clean)
    # Give neural TTS a clean micro-pause after a leading "Nine-one-one " if unpunctuated.
    out = re.sub(r"^(Nine-one-one)\s+(?=[A-Za-z])", r"\1, ", out)
    return out


def _has_dangling_ending(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if _RE_DANGLING_PAIR.search(stripped):
        return True
    last_token = re.sub(r"[^a-zA-Z']+$", "", stripped.split()[-1]).lower()
    return last_token in _DANGLING_END_WORDS


def _trim_to_word_budget(text: str, max_words: int = LLM_MAX_WORDS) -> str:
    """Keep crisp complete-sentence spoken dialogue (<= max_words) without mid-clause cuts."""
    sentences = [s.strip() for s in _RE_SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return ""

    words_all = text.split()
    if len(sentences) > 2:
        if len(sentences) == 3 and len(words_all) <= 13:
            chosen = " ".join(sentences)
        else:
            s2 = " ".join(sentences[:2])
            chosen = s2 if len(s2.split()) <= max_words else sentences[0]
    else:
        chosen = " ".join(sentences)

    if len(chosen.split()) <= max_words:
        return chosen

    # Keep only complete grammatical sentences that fit cleanly within the budget.
    s1_words = sentences[0].split()
    if LLM_MIN_WORDS <= len(s1_words) <= max_words:
        return sentences[0]
    return ""


def sanitize_llm_dialogue(raw: str) -> str | None:
    """Deterministically strip thinking tags, quotes, stage directions, markdown, and overflow.

    Returns a crisp 4..18 word spoken street dialogue line or None if unusable.
    """
    if not raw or not isinstance(raw, str):
        return None

    text = _RE_THINK_BLOCK.sub(" ", raw)
    text = _RE_THINK_UNCLOSED.sub(" ", text)
    text = _RE_THINK_TAG.sub(" ", text)
    text = _RE_CODE_FENCE.sub(" ", text).replace("`", "")
    text = _RE_BOLD_STAR.sub(r"\1", text)
    text = _RE_BOLD_UNDER.sub(r"\1", text)
    text = _RE_STAGE_STAR.sub(" ", text)
    text = _RE_STAGE_BRACKET.sub(" ", text)
    text = _RE_STAGE_PAREN.sub(" ", text)
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

    # Select the first actual spoken line, skipping meta preambles or empty lines.
    chosen_line = ""
    for candidate in text.splitlines():
        line = candidate.strip()
        line = re.sub(r"^[\s>*#•\-]+", "", line).strip()
        if not line:
            continue
        low = line.lower()
        if (
            low.startswith(("dialogue:", "spoken line:"))
            or (low.startswith(("sure,", "certainly,")) and (":" in line or "here is" in low or "here's" in low))
            or (low.startswith(("here is", "here's")) and (":" in line or "line" in low or "dialogue" in low))
        ):
            after = line.split(":", 1)[1].strip() if ":" in line else ""
            if after and sum(1 for c in after if c.isalpha()) >= 4:
                chosen_line = after
                break
            continue
        if sum(1 for c in line if c.isalpha()) >= 4:
            chosen_line = line
            break

    if not chosen_line:
        return None

    # Strip speaker labels and enclosing/stray quotes or markdown tokens.
    chosen_line = _RE_SPEAKER_PREFIX.sub("", chosen_line).strip()
    for _ in range(3):
        stripped = chosen_line.strip("\"' \t\r\n")
        if stripped == chosen_line:
            break
        chosen_line = stripped
    chosen_line = chosen_line.replace("*", "").replace('"', "")
    chosen_line = normalize_dashes_for_tts(chosen_line)
    if not chosen_line:
        return None

    # Clean capitalization of first char and standalone pronoun "I" / contractions.
    chosen_line = re.sub(r"\bi(?=(?:'(?:m|ll|ve|d)\b|\b))", "I", chosen_line)
    if chosen_line and chosen_line[0].islower():
        chosen_line = chosen_line[0].upper() + chosen_line[1:]
    if chosen_line and chosen_line[-1] not in ".!?":
        chosen_line += "."

    chosen_line = _trim_to_word_budget(chosen_line, LLM_MAX_WORDS)
    if not chosen_line:
        return None

    low = chosen_line.lower()
    if "<think" in low or "</think" in low:
        return None
    if any(bad in low for bad in ("as an ai", "language model", "here is a line", "dialogue line")):
        return None
    if _RE_NARRATION.search(chosen_line):
        return None
    if _RE_ARCHAIC_OR_CORRUPT.search(chosen_line):
        return None
    if _has_dangling_ending(chosen_line):
        return None

    words = chosen_line.split()
    if not (LLM_MIN_WORDS <= len(words) <= LLM_MAX_WORDS):
        return None
    if len(chosen_line) > LLM_MAX_CHARS:
        return None
    return chosen_line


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

    if persona:
        identity = persona
    else:
        identity = " ".join(x for x in (age_band, gender, "San Francisco street resident") if x)

    delivery: list[str] = [EMOTION_DIRECTIONS.get(emotion, EMOTION_DIRECTIONS["calm"])]
    is_whisper = emotion in ("whispered_911", "whisper", "hushed")
    if is_whisper:
        delivery.append("strictly low whispered volume, soft breathy voice, never shouting")
    else:
        if anger > 0.55:
            delivery.append("firm confrontational intensity")
        elif arousal > 0.72:
            delivery.append("high vocal energy")
    if exertion > 0.45 and not is_whisper and emotion != "carjack_panic":
        delivery.append("slightly out of breath")
    if rate > 1.12:
        delivery.append("speaking quickly")
    elif rate < 0.88:
        delivery.append("measured slower pace")
    return f"{identity}. " + ", ".join(delivery) + "."


def _emotion_voice_family(emotion: str) -> str:
    emo = emotion.strip().lower()
    if emo in ("startled", "shove_furious", "brawl_aggressive", "annoyed"):
        return "confrontation"
    if emo in ("carjack_panic", "panicked"):
        return "crisis"
    if emo == "terrified_robbery":
        return "robbery"
    if emo in ("whispered_911", "whisper", "hushed"):
        return "whisper"
    return "conversational"


_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "out", "just",
    "are", "was", "have", "from", "into", "here", "there", "right", "now",
}


def _content_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z]{3,}", text.lower())
        if w not in _STOP_WORDS
    }


def _shares_contiguous_ngram(candidate: str, previous_line: str, n: int = 4) -> bool:
    """Return True if candidate echoes any contiguous n-word phrase verbatim from previous_line."""
    c_words = re.findall(r"[a-z']+", candidate.lower())
    p_words = re.findall(r"[a-z']+", previous_line.lower())
    if len(c_words) < n or len(p_words) < n:
        return False
    p_ngrams = {tuple(p_words[i : i + n]) for i in range(len(p_words) - n + 1)}
    return any(tuple(c_words[i : i + n]) in p_ngrams for i in range(len(c_words) - n + 1))


def _is_parroting(candidate: str, previous_line: str) -> bool:
    if not previous_line:
        return False
    c_norm = re.sub(r"[^a-z0-9]+", " ", candidate.lower()).strip()
    p_norm = re.sub(r"[^a-z0-9]+", " ", previous_line.lower()).strip()
    if not c_norm or not p_norm:
        return False
    if c_norm == p_norm or c_norm in p_norm or p_norm in c_norm:
        return True
    if _shares_contiguous_ngram(candidate, previous_line, n=4):
        return True
    cw = _content_words(candidate)
    pw = _content_words(previous_line)
    if not cw or not pw:
        return False
    overlap = len(cw & pw) / float(min(len(cw), len(pw)))
    return overlap >= 0.55


def _dialogue_context(context: Any) -> dict[str, Any]:
    """Accept both the simulation's SlmDialogueContext and voice demo requests."""
    if not isinstance(context, dict):
        return {"situation": str(context or "")}
    ctx = dict(context)
    ctx.setdefault("speaker_role", ctx.get("occupation"))
    ctx.setdefault("location", ctx.get("street_context"))
    ctx.setdefault("previous_line", ctx.get("partner_last_line"))
    ctx.setdefault("must_reply", bool(ctx.get("partner_last_line")))
    if not (ctx.get("situation") or ctx.get("scene")):
        keys = ("topic", "relationship", "weather", "recent_memory", "active_story", "crime_stage")
        ctx["situation"] = ", ".join(f"{k}={ctx[k]}" for k in keys if ctx.get(k))
    return ctx


def _build_slm_user_prompt(
    base_text: str,
    slm_context: Any,
    req: dict[str, Any] | None,
    require_911: bool,
    include_prev: bool = True,
) -> str:
    slm_context = _dialogue_context(slm_context)
    role = "pedestrian"
    emotion = str((req or {}).get("emotion") or "calm")
    location = "street"
    situation = ""
    goal = ""
    prev = ""
    avoid_phrases: list[str] = []
    avoid_openers: list[str] = []
    must_reply = False
    role = str(slm_context.get("speaker_role") or role)
    emotion = str(slm_context.get("emotion") or emotion)
    location = str(slm_context.get("location") or slm_context.get("scene") or location)
    situation = str(slm_context.get("situation") or slm_context.get("scene") or "")
    goal = str(slm_context.get("goal") or "")
    must_reply = bool(slm_context.get("must_reply"))
    if include_prev and slm_context.get("previous_line"):
        prev = str(slm_context["previous_line"]).strip()
    raw_avoid = slm_context.get("avoid_phrases")
    if isinstance(raw_avoid, list):
        avoid_phrases = [str(p).strip() for p in raw_avoid if str(p).strip()]
    raw_openers = slm_context.get("avoid_openers")
    if isinstance(raw_openers, list):
        avoid_openers = [str(p).strip() for p in raw_openers if str(p).strip()]
    parts = [f"Speaker: {role} ({location}, {emotion})"]
    if situation:
        parts.append(f"Scene: {situation}")
    if prev:
        parts.append(f"Just heard (reply naturally with fresh words): {prev}")
        if must_reply:
            parts.append("Reply rule: briefly answer what you just heard first, then add your closing remark.")
    if goal:
        parts.append(f"Key points to say out loud in your own words: {goal}")
    else:
        parts.append(f"Key points to say out loud in your own words: {base_text}")
    if avoid_openers:
        parts.append("Do not start your line with: " + ", ".join(avoid_openers))
    if avoid_phrases:
        parts.append("Do not reuse these phrases: " + ", ".join(avoid_phrases))
    if require_911:
        parts.append("Emergency rule: start with '911,' followed by a comma or exclamation mark, and punctuate cleanly between clauses.")
    parts.append("Spoken line (5 to 14 words, natural punctuation, no em-dashes): /no_think")
    return "\n".join(parts)


def maybe_rewrite_with_slm(
    base_text: str,
    slm_context: Any,
    llm_url: str | None,
    llm_model: str,
    timeout_s: float,
    req: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optionally rewrite dialogue via a local OpenAI-compatible Qwen3 llama-server.

    Always normalizes dashes & 911 -> Nine-one-one both before and after rewrite, strips any
    <think>...</think> blocks, quotes, stage directions, markdown, narration, archaic openers,
    or truncated dangling clauses, and returns hard telemetry alongside graceful offline fallback.
    """
    base_norm = normalize_tts_text(base_text)
    result: dict[str, Any] = {
        "text": base_norm,
        "llm_used": False,
        "llm_ms": 0.0,
        "llm_model": llm_model if llm_url else "",
        "llm_text": None,
        "llm_prompt_tokens": 0,
        "llm_completion_tokens": 0,
        "llm_tok_s": 0.0,
        "llm_error": None,
    }
    if not llm_url or not slm_context:
        return result

    slm_context = _dialogue_context(slm_context)
    endpoint = llm_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint = endpoint + "/chat/completions"
        else:
            endpoint = endpoint + "/v1/chat/completions"

    require_911 = bool(
        (slm_context.get("require_911"))
        or bool(_RE_911.search(base_text))
        or ("nine-one-one" in base_norm.lower())
    )
    prev_line = str(slm_context.get("previous_line") or "").strip()
    avoid_phrases_lower = [
        str(p).strip().lower()
        for p in (slm_context.get("avoid_phrases") or [])
        if str(p).strip()
    ]
    avoid_openers_lower = [
        re.sub(r"[^a-z']+", "", str(p).strip().lower())
        for p in (slm_context.get("avoid_openers") or [])
        if str(p).strip()
    ]
    avoid_openers_lower = [o for o in avoid_openers_lower if o]
    must_reply = bool(slm_context.get("must_reply"))
    # Strictly zero scene-specific few-shot examples so Qwen3 never leaks another scene's dialogue.
    system_prompt = (
        "You write ONE natural, spontaneous spoken line (5 to 14 words) for the speaker in the supplied scene.\n"
        "Output ONLY the exact direct words the speaker says out loud right now.\n"
        "Sound like a real modern person: natural contractions, everyday words, complete grammatical sentence.\n"
        "Separate independent clauses with a comma, period, or exclamation mark; never write run-on sentences.\n"
        "NEVER write em-dashes, quotes, speaker labels, stage directions, narration, or <think> tags."
    )

    total_llm_ms = 0.0
    max_attempts = 3
    for attempt in range(max_attempts):
        include_prev = (attempt == 0) or (must_reply and attempt <= 1)
        temp = 0.65 if attempt == 0 else (0.52 if attempt == 1 else 0.40)
        prompt_text = _build_slm_user_prompt(
            base_norm, slm_context, req, require_911, include_prev=include_prev
        )
        if attempt > 0:
            extra_hint = "Write one complete natural spoken sentence (5 to 13 words)."
            if require_911:
                extra_hint += " Start with '911'."
            prompt_text = prompt_text.replace("/no_think", f"{extra_hint} /no_think")
        payload = json.dumps(
            {
                "model": llm_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text},
                ],
                "max_tokens": 52,
                "temperature": temp,
                "top_p": 0.90,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.15,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")

        t0 = time.perf_counter()
        try:
            http_req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            call_ms = (time.perf_counter() - t0) * 1000.0
            total_llm_ms += call_ms

            reported_model = str(data.get("model") or llm_model)
            result["llm_model"] = reported_model
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            prompt_toks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
            comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            pred_tps = float(timings.get("predicted_per_second") or 0.0)
            if pred_tps <= 0.0 and comp_toks > 0 and call_ms > 1.0:
                pred_tps = comp_toks / (call_ms * 1e-3)
            result["llm_prompt_tokens"] = prompt_toks
            result["llm_completion_tokens"] = comp_toks
            result["llm_tok_s"] = round(pred_tps, 2)
            result["llm_ms"] = round(total_llm_ms, 2)

            choice = data["choices"][0]
            finish_reason = str(choice.get("finish_reason") or "")
            raw_content = str(choice["message"].get("content") or "")
            if finish_reason == "length" and raw_content.rstrip()[-1:] not in ".!?":
                result["llm_error"] = "truncated_max_tokens"
                continue
            cleaned = sanitize_llm_dialogue(raw_content)
            if cleaned is None:
                result["llm_error"] = "sanitized_rejected"
                log(f"SLM attempt {attempt+1} rejected (sanitized_rejected): {raw_content[:100]!r}")
                continue
            normalized = normalize_tts_text(cleaned)
            if _has_dangling_ending(normalized) or _RE_ARCHAIC_OR_CORRUPT.search(normalized):
                result["llm_error"] = "post_guard_rejected"
                continue
            if prev_line and _is_parroting(normalized, prev_line):
                result["llm_error"] = "parroted_previous_line"
                continue
            first_word = re.sub(r"[^a-z']+", "", normalized.split()[0].lower()) if normalized.split() else ""
            if (
                avoid_openers_lower
                and first_word in avoid_openers_lower
                and not (require_911 and first_word.startswith("nine"))
            ):
                result["llm_error"] = "repeated_opener"
                continue
            if avoid_phrases_lower and any(p in normalized.lower() for p in avoid_phrases_lower):
                result["llm_error"] = "repeated_avoid_phrase"
                continue
            if require_911 and "nine-one-one" not in normalized.lower():
                result["llm_error"] = "missing_911"
                continue
            result["text"] = normalized
            result["llm_used"] = True
            result["llm_text"] = normalized
            result["llm_error"] = None
            return result
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
            total_llm_ms += (time.perf_counter() - t0) * 1000.0
            result["llm_ms"] = round(total_llm_ms, 2)
            result["llm_error"] = str(exc)
            log(f"SLM rewrite skipped ({exc}); using built-in line")
            return result

    log(f"SLM rewrite rejected ({result['llm_error']}); using built-in line")
    return result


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


def trim_isolated_tail_burst(samples: list[float], sample_rate: int, word_count: int) -> list[float]:
    """Trim an isolated trailing post-speech gasp/breath burst after >=320 ms near-silence.

    Leaves genuine multi-clause speech intact by requiring sufficient spoken duration before
    the silence valley and a short (<1.0 s) isolated final burst, then applies a smooth 15 ms
    cosine fade-out.
    """
    if not samples or sample_rate <= 0:
        return samples
    frame_len = max(1, int(round(sample_rate * 0.020)))  # 20 ms frames
    n_frames = len(samples) // frame_len
    if n_frames < 30:
        return samples

    sil_thr = 10.0 ** (-44.0 / 20.0)  # -44 dBFS (~0.00631)
    frame_rms: list[float] = []
    for f in range(n_frames):
        seg = samples[f * frame_len : (f + 1) * frame_len]
        rms = math.sqrt(sum(x * x for x in seg) / float(frame_len))
        frame_rms.append(rms)

    # Locate last active frame above silence threshold.
    last_active = next((i for i in range(n_frames - 1, -1, -1) if frame_rms[i] >= sil_thr), -1)
    if last_active < 20:
        return samples

    # Walk backward from last_active to measure the final active burst.
    burst_start = last_active
    while burst_start > 0 and frame_rms[burst_start - 1] >= sil_thr:
        burst_start -= 1
    burst_len_s = (last_active - burst_start + 1) * 0.020

    # Walk backward across the silence valley preceding the final burst.
    valley_start = burst_start
    while valley_start > 0 and frame_rms[valley_start - 1] < sil_thr:
        valley_start -= 1
    valley_len_s = (burst_start - valley_start) * 0.020

    # Measure speech duration before the valley.
    first_active = next((i for i in range(valley_start) if frame_rms[i] >= sil_thr), valley_start)
    speech_before_s = max(0.0, (valley_start - first_active) * 0.020)
    min_main_speech_s = max(0.65, word_count * 0.22)

    if valley_len_s >= 0.32 and 0.02 <= burst_len_s < 1.00 and speech_before_s >= min_main_speech_s:
        cut_idx = min(len(samples), int(round((valley_start * 0.020 + 0.050) * sample_rate)))
        trimmed = list(samples[:cut_idx])
        fade_n = min(len(trimmed), max(1, int(round(sample_rate * 0.015))))
        for k in range(fade_n):
            gain = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / float(fade_n)))
            trimmed[len(trimmed) - fade_n + k] *= gain
        return trimmed
    return samples


def soft_tame_peaks(samples: list[float], knee: float = 0.52, ceiling: float = 0.84) -> list[float]:
    """Gently tame isolated transient spikes so downstream peak-relative VAD preserves soft onsets."""
    if not samples:
        return samples
    headroom = max(1e-4, ceiling - knee)
    out = []
    for x in samples:
        ax = abs(x)
        if ax <= knee:
            out.append(x)
        else:
            excess = (ax - knee) / headroom
            shaped = knee + headroom * math.tanh(excess)
            out.append(shaped if x >= 0.0 else -shaped)
    return out


def trim_leading_silence_and_sigh(samples: list[float], sample_rate: int, word_count: int) -> tuple[list[float], float]:
    """Trim pure near-silence (< -46 dBFS) with a strict 55 ms pre-onset pad, plus isolated sighs.

    Only strips a leading breath/sigh if it lasts < 0.75 s, is followed by >= 450 ms of
    < -46 dBFS dead silence, leaves full main speech after the valley, and is > 10 dB quieter
    than main speech RMS — never cutting soft unstressed opening syllables like 'En-' or 'I'm'.
    """
    if not samples or sample_rate <= 0:
        return samples, 0.0
    frame_len = max(1, int(round(sample_rate * 0.020)))
    n_frames = len(samples) // frame_len
    if n_frames < 20:
        return samples, 0.0

    sil_thr = 10.0 ** (-46.0 / 20.0)
    frame_rms: list[float] = []
    for f in range(n_frames):
        seg = samples[f * frame_len : (f + 1) * frame_len]
        frame_rms.append(math.sqrt(sum(x * x for x in seg) / float(frame_len)))

    first_active = next((i for i in range(n_frames) if frame_rms[i] >= sil_thr), -1)
    if first_active < 0:
        return samples, 0.0

    # Strict >= 55 ms safety pad (3 * 20 ms = 60 ms) before first rising frame.
    pad_frames = 3
    start_frame = max(0, first_active - pad_frames)

    # Check for an isolated pre-speech sigh/breath burst before >= 450 ms of dead silence.
    burst_end = first_active
    while burst_end < n_frames and frame_rms[burst_end] >= sil_thr:
        burst_end += 1
    burst_len_s = (burst_end - first_active) * 0.020

    valley_end = burst_end
    while valley_end < n_frames and frame_rms[valley_end] < sil_thr:
        valley_end += 1
    valley_len_s = (valley_end - burst_end) * 0.020

    last_active = next((i for i in range(n_frames - 1, -1, -1) if frame_rms[i] >= sil_thr), valley_end)
    main_speech_s = max(0.0, (last_active - valley_end + 1) * 0.020)
    min_main_s = max(1.00, word_count * 0.22)

    if valley_end < n_frames and 0.04 <= burst_len_s < 0.75 and valley_len_s >= 0.45 and main_speech_s >= min_main_s:
        burst_seg = samples[first_active * frame_len : burst_end * frame_len]
        main_seg = samples[valley_end * frame_len : (last_active + 1) * frame_len]
        burst_rms = math.sqrt(sum(x * x for x in burst_seg) / float(max(1, len(burst_seg))))
        main_rms = math.sqrt(sum(x * x for x in main_seg) / float(max(1, len(main_seg))))
        if main_rms > 1e-5 and burst_rms < main_rms * 0.316:
            start_frame = max(0, valley_end - pad_frames)

    cut_idx = min(len(samples), start_frame * frame_len)
    if cut_idx <= frame_len:
        return samples, 0.0
    trimmed = list(samples[cut_idx:])
    # Tiny 6 ms anti-click ramp only at start of the 60 ms pre-roll silence pad.
    fade_n = min(len(trimmed), max(1, int(round(sample_rate * 0.006))))
    for k in range(fade_n):
        gain = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / float(fade_n)))
        trimmed[k] *= gain
    return trimmed, cut_idx / float(sample_rate)


def has_choppy_pauses(samples: list[float], sample_rate: int, emotion: str, word_count: int = 8) -> bool:
    """Detect severe internal dead gaps / double-stuttering without false-triggering crisp lines."""
    if not samples or sample_rate <= 0 or emotion in ("whispered_911", "whisper", "hushed"):
        return False
    dur_s = len(samples) / float(sample_rate)
    if dur_s <= max(3.4, word_count * 0.40):
        return False
    frame_len = max(1, int(round(sample_rate * 0.020)))
    n_frames = len(samples) // frame_len
    if n_frames < 25:
        return False

    sil_thr = 10.0 ** (-44.0 / 20.0)
    frame_rms = [
        math.sqrt(sum(x * x for x in samples[f * frame_len : (f + 1) * frame_len]) / float(frame_len))
        for f in range(n_frames)
    ]
    first_active = next((i for i in range(n_frames) if frame_rms[i] >= sil_thr), -1)
    last_active = next((i for i in range(n_frames - 1, -1, -1) if frame_rms[i] >= sil_thr), -1)
    if first_active < 0 or last_active <= first_active + 10:
        return False

    long_gap_s = 1.25 if emotion == "terrified_robbery" else 1.05
    med_gap_s = 0.60 if emotion == "terrified_robbery" else 0.50
    med_count = 0
    total_gap_s = 0.0
    cur_sil = 0
    for i in range(first_active, last_active + 1):
        if frame_rms[i] < sil_thr:
            cur_sil += 1
        else:
            gap_s = cur_sil * 0.020
            if gap_s >= long_gap_s:
                return True
            if gap_s >= med_gap_s:
                med_count += 1
                total_gap_s += gap_s
            cur_sil = 0
    return med_count >= 3 or (med_count >= 2 and total_gap_s >= 1.15)


def is_end_clipped(samples: list[float], sample_rate: int, est_tokens: int) -> bool:
    """Detect mid-word truncation: strong voiced energy (>-26 dBFS) in final 100 ms or token cap hit."""
    if not samples or sample_rate <= 0:
        return True
    dur_s = len(samples) / float(sample_rate)
    ceiling_s = est_tokens / 12.0
    tail_n = min(len(samples), max(1, int(round(sample_rate * 0.100))))
    tail = samples[-tail_n:]
    tail_rms = math.sqrt(sum(x * x for x in tail) / float(tail_n))
    tail_dbfs = 20.0 * math.log10(max(tail_rms, 1e-9))
    if tail_dbfs > -26.0:
        return True
    if dur_s >= ceiling_s - 0.35 and tail_dbfs > -34.0:
        return True
    return False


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
        # Reuse conditioning only for the same resident, persona and emotion family.
        self._citizen_instruct_cache: dict[tuple[int, str, str], str] = {}

    def _generate_once(
        self,
        text: str,
        instruct: str,
        rate: float,
        est_tokens: int,
        citizen_seed: int,
        temperature: float = 0.62,
    ) -> tuple[Any, int]:
        np = self.np
        chunks = []
        sr = self.native_rate
        with contextlib.redirect_stdout(sys.stderr):
            # Deterministic per-citizen seed + lower sampling temperature locks base vocal timbre.
            self.mx.random.seed(citizen_seed)
            if self.tts_model_type == "voice_design" and hasattr(self.model, "generate_voice_design"):
                gen = self.model.generate_voice_design(
                    text=text,
                    instruct=instruct,
                    language="English",
                    temperature=temperature,
                    top_p=0.90,
                    top_k=35,
                    max_tokens=est_tokens,
                    verbose=False,
                )
            else:
                gen = self.model.generate(
                    text=text,
                    instruct=instruct,
                    temperature=temperature,
                    top_p=0.90,
                    top_k=35,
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
            return None, sr
        return np.concatenate(chunks), sr

    def synthesize(self, text: str, req: dict[str, Any]) -> tuple[list[float], int]:
        np = self.np
        emotion = str(req.get("emotion") or "calm").strip().lower()
        rate = float(req.get("speaking_rate") or 1.0)
        citizen_id = int(req.get("citizen_id", 1))
        family_key = (citizen_id, str(req.get("persona", "")), _emotion_voice_family(emotion))
        instruct = self._citizen_instruct_cache.get(family_key)
        if instruct is None:
            instruct = build_voice_instruct(req)
            if len(self._citizen_instruct_cache) >= 256:
                del self._citizen_instruct_cache[next(iter(self._citizen_instruct_cache))]
            self._citizen_instruct_cache[family_key] = instruct
        base_seed = ((citizen_id * 2654435761) & 0x7FFF_FFFF) or 1
        word_count = max(1, len(text.split()))
        # Generous codec token headroom (12 Hz -> 12 tokens/s) so expressive chuckles/breaths
        # never hit the ceiling mid-word, while still bounding genuine EOS misses.
        est_tokens = max(120, min(260, word_count * 12 + 48))
        if emotion == "whispered_911":
            max_natural_s = max(4.2, word_count * 0.62 + 1.2)
        elif emotion == "terrified_robbery":
            max_natural_s = max(3.8, word_count * 0.54 + 1.2)
        else:
            max_natural_s = max(3.0, word_count * 0.48 + 1.0)

        def _postprocess(raw_samples: list[float], sample_rate: int) -> tuple[list[float], float]:
            trimmed_lead, lead_cut_s = trim_leading_silence_and_sigh(raw_samples, sample_rate, word_count)
            trimmed_both = trim_isolated_tail_burst(trimmed_lead, sample_rate, word_count)
            return soft_tame_peaks(trimmed_both), lead_cut_s

        mono, sr = self._generate_once(text, instruct, rate, est_tokens, base_seed)
        if mono is None:
            return [], TARGET_RATE

        raw_list = mono.tolist()
        clipped1 = is_end_clipped(raw_list, sr, est_tokens)
        clean1, lead_cut1 = _postprocess(raw_list, sr)
        dur1 = len(clean1) / float(sr)
        choppy1 = has_choppy_pauses(clean1, sr, emotion, word_count)
        needs_retry = clipped1 or dur1 > max_natural_s or lead_cut1 > 0.75 or choppy1

        chosen = clean1
        if needs_retry:
            retry_tokens = min(280, est_tokens + 48)
            # Keep instruct identical on retry so speaker identity never shifts.
            mono2, sr2 = self._generate_once(text, instruct, rate, retry_tokens, base_seed + 1)
            if mono2 is not None:
                list2 = mono2.tolist()
                clipped2 = is_end_clipped(list2, sr2, retry_tokens)
                clean2, lead_cut2 = _postprocess(list2, sr2)
                dur2 = len(clean2) / float(sr2)
                choppy2 = has_choppy_pauses(clean2, sr2, emotion, word_count)
                score1 = (
                    (100.0 if clipped1 else 0.0)
                    + (12.0 if choppy1 else 0.0)
                    + max(0.0, dur1 - max_natural_s) * 4.0
                    + max(0.0, lead_cut1 - 0.75) * 3.0
                )
                score2 = (
                    (100.0 if clipped2 else 0.0)
                    + (12.0 if choppy2 else 0.0)
                    + max(0.0, dur2 - max_natural_s) * 4.0
                    + max(0.0, lead_cut2 - 0.75) * 3.0
                )
                if score2 < score1:
                    chosen, sr = clean2, sr2

        mono_clean = np.asarray(chosen, dtype=np.float32)
        if sr != TARGET_RATE and mono_clean.size > 1:
            dst_len = max(1, int(round(mono_clean.size * (TARGET_RATE / float(sr)))))
            src_x = np.linspace(0.0, 1.0, mono_clean.size, dtype=np.float64)
            dst_x = np.linspace(0.0, 1.0, dst_len, dtype=np.float64)
            mono_clean = np.interp(dst_x, src_x, mono_clean).astype(np.float32)
            sr = TARGET_RATE
        return mono_clean.tolist(), sr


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


def _append_telemetry_log(log_path: Path | None, record: dict[str, Any]) -> None:
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        log(f"telemetry log write skipped ({exc})")


def run_stdio_loop(
    synth: Any,
    model_id: str,
    llm_url: str | None,
    llm_model: str,
    llm_timeout: float,
    telemetry_log: Path | None = None,
) -> int:
    emit_json(
        {
            "type": "ready",
            "ok": True,
            "backend": synth.backend_name,
            "model": model_id,
            "sample_rate": TARGET_RATE,
            "llm_enabled": bool(llm_url),
            "llm_model": llm_model if llm_url else "",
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

        try:
            llm_info = maybe_rewrite_with_slm(
                base_text,
                req.get("slm_context"),
                llm_url,
                llm_model,
                llm_timeout,
                req=req,
            )
            spoken_text = normalize_tts_text(llm_info["text"])
            llm_text_norm = normalize_tts_text(llm_info["llm_text"]) if llm_info["llm_text"] else None

            t_tts = time.perf_counter()
            samples, sr = synth.synthesize(spoken_text, req)
            if not samples:
                emit_json({"id": req_id, "ok": False, "error": "empty_audio"})
                continue
            seq += 1
            wav_path = tmp_dir / f"eo-npc-tts-{pid}-{req_id}-{seq}.wav"
            write_wav_mono_i16(wav_path, samples, sr)
            tts_synth_ms = (time.perf_counter() - t_tts) * 1000.0
            duration_s = len(samples) / float(sr)
            rtf = (tts_synth_ms * 1e-3) / duration_s if duration_s > 0.01 else 0.0
            total_ms = llm_info["llm_ms"] + tts_synth_ms
            word_spans = estimate_word_spans(spoken_text, samples, sr)
            resp_obj = {
                "id": req_id,
                "citizen_id": req.get("citizen_id"),
                "ok": True,
                "text": spoken_text,
                "wav_path": str(wav_path),
                "sample_rate": sr,
                "duration_s": round(duration_s, 4),
                "synth_ms": round(tts_synth_ms, 2),
                "tts_synth_ms": round(tts_synth_ms, 2),
                "total_ms": round(total_ms, 2),
                "rtf": round(rtf, 4),
                "backend": synth.backend_name,
                "llm_used": llm_info["llm_used"],
                "llm_ms": llm_info["llm_ms"],
                "llm_model": llm_info["llm_model"],
                "llm_text": llm_text_norm,
                "llm_tok_s": llm_info["llm_tok_s"],
                "llm_prompt_tokens": llm_info["llm_prompt_tokens"],
                "llm_completion_tokens": llm_info["llm_completion_tokens"],
                "word_spans": word_spans,
            }
            emit_json(resp_obj)
            _append_telemetry_log(
                telemetry_log,
                {
                    "id": req_id,
                    "citizen_id": req.get("citizen_id", 0),
                    "fallback_text": base_text,
                    "spoken_text": spoken_text,
                    "backend": synth.backend_name,
                    "duration_s": round(duration_s, 4),
                    "tts_synth_ms": round(tts_synth_ms, 2),
                    "synth_ms": round(tts_synth_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "rtf": round(rtf, 4),
                    "llm_used": llm_info["llm_used"],
                    "llm_ms": llm_info["llm_ms"],
                    "llm_model": llm_info["llm_model"],
                    "llm_text": llm_text_norm,
                    "llm_tok_s": llm_info["llm_tok_s"],
                    "llm_prompt_tokens": llm_info["llm_prompt_tokens"],
                    "llm_completion_tokens": llm_info["llm_completion_tokens"],
                    "llm_error": llm_info["llm_error"],
                },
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
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=float(os.environ.get("EO_NPC_LLM_TIMEOUT", "4.0")),
    )
    parser.add_argument(
        "--telemetry-log",
        type=Path,
        default=Path(os.environ["EO_NPC_VOICE_TELEMETRY_LOG"])
        if os.environ.get("EO_NPC_VOICE_TELEMETRY_LOG", "").strip()
        else None,
        help="Optional JSONL path to append per-request LLM/TTS telemetry",
    )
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
    return run_stdio_loop(synth, args.model, llm_url, args.llm_model, args.llm_timeout, args.telemetry_log)


if __name__ == "__main__":
    raise SystemExit(main())
