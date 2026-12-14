#!/usr/bin/env python3
"""
Created on 15.05.2026

@authors: Markus Aswendt, ChatGPT
Department of Neurology
University Hospital Frankfurt
Theodor-Stern-Kai 7
D-60590 Frankfurt am Main

"""

import argparse
import json
import math
import os
import re
import subprocess
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Dict, Any, Optional


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str = "UNKNOWN"


@dataclass
class SpeakerSegment:
    start: float
    end: float
    speaker: str


# -----------------------------------------------------------------------------
# Model presets
# -----------------------------------------------------------------------------
# Keep these presets conservative: all transcription entries use the same
# mlx-whisper backend as the validated pipeline below.
WHISPER_MODEL_PRESETS = {
    # Recommended default for multilingual meetings on Apple Silicon.
    "auto": "mlx-community/whisper-large-v3-turbo",
    # Highest-quality validated option; slower and larger.
    "accurate": "mlx-community/whisper-large-v3-mlx",
    # Good quality/speed compromise.
    "balanced": "mlx-community/whisper-large-v3-turbo",
    # Faster option for large batches.
    "fast": "mlx-community/whisper-medium-mlx",
}

# Summary presets do not download models automatically. They choose among
# models already installed in Ollama, in preference order.
OLLAMA_MODEL_PREFERENCES = {
    "auto": [
        "qwen3:8b",
        "gemma3:12b",
        "llama3.1:8b",
        "gemma3:4b",
        "llama3.2:3b",
    ],
    "accurate": [
        "qwen3:14b",
        "gemma3:12b",
        "qwen3:8b",
        "llama3.1:8b",
    ],
    "balanced": [
        "qwen3:8b",
        "llama3.1:8b",
        "gemma3:4b",
        "llama3.2:3b",
    ],
    "fast": [
        "llama3.2:3b",
        "gemma3:4b",
        "qwen3:4b",
        "qwen3:1.7b",
    ],
}


def huggingface_cache_root() -> Path:
    """Return the Hugging Face hub cache root used for local model checks."""
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "huggingface" / "hub"

    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_repo_cache_dir(repo_id: str) -> Path:
    """Map 'org/model' to the standard Hugging Face hub cache directory."""
    return huggingface_cache_root() / f"models--{repo_id.replace('/', '--')}"


def find_cached_hf_snapshot(repo_id: str) -> Optional[Path]:
    """Return a usable cached snapshot path, or None if the model is not cached."""
    repo_dir = hf_repo_cache_dir(repo_id)
    snapshots_dir = repo_dir / "snapshots"

    if not snapshots_dir.exists():
        return None

    snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not snapshots:
        return None

    # Prefer the most recently modified snapshot.
    snapshots.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return snapshots[0]


def resolve_whisper_model(selection: str, offline: bool = False) -> str:
    """
    Resolve a transcription preset or custom model/path.

    If --offline is active, Hugging Face repository IDs must already exist in
    the local cache and the concrete snapshot path is passed to mlx-whisper.
    """
    selected = WHISPER_MODEL_PRESETS.get(selection, selection)

    local_path = Path(selected).expanduser()
    if local_path.exists():
        return str(local_path.resolve())

    if "/" in selected:
        cached_snapshot = find_cached_hf_snapshot(selected)
        if offline:
            if cached_snapshot is None:
                raise RuntimeError(
                    f"Whisper model is not available locally: {selected}\n"
                    "Download it once while online or choose another cached model."
                )
            return str(cached_snapshot)

    return selected


def get_installed_ollama_models(ollama_url: str) -> List[str]:
    """Return model names currently installed in the local Ollama instance."""
    import requests

    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not query local Ollama at {ollama_url}. "
            "Make sure Ollama is running."
        ) from exc

    models = response.json().get("models", [])
    names = []
    for model in models:
        name = model.get("name") or model.get("model")
        if name:
            names.append(name)
    return names


def _ollama_name_matches(installed: str, requested: str) -> bool:
    """Allow matching 'model:tag' while tolerating Ollama's explicit latest tag."""
    if installed == requested:
        return True
    if installed == f"{requested}:latest":
        return True
    if requested == f"{installed}:latest":
        return True
    return False


def resolve_ollama_model(selection: str, ollama_url: str) -> str:
    """
    Resolve a summary preset using only models already installed in Ollama.

    Custom model names are accepted, but must also be installed locally.
    """
    installed = get_installed_ollama_models(ollama_url)

    if not installed:
        raise RuntimeError(
            "No Ollama models are installed. Install one first, e.g. "
            "'ollama pull llama3.1:8b'."
        )

    if selection in OLLAMA_MODEL_PREFERENCES:
        for preferred in OLLAMA_MODEL_PREFERENCES[selection]:
            for candidate in installed:
                if _ollama_name_matches(candidate, preferred):
                    return candidate

        # Preset fallback: prefer a locally installed general text model rather
        # than failing simply because its name is not in our preference table.
        return installed[0]

    for candidate in installed:
        if _ollama_name_matches(candidate, selection):
            return candidate

    raise RuntimeError(
        f"Requested Ollama model is not installed locally: {selection}\n"
        f"Installed models: {', '.join(installed)}"
    )


def print_model_status(ollama_url: str) -> None:
    """Print local transcription cache and Ollama model status."""
    print("Model status")
    print("============")
    print()
    print("Transcription presets:")

    for preset, repo_id in WHISPER_MODEL_PRESETS.items():
        snapshot = find_cached_hf_snapshot(repo_id)
        state = "cached" if snapshot else "not cached"
        print(f"  {preset:9s} {repo_id} [{state}]")

    print()
    print("Installed Ollama models:")
    try:
        installed = get_installed_ollama_models(ollama_url)
        if installed:
            for model in installed:
                print(f"  - {model}")
        else:
            print("  (none installed)")
    except RuntimeError as exc:
        print(f"  unavailable: {exc}")

    print()
    print("Preset behavior:")
    print("  --model auto       -> Whisper Large V3 Turbo")
    print("  --model accurate   -> Whisper Large V3")
    print("  --model balanced   -> Whisper Large V3 Turbo")
    print("  --model fast       -> Whisper Medium")
    print("  --summary-model ... selects only from locally installed Ollama models")


def require_apple_silicon() -> None:
    system = subprocess.check_output(["uname", "-s"], text=True).strip()
    machine = subprocess.check_output(["uname", "-m"], text=True).strip()

    if system != "Darwin" or machine != "arm64":
        raise RuntimeError(
            "This script is intentionally limited to Apple Silicon macOS only. "
            f"Detected system={system}, machine={machine}."
        )


def run_command(cmd: List[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_audio(video_path: Path, wav_path: Path) -> None:
    """
    Converts input video/audio to 16 kHz mono 16-bit PCM WAV.
    This format is required by WebRTC VAD and works well for Whisper.
    """
    run_command([
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-sample_fmt", "s16",
        "-f", "wav",
        str(wav_path),
    ])


def normalize_word(word: str) -> str:
    return "".join(c for c in word.casefold() if c.isalnum())


def collapse_consecutive_words(text: str, max_repeat: int = 2) -> str:
    """
    Example:
      "yes yes yes yes"
    becomes:
      "yes yes"

    Keeps up to max_repeat repetitions because natural speech can repeat once.
    """
    tokens = text.split()

    if not tokens:
        return text

    output = []
    last_norm = None
    repeat_count = 0

    for token in tokens:
        norm = normalize_word(token)

        if norm and norm == last_norm:
            repeat_count += 1
        else:
            repeat_count = 1
            last_norm = norm

        if repeat_count <= max_repeat:
            output.append(token)

    return " ".join(output)


def collapse_repeated_phrases(text: str, max_phrase_words: int = 10) -> str:
    """
    Removes repeated phrase loops.

    Example:
      "Then early registration. Then early registration. Then early registration."
    becomes:
      "Then early registration."
    """
    words = text.split()

    if len(words) < 6:
        return text

    normalized = [normalize_word(w) for w in words]
    i = 0
    output = []

    while i < len(words):
        removed_loop = False

        for phrase_len in range(max_phrase_words, 1, -1):
            if i + phrase_len * 2 > len(words):
                continue

            phrase = words[i:i + phrase_len]
            phrase_norm = normalized[i:i + phrase_len]
            if any(phrase_norm) and phrase_norm == normalized[i + phrase_len:i + phrase_len * 2]:
                output.extend(phrase)

                i += phrase_len * 2

                while i + phrase_len <= len(words):
                    candidate_norm = normalized[i:i + phrase_len]
                    if candidate_norm == phrase_norm:
                        i += phrase_len
                    else:
                        break

                removed_loop = True
                break

        if not removed_loop:
            output.append(words[i])
            i += 1

    return " ".join(output)


def remove_repeated_sentences(text: str, max_repeat: int = 1) -> str:
    """
    Removes repeated adjacent sentences.
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())

    if len(parts) <= 1:
        return text

    output = []
    last_norm = None
    repeat_count = 0

    for part in parts:
        norm = re.sub(r"\s+", " ", part.strip().lower())

        if norm == last_norm:
            repeat_count += 1
        else:
            repeat_count = 1
            last_norm = norm

        if repeat_count <= max_repeat:
            output.append(part)

    return " ".join(output)


def remove_low_diversity_tail(text: str, min_tail_words: int = 12, diversity_threshold: float = 0.25) -> str:
    """
    Removes obvious hallucinated tails such as:
      "... then 3 3 3 3 3 3 3 3 ..."
      "... morph morph morph morph ..."
    """
    words = text.split()

    if len(words) < min_tail_words:
        return text

    # Scan suffixes once, preserving the earliest matching boundary.
    seen = set()
    count = 0
    cut = len(words)
    for i in range(len(words) - 1, -1, -1):
        word = normalize_word(words[i])
        if word:
            seen.add(word)
            count += 1
        if count >= min_tail_words and len(seen) / count < diversity_threshold:
            cut = i
    if cut < len(words):
        return " ".join(words[:cut])

    return text


def clean_repeated_text(text: str) -> str:
    """
    Main cleanup function for Whisper repetition artifacts.
    """
    text = re.sub(r"\s+", " ", text).strip()

    previous = None

    for _ in range(4):
        if text == previous:
            break

        previous = text
        text = collapse_consecutive_words(text, max_repeat=2)
        text = collapse_repeated_phrases(text, max_phrase_words=10)
        text = remove_repeated_sentences(text, max_repeat=1)
        text = remove_low_diversity_tail(text)
        text = re.sub(r"\s+", " ", text).strip()

    return text


def should_keep_transcript_segment(text: str) -> bool:
    # Short answers (including votes and negations) can change a decision.
    words = segment_text_key(text).split()
    if not words or " ".join(words) in {"thanks for watching", "thank you for watching"}:
        return False
    if all(w in {"mhm", "hm", "hmm", "uh", "um", "äh", "ähm", "hmhm"} for w in words):
        return False
    return len(words) < 8 or len(set(words)) / len(words) >= 0.25


def segment_text_key(text: str) -> str:
    """
    Normalized key used to detect repeated transcript loops across segments.
    """
    words = [normalize_word(w) for w in text.split()]
    words = [w for w in words if w]
    return " ".join(words)


def remove_repeated_segment_loops(
    segments: List[TranscriptSegment],
    max_consecutive_repeats: int = 2,
) -> List[TranscriptSegment]:
    """
    Removes transcript loops across segment boundaries.

    This catches cases where Whisper outputs the same phrase for many consecutive
    timestamps, e.g. "Ja, ich hab noch eine E-Mail" for minutes.
    """
    cleaned: List[TranscriptSegment] = []
    last_key = None
    repeat_count = 0

    previous = None
    for seg in segments:
        key = segment_text_key(seg.text)

        if (key and key == last_key and previous is not None
                and previous.speaker == seg.speaker and seg.start - previous.end <= 1.5):
            repeat_count += 1
        else:
            repeat_count = 1
            last_key = key

        previous = seg
        if repeat_count <= max_consecutive_repeats:
            cleaned.append(seg)

    return cleaned


def merge_regions_for_transcription(
    regions: List[SpeakerSegment],
    max_chunk_seconds: float = 30.0,
    max_gap_seconds: float = 1.0,
    pad_seconds: float = 0.25,
    total_duration: Optional[float] = None,
) -> List[SpeakerSegment]:
    """
    Merges VAD speech regions into chunks for Whisper.

    This prevents Whisper from transcribing long silence/noise stretches, which
    is the main cause of repeated hallucinations such as "Thank you" or
    "Das ist ganz doof".
    """
    if not regions:
        return []

    regions = sorted(regions, key=lambda r: r.start)
    merged: List[SpeakerSegment] = []

    cur_start = regions[0].start
    cur_end = regions[0].end

    for region in regions[1:]:
        gap = region.start - cur_end
        new_len = region.end - cur_start

        if gap <= max_gap_seconds and new_len + 2 * pad_seconds <= max_chunk_seconds:
            cur_end = max(cur_end, region.end)
        else:
            start = max(0.0, cur_start - pad_seconds)
            end = cur_end + pad_seconds
            if total_duration is not None:
                end = min(total_duration, end)
            merged.append(SpeakerSegment(start=start, end=end, speaker="UNKNOWN"))
            cur_start = region.start
            cur_end = region.end

    start = max(0.0, cur_start - pad_seconds)
    end = cur_end + pad_seconds
    if total_duration is not None:
        end = min(total_duration, end)
    merged.append(SpeakerSegment(start=start, end=end, speaker="UNKNOWN"))

    # Do not decode the same padding twice at adjacent chunk boundaries.
    for left, right in zip(merged, merged[1:]):
        if left.end > right.start:
            left.end = right.start = (left.end + right.start) / 2
    return merged


def transcribe_audio_chunk(
    audio,
    whisper_model: str,
    language: Optional[str],
    initial_prompt: Optional[str] = None,
) -> List[TranscriptSegment]:
    """
    Transcribes one speech chunk with anti-loop decoding settings.
    """
    kwargs: Dict[str, Any] = {
        "path_or_hf_repo": whisper_model,
        "verbose": False,

        # Deterministic decoding.
        "temperature": 0.0,

        # Crucial: do not let a hallucinated phrase carry into the next segment.
        "condition_on_previous_text": False,

        # Stricter hallucination filtering than the original version.
        "compression_ratio_threshold": 2.0,
        "logprob_threshold": -0.7,
        "no_speech_threshold": 0.85,

        # Important: transcribe, do not translate.
        "task": "transcribe",
    }

    if language:
        kwargs["language"] = language

    import mlx_whisper

    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    result = mlx_whisper.transcribe(audio, **kwargs)

    segments: List[TranscriptSegment] = []

    for seg in result.get("segments", []):
        text = seg.get("text", "").strip()

        if not text:
            continue

        text = clean_repeated_text(text)

        if should_keep_transcript_segment(text):
            segments.append(
                TranscriptSegment(
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=text,
                )
            )

    return segments


def transcribe_audio(
    wav_path: Path,
    whisper_model: str,
    language: Optional[str],
    speech_regions: List[SpeakerSegment],
    initial_prompt: Optional[str] = None,
) -> List[TranscriptSegment]:
    """Read only speech windows as normalized float32 samples for MLX."""
    import soundfile as sf

    segments = []
    with sf.SoundFile(str(wav_path)) as wav:
        rate = wav.samplerate
        chunks = merge_regions_for_transcription(speech_regions, total_duration=len(wav) / rate)
        for idx, chunk in enumerate(chunks, 1):
            print(f"Transcribing speech chunk {idx}/{len(chunks)} "
                  f"[{format_timestamp(chunk.start)} - {format_timestamp(chunk.end)}]")
            start = round(chunk.start * rate)
            stop = round(chunk.end * rate)
            wav.seek(start)
            audio = wav.read(stop - start, dtype="float32")
            for seg in transcribe_audio_chunk(audio, whisper_model, language, initial_prompt):
                # Whisper can emit timestamps in its internal silence padding.
                seg.start = max(0.0, seg.start) + start / rate
                seg.end = min(stop / rate, seg.end + start / rate)
                if seg.end > seg.start:
                    segments.append(seg)

    return sorted(segments, key=lambda seg: seg.start)


def collect_speech_regions(
    wav_path: Path,
    aggressiveness: int = 2,
    frame_ms: int = 30,
    padding_ms: int = 300,
    min_region_seconds: float = 0.8,
) -> List[SpeakerSegment]:
    """
    Detects speech regions using WebRTC VAD.

    aggressiveness:
      0 = least aggressive
      3 = most aggressive

    frame_ms must be 10, 20, or 30.
    """
    if frame_ms not in (10, 20, 30):
        raise ValueError("frame_ms must be 10, 20, or 30.")

    import webrtcvad

    vad = webrtcvad.Vad(aggressiveness)
    regions = []
    padding_frames = max(1, padding_ms // frame_ms)
    frame_samples = 16 * frame_ms
    first = None
    last = 0
    with wave.open(str(wav_path), "rb") as wf:
        if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (16000, 1, 2):
            raise RuntimeError("Expected 16 kHz mono 16-bit PCM WAV.")
        duration = wf.getnframes() / 16000
        for i in range(0, wf.getnframes(), frame_samples):
            frame = wf.readframes(frame_samples)
            if vad.is_speech(frame.ljust(frame_samples * 2, b"\0"), 16000):
                if first is None:
                    first = i
                last = i + frame_samples
            elif first is not None and i + frame_samples - last >= padding_frames * frame_samples:
                if last - first >= min_region_seconds * 16000:
                    regions.append(SpeakerSegment(first / 16000, last / 16000, "UNKNOWN"))
                first = None
        if first is not None and duration - first / 16000 >= min_region_seconds:
            regions.append(SpeakerSegment(first / 16000, duration, "UNKNOWN"))
    return regions


def split_long_regions(
    regions: List[SpeakerSegment],
    max_len: float = 6.0,
    min_len: float = 1.0,
) -> List[SpeakerSegment]:
    """
    Speaker embeddings work better on moderately short chunks.
    """
    chunks: List[SpeakerSegment] = []

    for region in regions:
        duration = region.end - region.start
        if duration < min_len:
            continue
        # Redistribute short tails instead of dropping the end of a turn.
        count = math.ceil(duration / max_len)
        for i in range(count):
            chunks.append(SpeakerSegment(
                region.start + duration * i / count,
                region.start + duration * (i + 1) / count,
                "UNKNOWN",
            ))

    return chunks


def cluster_speakers(embeddings, min_speakers=None, max_speakers=None):
    """Cut one average-linkage tree using voice similarity and caller bounds."""
    from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

    n = len(embeddings)
    lower = min(n, min_speakers or 1)
    upper = min(n, max_speakers or max(4, lower))
    if upper == 1:
        return [0] * n
    tree = linkage(embeddings, method="average", metric="cosine")
    # Heuristic cosine distance. Similar samples can belong to a single voice.
    labels = fcluster(tree, t=0.30, criterion="distance")
    count = int(labels.max())
    if lower <= count <= upper:
        # Keep labels in order of first appearance, independent of tree order.
        ids = {}
        return [ids.setdefault(label, len(ids)) for label in labels]
    return cut_tree(tree, n_clusters=max(lower, min(count, upper))).ravel()


def merge_speaker_segments(
    segments: List[SpeakerSegment],
    max_gap_seconds: float = 0.7,
) -> List[SpeakerSegment]:
    """
    Merges adjacent speaker chunks with the same speaker label.
    """
    if not segments:
        return []

    segments = sorted(segments, key=lambda s: s.start)
    merged: List[SpeakerSegment] = [segments[0]]

    for seg in segments[1:]:
        prev = merged[-1]

        same_speaker = seg.speaker == prev.speaker
        small_gap = seg.start - prev.end <= max_gap_seconds

        if same_speaker and small_gap:
            prev.end = seg.end
        else:
            merged.append(seg)

    return merged


@lru_cache(maxsize=1)
def speaker_encoder():
    from resemblyzer import VoiceEncoder
    return VoiceEncoder()


def diarize_audio(
    wav_path: Path,
    speech_regions: List[SpeakerSegment],
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> List[SpeakerSegment]:
    """
    Hugging Face-free local diarization using:
      - WebRTC VAD
      - Resemblyzer speaker embeddings
      - Agglomerative clustering
    """
    print("Diarizing locally with Resemblyzer + WebRTC VAD + clustering")

    import numpy as np
    import soundfile as sf
    from resemblyzer import preprocess_wav

    chunks = split_long_regions(speech_regions)

    if not chunks:
        print("No speech chunks detected.")
        return []

    encoder = speaker_encoder()
    embeddings = []
    valid_chunks = []
    with sf.SoundFile(str(wav_path)) as wav:
        for chunk in chunks:
            start = round(chunk.start * wav.samplerate)
            wav.seek(start)
            audio = wav.read(round(chunk.end * wav.samplerate) - start, dtype="float32")
            processed = preprocess_wav(audio, source_sr=wav.samplerate)
            if not len(processed) or not np.isfinite(processed).all():
                continue
            embedding = encoder.embed_utterance(processed)
            if np.isfinite(embedding).all() and np.linalg.norm(embedding) > 0:
                embeddings.append(embedding)
                valid_chunks.append(chunk)

    if not embeddings:
        print("No valid speaker embeddings created.")
        return []

    labels = cluster_speakers(np.vstack(embeddings), min_speakers, max_speakers)

    diarized: List[SpeakerSegment] = []

    for chunk, label in zip(valid_chunks, labels):
        diarized.append(
            SpeakerSegment(
                start=chunk.start,
                end=chunk.end,
                speaker=f"SPEAKER_{int(label):02d}",
            )
        )

    return merge_speaker_segments(diarized)


def overlap_seconds(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(
    transcript_segments: List[TranscriptSegment],
    speaker_segments: List[SpeakerSegment],
) -> List[TranscriptSegment]:
    """
    Sum overlap by speaker across all turns intersecting each transcript.
    Both lists are chronological in the recording pipeline.
    """
    first = 0
    for t in transcript_segments:
        while first < len(speaker_segments) and speaker_segments[first].end <= t.start:
            first += 1
        totals = {}
        for i in range(first, len(speaker_segments)):
            turn = speaker_segments[i]
            if turn.start >= t.end:
                break
            overlap = overlap_seconds(t.start, t.end, turn.start, turn.end)
            if overlap:
                totals[turn.speaker] = totals.get(turn.speaker, 0.0) + overlap
        if totals:
            t.speaker = max(totals, key=totals.get)

    return transcript_segments


def merge_adjacent_transcript_segments(
    segments: List[TranscriptSegment],
    max_gap_seconds: float = 1.5,
) -> List[TranscriptSegment]:
    """
    Combines adjacent transcript segments from the same speaker.
    """
    if not segments:
        return []

    merged: List[TranscriptSegment] = [segments[0]]

    for seg in segments[1:]:
        prev = merged[-1]

        same_speaker = seg.speaker == prev.speaker
        small_gap = seg.start - prev.end <= max_gap_seconds

        if same_speaker and small_gap and seg.end - prev.start <= 30.0:
            prev.end = max(prev.end, seg.end)
            prev.text = f"{prev.text} {seg.text}".strip()
        else:
            merged.append(seg)

    return merged


def clean_transcript_segments_after_merge(
    segments: List[TranscriptSegment],
) -> List[TranscriptSegment]:
    """
    Cleans repetition artifacts after speaker assignment and segment merging.
    """
    cleaned: List[TranscriptSegment] = []

    for seg in segments:
        seg.text = clean_repeated_text(seg.text)

        if should_keep_transcript_segment(seg.text):
            cleaned.append(seg)

    cleaned = remove_repeated_segment_loops(cleaned, max_consecutive_repeats=2)
    return cleaned


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60

    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    return f"{minutes:02d}:{secs:02d}"


def transcript_to_markdown(segments: List[TranscriptSegment]) -> str:
    lines = ["# Meeting Transcript", ""]

    for seg in segments:
        lines.append(
            f"**[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}] "
            f"{seg.speaker}:** {seg.text}"
        )
        lines.append("")

    return "\n".join(lines)


def transcript_to_plain_text(segments: List[TranscriptSegment]) -> str:
    lines = []

    for seg in segments:
        lines.append(
            f"[{format_timestamp(seg.start)} - {format_timestamp(seg.end)}] "
            f"{seg.speaker}: {seg.text}"
        )

    return "\n".join(lines)


def chunk_text(
    text: str,
    max_chars: int = 18000,
) -> List[str]:
    """
    Simple text chunking for long meetings.
    """
    if len(text) <= max_chars:
        return [text]

    lines = text.splitlines()
    chunks = []
    current = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1

        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("\n".join(current))

    return chunks


def call_ollama(
    prompt: str,
    ollama_model: str,
    ollama_url: str,
    temperature: float = 0.2,
    num_ctx: int = 32768,
) -> str:
    import requests

    response = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        },
        timeout=900,
    )

    response.raise_for_status()
    return response.json()["response"].strip()


def summarize_chunk_with_ollama(
    transcript_chunk: str,
    ollama_model: str,
    ollama_url: str,
    chunk_number: int,
    total_chunks: int,
) -> str:
    prompt = f"""
You are a precise meeting assistant.

Summarize transcript chunk {chunk_number} of {total_chunks}.

Return:

# Chunk Summary
A concise summary of this part.

# Key Points
Bullet list of important points.

# Decisions
Explicit decisions, if any.

# Action Items
Action items with owner and due date if mentioned.

# Open Questions
Open questions, risks, blockers, or dependencies.

Transcript chunk:

{transcript_chunk}
""".strip()

    return call_ollama(
        prompt=prompt,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )


def combine_summaries_with_ollama(
    chunk_summaries: List[str],
    ollama_model: str,
    ollama_url: str,
) -> str:
    combined = "\n\n---\n\n".join(
        f"PART {i + 1}\n\n{summary}"
        for i, summary in enumerate(chunk_summaries)
    )

    prompt = f"""
You are a precise meeting assistant.

Create the final meeting summary from the partial summaries below.

Use this exact structure:

# Executive Summary
Summarize the whole meeting in 5-8 sentences.

# Key Topics
List the main topics discussed.

# Decisions
List explicit decisions. If none, say "No explicit decisions captured."

# Action Items
For each action item, include:
- Owner, if mentioned
- Task
- Due date, if mentioned

# Risks / Blockers
List risks, blockers, open questions, or dependencies.

# Speaker Contributions
Summarize what each speaker contributed. Use speaker labels such as SPEAKER_00.

# Suggested Follow-Up
List useful follow-up steps.

Partial summaries:

{combined}
""".strip()

    return call_ollama(
        prompt=prompt,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )


def summarize_with_ollama(
    transcript_text: str,
    ollama_model: str,
    ollama_url: str,
    max_chars_per_chunk: int,
) -> str:
    chunks = chunk_text(transcript_text, max_chars=max_chars_per_chunk)

    if len(chunks) == 1:
        prompt = f"""
You are a precise meeting assistant.

Summarize the following meeting transcript.

Use this exact structure:

# Executive Summary
Summarize the meeting in 5-8 sentences.

# Key Topics
List the main topics discussed.

# Decisions
List explicit decisions. If none, say "No explicit decisions captured."

# Action Items
For each action item, include:
- Owner, if mentioned
- Task
- Due date, if mentioned

# Risks / Blockers
List risks, blockers, open questions, or dependencies.

# Speaker Contributions
Summarize what each speaker contributed. Use speaker labels such as SPEAKER_00.

# Suggested Follow-Up
List useful follow-up steps.

Transcript:

{transcript_text}
""".strip()

        return call_ollama(
            prompt=prompt,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
        )

    print(f"Transcript is long. Summarizing in {len(chunks)} chunks.")

    chunk_summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Summarizing chunk {i}/{len(chunks)}")

        chunk_summary = summarize_chunk_with_ollama(
            transcript_chunk=chunk,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
            chunk_number=i,
            total_chunks=len(chunks),
        )

        chunk_summaries.append(chunk_summary)

    return combine_summaries_with_ollama(
        chunk_summaries=chunk_summaries,
        ollama_model=ollama_model,
        ollama_url=ollama_url,
    )


def save_json(
    output_path: Path,
    transcript_segments: List[TranscriptSegment],
    speaker_segments: List[SpeakerSegment],
    summary: str,
) -> None:
    payload = {
        "summary": summary,
        "transcript": [
            {
                "start": seg.start,
                "end": seg.end,
                "start_timestamp": format_timestamp(seg.start),
                "end_timestamp": format_timestamp(seg.end),
                "speaker": seg.speaker,
                "text": seg.text,
            }
            for seg in transcript_segments
        ],
        "diarization": [
            {
                "start": seg.start,
                "end": seg.end,
                "start_timestamp": format_timestamp(seg.start),
                "end_timestamp": format_timestamp(seg.end),
                "speaker": seg.speaker,
            }
            for seg in speaker_segments
        ],
    }

    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )



VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg"}

SKIP_DIRECTORY_NAMES = {
    "meeting_transcript",
    "meeting_output",
    "meeting_output_clean",
    "meeting_output_fixed",
    "meeting_output_vad_clean",
    "__pycache__",
}


@dataclass
class ProcessingJob:
    """
    Represents one recording to process.

    recording_path:
      The original video/audio file used as the logical recording name.

    source_audio_or_video:
      The actual file converted to 16 kHz WAV. For Zoom recordings this may be
      audio_only.m4a instead of the MP4.
    """
    recording_path: Path
    source_audio_or_video: Path
    output_dir: Path
    base_name: str


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def is_audio_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS


def is_generated_or_temporary_file(path: Path) -> bool:
    """
    Avoid re-processing files created by this script.
    """
    name = path.name.lower()
    stem = path.stem.lower()

    if any(part in SKIP_DIRECTORY_NAMES for part in path.parts):
        return True

    if name.endswith(".16k.wav") or name.endswith("_16k.wav"):
        return True

    if stem.endswith(".transcript") or stem.endswith("_transcript"):
        return True

    if stem.endswith(".summary") or stem.endswith("_summary"):
        return True

    if stem.endswith(".meeting") or stem.endswith("_meeting"):
        return True

    return False


def find_zoom_audio_file(video_path: Path) -> Optional[Path]:
    """
    Zoom recordings often contain a separate audio file in the same folder.
    Prefer that over extracting audio from the MP4.

    Typical Zoom names:
      audio_only.m4a
      audio_only.mp4
    """
    folder = video_path.parent
    files = sorted(p for p in folder.iterdir()
                   if p.is_file() and not is_generated_or_temporary_file(p))
    candidates = [p for p in files if is_audio_file(p) or p.name.lower() == "audio_only.mp4"]
    # A same-stem track is unambiguous even in a folder with several meetings.
    for candidate in candidates:
        if candidate.stem.lower() == video_path.stem.lower() and candidate != video_path:
            return candidate

    videos = [p for p in files if is_video_file(p) and p.name.lower() != "audio_only.mp4"]
    if len(videos) != 1 or video_path not in videos:
        return None
    for name in ("audio_only.m4a", "audio_only.mp4", "audio.m4a", "audio.wav", "audio record.m4a"):
        for candidate in candidates:
            if candidate.name.lower() == name:
                return candidate
    return candidates[0] if len(candidates) == 1 else None


def transcript_output_paths(out_dir: Path, base_name: str) -> List[Path]:
    """
    Supports both historical dot naming and newer underscore naming.
    The current script writes dot naming by default.
    """
    return [
        out_dir / f"{base_name}.transcript.md",
        out_dir / f"{base_name}_transcript.md",
    ]


def transcript_already_exists(out_dir: Path, base_name: str) -> bool:
    return any(path.exists() for path in transcript_output_paths(out_dir, base_name))


def default_output_dir_for_recording(recording_path: Path) -> Path:
    return recording_path.parent / "meeting_transcript"


def safe_folder_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9ÄÖÜäöüß._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "recording"


def output_dir_for_job(
    recording_path: Path,
    input_root: Path,
    batch_out_root: Optional[Path],
    output_folder_name: str,
) -> Path:
    """
    For batch mode:
      - default: put output into each recording folder / output_folder_name
      - if --out-dir is given: mirror the relative folder structure under that root
    """
    if batch_out_root is None:
        return recording_path.parent / output_folder_name

    try:
        relative_parent = recording_path.parent.relative_to(input_root)
    except ValueError:
        relative_parent = Path(".")

    if str(relative_parent) == ".":
        return batch_out_root / safe_folder_name(recording_path.stem)

    return batch_out_root / relative_parent / safe_folder_name(recording_path.stem)


def choose_source_for_recording(
    recording_path: Path,
    audio_source_mode: str,
) -> Path:
    """
    audio_source_mode:
      auto  = prefer separate Zoom audio for video, otherwise use video/audio input
      video = always use the video/audio file provided
      audio = require/prefer a separate audio file for videos
    """
    if is_audio_file(recording_path) or recording_path.name.lower() == "audio_only.mp4":
        return recording_path

    if not is_video_file(recording_path):
        return recording_path

    if audio_source_mode == "video":
        return recording_path

    zoom_audio = find_zoom_audio_file(recording_path)

    if zoom_audio:
        return zoom_audio

    if audio_source_mode == "audio":
        raise FileNotFoundError(
            f"No separate audio file found next to video: {recording_path}"
        )

    return recording_path


def discover_recordings(
    input_path: Path,
    recursive: bool,
    batch_out_root: Optional[Path],
    output_folder_name: str,
    audio_source_mode: str,
) -> List[ProcessingJob]:
    """
    Finds recordings from a file or directory.

    Directory behavior:
      - scans subfolders
      - if a folder contains videos, processes the videos and prefers Zoom audio
      - if a folder contains no videos but contains audio files, processes audio files
      - skips generated output files and output folders
    """
    input_path = input_path.expanduser().resolve()

    if input_path.is_file():
        if not (is_video_file(input_path) or is_audio_file(input_path)):
            raise ValueError(f"Unsupported input file type: {input_path}")

        source = choose_source_for_recording(input_path, audio_source_mode)
        out_dir = batch_out_root if batch_out_root else default_output_dir_for_recording(input_path)

        return [
            ProcessingJob(
                recording_path=input_path,
                source_audio_or_video=source,
                output_dir=out_dir,
                base_name=input_path.stem,
            )
        ]

    if not input_path.is_dir():
        raise FileNotFoundError(input_path)

    if recursive:
        folders = [input_path] + [
            p for p in input_path.rglob("*")
            if p.is_dir() and not any(part in SKIP_DIRECTORY_NAMES for part in p.parts)
        ]
    else:
        folders = [input_path] + [
            p for p in input_path.iterdir()
            if p.is_dir() and p.name not in SKIP_DIRECTORY_NAMES
        ]

    jobs: List[ProcessingJob] = []

    for folder in sorted(folders):
        if any(part in SKIP_DIRECTORY_NAMES for part in folder.parts):
            continue

        files = [
            p for p in folder.iterdir()
            if p.is_file() and not is_generated_or_temporary_file(p)
        ]

        videos = sorted(p for p in files if is_video_file(p) and p.name.lower() != "audio_only.mp4")
        audios = sorted(p for p in files if is_audio_file(p) or p.name.lower() == "audio_only.mp4")

        if videos:
            for video in videos:
                source = choose_source_for_recording(video, audio_source_mode)
                out_dir = output_dir_for_job(
                    recording_path=video,
                    input_root=input_path,
                    batch_out_root=batch_out_root,
                    output_folder_name=output_folder_name,
                )
                jobs.append(
                    ProcessingJob(
                        recording_path=video,
                        source_audio_or_video=source,
                        output_dir=out_dir,
                        base_name=video.stem,
                    )
                )
        else:
            for audio in audios:
                out_dir = output_dir_for_job(
                    recording_path=audio,
                    input_root=input_path,
                    batch_out_root=batch_out_root,
                    output_folder_name=output_folder_name,
                )
                jobs.append(
                    ProcessingJob(
                        recording_path=audio,
                        source_audio_or_video=audio,
                        output_dir=out_dir,
                        base_name=audio.stem,
                    )
                )

    # De-duplicate by recording path.
    unique: Dict[str, ProcessingJob] = {}
    for job in jobs:
        unique[str(job.recording_path.resolve())] = job

    return list(unique.values())


def process_recording_job(
    job: ProcessingJob,
    args: argparse.Namespace,
) -> None:
    """
    Runs the full transcription/summarization pipeline for one recording.
    """
    out_dir = job.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = job.base_name

    wav_path = out_dir / f"{base_name}.16k.wav"
    transcript_md_path = out_dir / f"{base_name}.transcript.md"
    summary_md_path = out_dir / f"{base_name}.summary.md"
    json_path = out_dir / f"{base_name}.meeting.json"

    if transcript_already_exists(out_dir, base_name) and not args.force:
        print()
        print(f"Skipping existing transcript: {job.recording_path}")
        print(f"Transcript already exists in: {out_dir}")
        return

    print()
    print("=" * 80)
    print(f"Recording: {job.recording_path}")
    print(f"Audio source: {job.source_audio_or_video}")
    print(f"Output directory: {out_dir}")
    print("=" * 80)
    print()

    extract_audio(job.source_audio_or_video, wav_path)

    speech_regions = collect_speech_regions(
        wav_path, aggressiveness=args.vad_aggressiveness, min_region_seconds=0.24,
    )
    if not speech_regions:
        print("No speech detected. Skipping Whisper and summary. Try --vad-aggressiveness 0.")
        return

    transcript_segments = transcribe_audio(
        speech_regions=speech_regions,
        initial_prompt=args.initial_prompt,
        wav_path=wav_path,
        whisper_model=args.resolved_whisper_model,
        language=args.language,
    )

    if not transcript_segments:
        print("No usable speech recognized. Skipping diarization and summary.")
        return

    if args.skip_diarization or args.max_speakers == 1:
        print("Using a single speaker label.")
        speaker_segments = []
        for seg in transcript_segments:
            seg.speaker = "SPEAKER_00"
    else:
        speaker_segments = diarize_audio(
            wav_path=wav_path,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            speech_regions=speech_regions,
        )

        transcript_segments = assign_speakers(
            transcript_segments=transcript_segments,
            speaker_segments=speaker_segments,
        )

    transcript_segments = remove_repeated_segment_loops(transcript_segments)
    transcript_segments = merge_adjacent_transcript_segments(transcript_segments)
    transcript_segments = clean_transcript_segments_after_merge(transcript_segments)

    transcript_md = transcript_to_markdown(transcript_segments)
    transcript_md_path.write_text(transcript_md, encoding="utf-8")

    transcript_text = transcript_to_plain_text(transcript_segments)

    if args.skip_summary:
        summary = "Summary skipped."
        summary_md_path.write_text(
            "# Meeting Summary\n\nSummary skipped.\n",
            encoding="utf-8",
        )
    else:
        summary = summarize_with_ollama(
            transcript_text=transcript_text,
            ollama_model=args.resolved_ollama_model,
            ollama_url=args.ollama_url,
            max_chars_per_chunk=args.max_chars_per_summary_chunk,
        )

        summary_md = f"# Meeting Summary\n\n{summary}\n"
        summary_md_path.write_text(summary_md, encoding="utf-8")

    save_json(
        output_path=json_path,
        transcript_segments=transcript_segments,
        speaker_segments=speaker_segments,
        summary=summary,
    )

    print()
    print("Done.")
    print(f"Audio:      {wav_path}")
    print(f"Transcript: {transcript_md_path}")
    print(f"Summary:    {summary_md_path}")
    print(f"JSON:       {json_path}")



def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Local Apple Silicon batch meeting transcription. "
            "Accepts one video/audio file or a parent folder with Zoom/session subfolders."
        )
    )

    parser.add_argument(
        "input_path",
        nargs="?",
        help=(
            "Path to one video/audio file or to a folder containing recording subfolders. "
            "May be omitted when using --check-models."
        ),
    )

    parser.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Output directory. For one file: writes directly there. "
            "For a folder: mirrors recording folders under this output root. "
            "If omitted in folder mode, each recording gets a 'meeting_transcript' subfolder."
        ),
    )

    parser.add_argument(
        "--output-folder-name",
        default="meeting_transcript",
        help=(
            "Folder name created next to each recording when --out-dir is not used "
            "in folder mode. Default: meeting_transcript."
        ),
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="Recursively scan input folders. Enabled by default.",
    )

    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Only scan the input folder and its direct subfolders.",
    )

    parser.add_argument(
        "--audio-source",
        choices=["auto", "video", "audio"],
        default="auto",
        help=(
            "auto: for videos, prefer separate Zoom audio file if present; "
            "video: always extract from video; "
            "audio: require separate audio next to videos."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process recordings even if a transcript already exists.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list what would be processed. Do not transcribe.",
    )

    parser.add_argument(
        "--model",
        default="auto",
        help=(
            "Transcription model preset or custom MLX Whisper model/path. "
            "Presets: auto, accurate, balanced, fast. "
            "Default: auto (Whisper Large V3 Turbo)."
        ),
    )

    parser.add_argument(
        "--whisper-model",
        default=None,
        help=(
            "Backward-compatible alias for --model. If supplied, this value takes "
            "precedence over --model."
        ),
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Do not allow transcription model downloads. Repository models must "
            "already be present in the local Hugging Face cache."
        ),
    )

    parser.add_argument(
        "--check-models",
        action="store_true",
        help=(
            "Show cached Whisper preset models and locally installed Ollama models, "
            "then exit. No meeting is processed."
        ),
    )

    parser.add_argument(
        "--initial-prompt",
        help="Short vocabulary hint for Whisper, e.g. names and technical terms.",
    )

    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code, e.g. en, de, fr. Use 'en' for English, not 'eng'.",
    )

    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Optional minimum number of speakers.",
    )

    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Optional maximum number of speakers.",
    )

    parser.add_argument(
        "--vad-aggressiveness",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="WebRTC VAD aggressiveness for transcription and diarization: 0 least aggressive, 3 most aggressive.",
    )

    parser.add_argument(
        "--skip-diarization",
        action="store_true",
        help="Skip speaker diarization and label all transcript segments as SPEAKER_00.",
    )

    parser.add_argument(
        "--summary-model",
        default="auto",
        help=(
            "Summary model preset or exact locally installed Ollama model. "
            "Presets: auto, accurate, balanced, fast. Default: auto."
        ),
    )

    parser.add_argument(
        "--ollama-model",
        default=None,
        help=(
            "Backward-compatible alias for --summary-model. If supplied, this value "
            "takes precedence over --summary-model."
        ),
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL.",
    )

    parser.add_argument(
        "--max-chars-per-summary-chunk",
        type=int,
        default=18000,
        help="Maximum transcript characters per summarization chunk.",
    )

    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Only create transcript and JSON. Do not summarize with Ollama.",
    )

    args = parser.parse_args()

    if args.check_models:
        print_model_status(args.ollama_url)
        return
    if not args.input_path:
        parser.error("input_path is required unless --check-models is used")
    if any(n is not None and n < 1 for n in (args.min_speakers, args.max_speakers)):
        parser.error("speaker counts must be positive")
    if args.min_speakers and args.max_speakers and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers cannot exceed --max-speakers")

    input_path = Path(args.input_path).expanduser().resolve()
    print(f"Scanning: {input_path}")
    batch_out_root = Path(args.out_dir).expanduser().resolve() if args.out_dir else None

    jobs = discover_recordings(
        input_path=input_path,
        recursive=args.recursive,
        batch_out_root=batch_out_root,
        output_folder_name=args.output_folder_name,
        audio_source_mode=args.audio_source,
    )

    if not jobs:
        print(f"No video/audio recordings found in: {input_path}")
        return

    print(f"Found {len(jobs)} recording(s).")

    pending_jobs: List[ProcessingJob] = []
    skipped_count = 0

    for job in jobs:
        if transcript_already_exists(job.output_dir, job.base_name) and not args.force:
            skipped_count += 1
        else:
            pending_jobs.append(job)

    print(f"Already processed: {skipped_count}")
    print(f"To process:         {len(pending_jobs)}")

    if args.dry_run:
        print()
        print("Dry run. No files will be processed.")
        for job in jobs:
            status = "SKIP exists" if transcript_already_exists(job.output_dir, job.base_name) and not args.force else "PROCESS"
            print(f"[{status}]")
            print(f"  recording: {job.recording_path}")
            print(f"  source:    {job.source_audio_or_video}")
            print(f"  output:    {job.output_dir}")
        return

    if not pending_jobs:
        return

    require_apple_silicon()
    args.resolved_whisper_model = resolve_whisper_model(
        args.whisper_model or args.model, offline=args.offline,
    )
    print(f"Transcription model: {args.resolved_whisper_model}")
    args.resolved_ollama_model = None
    if not args.skip_summary:
        args.resolved_ollama_model = resolve_ollama_model(
            args.ollama_model or args.summary_model, args.ollama_url,
        )
        print(f"Summary model: {args.resolved_ollama_model}")

    failures = 0
    for index, job in enumerate(pending_jobs, start=1):
        print()
        print(f"Job {index}/{len(pending_jobs)}")

        try:
            process_recording_job(job, args)
        except Exception as exc:
            failures += 1
            print()
            print(f"ERROR while processing: {job.recording_path}")
            print(f"{type(exc).__name__}: {exc}")
            print("Continuing with next recording.")

    print()
    print("=" * 80)
    print("Batch finished.")
    print(f"Total recordings found: {len(jobs)}")
    print(f"Failures:               {failures}")
    print("=" * 80)


if __name__ == "__main__":
    main()
