# MeetingTranscriber

Local meeting transcription, approximate speaker diarization, and optional Ollama-based summarization for Apple Silicon macOS. Audio and transcript processing can remain local after models have been downloaded.

## Scripts

- `MeetingTranscriber.py`: current single-recording pipeline with improved chunking and repetition filtering.
- `MeetingTranscriber_batch.py`: recommended batch workflow; recursively discovers recordings, prefers separate Zoom audio where available, skips existing transcripts, supports model presets and offline operation, and continues after individual failures. The removed first version remains available in Git history.

## Requirements

```bash
brew install ffmpeg ollama
pip install mlx-whisper resemblyzer webrtcvad scikit-learn scipy soundfile numpy requests
```

The scripts enforce Apple Silicon because transcription uses MLX. For summaries, start Ollama and install a local model:

```bash
ollama serve
ollama pull llama3.1:8b
```

## Single recording

```bash
python MeetingTranscriber.py /path/to/meeting.mp4 \
  --out-dir /path/to/output \
  --language de \
  --min-speakers 2 \
  --max-speakers 4
```

Use `--skip-summary` to produce transcripts without Ollama. Supported inputs include common video and audio formats; audio is normalized to a 16 kHz WAV with ffmpeg.

## Batch processing

Preview discovery first. A batch dry run needs only Python and does not query Ollama or load the models.

```bash
python MeetingTranscriber_batch.py /path/to/recordings --language de --dry-run
```

Then process:

```bash
python MeetingTranscriber_batch.py /path/to/recordings \
  --language de \
  --model auto \
  --summary-model auto \
  --min-speakers 2 \
  --max-speakers 4
```

Use `--offline` after the Whisper model is cached to prevent model downloads, `--skip-summary` for transcripts only, and `--force` to reprocess completed meetings. Run the selected script with `--help` for all current tuning and output options.

### Improving batch transcription

- Set `--language de` or `--language en` for a meeting in one known language. Omit it for automatic detection per speech chunk. Try `--model accurate` for the larger Whisper model.
- Use a short hint such as `--initial-prompt "AIDAmri, DataLad, OpenAlex"` for names and technical terms. Whisper receives it with each speech chunk. Check uncommon names against the recording.
- Speaker counts are estimated from voice similarity, normally between one and four. Set both limits to the same number for a known count. Use `--max-speakers 1` for a solo recording to skip voice encoding. Short turns may remain `UNKNOWN`.
- `--vad-aggressiveness` controls the shared speech detector for transcription and speaker labeling. The default is 2. Try 0 or 1 for quiet speech, or 3 for noisy backgrounds. If no speech is detected, the script leaves the extracted WAV and skips transcription and summarization.
- In folders with several videos, automatic audio selection uses a matching filename stem or the video's own audio. Check the source paths with `--dry-run` before processing. Use `--audio-source video` to ignore sidecar tracks.

The batch script writes a normalized WAV, a Markdown transcript, a meeting JSON file and a Markdown summary (a placeholder with `--skip-summary`). Speaker labels are clustering estimates, not verified identities; review important decisions and action items against the recording.
