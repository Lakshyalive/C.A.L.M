"""
voice_input.py — Microphone recording + Whisper transcription
"""

import time
from collections import deque
from queue import SimpleQueue, Empty
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from functools import lru_cache


@lru_cache(maxsize=1)
def recognizer():
    return WhisperModel("small", device="cpu", compute_type="int8")


# ── Settings — TUNE THESE if needed ──────────────────────
MIN_SPEECH_SECS    = 3.0
SAMPLE_RATE        = 16000
CHANNELS           = 1
SPEECH_THRESHOLD   = 0.02
SILENCE_SECONDS    = 5.0    # gives enough pause time after you stop speaking
PRE_SPEECH_TIMEOUT = 10.0
MAX_DURATION       = 120.0


def _open_input_stream(callback, chunk_size, max_retries=5, retry_delay=0.6):
    """
    Open sd.InputStream with automatic retry for macOS CoreAudio AUHAL errors.

    Background: when sd.play() (output at 24000 Hz) finishes and the audio
    device's CoreAudio unit hasn't fully torn down yet, opening a new InputStream
    at 16000 Hz triggers kAudioUnitErr_InvalidPropertyValue (-10851) / PaErrorCode
    -9986.  Waiting a short moment and retrying reliably resolves it.
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            stream = sd.InputStream(
                samplerate = SAMPLE_RATE,
                channels   = CHANNELS,
                dtype      = "float32",
                blocksize  = chunk_size,
                callback   = callback,
            )
            stream.start()
            return stream
        except sd.PortAudioError as e:
            last_err = e
            if attempt < max_retries - 1:
                # Stop any lingering global output stream before retrying
                try:
                    sd.stop()
                except Exception:
                    pass
                time.sleep(retry_delay)
            # else fall through and raise
    raise last_err


def record_until_silence(stop_event=None, on_open=lambda: None):
    """
    Record audio with live visual feedback.
    Stops after SILENCE_SECONDS of quiet following speech.
    Returns numpy audio array or None.

    stop_event — optional threading.Event. When set from outside (e.g. user
    clicks the mic button), recording finishes immediately:
      • If already in 'speaking' phase → transcribe what's buffered.
      • If still in 'waiting' phase    → treat as timeout (no speech).
    """
    pending = SimpleQueue()
    pre_roll = deque(maxlen=6)
    audio_buffer = []

    def audio_callback(indata, frames, timestamp, status):
        pending.put(indata.copy())

    stream = _open_input_stream(audio_callback, int(SAMPLE_RATE * .05))
    start = time.monotonic()
    silence = None
    try:
        on_open()
        while time.monotonic() - start < MAX_DURATION:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                chunk = pending.get(timeout=.05).reshape(-1)
            except Empty:
                continue
            now = time.monotonic()
            loud = np.sqrt(np.mean(chunk ** 2)) > SPEECH_THRESHOLD
            if not audio_buffer:
                if not loud:
                    pre_roll.append(chunk)
                    if now - start > PRE_SPEECH_TIMEOUT:
                        break
                    continue
                audio_buffer.extend(pre_roll)
            audio_buffer.append(chunk)
            if loud:
                silence = None
            elif silence is None:
                silence = now
            elif now - silence >= SILENCE_SECONDS and len(audio_buffer) * .05 >= MIN_SPEECH_SECS:
                break
    finally:
        try:
            stream.stop()
        finally:
            stream.close()
    return np.concatenate(audio_buffer) if audio_buffer else None


def transcribe(audio_array):
    """Convert audio to text via Whisper."""
    if audio_array is None or len(audio_array) < SAMPLE_RATE * 0.3:
        return None

    print("  ✍  Transcribing...", end="\r")

    segments, _ = recognizer().transcribe(
        audio_array,
        language       = "en",
        beam_size      = 5,
        vad_filter     = True,
        vad_parameters = dict(min_silence_duration_ms=300)
    )

    text = " ".join(seg.text for seg in segments).strip()
    print("                      ", end="\r")  # Clear line

    return text if text else None


def listen(stop_event=None, on_open=lambda: None, on_closed=lambda: None, cancel=None):
    """Main entry point — record then transcribe.

    stop_event — optional threading.Event for early termination.
    When set, recording stops immediately and whatever audio has been
    captured is transcribed (secondary 'done' button behaviour).
    """
    audio = record_until_silence(stop_event=stop_event, on_open=on_open)
    on_closed()
    if audio is None or (cancel is not None and cancel.is_set()):
        return None
    return transcribe(audio)