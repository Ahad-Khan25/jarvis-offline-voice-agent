"""
stt.py
------
Records a command from the microphone and transcribes it locally using
faster-whisper (a fast CTranslate2-based reimplementation of Whisper).

Two recording modes are provided:
- record_until_silence()  (recommended, used by default) -- listens until
  the speaker stops talking, using WebRTC VAD (voice activity detection).
  Adapts to however long the command actually is, instead of always
  recording a fixed window.
- record_audio()  (legacy) -- records for a fixed duration regardless of
  when the speaker actually stops. Kept for reference/fallback.

Model size tradeoffs (speed vs accuracy), all run fully offline:
    tiny   - fastest, least accurate.
    base   - good balance; noticeably weaker on real-world speech/noise.
    small  - meaningfully more accurate than base, still fine on CPU.
              (current default -- upgraded from "base" after testing showed
              "base" mis-transcribed a meaningful fraction of commands)
    medium - much better accuracy, needs a decent CPU/GPU.

Usage:
    from stt import record_and_transcribe
    text = record_and_transcribe()
"""

import collections

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel

MODEL_SIZE = "small"
SAMPLE_RATE = 16000  # Whisper (and WebRTC VAD) expect 16kHz mono audio

# VAD / silence-detection tuning
VAD_AGGRESSIVENESS = 2       # 0 (least aggressive) - 3 (most aggressive) filtering of non-speech
FRAME_DURATION_MS = 30       # WebRTC VAD only accepts 10, 20, or 30 ms frames
SILENCE_DURATION_S = 1.0     # how long a pause has to be before we consider the command "done"
MAX_RECORDING_S = 12         # hard safety cap so we never record forever
PADDING_FRAMES = 10          # frames of audio kept before speech is first detected, to avoid clipping the start of the word

_model = None


def _get_model():
    global _model
    if _model is None:
        print(f"[stt] Loading Whisper model '{MODEL_SIZE}' (first load only)...")
        # compute_type="int8" keeps this fast on CPU-only machines.
        _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
    return _model


def record_until_silence(
    max_duration=MAX_RECORDING_S,
    silence_duration=SILENCE_DURATION_S,
    sample_rate=SAMPLE_RATE,
):
    """
    Listens on the mic and records until the speaker pauses for
    `silence_duration` seconds, or `max_duration` is reached (safety cap).
    Returns a float32 numpy array of the captured audio (silence trimmed
    off the front, a little padding kept at the start of speech).
    """
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    frame_size = int(sample_rate * FRAME_DURATION_MS / 1000)
    silence_frames_needed = int((silence_duration * 1000) / FRAME_DURATION_MS)
    max_frames = int((max_duration * 1000) / FRAME_DURATION_MS)

    ring_buffer = collections.deque(maxlen=PADDING_FRAMES)
    voiced_frames = []
    triggered = False
    silent_run = 0

    print("[stt] Listening for your command...")
    stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", blocksize=frame_size)
    stream.start()
    try:
        for _ in range(max_frames):
            frame, _overflow = stream.read(frame_size)
            frame_bytes = frame.tobytes()
            is_speech = vad.is_speech(frame_bytes, sample_rate)

            if not triggered:
                ring_buffer.append(frame)
                if is_speech:
                    triggered = True
                    # include the pre-speech padding so we don't clip the first syllable
                    voiced_frames.extend(ring_buffer)
                    ring_buffer.clear()
            else:
                voiced_frames.append(frame)
                if is_speech:
                    silent_run = 0
                else:
                    silent_run += 1
                    if silent_run >= silence_frames_needed:
                        break
    finally:
        stream.stop()
        stream.close()

    if not voiced_frames:
        return np.array([], dtype=np.float32)

    audio_int16 = np.concatenate(voiced_frames).flatten()
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    return audio_float32


def record_audio(duration_seconds=5, sample_rate=SAMPLE_RATE):
    """Legacy fixed-duration recording. Kept for reference/fallback use."""
    print(f"[stt] Recording for {duration_seconds}s...")
    audio = sd.rec(
        int(duration_seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio.flatten()


def transcribe(audio, sample_rate=SAMPLE_RATE):
    """Transcribes a numpy float32 audio array to text."""
    if audio.size == 0:
        return ""
    model = _get_model()
    segments, _info = model.transcribe(audio, language="en", beam_size=5)
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip()


def record_and_transcribe(use_silence_detection=True, duration_seconds=5):
    """
    Records a command and transcribes it.
    By default uses silence-detection (record_until_silence); pass
    use_silence_detection=False to fall back to the old fixed-duration mode.
    """
    if use_silence_detection:
        audio = record_until_silence()
    else:
        audio = record_audio(duration_seconds=duration_seconds)

    text = transcribe(audio)
    print(f"[stt] Transcribed: {text!r}")
    return text


if __name__ == "__main__":
    result = record_and_transcribe()
    print("Result:", result)