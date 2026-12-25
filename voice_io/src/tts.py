"""
tts.py
------
Converts text responses to spoken audio locally using Piper.

NOTE: this uses the current "piper-tts" package from the OHF-Voice/piper1-gpl
project (the actively maintained fork -- the original rhasspy/piper package
is archived and its old piper-phonemize dependency had no Windows wheels).
This current version bundles espeak-ng directly into the wheel, so
`pip install piper-tts` works cleanly on Windows now -- no separate
executable needed.

LICENSE NOTE: piper1-gpl is GPL-3.0 licensed (the old MIT-licensed version
is archived/frozen). If this ever becomes a distributed/commercial product,
research GPL-3.0's copyleft implications before shipping -- it can require
open-sourcing code that links against it. Not a concern for FYP/dev use.

Setup required before this will run:
1. pip install piper-tts (already in requirements.txt)
2. Download a voice model:
       python -m piper.download_voices en_US-lessac-medium
   Run this from inside jarvis-voiceIO/models/ so the files land there, or
   move the downloaded .onnx + .onnx.json files into models/ afterward.

Usage:
    from tts import speak
    speak("At your service.")
"""

import os
import platform
import subprocess
import wave

from piper import PiperVoice

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
VOICE_MODEL_PATH = os.path.join(BASE_DIR, "models", "en_US-lessac-medium.onnx")
OUTPUT_WAV_PATH = os.path.join(BASE_DIR, "models", "_tts_output.wav")

_voice = None


def _get_voice():
    global _voice
    if _voice is None:
        if not os.path.exists(VOICE_MODEL_PATH):
            raise RuntimeError(
                f"Voice model not found at {VOICE_MODEL_PATH}. Download one with:\n"
                "    python -m piper.download_voices en_US-lessac-medium\n"
                "then move the .onnx + .onnx.json files into models/."
            )
        print("[tts] Loading Piper voice model (first load only)...")
        _voice = PiperVoice.load(VOICE_MODEL_PATH)
    return _voice


def synthesize_to_file(text, output_path=OUTPUT_WAV_PATH):
    voice = _get_voice()
    with wave.open(output_path, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return output_path


def play_wav(path):
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
    elif system == "Darwin":
        subprocess.run(["afplay", path], check=False)
    else:
        subprocess.run(["aplay", path], check=False)


def speak(text):
    print(f"[tts] Speaking: {text!r}")
    wav_path = synthesize_to_file(text)
    play_wav(wav_path)


if __name__ == "__main__":
    speak("At your service, sir.")