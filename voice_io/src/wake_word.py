"""
wake_word.py
------------
Listens continuously on the microphone for the custom "JARVIS" wake word
using openWakeWord -- a free, open-source (MIT-licensed) wake-word engine
that runs fully on-device. No account, API key, or email signup required.

This is intentionally lightweight -- it does NOT transcribe anything. It
only fires a callback the instant it detects the wake word, so the heavier
STT (Whisper) only spins up when needed.

Setup required before this will run:
1. Train a custom "JARVIS" wake-word model at https://openwakeword.com/train
   (free, no signup needed for basic use -- generates a synthetic training
   set and downloads a ready-to-use .onnx model in a few minutes).
2. Download the resulting model and place it at models/jarvis.onnx.
   (openWakeWord also auto-downloads its shared melspectrogram/embedding
   models on first run -- that part is automatic, nothing to set up.)

Usage:
    from wake_word import WakeWordListener

    def on_wake():
        print("Wake word detected!")

    listener = WakeWordListener(on_wake=on_wake)
    listener.start()  # blocks, runs until Ctrl+C
"""

import os

import numpy as np
import pyaudio
from openwakeword.model import Model

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "jarvis.onnx")
DETECTION_THRESHOLD = 0.5  # 0.0-1.0. Raise if you get false triggers, lower if it misses you.

CHUNK_SIZE = 1280  # openWakeWord expects 80ms chunks at 16kHz (1280 samples)
SAMPLE_RATE = 16000


class WakeWordListener:
    def __init__(self, on_wake, model_path=MODEL_PATH, threshold=DETECTION_THRESHOLD):
        if not os.path.exists(model_path):
            raise RuntimeError(
                f"Wake word model not found at {model_path}. Train one for 'JARVIS' "
                "at https://openwakeword.com/train and place the downloaded .onnx "
                "file at models/jarvis.onnx."
            )

        self.on_wake = on_wake
        self.threshold = threshold
        # inference_framework="onnx" avoids needing a full tflite/tensorflow install
        self.model = Model(wakeword_models=[model_path], inference_framework="onnx")
        self.model_name = list(self.model.models.keys())[0]

        self.pa = None
        self.audio_stream = None

    def start(self):
        self.pa = pyaudio.PyAudio()
        self.audio_stream = self.pa.open(
            rate=SAMPLE_RATE,
            channels=1,
            format=pyaudio.paInt16,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
        )

        print("[wake_word] Listening for 'JARVIS'... (Ctrl+C to stop)")
        try:
            while True:
                pcm_bytes = self.audio_stream.read(CHUNK_SIZE, exception_on_overflow=False)
                pcm = np.frombuffer(pcm_bytes, dtype=np.int16)

                prediction = self.model.predict(pcm)
                score = prediction[self.model_name]

                if score > self.threshold:
                    print(f"[wake_word] Detected 'JARVIS' (score={score:.2f})")
                    self.on_wake()
        except KeyboardInterrupt:
            print("\n[wake_word] Stopping.")
        finally:
            self.stop()

    def stop(self):
        if self.audio_stream is not None:
            self.audio_stream.close()
        if self.pa is not None:
            self.pa.terminate()


if __name__ == "__main__":
    def _on_wake():
        print(">>> callback fired, would start recording a command now")

    listener = WakeWordListener(on_wake=_on_wake)
    listener.start()