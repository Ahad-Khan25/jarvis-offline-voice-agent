**Commit 1: BaselineVersion**

# JARVIS Voice I/O — Project README

A local, offline-first voice input/output layer for a JARVIS-style personal
AI assistant. This module sits on top of an existing NLP command-routing
agent and adds: wake-word detection, speech-to-text, text-to-speech, and the
orchestration logic tying them together.

**Working name note:** "JARVIS" is used as the dev-time codename throughout
this project. It will be renamed before any public/commercial release, since
JARVIS is a Marvel trademark.

---

## 1. What This Project Does

You say **"JARVIS"** (anywhere in a sentence — "JARVIS do this," "hey
JARVIS," "JARVIS, what's the weather," etc.). The system:

1. Detects the wake word locally, using a custom-trained model
2. Records the command that follows
3. Transcribes it to text
4. Sends the text to an existing NLP pipeline (in `nlp_router/`) for intent classification and routing
5. Speaks a response back

Everything runs **fully offline and locally** — no cloud APIs, no
recurring costs, no internet dependency at runtime (only needed once,
during setup, to download models).

---

## 2. Architecture

```
Mic (always listening, lightweight)
  │
  ▼
Wake-word engine (openWakeWord + custom "jarvis.onnx" model)
  │  fires only when "JARVIS" is detected
  ▼
Speech-to-Text (faster-whisper, "base" model)
  │  transcribes the command that follows
  ▼
NLP Agent API (built in an earlier project phase — FastAPI /process endpoint)
  │  classifies intent, extracts slots, may ask for clarification
  ▼
Response formatting (orchestrator.py)
  │  turns the API's JSON result into natural spoken text
  ▼
Text-to-Speech (Piper)
  │  speaks the reply aloud
  ▼
back to listening
```

The wake-word engine is the only component that runs **continuously**.
Everything downstream of it (recording, transcription, API call, speech
synthesis) only activates after "JARVIS" is heard — keeping CPU usage low
the rest of the time.

---

## 3. Project Structure

```
jarvis-voiceIO/
├── models/
│   ├── jarvis.onnx              # custom-trained wake-word model
│   ├── jarvis.onnx.data         # companion weights file (required alongside jarvis.onnx)
│   ├── en_US-lessac-medium.onnx # Piper TTS voice model
│   └── en_US-lessac-medium.onnx.json
├── src/
│   ├── wake_word.py             # wake-word detection (openWakeWord)
│   ├── stt.py                   # speech-to-text (faster-whisper)
│   ├── tts.py                   # text-to-speech (Piper)
│   └── orchestrator.py          # ties everything together, calls the NLP API
├── requirements.txt
└── README.md                    # this file
```

A separate document, `jarvis-wakeword-notebook-explained.md`, covers the
Kaggle notebook used to train `jarvis.onnx` in full cell-by-cell detail —
see that file for the training pipeline specifically.

---

## 4. File-by-File Explanation

### `src/wake_word.py`
Runs a continuous microphone listener using **openWakeWord**, an
open-source, MIT-licensed wake-word detection library. Loads the custom
`jarvis.onnx` model and fires a callback the instant "JARVIS" is detected —
without ever transcribing anything itself. This keeps the always-on
component of the pipeline lightweight; heavier processing (Whisper) only
spins up on actual detection.

Key settings:
- `DETECTION_THRESHOLD` (default 0.5) — confidence cutoff for triggering.
  Raise it if you get false triggers, lower it if it's missing you.
- Requires `models/jarvis.onnx` (trained separately — see Section 6).

### `src/stt.py`
Records a fixed 5-second window of audio after the wake word fires, then
transcribes it locally using **faster-whisper** (the `"base"` model by
default — a CTranslate2-based, CPU-efficient reimplementation of OpenAI's
Whisper). Runs fully offline once the model is cached locally after first
use.

**Known limitation:** the fixed 5-second recording window can cut off
longer commands or pad short ones with dead air. A planned improvement is
switching to silence-detection-based recording (e.g., via `webrtcvad`) so
recording length adapts to the actual command.

### `src/tts.py`
Converts text responses to spoken audio using **Piper** (specifically the
current `piper-tts` package from the actively maintained
**OHF-Voice/piper1-gpl** fork — see Section 7 for why this specific version
matters). Uses `PiperVoice.load()` + `synthesize_wav()` to generate audio,
then plays it back (`winsound` on Windows, `afplay` on macOS, `aplay` on
Linux).

### `src/orchestrator.py`
The main run loop. Wires together `wake_word.py` → `stt.py` → the NLP
agent's `/process` API endpoint → `tts.py`. Contains `format_reply()`,
which converts the NLP API's JSON response into natural spoken text —
tuned to match the API's actual response shape (see Section 8 for the
debugging history behind this).

---

## 5. Technology Stack

### Core voice pipeline (this project)
| Component | Technology | Why |
|---|---|---|
| Wake word | [openWakeWord](https://github.com/dscripka/openwakeword) | Free, open-source (MIT), fully local, no account/API key required |
| Speech-to-text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Fast, CPU-efficient Whisper reimplementation, runs offline |
| Text-to-speech | [Piper](https://github.com/OHF-Voice/piper1-gpl) | Fast, lightweight, good quality, offline, Windows-compatible |
| Wake-word training | [openWakeWord training pipeline](https://github.com/dscripka/openwakeword) + [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) | Synthesizes training audio via TTS, trains a lightweight classifier on shared pretrained audio-embedding features |

### Supporting/upstream technologies (used during training, not at runtime)
| Technology | Role |
|---|---|
| PyTorch | Underlying ML framework for training + Piper's TTS model |
| ONNX / onnxruntime | Format the final wake-word and TTS models run in at inference time |
| Kaggle Notebooks | Free GPU (T4) environment used to train the wake-word model |
| Hugging Face Hub / `datasets` / `huggingface_hub` | Source of training audio datasets (room impulse responses, precomputed negative-example features) |

### External NLP dependency (built in an earlier project phase, not part of this repo)
| Component | Role |
|---|---|
| NLP Agent API (FastAPI, `/process` endpoint) | Intent classification, slot extraction, compound-command splitting — built via n8n-based agentic workflow experimentation in an earlier phase |

---

## 6. Setup Instructions

### 6.1 Python environment
**Must be Python 3.11** (not 3.13) — several dependencies
(`numpy==1.26.4`, `faster-whisper`'s stack) lack prebuilt wheels for 3.13 on
Windows, causing build failures.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python --version   # confirm it prints Python 3.11.x
pip install -r requirements.txt
```

### 6.2 Wake-word model
Either use the pretrained `jarvis.onnx` (if you have it), or train your own
— see `jarvis-wakeword-notebook-explained.md` for the full Kaggle training
walkthrough. Once you have both `jarvis.onnx` and its companion
`jarvis.onnx.data`, place them in `models/`.

Also ensure openWakeWord's own shared backbone models are present — if
missing, fetch them with:
```powershell
python -c "from openwakeword.utils import download_models; download_models()"
```

### 6.3 Piper voice model
```powershell
cd models
python -m piper.download_voices en_US-lessac-medium
cd ..
```

### 6.4 Start the NLP Agent API
This voice module expects the NLP agent's API running separately:
```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

### 6.5 Run it
```powershell
cd src
python orchestrator.py
```
Say "JARVIS" followed by a command.

---

## 7. Notable Technical Decisions & Why

**Why openWakeWord instead of Porcupine (Picovoice)?**
Picovoice's console requires a "company email" for signup — personal and
student emails were both rejected. openWakeWord requires no account at all,
is open-source, and avoids Porcupine's commercial-use licensing
restrictions on custom wake words, which matters given the eventual plan to
turn this into a SaaS product.

**Why the current `piper-tts` package instead of the original?**
The original `rhasspy/piper` project (and its `piper-phonemize` dependency)
is now archived. `piper-phonemize` never published wheels for Python 3.12
on any OS, and has no Windows wheels at all under Python 3.11 either — it's
effectively unusable going forward. The actively maintained fork,
**OHF-Voice/piper1-gpl**, bundles `espeak-ng` directly into the wheel and
publishes proper Windows builds, so plain `pip install piper-tts` works.

**License note:** this current Piper is **GPL-3.0** licensed (the old
version was MIT). GPL-3.0 has copyleft implications worth researching
before this project is ever distributed commercially — noted here as a
flag for that future decision, not yet resolved.

**Why trigger-after-detection instead of strip-from-transcript?**
Since "JARVIS" can appear anywhere in a spoken phrase, there were two ways
to handle it: (a) transcribe everything including the wake word, then strip
it out of the text, or (b) have the wake-word engine trigger a *fresh*
recording that starts only after the word is detected, so Whisper never
even sees it. Option (b) was chosen — it's more efficient (Whisper only
runs on the actual command, not extra audio) and more robust (no risk of
mis-transcription or imperfect string-stripping corrupting the command
text before it reaches the NLP pipeline).

---

## 8. Development History & Key Fixes

This project went through substantial environment-compatibility
troubleshooting worth documenting for future reference:

- **Windows + Python 3.13 build failures** — several packages
  (`numpy`, `pyaudio`, `faster-whisper`'s dependency chain) lack prebuilt
  wheels for 3.13 on Windows. Resolved by standardizing on Python 3.11.
- **`piper-phonemize` unavailable** — root cause of multiple install
  failures across both the runtime TTS setup and the wake-word training
  pipeline; resolved differently in each context (switched to the modern
  `piper-tts` package for runtime TTS; used the community fork
  `piper-phonemize-cross` for training, which ships Python 3.12 wheels).
- **Picovoice Console email rejection** — pivoted the whole wake-word
  approach from Porcupine to openWakeWord.
- **Wake-word model training** — moved from a paid hosted training
  service, to a broken/outdated Colab notebook, to a from-scratch rebuilt
  Kaggle notebook after hitting a long chain of library-version conflicts
  (`torchaudio` API removal, `datasets`/`torchcodec` CUDA-version mismatch,
  a restructured upstream `piper-sample-generator` repo, PyTorch's
  `weights_only` security default change, a missing `onnxscript`
  dependency for ONNX export). See
  `jarvis-wakeword-notebook-explained.md` for the full technical
  breakdown of each fix.
- **`orchestrator.py`'s response formatting** — initially guessed at the
  NLP API's response shape incorrectly (assumed a flat `status` field);
  corrected once the actual shape (`{"input":..., "results": [{status,
  intent, slots, ...}]}`) was confirmed via direct API testing.

**Final result:** a fully working, locally-tested voice pipeline —
wake-word detection at 88-92% confidence, end-to-end voice commands
correctly routed to distinct intents (`check_weather`, `control_pc`,
`book_ticket`, `general_query`), with spoken replies.

---

## 9. Known Limitations / Next Steps

- **STT accuracy**: the `"base"` Whisper model is noisy on some phrases.
  Upgrading to `"small"` (still CPU-friendly) is a likely next improvement.
- **Fixed-duration recording**: 5-second window doesn't adapt to actual
  command length. Silence-detection-based recording (`webrtcvad`) is a
  planned upgrade.
- **No clarification loop**: when the NLP pipeline returns
  `clarify_intent` or `clarify_slot`, JARVIS speaks the clarifying question
  but doesn't yet listen for a follow-up answer — this loop isn't closed.
- **GPL-3.0 licensing** of the current Piper TTS needs research before any
  commercial/distributed release.
- **`aplay`/`afplay`/`winsound` playback** is platform-specific; works but
  could be made more uniform with a cross-platform audio library if this
  project targets multiple OSes later.