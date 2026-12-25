# JARVIS — Offline-First Voice & DistilBERT Multi-Agent Router

> Local, zero-API-cost voice assistant architecture pairing a custom `openWakeWord` detector, `faster-whisper` speech-to-text, a fine-tuned `DistilBERT` + `spaCy` command-routing pipeline, multi-turn clarification loops, and local `Piper` neural text-to-speech.

---

## Problem & Engineering Motivation

Routing spoken desktop commands directly through an unconstrained LLM introduces high latency, recurring API costs, privacy exposure, and brittle tool selection on compound instructions (*"Open Chrome and set a timer for 10 minutes"*).

**JARVIS** decouples perception and routing into two deterministic, testable local modules:
1. **`voice_io/`** — Always-on lightweight wake-word detection (`openWakeWord`), WebRTC/silence-gated audio capture, `faster-whisper` transcription, and local `Piper` neural TTS synthesis.
2. **`nlp_router/`** — Compound-command splitting, a purpose-trained `DistilBERT` 5-intent classifier, deterministic `spaCy` + rule-based slot extraction, a stateful dialogue clarification manager, and a `FastAPI` service boundary for downstream specialist agents.

---

## System Architecture

```mermaid
flowchart LR
    Mic(["Microphone Stream"]) --> Wake["openWakeWord Detector<br/>(0.88–0.92 live conf)"]
    Wake -->|"Wake Triggered"| STT["faster-whisper STT<br/>+ Silence Gate"]
    STT --> Split["Compound Command<br/>Splitter"]
    Split --> Intent["DistilBERT 5-Intent<br/>Classifier"]
    Intent --> Slots["spaCy + Rule<br/>Slot Extractor"]
    Slots --> DM{"Dialogue Manager<br/>Missing Required Slots?"}
    DM -->|"Yes"| Clarify["Clarification Prompt"] --> TTS["Piper Neural TTS"]
    DM -->|"No (Complete)"| API["FastAPI Action Payload<br/>for Specialist Agents"] --> TTS
```

---

## AI, NLP & Voice Pipeline Details

- **Wake-Word Model (`voice_io/src/wake_word.py`):** Custom `"JARVIS"` wake-word model trained via `openWakeWord`, achieving **0.88–0.92 detection confidence** in live acoustic testing while running continuously on CPU.
- **Speech-to-Text (`voice_io/src/stt.py`):** `faster-whisper` CTranslate2 inference with silence-duration end-of-utterance gating.
- **Compound Command Decomposition (`nlp_router/command_splitter.py`):** Splits multi-clause utterances across conjunction boundaries while preserving single-intent phrases.
- **Intent Classification (`nlp_router/train.py`, `predict.py`):** Fine-tuned `distilbert-base-uncased` across 5 core operational intents, achieving **100% accuracy (`15/15`)** on a fresh held-out evaluation set (`nlp_router/evaluation_report/`).
- **Slot Extraction & Guardrails (`nlp_router/slots.py`, `dialogue_manager.py`):** Deterministic slot extraction (`spaCy` entities + domain patterns) backed by multi-turn slot-filling clarification loops so incomplete commands never trigger malformed downstream actions.

### Held-Out Evaluation Report (`nlp_router/evaluation_report/`)

![DistilBERT Intent Confusion Matrix](./nlp_router/evaluation_report/confusion_matrix.png)

```text
Fresh (unseen, hand-written) test set  Classification Report

               precision    recall  f1-score   support

  book_ticket       1.00      1.00      1.00         3
check_weather       1.00      1.00      1.00         3
   control_pc       1.00      1.00      1.00         3
general_query       1.00      1.00      1.00         3
   send_email       1.00      1.00      1.00         3

     accuracy                           1.00        15
    macro avg       1.00      1.00      1.00        15
 weighted avg       1.00      1.00      1.00        15
```

---

## Repository Structure

```text
jarvis-offline-voice-agent/
├── nlp_router/                 # DistilBERT intent router, slot extractor & FastAPI service
│   ├── api.py                  # FastAPI /parse & multi-turn session endpoints
│   ├── command_splitter.py     # Multi-intent utterance splitter
│   ├── dialogue_manager.py     # Stateful clarification & slot-completion engine
│   ├── slots.py                # spaCy + deterministic slot extractors
│   ├── train.py / evaluate.py  # Fine-tuning & held-out evaluation scripts
│   └── evaluation_report/      # Confusion matrix, confidence histogram & report
├── voice_io/                   # Offline wake-word, faster-whisper STT & Piper TTS
│   └── src/
│       ├── orchestrator.py     # End-to-end voice loop connecting STT -> NLP API -> TTS
│       ├── wake_word.py        # openWakeWord real-time stream detector
│       ├── stt.py              # faster-whisper transcription with silence detection
│       └── tts.py              # Local Piper neural speech synthesis
├── tests/                      # Offline unit & smoke tests (no GPU/weights required)
├── .env.example
└── LICENSE
```

---

## Quickstart

```bash
git clone https://github.com/Ahad-Khan25/jarvis-offline-voice-agent.git
cd jarvis-offline-voice-agent
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r nlp_router/requirements.txt
cp .env.example .env

# 1. Train (or load) the DistilBERT intent checkpoint & start the FastAPI router:
python nlp_router/train.py
uvicorn nlp_router.api:app --reload --port 8000

# 2. In a second terminal, install voice dependencies and launch the offline voice loop:
pip install -r voice_io/requirements.txt
python voice_io/src/orchestrator.py
```

### Run Smoke Tests

```bash
pytest -q
```

---

## Limitations & Roadmap

- **Model Checkpoints Excluded From Git:** Fine-tuned DistilBERT weights (`~255 MB`) and Piper `.onnx` voices are excluded via `.gitignore`; `python nlp_router/train.py` reproduces the intent checkpoint locally in minutes.
- **Next Milestones:** Persistent SQLite episodic memory, OS-level action permission scopes, and streaming TTS sentence chunking.

## License

Released under the [MIT License](./LICENSE).
