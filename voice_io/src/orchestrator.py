"""
orchestrator.py
----------------
The main run loop. Ties together:
    wake_word.py  -> detects "JARVIS"
    stt.py        -> transcribes the command that follows (silence-detection based)
    api.py        -> your existing NLP pipeline (FastAPI /process endpoint)
    tts.py        -> speaks the response back

Handles the clarification loop: if the NLP pipeline reports it needs more
information (clarify_intent / clarify_slot), JARVIS speaks the clarifying
question and listens for a follow-up answer, re-submitting it to the API.
Capped at MAX_CLARIFICATION_ROUNDS to avoid ever looping forever if the
person's answers keep needing more clarification.

Note: each follow-up round sends only the new answer as fresh input to the
API, not the original phrase + answer combined -- the NLP pipeline this
talks to does not currently carry conversational context between calls.
If/when the pipeline supports multi-turn context, this is the place to
pass it through.

This assumes your NLP agent's api.py (from the earlier phase) is already
running locally, e.g.:
    uvicorn api:app --host 0.0.0.0 --port 8000

Run this file to start the full voice loop:
    python orchestrator.py
"""

import requests

from wake_word import WakeWordListener
from stt import record_and_transcribe
from tts import speak

NLP_API_URL = "http://localhost:8000/process"
MAX_CLARIFICATION_ROUNDS = 2


def handle_command():
    """Called every time the wake word is detected."""
    text = record_and_transcribe()

    if not text:
        speak("I didn't catch that, sir.")
        return

    process_and_respond(text)


def process_and_respond(text, round_num=0):
    try:
        response = requests.post(NLP_API_URL, json={"text": text}, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as e:
        print(f"[orchestrator] API call failed: {e}")
        speak("I'm having trouble reaching my systems, sir.")
        return

    reply_text, needs_clarification = format_reply(result)
    speak(reply_text)

    if needs_clarification and round_num < MAX_CLARIFICATION_ROUNDS:
        follow_up = record_and_transcribe()
        if follow_up:
            process_and_respond(follow_up, round_num=round_num + 1)
        else:
            speak("Let's come back to that later, sir.")


def format_reply(result):
    """
    Turns your pipeline's structured output into something speakable.

    Actual API shape:
        {"input": ..., "results": [ {status, intent, slots, ...}, ... ]}
    A single utterance can produce multiple results (compound commands),
    so each one is spoken in turn.

    Returns (reply_text, needs_clarification).
    """
    results = result.get("results", [])
    if not results:
        return "I didn't catch that, sir.", False

    replies = []
    needs_clarification = False

    for r in results:
        status = r.get("status")
        if status == "clarify_intent":
            replies.append("I'm not sure what you meant.")
            needs_clarification = True
        elif status == "clarify_slot":
            missing = r.get("missing_slot", "some information")
            replies.append(f"I need more information: {missing}?")
            needs_clarification = True
        elif status == "ready":
            intent = r.get("intent", "your request").replace("_", " ")
            replies.append(f"Got it, working on {intent}, sir.")
        else:
            replies.append("Done.")

    return " ".join(replies), needs_clarification


def main():
    listener = WakeWordListener(on_wake=handle_command)
    listener.start()


if __name__ == "__main__":
    main()