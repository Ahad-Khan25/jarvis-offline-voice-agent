"""
dialogue_manager.py — Phase 3: combines intent classification + slot
extraction into a routing decision, with confidence-based and
missing-slot-based fallback to clarification questions.
"""

INTENT_CONFIDENCE_THRESHOLD = 0.75  # calibrated from earlier predict.py testing

REQUIRED_SLOTS = {
    "book_ticket": ["destination"],  # origin can fall back to device location
    "send_email": ["recipient"],     # topic is nice-to-have, not blocking
    "check_weather": ["location"],
    "control_pc": ["action"],        # target can be optional for some actions (e.g. shutdown)
    "general_query": [],             # no required slots
}

CLARIFICATION_QUESTIONS = {
    "book_ticket": {
        "destination": "Where would you like to go?",
    },
    "send_email": {
        "recipient": "Who should I send this email to?",
    },
    "check_weather": {
        "location": "Which city do you want the weather for?",
    },
    "control_pc": {
        "action": "What would you like me to do on your PC?",
    },
}

LOW_CONFIDENCE_MESSAGE = "I'm not fully sure what you'd like me to do — could you rephrase that?"


def resolve_command(intent, confidence, slots):
    """
    Returns one of:
      {"status": "clarify_intent", "message": ...}
      {"status": "clarify_slot", "intent": ..., "missing_slot": ..., "message": ...}
      {"status": "ready", "intent": ..., "slots": ...}
    """
    if confidence < INTENT_CONFIDENCE_THRESHOLD:
        return {"status": "clarify_intent", "message": LOW_CONFIDENCE_MESSAGE}

    required = REQUIRED_SLOTS.get(intent, [])
    for slot_name in required:
        if not slots.get(slot_name):
            question = CLARIFICATION_QUESTIONS.get(intent, {}).get(
                slot_name, f"Could you provide the {slot_name}?"
            )
            return {
                "status": "clarify_slot",
                "intent": intent,
                "missing_slot": slot_name,
                "message": question,
            }

    return {"status": "ready", "intent": intent, "slots": slots}