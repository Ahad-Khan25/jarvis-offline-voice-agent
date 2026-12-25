"""
pipeline.py — End-to-end test harness for the JARVIS-NLP agent.

raw text -> split compound commands -> classify intent -> extract slots
-> resolve (route / clarify intent / clarify missing slot)
"""

from command_splitter import split_compound_command
from predict import predict_intent
from slots import (
    extract_booking_slots,
    extract_email_slots,
    extract_weather_slots,
    extract_pc_slots,
    extract_general_query_slots,
)
from dialogue_manager import resolve_command

# Maps each intent to its corresponding slot-extraction function
SLOT_EXTRACTORS = {
    "book_ticket": extract_booking_slots,
    "send_email": extract_email_slots,
    "check_weather": extract_weather_slots,
    "control_pc": extract_pc_slots,
    "general_query": extract_general_query_slots,
}


def process_command(raw_text):
    sub_commands = split_compound_command(raw_text)
    results = []

    for sub_text in sub_commands:
        intent, confidence = predict_intent(sub_text)
        extractor = SLOT_EXTRACTORS.get(intent, lambda text: {})
        slots = extractor(sub_text)

        decision = resolve_command(intent, confidence, slots)
        decision["input_text"] = sub_text
        decision["confidence"] = round(confidence, 2)
        results.append(decision)

    return results


if __name__ == "__main__":
    test_commands = [
        "Book me a bus ticket to Lahore for tomorrow",
        "What's the weather like today?",  # missing location -> should clarify_slot
        "book something for me",           # low confidence -> should clarify_intent
        "Open the terminal and check how much storage space I have left",  # compound
        "Draft an email to my professor about the deadline",
        "shut down my pc",
    ]

    for cmd in test_commands:
        print(f"\nINPUT: '{cmd}'")
        results = process_command(cmd)
        for r in results:
            print(f"  -> {r}")