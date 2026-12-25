"""
command_splitter.py — Detects compound commands (multiple actions joined by
"and") and splits them into separate sub-commands, each to be run through
intent classification + slot extraction independently.

Only splits on "and" when what follows is a NEW ACTION (a verb) — not when
"and" is just joining two nouns for the same action (e.g. "to Lahore and
Karachi", "to John and Sarah"), which should stay as one command.
"""

import spacy

nlp = spacy.load("en_core_web_sm")


def split_compound_command(text):
    doc = nlp(text)

    split_indices = []
    for token in doc:
        if token.text.lower() == "and" and token.i + 1 < len(doc):
            next_token = doc[token.i + 1]
            if next_token.pos_ in ("VERB", "AUX"):
                split_indices.append(token.i)

    if not split_indices:
        return [text.strip()]

    segments = []
    start = 0
    for idx in split_indices:
        segment = doc[start:idx].text.strip()
        if segment:
            segments.append(segment)
        start = idx + 1

    final_segment = doc[start:].text.strip()
    if final_segment:
        segments.append(final_segment)

    return segments


if __name__ == "__main__":
    test_phrases = [
        "Open the terminal and check how much storage space I have left",
        "Open Chrome and search for the latest Python documentation",
        "Book me a bus ticket to Lahore and Islamabad",  # should NOT split
        "Draft an email to my professor and my manager about the deadline",  # should NOT split
        "shut down my pc and restart it",
        "Ask John if he can send me the files and tell my manager I'll be late",
    ]

    for phrase in test_phrases:
        result = split_compound_command(phrase)
        print(f"'{phrase}'\n  -> {result}\n")