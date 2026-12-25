"""
slots.py — Slot extraction module for JARVIS-NLP.

Given raw command text, extracts the structured parameters ("slots") each
intent needs. Pure functions only: text in, structured dict out. No device
access, no side effects — those belong one layer up, in whatever agent
calls this module (e.g. injecting device location as a fallback origin).
"""

import re
import spacy

nlp = spacy.load("en_core_web_sm")

# ============================================================
# general_query — query text passthrough + search-vs-knowledge hint
# ============================================================

# Signals that a query needs current/live information (not just general
# knowledge an LLM would already know from training).
SEARCH_SIGNAL_KEYWORDS = {
    "latest", "current", "today", "right now", "this week", "recent",
    "news", "price of", "who is the current", "score", "weather",
    "happening", "update", "trending",
}


def classify_query_type(text):
    text_lower = text.lower()
    for signal in SEARCH_SIGNAL_KEYWORDS:
        if signal in text_lower:
            return "search"
    return "knowledge"


def extract_general_query_slots(text):
    return {
        "query_text": text.strip(),
        "query_type": classify_query_type(text),  # "search" or "knowledge"
    }


# ============================================================
# Shared constants
# ============================================================

# Fallback gazetteer — catches cities spaCy's small model mislabels or misses
# entirely. Focused on domain-relevant (Pakistani + common international) cities.
KNOWN_CITIES = {
    "lahore", "karachi", "islamabad", "peshawar", "rawalpindi", "multan",
    "faisalabad", "quetta", "murree", "hyderabad", "sialkot", "gwadar",
    "skardu", "gilgit", "abbottabad", "dubai", "london", "istanbul", "doha",
}


# ============================================================
# book_ticket — origin / destination / date / travel mode
# ============================================================

TRAVEL_MODE_KEYWORDS = {
    "bus": ["bus", "coach"],
    "train": ["train", "rail"],
    "flight": ["flight", "fly", "plane", "airline"],
}


def extract_travel_mode(text):
    text_lower = text.lower()
    for mode, keywords in TRAVEL_MODE_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return mode
    return None


def find_preceding_prep(doc, start_idx):
    """Walk backwards from start_idx until hitting 'from'/'to', or a
    punctuation/entity boundary that means no preposition governs this span."""
    for i in range(start_idx - 1, -1, -1):
        token = doc[i]
        if token.text.lower() in ("from", "to"):
            return token.text.lower()
        if token.pos_ == "PUNCT" or token.ent_type_:
            break
    return None


def assign_location(origin, destination, text, prep):
    """Assigns a detected location string to origin or destination based on
    the preceding preposition ('from' -> origin, 'to' -> destination), with
    reasonable fallbacks when no preposition is found."""
    if prep == "from":
        return text, destination
    elif prep == "to":
        return origin, text
    elif destination is None:
        return origin, text
    else:
        return text, destination


def extract_booking_slots(text):
    doc = nlp(text)

    origin = None
    destination = None
    date = None
    matched_token_indices = set()

    # Pass 1: spaCy entity recognition (GPE primary, ORG as fallback —
    # small model sometimes mislabels cities as ORG)
    for ent in doc.ents:
        if ent.label_ in ("GPE", "ORG"):
            prep = find_preceding_prep(doc, ent.start)
            origin, destination = assign_location(origin, destination, ent.text, prep)
            matched_token_indices.update(range(ent.start, ent.end))
        elif ent.label_ == "DATE":
            date = ent.text

    # Pass 2: gazetteer fallback for any known city spaCy missed entirely
    if origin is None or destination is None:
        for token in doc:
            if token.i in matched_token_indices:
                continue
            if token.text.lower() in KNOWN_CITIES:
                prep = find_preceding_prep(doc, token.i)
                origin, destination = assign_location(origin, destination, token.text, prep)
                matched_token_indices.add(token.i)

    mode = extract_travel_mode(text)

    return {
        "origin": origin,
        "destination": destination,
        "date": date,
        "mode": mode,
    }


# ============================================================
# send_email — recipient (person or role) / topic
# ============================================================

RECIPIENT_ROLES = {
    "professor", "manager", "boss", "client", "team", "hr", "recruiter",
    "landlord", "colleague", "interviewer", "customer", "supervisor",
    "teacher", "vendor", "everyone",
}

TOPIC_MARKERS = ["about ", "regarding ", "asking for ", "asking about ", "that "]


def extract_recipient(doc):
    # 1. Named PERSON entity first
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text, "person"

    # 2. Fallback: known role keyword, preserving "my"/"the"/"our" if present
    tokens = [t.text.lower() for t in doc]
    for i, tok in enumerate(tokens):
        if tok in RECIPIENT_ROLES:
            if i > 0 and tokens[i - 1] in ("my", "the", "our"):
                return f"{tokens[i - 1]} {tok}", "role"
            return tok, "role"

    return None, None


def extract_topic(text):
    text_lower = text.lower()
    for marker in TOPIC_MARKERS:
        if marker in text_lower:
            idx = text_lower.index(marker) + len(marker)
            return text[idx:].strip().rstrip(".?!")
    return None


def extract_email_slots(text):
    doc = nlp(text)
    recipient, recipient_type = extract_recipient(doc)
    topic = extract_topic(text)

    return {
        "recipient": recipient,
        "recipient_type": recipient_type,  # "person" or "role"
        "topic": topic,
    }


# ============================================================
# check_weather — location
# ============================================================

def extract_weather_slots(text):
    doc = nlp(text)

    location = None
    for ent in doc.ents:
        if ent.label_ in ("GPE", "ORG"):
            location = ent.text
            break

    # Gazetteer fallback, same as booking — catches cities spaCy misses entirely
    if location is None:
        for token in doc:
            if token.text.lower() in KNOWN_CITIES:
                location = token.text
                break

    return {"location": location}


# ============================================================
# control_pc — action / target (app or arbitrary custom name)
# ============================================================

PC_ACTIONS = {
    "open": ["open", "launch", "start", "fire up", "spin up"],
    "close": ["close", "quit", "exit"],
    "create": ["create", "make", "new"],
    "delete": ["delete", "remove", "empty"],
    "check": ["check", "show me", "how much", "what's using"],
    "shutdown": ["shut down", "shutdown", "power off"],
    "restart": ["restart", "reboot"],
    "run": ["run", "execute"],
    "connect": ["connect"],
}

KNOWN_APPS = {
    "chrome", "vs code", "vscode", "pycharm", "notepad", "spotify",
    "task manager", "cmd", "terminal", "photoshop", "docker",
}

# Arbitrary user-provided names ("called Projects", "named Office-WiFi") can't
# be enumerated in a fixed vocabulary — extracted via pattern instead.
NAME_PATTERNS = [
    r"called ([\w\- ]+?)(?:\s+on\b|\s+in\b|\s+from\b|$|[.?!])",
    r"named ([\w\- ]+?)(?:\s+on\b|\s+in\b|\s+from\b|$|[.?!])",
]


def extract_pc_action(text):
    text_lower = text.lower()
    for action, keywords in PC_ACTIONS.items():
        for kw in keywords:
            if kw in text_lower:
                return action
    return None


def extract_named_target(text):
    for pattern in NAME_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def extract_pc_target(text):
    text_lower = text.lower()

    # 1. Known app names first (fixed vocabulary)
    for app in KNOWN_APPS:
        if app in text_lower:
            return app, "app"

    # 2. Pattern-based arbitrary names ("called X" / "named X")
    named = extract_named_target(text)
    if named:
        return named, "custom_name"

    return None, None


def extract_pc_slots(text):
    action = extract_pc_action(text)
    target, target_type = extract_pc_target(text)

    return {
        "action": action,
        "target": target,
        "target_type": target_type,  # "app" or "custom_name"
    }


# ============================================================
# Manual test suite
# ============================================================

if __name__ == "__main__":
    print("=== BOOKING SLOTS ===")
    booking_tests = [
        "Book me a bus ticket to Lahore for tomorrow",
        "Find me a train from Islamabad to Karachi this weekend",
        "Get me the cheapest flight from Lahore to Dubai next Friday",
        "I need a flight from Islamabad to London for next month",
        "Book me the next available flight to Karachi",
    ]
    for phrase in booking_tests:
        print(f"'{phrase}'\n  -> {extract_booking_slots(phrase)}\n")

    print("=== EMAIL SLOTS ===")
    email_tests = [
        "Draft an email to my professor about the deadline",
        "Ask John if he can send me the project files",
        "Tell my manager that I'll be working from home tomorrow",
        "Send Sarah a message about tomorrow's meeting",
        "Write to HR asking about my application status",
    ]
    for phrase in email_tests:
        print(f"'{phrase}'\n  -> {extract_email_slots(phrase)}\n")

    print("=== WEATHER SLOTS ===")
    weather_tests = [
        "What's the weather in Peshawar",
        "yo whats the weather in Karachi rn",
        "Is it going to rain in Lahore this evening?",
        "Should I carry a jacket if I'm heading to Skardu?",
        "What's the weather like today?",  # no location -> should be None
    ]
    for phrase in weather_tests:
        print(f"'{phrase}'\n  -> {extract_weather_slots(phrase)}\n")

    print("=== PC CONTROL SLOTS ===")
    pc_tests = [
        "Open Chrome and search for the latest Python documentation",
        "Create a new folder on my desktop called Projects",
        "Connect to the Wi-Fi network named Office-WiFi",
        "shut down my pc",
        "Open the terminal and check how much storage space I have left",
    ]
    for phrase in pc_tests:
        print(f"'{phrase}'\n  -> {extract_pc_slots(phrase)}\n")
    print("=== GENERAL QUERY SLOTS ===")
    gq_tests = [
        "What's the capital of France",
        "Who wrote Romeo and Juliet",
        "What are the latest developments in AI",
        "What's the current price of Bitcoin",
        "How does photosynthesis work",
        "What's happening in tech news today",
    ]
    for phrase in gq_tests:
        print(f"'{phrase}'\n  -> {extract_general_query_slots(phrase)}\n")