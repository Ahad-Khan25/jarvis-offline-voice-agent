import spacy

nlp = spacy.load("en_core_web_sm")

test_phrases = [
    "Book me a bus ticket to Lahore for tomorrow",
    "What's the weather in Peshawar",
    "Draft an email to my professor about the deadline",
]

for phrase in test_phrases:
    doc = nlp(phrase)
    print(f"\n'{phrase}'")
    for ent in doc.ents:
        print(f"  {ent.text} -> {ent.label_}")