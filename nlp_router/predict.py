import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = "model/final"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
label_encoder = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")

model.eval()

def predict_intent(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=32)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)
    pred_idx = torch.argmax(probs, dim=-1).item()
    confidence = probs[0][pred_idx].item()
    intent = label_encoder.inverse_transform([pred_idx])[0]
    return intent, confidence


if __name__ == "__main__":
    # Test with phrasings NOT in your training data
    test_phrases = [
        # book_ticket - unseen phrasing/cities
        "I gotta get to Gwadar by Thursday, sort out a ticket",
        "Any seats left on tonight's coach to Sialkot?",
        "Need to fly out to Doha sometime next week",

        # check_weather - unseen phrasing
        "Should I carry a jacket if I'm heading to Skardu?",
        "Hows it looking outside in Sialkot rn",
        "Gonna be sunny in Gilgit this weekend?",

        # send_email - unseen phrasing
        "Drop a line to accounts asking about my reimbursement",
        "Let my landlord know the rent will be a few days late",
        "Can u fire off a message to the vendor about the invoice",

        # control_pc - unseen phrasing
        "Kill all the background processes eating my memory",
        "Fire up Photoshop and open my last project",
        "Check if my graphics drivers are up to date",

        # general_query - unseen phrasing
        "What's causing inflation to rise so much lately",
        "How tall is Mount Everest",
        "Explain what a hash function does",

        # Deliberately ambiguous / edge cases (no clean ground truth expected)
        "Peshawar",  # bare city name, no verb at all
        "email",     # single word, minimal context
        "book something for me",  # vague, no destination/mode
    ]

    for phrase in test_phrases:
        intent, conf = predict_intent(phrase)
        print(f"'{phrase}' -> {intent} (confidence: {conf:.2f})")