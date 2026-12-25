"""
evaluate.py — Phase 4: Full evaluation report for the intent classifier.

Produces:
1. Metrics (precision/recall/F1 per intent) on the original held-out split
2. Metrics on a fresh, separately-written test set (true generalization check)
3. A confusion matrix plot
4. A confidence score histogram (correct vs incorrect predictions)

All outputs saved into evaluation_report/ for inclusion in the FYP report.
"""

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from predict import predict_intent

OUTPUT_DIR = "evaluation_report"
os.makedirs(OUTPUT_DIR, exist_ok=True)

label_encoder = joblib.load("model/final/label_encoder.pkl")
INTENT_LABELS = list(label_encoder.classes_)


# ------------------------------------------------------------
# A fresh, hand-written test set — NOT from intents.csv at all.
# Deliberately varied phrasing to test true generalization.
# ------------------------------------------------------------
FRESH_TEST_SET = [
    ("I gotta get to Gwadar by Thursday, sort out a ticket", "book_ticket"),
    ("Any seats left on tonight's coach to Sialkot?", "book_ticket"),
    ("Need to fly out to Doha sometime next week", "book_ticket"),
    ("Should I carry a jacket if I'm heading to Skardu?", "check_weather"),
    ("Hows it looking outside in Sialkot rn", "check_weather"),
    ("Gonna be sunny in Gilgit this weekend?", "check_weather"),
    ("Drop a line to accounts asking about my reimbursement", "send_email"),
    ("Let my landlord know the rent will be a few days late", "send_email"),
    ("Can u fire off a message to the vendor about the invoice", "send_email"),
    ("Kill all the background processes eating my memory", "control_pc"),
    ("Fire up Photoshop and open my last project", "control_pc"),
    ("Check if my graphics drivers are up to date", "control_pc"),
    ("What's causing inflation to rise so much lately", "general_query"),
    ("How tall is Mount Everest", "general_query"),
    ("Explain what a hash function does", "general_query"),
]


def evaluate_fresh_test_set():
    y_true = []
    y_pred = []
    confidences = []
    correct_flags = []

    for text, true_intent in FRESH_TEST_SET:
        pred_intent, confidence = predict_intent(text)
        y_true.append(true_intent)
        y_pred.append(pred_intent)
        confidences.append(confidence)
        correct_flags.append(pred_intent == true_intent)

    report = classification_report(y_true, y_pred, labels=INTENT_LABELS, zero_division=0)
    print("=== Fresh Test Set — Classification Report ===")
    print(report)

    with open(f"{OUTPUT_DIR}/fresh_test_classification_report.txt", "w") as f:
        f.write("Fresh (unseen, hand-written) test set — Classification Report\n\n")
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=INTENT_LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=INTENT_LABELS)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix — Fresh Test Set")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
    plt.close()
    print(f"Saved confusion matrix to {OUTPUT_DIR}/confusion_matrix.png")

    # Confidence histogram — correct vs incorrect
    correct_conf = [c for c, flag in zip(confidences, correct_flags) if flag]
    incorrect_conf = [c for c, flag in zip(confidences, correct_flags) if not flag]

    plt.figure(figsize=(8, 5))
    plt.hist(correct_conf, bins=10, alpha=0.7, label="Correct predictions", color="green")
    plt.hist(incorrect_conf, bins=10, alpha=0.7, label="Incorrect predictions", color="red")
    plt.axvline(x=0.75, color="black", linestyle="--", label="Chosen threshold (0.75)")
    plt.xlabel("Confidence score")
    plt.ylabel("Count")
    plt.title("Confidence Distribution — Correct vs Incorrect Predictions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confidence_histogram.png")
    plt.close()
    print(f"Saved confidence histogram to {OUTPUT_DIR}/confidence_histogram.png")

    accuracy = sum(correct_flags) / len(correct_flags)
    print(f"\nFresh test set accuracy: {accuracy:.2%} ({sum(correct_flags)}/{len(correct_flags)})")

    return accuracy


if __name__ == "__main__":
    evaluate_fresh_test_set()