import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# ---- 1. Load data ----
df = pd.read_csv("data/intents.csv")

# ---- 2. Encode labels (intent names -> numbers) ----
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["intent"])
num_labels = len(label_encoder.classes_)
print(f"Intents found: {list(label_encoder.classes_)}")

# ---- 3. Train/test split ----
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["label"]
)

train_dataset = Dataset.from_pandas(train_df[["text", "label"]])
test_dataset = Dataset.from_pandas(test_df[["text", "label"]])

# ---- 4. Tokenizer ----
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=32)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# ---- 5. Model ----
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=num_labels
)

# ---- 6. Metrics ----
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }

# ---- 7. Training config ----
training_args = TrainingArguments(
    output_dir="model/checkpoints",
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1, 
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=10,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# ---- 8. Train ----
trainer.train()

# ---- 9. Save final model + tokenizer + label encoder ----
model.save_pretrained("model/final")
tokenizer.save_pretrained("model/final")

import joblib
joblib.dump(label_encoder, "model/final/label_encoder.pkl")

print("Training complete. Model saved to model/final/")