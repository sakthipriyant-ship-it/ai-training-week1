
import time
import numpy as np
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline


model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("TOKENIZER OUTPUT")

sentences = [
    "I am happy with the service.",
    "The delivery was very late."
]

for sentence in sentences:
    tokens = tokenizer.tokenize(sentence)
    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])


print("\nSENTIMENT ANALYSIS")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "The product is excellent.",
    "I am disappointed with the service.",
    "The experience was average."
]

for sentence in sentiment_sentences:
    result = sentiment_pipeline(sentence)
    print(sentence, "->", result)


print("\nNAMED ENTITY RECOGNITION")

ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Ravi works at Google in Chennai.",
    "Microsoft opened an office in London.",
    "Sakthi visited New York last week."
]

for sentence in ner_sentences:
    result = ner_pipeline(sentence)
    print(sentence, "->", result)


print("\nLOADING DATASET")

dataset = load_dataset("dair-ai/emotion")

train_data = dataset["train"].select(range(2000))
validation_data = dataset["validation"]
test_data = dataset["test"]

X_train = train_data["text"]
y_train = train_data["label"]

X_test = test_data["text"]
y_test = test_data["label"]

label_names = train_data.features["label"].names
num_labels = len(label_names)

print("Training samples:", len(train_data))
print("Validation samples:", len(validation_data))
print("Testing samples:", len(test_data))


def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


tokenized_train = train_data.map(
    tokenize_function,
    batched=True
)

tokenized_validation = validation_data.map(
    tokenize_function,
    batched=True
)

tokenized_test = test_data.map(
    tokenize_function,
    batched=True
)

tokenized_train = tokenized_train.rename_column(
    "label", "labels"
)

tokenized_validation = tokenized_validation.rename_column(
    "label", "labels"
)

tokenized_test = tokenized_test.rename_column(
    "label", "labels"
)

tokenized_train = tokenized_train.remove_columns(["text"])
tokenized_validation = tokenized_validation.remove_columns(["text"])
tokenized_test = tokenized_test.remove_columns(["text"])


model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels
)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


training_args = TrainingArguments(
    output_dir="./task4_results",
    learning_rate=2e-5,
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_validation,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)


print("\nTRAINING DISTILBERT")

transformer_start = time.time()

trainer.train()

transformer_training_time = time.time() - transformer_start

print("\nVALIDATION METRICS")
print(trainer.evaluate())


print("\nTEST EVALUATION")

test_metrics = trainer.evaluate(tokenized_test)
print(test_metrics)

test_predictions = trainer.predict(tokenized_test)

predicted_labels = np.argmax(
    test_predictions.predictions,
    axis=1
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predicted_labels))


print("\nSAVING MODEL")

trainer.save_model("./task4_model")
tokenizer.save_pretrained("./task4_model")


print("\nTESTING 5 NEW SENTENCES")

trained_pipeline = pipeline(
    "text-classification",
    model="./task4_model",
    tokenizer="./task4_model"
)

new_sentences = [
    "I love this product.",
    "This is the worst experience.",
    "I feel very happy today.",
    "I am afraid of the result.",
    "The service was not good."
]

for sentence in new_sentences:
    result = trained_pipeline(sentence)[0]
    print(
        sentence,
        "->",
        result["label"],
        "Confidence:",
        round(result["score"], 4)
    )


print("\nTF-IDF BASELINE")

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

tfidf_start = time.time()

tfidf_model.fit(X_train, y_train)

tfidf_training_time = time.time() - tfidf_start

tfidf_start = time.time()

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_inference_time = (
    time.time() - tfidf_start
) / len(X_test)

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)


print("\nTRANSFORMER BASELINE")

transformer_start = time.time()

transformer_predictions = trainer.predict(
    tokenized_test
)

transformer_inference_time = (
    time.time() - transformer_start
) / len(X_test)

transformer_labels = np.argmax(
    transformer_predictions.predictions,
    axis=1
)

transformer_accuracy = accuracy_score(
    y_test,
    transformer_labels
)

transformer_f1 = f1_score(
    y_test,
    transformer_labels,
    average="macro"
)


print("\nCOMPARISON TABLE")

print(
    "Model | Accuracy | Macro F1 | Training Time | "
    "Inference Time per Sample"
)

print(
    f"TF-IDF | {tfidf_accuracy:.4f} | "
    f"{tfidf_f1:.4f} | "
    f"{tfidf_training_time:.2f}s | "
    f"{tfidf_inference_time:.6f}s"
)

print(
    f"DistilBERT | {transformer_accuracy:.4f} | "
    f"{transformer_f1:.4f} | "
    f"{transformer_training_time:.2f}s | "
    f"{transformer_inference_time:.6f}s"
)


print("\nBERT VS GPT")

print("1. BERT is an encoder-only transformer.")
print("2. GPT is a decoder-only transformer.")
print("3. BERT reads context from both directions.")
print("4. GPT generates text one token at a time.")
print("5. BERT is suitable for ticket classification; GPT is suitable for drafting replies.")
