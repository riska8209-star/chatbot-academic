import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from chatbot_core import clean_text

BASE_URL = "https://huggingface.co/datasets/nayabe13/uajy-chatbot-dataset/resolve/main/data"
SPLITS = ("train", "val", "test")


def download_dataset(data_dir: Path) -> None:
    """Mengunduh split train, val, dan test dari Hugging Face jika belum ada di lokal."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        target = data_dir / f"{split}.jsonl"
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"{BASE_URL}/{split}.jsonl"
        print(f"Mengunduh {split}.jsonl ...")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        target.write_bytes(resp.content)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_split(clf: LinearSVC, X, y_true: list[str]) -> dict[str, float]:
    y_pred = clf.predict(X)
    scores = clf.decision_function(X)
    classes = clf.classes_
    top3_idx = np.argsort(scores, axis=1)[:, -3:]
    top3_hits = sum(y_true[i] in classes[top3_idx[i]] for i in range(len(y_true)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "top3_accuracy": float(top3_hits / len(y_true)),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    download_dataset(data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_rows = load_jsonl(data_dir / "test.jsonl")

    print(f"Data dimuat -> Train: {len(train_rows)}, Val: {len(val_rows)}, Test: {len(test_rows)}")

    t0 = time.perf_counter()
    train_texts = [clean_text(r["instruction"]) for r in train_rows]
    train_intents = [r["intent"] for r in train_rows]
    val_texts = [clean_text(r["instruction"]) for r in val_rows]
    val_intents = [r["intent"] for r in val_rows]
    test_texts = [clean_text(r["instruction"]) for r in test_rows]
    test_intents = [r["intent"] for r in test_rows]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)

    classifier = LinearSVC(C=1.0, random_state=42)
    classifier.fit(X_train, train_intents)
    train_seconds = time.perf_counter() - t0

    val_metrics = evaluate_split(classifier, X_val, val_intents)
    test_metrics = evaluate_split(classifier, X_test, test_intents)

    print(f"\nTraining selesai dalam {train_seconds:.2f} detik")
    print(
        f"Validasi -> Accuracy: {val_metrics['accuracy']:.4f} | "
        f"Weighted-F1: {val_metrics['weighted_f1']:.4f} | "
        f"Top-3 Acc: {val_metrics['top3_accuracy']:.4f}"
    )
    print(
        f"Uji      -> Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Weighted-F1: {test_metrics['weighted_f1']:.4f} | "
        f"Top-3 Acc: {test_metrics['top3_accuracy']:.4f}"
    )

    intent_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, intent in enumerate(train_intents):
        intent_to_indices[intent].append(idx)

    bundle = {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "classes": classifier.classes_.tolist(),
        "kb_matrix": X_train,
        "kb_questions": [r["instruction"] for r in train_rows],
        "kb_answers": [r["output"] for r in train_rows],
        "kb_intents": train_intents,
        "intent_to_indices": dict(intent_to_indices),
    }

    metadata = {
        "model_name": "TF-IDF + LinearSVC + Cosine Similarity",
        "dataset": "nayabe13/uajy-chatbot-dataset",
        "num_train": len(train_rows),
        "num_val": len(val_rows),
        "num_test": len(test_rows),
        "num_intents": len(classifier.classes_),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "train_seconds": round(train_seconds, 2),
    }

    model_path = models_dir / "chatbot_model.joblib"
    meta_path = models_dir / "metadata.json"
    joblib.dump(bundle, model_path, compress=3)
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nModel disimpan ke: {model_path} ({model_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Metadata disimpan ke: {meta_path}")


if __name__ == "__main__":
    main()
