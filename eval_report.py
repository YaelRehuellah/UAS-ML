"""
Run 5 stratified 80/20 experiments (matching TugasMLD protocol) and print
Precision, Recall, Accuracy, F1-Score, and Training Time for SVM, Random Forest, and Deep Learning (MLP).
"""
import os
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ml_engine import SUPPORTED_ALGORITHMS, build_pipeline, load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")


def main() -> None:
    X, y, _ = load_dataset(DATASET_DIR)
    enc = LabelEncoder()
    y_enc = enc.fit_transform(y)

    for algo in SUPPORTED_ALGORITHMS:
        label_title = "DEEP LEARNING (MLP)" if algo == "mlp" else algo.upper()
        print(f"\n=== {label_title} ===")
        rows = []
        for exp in range(1, 6):
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y_enc, test_size=0.2, stratify=y_enc, random_state=exp * 42
            )
            min_count = int(np.bincount(y_tr).min())
            pipe = build_pipeline(algorithm=algo, min_class_count=min_count)

            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            train_time = time.perf_counter() - t0

            preds = pipe.predict(X_te)
            prec = precision_score(y_te, preds, average="macro", zero_division=0) * 100
            rec = recall_score(y_te, preds, average="macro", zero_division=0) * 100
            acc = accuracy_score(y_te, preds) * 100
            f1 = f1_score(y_te, preds, average="macro", zero_division=0) * 100
            rows.append((prec, rec, acc, f1, train_time))
            print(f"Exp {exp}: Prec={prec:.2f}% | Rec={rec:.2f}% | Acc={acc:.2f}% | F1={f1:.2f}% | Time={train_time:.3f}s")

        avg = np.mean(rows, axis=0)
        print(f"AVG  : Prec={avg[0]:.2f}% | Rec={avg[1]:.2f}% | Acc={avg[2]:.2f}% | F1={avg[3]:.2f}% | Time={avg[4]:.3f}s")


if __name__ == "__main__":
    main()
