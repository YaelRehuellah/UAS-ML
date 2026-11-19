"""
Simple CLI tool to train, evaluate, and test handwriting/signature predictions
before building the web frontend.

Usage:
  1. Put training images inside: dataset/<OwnerName>/*.jpg (or .png)
  2. Train & evaluate:          python run_cli.py train
  3. Predict a new image:       python run_cli.py predict path/to/new_image.jpg
"""

import argparse
import os

from ml_engine import (
    SUPPORTED_ALGORITHMS,
    SUPPORTED_EXTENSIONS,
    evaluate_dataset,
    load_dataset,
    predict_image,
    train_and_save,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")


def cmd_train(algorithm: str) -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)
    preloaded = load_dataset(DATASET_DIR)
    summary = train_and_save(DATASET_DIR, MODEL_PATH, algorithm=algorithm, preloaded=preloaded)
    print("\n=== Pelatihan Model Selesai ===")
    print(f"Algoritma   : {summary['algorithm'].upper()}")
    print(f"Total Gambar: {summary['total_samples']}")
    print(f"Fitur/Gambar: {summary['feature_dim']}")
    print(f"Jumlah Kelas: {summary['num_classes']} -> {summary['sample_counts']}")
    print(f"Model saved : {MODEL_PATH}")

    min_count = min(summary["sample_counts"].values())
    if min_count >= 2:
        eval_res = evaluate_dataset(DATASET_DIR, n_splits=5, preloaded=preloaded)
        print(f"\n=== Evaluasi ({eval_res['splits']}-Fold Cross Validation) ===")
        for algo_name, m in eval_res["models"].items():
            print(
                f"  {algo_name.upper():<4} | Accuracy: {m['accuracy']*100:.2f}% | "
                f"Precision: {m['precision']*100:.2f}% | Recall: {m['recall']*100:.2f}% | "
                f"F1: {m['f1_score']*100:.2f}%"
            )
    else:
        print("\n[Info] Evaluasi dilewati karena ada pemilik yang jumlah gambarnya < 2.")


def _print_prediction(image_path: str, top_k: int = 5) -> None:
    result = predict_image(image_path, MODEL_PATH)
    print(f"\n=== Hasil Prediksi: {os.path.basename(image_path)} ===")
    print(f"Pemilik Terdeteksi: {result.predicted_name} ({result.confidence:.2f}%)")
    print(f"Top-{top_k} Rincian Skor:")
    for item in result.scores[:top_k]:
        print(f"  - {item['name']}: {item['probability']:.2f}%")


def cmd_predict(target_path: str) -> None:
    if not os.path.exists(target_path):
        print(f"File atau folder tidak ditemukan: {target_path}")
        return

    if os.path.isdir(target_path):
        files = [
            os.path.join(target_path, f)
            for f in sorted(os.listdir(target_path))
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
        ]
        if not files:
            print(f"Tidak ada file gambar di folder: {target_path}")
            return
        for fpath in files:
            _print_prediction(fpath)
    else:
        _print_prediction(target_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI Identifikasi Tulisan Tangan / Tanda Tangan")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Latih & evaluasi model dari folder dataset/")
    train_parser.add_argument(
        "--algo",
        choices=list(SUPPORTED_ALGORITHMS),
        default="svm",
        help="Pilih algoritma: svm, rf, atau mlp (Deep Learning) (default: svm)",
    )

    pred_parser = subparsers.add_parser("predict", help="Prediksi pemilik dari 1 gambar baru")
    pred_parser.add_argument("image", help="Path ke gambar tulisan tangan / tanda tangan baru")

    args = parser.parse_args()
    if args.command == "train":
        cmd_train(args.algo)
    elif args.command == "predict":
        cmd_predict(args.image)


if __name__ == "__main__":
    main()
