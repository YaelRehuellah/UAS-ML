"""
Unit & integration test for ml_engine.py using synthetic handwriting-like strokes.
Run with: python test_ml_engine.py
"""

import os
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from ml_engine import evaluate_dataset, predict_image, preprocess_image, extract_features, train_and_save


def _generate_sample_image(path: str, style: str, seed: int) -> None:
    """Create a synthetic white-paper image with distinct dark-ink stroke patterns."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (320, 160), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)

    jitter_x = int(rng.integers(-8, 9))
    jitter_y = int(rng.integers(-6, 7))

    if style == "andi":
        # Slanted parallel strokes + underline
        for i in range(5):
            x0 = 40 + i * 45 + jitter_x
            draw.line([(x0, 110 + jitter_y), (x0 + 30, 35 + jitter_y)], fill=(20, 20, 30), width=5)
        draw.line([(35, 125), (270, 120)], fill=(20, 20, 30), width=4)
    elif style == "budi":
        # Looped / circular signature style
        for i in range(4):
            x0 = 45 + i * 52 + jitter_x
            draw.ellipse([x0, 45 + jitter_y, x0 + 48, 105 + jitter_y], outline=(25, 25, 25), width=5)
    else:
        # Sharp zig-zag / wave strokes
        points = []
        for i in range(9):
            px = 35 + i * 30 + jitter_x
            py = (40 if i % 2 == 0 else 115) + jitter_y
            points.append((px, py))
        draw.line(points, fill=(15, 15, 25), width=5)

    img.save(path)


def run_tests() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="ml_engine_test_")
    try:
        dataset_dir = os.path.join(tmp_dir, "dataset")
        model_path = os.path.join(tmp_dir, "models", "model.joblib")

        for owner, style in [("Andi", "andi"), ("Budi", "budi"), ("Citra", "citra")]:
            owner_dir = os.path.join(dataset_dir, owner)
            os.makedirs(owner_dir, exist_ok=True)
            for idx in range(5):
                _generate_sample_image(os.path.join(owner_dir, f"sample_{idx}.png"), style, seed=idx + hash(owner) % 1000)

        # 1. Test preprocessing & feature extraction
        sample_path = os.path.join(dataset_dir, "Andi", "sample_0.png")
        gray_norm, binary_img, aspect_ratio = preprocess_image(sample_path)
        assert binary_img.shape[0] <= 64 and binary_img.shape[1] <= 512, f"Unexpected shape: {binary_img.shape}"
        assert aspect_ratio > 0
        feats = extract_features(gray_norm, binary_img, aspect_ratio)
        assert feats.shape == (137,), f"Unexpected feature dim: {feats.shape}"
        assert np.all(np.isfinite(feats)), "Features contain NaN or Inf"

        # 2. Test evaluation (SVM vs RF vs Deep Learning MLP)
        eval_res = evaluate_dataset(dataset_dir, n_splits=5)
        assert set(eval_res["models"].keys()) == {"svm", "rf", "mlp"}
        print("Evaluation Results (5-Fold CV):")
        for algo, metrics in eval_res["models"].items():
            print(
                f"  {algo.upper()}: Acc={metrics['accuracy']:.3f}, "
                f"Prec={metrics['precision']:.3f}, Rec={metrics['recall']:.3f}, F1={metrics['f1_score']:.3f}"
            )
            assert metrics["accuracy"] >= 0.8, f"Expected high accuracy on distinct synthetic strokes, got {metrics['accuracy']}"

        # 3. Test training & saving (including Deep Learning MLP)
        for algo_to_test in ("svm", "mlp"):
            train_summary = train_and_save(dataset_dir, model_path, algorithm=algo_to_test)
            print(f"Train Summary ({algo_to_test.upper()}):", train_summary)
            assert os.path.exists(model_path)

            # 4. Test prediction on unseen test images
            for expected_owner, style in [("Andi", "andi"), ("Budi", "budi"), ("Citra", "citra")]:
                test_img = os.path.join(tmp_dir, f"unseen_{expected_owner}.png")
                _generate_sample_image(test_img, style, seed=999)
                pred = predict_image(test_img, model_path)
                print(f"[{algo_to_test.upper()}] Predict unseen ({expected_owner}) -> {pred.predicted_name} ({pred.confidence}%)")
                assert pred.predicted_name == expected_owner, f"Expected {expected_owner}, got {pred.predicted_name}"

        print("ALL TESTS PASSED!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
