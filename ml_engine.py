from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import find_objects, label, maximum_filter, sobel, uniform_filter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SUPPORTED_ALGORITHMS = ("svm", "rf", "mlp")
NORM_HEIGHT = 64
MAX_WIDTH = 512


@dataclass
class PredictionResult:
    """Structured prediction output for a single handwriting/signature image."""

    predicted_name: str
    confidence: float
    scores: list[dict[str, float | str]]
    preprocessed_preview: np.ndarray


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute optimal Otsu threshold with tie-breaking midpoint."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total_pixels = gray.size
    if total_pixels == 0:
        return 128

    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0.0
    weight_background = 0.0
    max_variance = -1.0
    best_thresholds: list[int] = []

    for t in range(256):
        weight_background += hist[t]
        if weight_background == 0:
            continue
        weight_foreground = total_pixels - weight_background
        if weight_foreground == 0:
            break

        sum_background += t * hist[t]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground

        between_variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if between_variance > max_variance + 1e-9:
            max_variance = between_variance
            best_thresholds = [t]
        elif abs(between_variance - max_variance) <= 1e-9:
            best_thresholds.append(t)

    return int(round(np.mean(best_thresholds))) if best_thresholds else 128


def _remove_ruled_lines_and_borders(ink_mask: np.ndarray) -> np.ndarray:
    """
    Suppress notebook ruled lines (including slightly tilted/broken lines),
    dark outer borders, isolated header/footer bands, and edge fragments
    without erasing crossing handwriting strokes.
    """
    cleaned = ink_mask.copy()
    h, w = cleaned.shape

    # 1. Clear outer border columns/rows that are mostly dark (e.g. table edges)
    col_density = cleaned.mean(axis=0)
    row_density = cleaned.mean(axis=1)
    edge_cols = max(1, int(0.08 * w))
    for x in range(edge_cols):
        if col_density[x] > 0.35:
            cleaned[:, x] = 0
    for x in range(w - edge_cols, w):
        if col_density[x] > 0.35:
            cleaned[:, x] = 0

    edge_rows = max(1, int(0.08 * h))
    for y in range(edge_rows):
        if row_density[y] > 0.35:
            cleaned[y, :] = 0
    for y in range(h - edge_rows, h):
        if row_density[y] > 0.35:
            cleaned[y, :] = 0

    # 2. Remove tiny speckles and thin border lines near image edges
    labeled, num_feat = label(cleaned)
    if num_feat > 0:
        min_area = max(6, int(0.00003 * h * w))
        for idx, sl in enumerate(find_objects(labeled), start=1):
            if sl is None:
                continue
            ys, xs = sl
            comp_h = ys.stop - ys.start
            comp_w = xs.stop - xs.start
            area = int((labeled[sl] == idx).sum())
            touches_edge = (ys.start == 0 or ys.stop == h or xs.start == 0 or xs.stop == w)
            near_lr_edge = (xs.start <= int(0.05 * w) or xs.stop >= w - int(0.05 * w))
            if area < min_area:
                cleaned[sl][labeled[sl] == idx] = 0
            elif touches_edge and (comp_w <= max(6, int(0.015 * w)) or comp_h <= max(6, int(0.015 * h))):
                cleaned[sl][labeled[sl] == idx] = 0
            elif near_lr_edge and comp_w <= max(8, int(0.015 * w)) and comp_h >= int(0.40 * h):
                cleaned[sl][labeled[sl] == idx] = 0

    # Remove horizontal ruled lines (tolerant to slight tilt & small gaps)
    line_win = max(61, int(0.12 * w)) | 1
    if w >= line_win:
        band_presence = maximum_filter(cleaned.astype(np.float32), size=(5, 1))
        horiz_density = uniform_filter(band_presence, size=(1, line_win), mode="constant")
        line_candidates = maximum_filter((horiz_density >= 0.65).astype(np.uint8), size=(1, line_win // 2)) > 0

        max_line_thick = max(6, int(0.03 * h))
        vert_win = min(h, max(9, max_line_thick * 2 + 1))
        vert_sum = uniform_filter(cleaned.astype(np.float32), size=(vert_win, 1), mode="constant") * vert_win
        thin_pixels = vert_sum <= max_line_thick
        cleaned[line_candidates & thin_pixels] = 0

    # 4. Remove isolated small specks left after line removal
    labeled2, num_feat2 = label(cleaned)
    if num_feat2 > 0:
        counts = np.bincount(labeled2.ravel())
        min_area = max(8, int(0.00004 * h * w))
        remove_mask = counts < min_area
        remove_mask[0] = False
        cleaned[remove_mask[labeled2]] = 0

    # 5. Keep dominant horizontal text band if an isolated header/footer band exists
    row_sums = cleaned.sum(axis=1)
    if row_sums.sum() > 0:
        active = row_sums > 0
        padded = np.pad(active, (1, 1), constant_values=False)
        diff = np.diff(padded.astype(np.int8))
        b_starts = np.where(diff == 1)[0]
        b_ends = np.where(diff == -1)[0]
        merged = []
        min_gap = max(8, int(0.06 * h))
        for bs, be in zip(b_starts, b_ends):
            if merged and (bs - merged[-1][1]) < min_gap:
                merged[-1] = (merged[-1][0], be)
            else:
                merged.append((bs, be))
        if len(merged) > 1:
            band_totals = [int(row_sums[bs:be].sum()) for bs, be in merged]
            total_ink = sum(band_totals)
            best_idx = int(np.argmax(band_totals))
            if band_totals[best_idx] / max(total_ink, 1) >= 0.65:
                bs, be = merged[best_idx]
                new_cleaned = np.zeros_like(cleaned)
                new_cleaned[bs:be, :] = cleaned[bs:be, :]
                cleaned = new_cleaned

    # 6. Trim tiny isolated horizontal fragments separated by a large blank gap (> 15% of width)
    col_sums = cleaned.sum(axis=0)
    if col_sums.sum() > 0:
        active = col_sums > 0
        padded = np.pad(active, (1, 1), constant_values=False)
        diff = np.diff(padded.astype(np.int8))
        c_starts = np.where(diff == 1)[0]
        c_ends = np.where(diff == -1)[0]
        merged_c = []
        min_c_gap = max(20, int(0.15 * w))
        for cs, ce in zip(c_starts, c_ends):
            if merged_c and (cs - merged_c[-1][1]) < min_c_gap:
                merged_c[-1] = (merged_c[-1][0], ce)
            else:
                merged_c.append((cs, ce))
        if len(merged_c) > 1:
            total_ink = int(col_sums.sum())
            keep = np.zeros_like(cleaned)
            for cs, ce in merged_c:
                if int(col_sums[cs:ce].sum()) / max(total_ink, 1) >= 0.05:
                    keep[:, cs:ce] = cleaned[:, cs:ce]
            if keep.sum() > 0:
                cleaned = keep

    return cleaned


def preprocess_image(
    image_source: str | bytes | io.BytesIO,
    norm_height: int = NORM_HEIGHT,
    max_width: int = MAX_WIDTH,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Load an image, binarize ink strokes, crop tightly to ink bounding box,
    and normalize height (preserving stroke detail on wide line strips).

    Returns:
        gray_norm: Inverted grayscale ink intensity in [0.0, 1.0] (1.0 = darkest ink).
        binary_norm: Binary ink mask in {0.0, 1.0} (1.0 = ink).
        aspect_ratio: Width / height ratio of the cropped ink region.
    """
    if isinstance(image_source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(image_source))
    elif isinstance(image_source, io.BytesIO):
        pil_img = Image.open(image_source)
    else:
        pil_img = Image.open(image_source)

    pil_img = ImageOps.exif_transpose(pil_img).convert("L")
    gray = np.array(pil_img, dtype=np.float32)

    # Local adaptive thresholding to handle uneven lighting and camera shadows
    win_size = max(21, min(61, (min(gray.shape) // 4) | 1))
    local_mean = uniform_filter(gray, size=win_size, mode="nearest")
    diff = local_mean - gray
    ink_mask = (diff > 16.0).astype(np.uint8)

    # Fallback to Otsu if adaptive mask captures almost nothing (e.g. very low-contrast scan)
    if ink_mask.mean() < 0.005:
        thresh = otsu_threshold(gray.astype(np.uint8))
        ink_mask = (gray <= thresh).astype(np.uint8)
        ink_mask = _remove_ruled_lines_and_borders(ink_mask)
        gray_inv = np.clip((255.0 - gray) / 255.0, 0.0, 1.0) * ink_mask
    else:
        ink_mask = _remove_ruled_lines_and_borders(ink_mask)
        gray_inv = np.clip(diff / 128.0, 0.0, 1.0) * ink_mask

    ys, xs = np.where(ink_mask > 0)
    if len(ys) > 0 and len(xs) > 0:
        y_min, y_max = ys.min(), ys.max() + 1
        x_min, x_max = xs.min(), xs.max() + 1
        cropped_gray = gray_inv[y_min:y_max, x_min:x_max]
        cropped_bin = ink_mask[y_min:y_max, x_min:x_max]
    else:
        cropped_gray = gray_inv
        cropped_bin = ink_mask

    crop_h, crop_w = cropped_bin.shape
    aspect_ratio = float(crop_w) / max(float(crop_h), 1.0)

    # Normalize height to norm_height while capping width at max_width
    scale = norm_height / max(crop_h, 1)
    new_w = int(round(crop_w * scale))
    if new_w > max_width:
        scale = max_width / max(crop_w, 1)
        new_w = max_width
        new_h = max(int(round(crop_h * scale)), 16)
    else:
        new_h = norm_height
        new_w = max(new_w, 16)

    gray_pil = Image.fromarray((cropped_gray * 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.BILINEAR
    )
    bin_pil = Image.fromarray((cropped_bin * 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.BILINEAR
    )

    gray_norm = np.array(gray_pil, dtype=np.float32) / 255.0
    binary_norm = (np.array(bin_pil) > 75).astype(np.float32)
    return gray_norm, binary_norm, aspect_ratio


def _extract_orientation_features(gray_norm: np.ndarray) -> np.ndarray:
    """
    Compute global 36-bin stroke orientation histogram (5-deg resolution)
    plus 3 horizontal-band (upper/middle/lower) 12-bin histograms.
    """
    gx = sobel(gray_norm, axis=1)
    gy = sobel(gray_norm, axis=0)
    magnitude = np.hypot(gx, gy)
    angles = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    global_hist, _ = np.histogram(angles.ravel(), bins=36, range=(0.0, 180.0), weights=magnitude.ravel())
    global_hist = global_hist / (np.linalg.norm(global_hist) + 1e-6)

    h = gray_norm.shape[0]
    band_edges = [0, h // 3, (2 * h) // 3, h]
    band_features = []
    for i in range(3):
        y0, y1 = band_edges[i], max(band_edges[i + 1], band_edges[i] + 1)
        b_mag = magnitude[y0:y1, :]
        b_ang = angles[y0:y1, :]
        b_hist, _ = np.histogram(b_ang.ravel(), bins=12, range=(0.0, 180.0), weights=b_mag.ravel())
        b_hist = b_hist / (np.linalg.norm(b_hist) + 1e-6)
        band_features.append(b_hist)
        band_features.append(np.array([float(gray_norm[y0:y1, :].mean())], dtype=np.float32))

    return np.concatenate([global_hist.astype(np.float32)] + [f.astype(np.float32) for f in band_features])


def _run_length_hist(binary_2d: np.ndarray, target_val: int, bins: tuple[int, ...]) -> np.ndarray:
    """Vectorized run-length histogram along rows of a 2D binary array."""
    padded = np.pad(binary_2d == target_val, ((0, 0), (1, 1)), constant_values=False)
    diff = np.diff(padded.astype(np.int8), axis=1)
    starts = np.where(diff == 1)
    ends = np.where(diff == -1)
    lengths = ends[1] - starts[1]
    if len(lengths) == 0:
        return np.zeros(len(bins) - 1, dtype=np.float32)
    hist, _ = np.histogram(lengths, bins=bins)
    return (hist / (hist.sum() + 1e-6)).astype(np.float32)


def _extract_run_length_features(binary_norm: np.ndarray) -> np.ndarray:
    """Capture stroke thickness (ink runs) and letter/word spacing (gap runs) horizontally & vertically."""
    b = (binary_norm > 0.5).astype(np.uint8)
    ink_bins = (1, 2, 3, 4, 6, 9, 14, 24, 1000)
    gap_bins = (1, 3, 6, 12, 24, 48, 96, 1000)

    h_ink = _run_length_hist(b, 1, ink_bins)
    h_gap = _run_length_hist(b, 0, gap_bins)
    v_ink = _run_length_hist(b.T, 1, ink_bins)
    v_gap = _run_length_hist(b.T, 0, gap_bins)
    return np.concatenate([h_ink, h_gap, v_ink, v_gap])


def _extract_texture_features(gray_norm: np.ndarray, binary_norm: np.ndarray) -> np.ndarray:
    """
    Compute multi-distance quantized gray transitions and 8-neighbor binary patterns
    to capture pen pressure, edge smoothness, and micro-texture.
    """
    q = np.clip((gray_norm * 7).astype(np.int32), 0, 7)
    glcm_feats = []
    for dist in (1, 2, 4):
        for dy, dx in ((0, dist), (dist, 0), (dist, dist)):
            h, w = q.shape
            if h <= dist or w <= dist:
                glcm_feats.extend([0.0, 0.0])
                continue
            a = q[: h - dy, : w - dx]
            b = q[dy:, dx:]
            diff = np.abs(a - b).astype(np.float32)
            glcm_feats.append(float(diff.mean()))
            glcm_feats.append(float((diff == 0).mean()))

    # 8-neighbor ink density distribution (captures stroke thickness & curvature)
    b = (binary_norm > 0.5).astype(np.int32)
    padded = np.pad(b, 1, mode="constant", constant_values=0)
    neighbor_sum = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    )
    ink_neighbors = neighbor_sum[b == 1]
    if len(ink_neighbors) > 0:
        n_hist, _ = np.histogram(ink_neighbors, bins=np.arange(10))
        n_hist = (n_hist / (n_hist.sum() + 1e-6)).astype(np.float32)
    else:
        n_hist = np.zeros(9, dtype=np.float32)

    return np.concatenate([np.array(glcm_feats, dtype=np.float32), n_hist])


def extract_features(gray_norm: np.ndarray, binary_norm: np.ndarray, aspect_ratio: float) -> np.ndarray:
    """Combine text-independent orientation, zone, run-length, and texture features."""
    orientation = _extract_orientation_features(gray_norm)  # 36 + 3*(12+1) = 75
    run_lengths = _extract_run_length_features(binary_norm) # 8+7+8+7 = 30
    texture = _extract_texture_features(gray_norm, binary_norm) # 18+9 = 27

    # Vertical center of mass & spread
    y_coords = np.linspace(0.0, 1.0, binary_norm.shape[0], dtype=np.float32)[:, None]
    ink_sum = float(binary_norm.sum()) + 1e-6
    y_center = float((binary_norm * y_coords).sum() / ink_sum)
    y_std = float(np.sqrt(((binary_norm * (y_coords - y_center) ** 2).sum()) / ink_sum))

    global_stats = np.array(
        [aspect_ratio, float(binary_norm.mean()), float(gray_norm.mean()), y_center, y_std],
        dtype=np.float32,
    )
    return np.concatenate([orientation, run_lengths, texture, global_stats])


def load_dataset(dataset_dir: str) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Scan dataset_dir/<owner_name>/*.{jpg,png,...} and extract feature matrix X and labels y."""
    if not os.path.isdir(dataset_dir):
        return np.empty((0, 0)), np.array([]), {}

    features_list = []
    labels_list = []
    sample_counts: dict[str, int] = {}

    for owner_name in sorted(os.listdir(dataset_dir)):
        owner_dir = os.path.join(dataset_dir, owner_name)
        if not os.path.isdir(owner_dir):
            continue

        count = 0
        for fname in sorted(os.listdir(owner_dir)):
            if not fname.lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            fpath = os.path.join(owner_dir, fname)
            try:
                gray_norm, binary_norm, aspect_ratio = preprocess_image(fpath)
                feat = extract_features(gray_norm, binary_norm, aspect_ratio)
                features_list.append(feat)
                labels_list.append(owner_name)
                count += 1
            except Exception:
                continue

        if count > 0:
            sample_counts[owner_name] = count

    if not features_list:
        return np.empty((0, 0)), np.array([]), sample_counts

    return np.vstack(features_list), np.array(labels_list), sample_counts


def build_pipeline(algorithm: str = "svm", min_class_count: int = 3) -> Pipeline:
    """Create a leak-free Scikit-Learn Pipeline with StandardScaler inside."""
    algo = algorithm.lower()
    if algo == "rf":
        clf = RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif algo in ("mlp", "dl"):
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size="auto",
            learning_rate_init=1e-3,
            max_iter=500,
            random_state=42,
        )
    else:
        base_svc = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            random_state=42,
        )
        if min_class_count >= 3:
            clf = CalibratedClassifierCV(base_svc, cv=3, ensemble=False)
        else:
            clf = SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=42,
            )

    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def train_and_save(
    dataset_dir: str,
    model_path: str,
    algorithm: str = "svm",
    preloaded: tuple[np.ndarray, np.ndarray, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Train classifier on all registered owners in dataset_dir and persist to model_path."""
    X, y, sample_counts = preloaded if preloaded is not None else load_dataset(dataset_dir)
    unique_classes = sorted(sample_counts.keys())

    if len(unique_classes) < 2:
        raise ValueError(
            f"Minimal dibutuhkan 2 pemilik berbeda untuk melatih model (saat ini baru ada {len(unique_classes)})."
        )

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    min_count = min(sample_counts.values())

    pipeline = build_pipeline(algorithm=algorithm, min_class_count=min_count)
    pipeline.fit(X, y_encoded)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "label_encoder": encoder,
        "classes": encoder.classes_.tolist(),
        "sample_counts": sample_counts,
        "algorithm": algorithm,
        "feature_dim": int(X.shape[1]),
    }
    joblib.dump(artifact, model_path, compress=3)

    return {
        "total_samples": int(len(y)),
        "num_classes": len(unique_classes),
        "classes": encoder.classes_.tolist(),
        "sample_counts": sample_counts,
        "algorithm": algorithm,
        "feature_dim": int(X.shape[1]),
    }


def evaluate_dataset(
    dataset_dir: str,
    n_splits: int = 5,
    preloaded: tuple[np.ndarray, np.ndarray, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate SVM, Random Forest, and Deep Learning (MLP) using Stratified K-Fold (leak-free via Pipeline)."""
    X, y, sample_counts = preloaded if preloaded is not None else load_dataset(dataset_dir)
    if len(sample_counts) < 2:
        raise ValueError("Minimal dibutuhkan 2 pemilik berbeda untuk evaluasi.")

    min_samples = min(sample_counts.values())
    if min_samples < 2:
        raise ValueError("Setiap pemilik minimal harus memiliki 2 gambar agar bisa dievaluasi.")

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    actual_splits = min(n_splits, min_samples)

    results: dict[str, Any] = {
        "splits": actual_splits,
        "classes": encoder.classes_.tolist(),
        "models": {},
    }

    for algo_name in SUPPORTED_ALGORITHMS:
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=42)
        y_true_all, y_pred_all = [], []

        for train_idx, test_idx in skf.split(X, y_encoded):
            min_train_count = int(np.bincount(y_encoded[train_idx]).min())
            pipe = build_pipeline(algorithm=algo_name, min_class_count=min_train_count)
            pipe.fit(X[train_idx], y_encoded[train_idx])
            preds = pipe.predict(X[test_idx])
            y_true_all.extend(y_encoded[test_idx].tolist())
            y_pred_all.extend(preds.tolist())

        results["models"][algo_name] = {
            "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
            "precision": float(precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
            "f1_score": float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true_all, y_pred_all).tolist(),
        }

    return results


def predict_image(image_source: str | bytes | io.BytesIO, model_path: str) -> PredictionResult:
    """Predict the owner of a new handwriting/signature image using a trained model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model belum dilatih. Tambahkan minimal 2 pemilik terlebih dahulu.")

    artifact = joblib.load(model_path)
    pipeline: Pipeline = artifact["pipeline"]
    encoder: LabelEncoder = artifact["label_encoder"]

    gray_norm, binary_norm, aspect_ratio = preprocess_image(image_source)
    feat = extract_features(gray_norm, binary_norm, aspect_ratio).reshape(1, -1)

    probs = pipeline.predict_proba(feat)[0]
    best_idx = int(np.argmax(probs))
    predicted_name = str(encoder.inverse_transform([best_idx])[0])
    confidence = float(probs[best_idx] * 100.0)

    scores = [
        {"name": str(cls_name), "probability": round(float(prob * 100.0), 2)}
        for cls_name, prob in zip(encoder.classes_, probs)
    ]
    scores.sort(key=lambda item: item["probability"], reverse=True)

    return PredictionResult(
        predicted_name=predicted_name,
        confidence=round(confidence, 2),
        scores=scores,
        preprocessed_preview=binary_norm,
    )
