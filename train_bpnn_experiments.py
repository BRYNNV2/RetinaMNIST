import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from bpnn_features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    FEATURE_LABELS,
    FEATURE_NAMES,
    IMAGE_SIZE,
    extract_features_batch,
    fit_scaler,
    preprocess_for_bpnn,
    stratified_split_70_10_20,
    transform_scaler,
)

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
NPZ_PATH = BASE_DIR / "retinamnist_224.npz"
BEST_MODEL_PATH = BASE_DIR / "bpnn_best_model.keras"
ARTIFACTS_PATH = BASE_DIR / "bpnn_artifacts.json"

CLASS_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
TARGET_PER_CLASS_TRAIN = 600  # 5 * 600 = 3,000 balanced training images

CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "Model 1",
        "hidden_layers": [16],
        "architecture": "6 -> 16 -> 5",
        "learning_rate": 0.01,
        "max_epochs": 100,
        "batch_size": 16,
        "optimizer": "Adam",
        "hidden_activation": "ReLU",
        "output_activation": "Softmax",
    },
    {
        "name": "Model 2",
        "hidden_layers": [32, 16],
        "architecture": "6 -> 32 -> 16 -> 5",
        "learning_rate": 0.001,
        "max_epochs": 100,
        "batch_size": 16,
        "optimizer": "Adam",
        "hidden_activation": "ReLU",
        "output_activation": "Softmax",
    },
    {
        "name": "Model 3",
        "hidden_layers": [32, 16, 8],
        "architecture": "6 -> 32 -> 16 -> 8 -> 5",
        "learning_rate": 0.0005,
        "max_epochs": 100,
        "batch_size": 16,
        "optimizer": "Adam",
        "hidden_activation": "ReLU",
        "output_activation": "Softmax",
    },
]


def set_all_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def inspect_data_cleaning(
    train_images: np.ndarray,
    val_images: np.ndarray,
    test_images: np.ndarray,
) -> Dict[str, Any]:
    """Check NaN/Inf, image shapes, dark/constant images, and exact duplicates across splits."""
    report: Dict[str, Any] = {}
    all_hashes: Dict[str, str] = {}
    cross_split_dups = 0

    for split_name, imgs in [("train", train_images), ("val", val_images), ("test", test_images)]:
        nan_count = int(np.isnan(imgs).sum()) if np.issubdtype(imgs.dtype, np.floating) else 0
        inf_count = int(np.isinf(imgs).sum()) if np.issubdtype(imgs.dtype, np.floating) else 0
        stds = imgs.reshape(len(imgs), -1).std(axis=1)
        constant_images = int(np.sum(stds < 1.0))

        seen_local = set()
        dup_within = 0
        for i, im in enumerate(imgs):
            h = hashlib.md5(im.tobytes()).hexdigest()
            if h in seen_local:
                dup_within += 1
            else:
                seen_local.add(h)
            if h in all_hashes and not all_hashes[h].startswith(split_name):
                cross_split_dups += 1
            else:
                all_hashes.setdefault(h, f"{split_name}:{i}")

        report[split_name] = {
            "count": int(len(imgs)),
            "shape": list(imgs.shape),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "constant_or_blank_count": constant_images,
            "within_split_duplicates": dup_within,
        }

    report["cross_split_exact_duplicates"] = cross_split_dups
    return report


def preprocess_split_200(images_arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run Crop -> Gaussian Blur 3x3 -> CLAHE -> Resize 200x200x3 on a split."""
    n = len(images_arr)
    out = np.empty((n, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    crop_heights = []
    crop_widths = []
    small_crops = 0

    for i in range(n):
        proc_200, _, cropped = preprocess_for_bpnn(images_arr[i], target_size=IMAGE_SIZE)
        out[i] = proc_200
        ch, cw = cropped.shape[:2]
        crop_heights.append(ch)
        crop_widths.append(cw)
        if ch < 50 or cw < 50:
            small_crops += 1

    stats = {
        "count": n,
        "min_cropped_hw": [int(min(crop_heights)), int(min(crop_widths))],
        "avg_cropped_hw": [round(float(np.mean(crop_heights)), 1), round(float(np.mean(crop_widths)), 1)],
        "small_crops_lt50": small_crops,
        "output_shape": [n, IMAGE_SIZE, IMAGE_SIZE, 3],
    }
    return out, stats


def augment_image_6ops(img_200_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply all 6 data augmentation techniques on a 200x200x3 image:
    1. Zoom (0.90x - 1.12x)
    2. Rotation (-20..+20 deg)
    3. Flipping (horizontal & vertical)
    4. Brightness Adjustment (0.85x - 1.15x)
    5. Color Adjustment (HSV hue shift & saturation scale)
    6. Contrast Adjustment (0.85x - 1.15x)
    """
    h, w = img_200_u8.shape[:2]
    img = img_200_u8.copy()

    # 1. Zoom
    zoom = float(rng.uniform(0.90, 1.12))
    if zoom > 1.0:
        crop_h = max(20, int(round(h / zoom)))
        crop_w = max(20, int(round(w / zoom)))
        y0 = (h - crop_h) // 2
        x0 = (w - crop_w) // 2
        img = cv2.resize(img[y0 : y0 + crop_h, x0 : x0 + crop_w], (w, h), interpolation=cv2.INTER_LINEAR)
    elif zoom < 1.0:
        new_h = max(20, int(round(h * zoom)))
        new_w = max(20, int(round(w * zoom)))
        small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros_like(img)
        y0 = (h - new_h) // 2
        x0 = (w - new_w) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = small
        img = canvas

    # 2. Rotation
    angle = float(rng.uniform(-20.0, 20.0))
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    img = cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # 3. Flipping (horizontal & vertical)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.5:
        img = cv2.flip(img, 0)

    # 5. Color Adjustment (Hue & Saturation)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-6.0, 6.0))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.88, 1.12)), 0.0, 255.0)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # 4. Brightness & 6. Contrast Adjustment
    brightness = float(rng.uniform(0.88, 1.12))
    contrast = float(rng.uniform(0.88, 1.12))
    img_f = img.astype(np.float32)
    mean_val = float(img_f.mean())
    img_f = (img_f - mean_val) * contrast + mean_val
    img_f = img_f * brightness
    return np.clip(img_f, 0.0, 255.0).astype(np.uint8)


def balanced_augment_training_set(
    train_200: np.ndarray,
    y_train: np.ndarray,
    target_per_class: int = TARGET_PER_CLASS_TRAIN,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep all original 1,120 preprocessed training images and augment classes up to target_per_class."""
    rng = np.random.default_rng(seed)
    aug_imgs: List[np.ndarray] = [train_200]
    aug_lbls: List[np.ndarray] = [y_train]

    for cid in range(len(CLASS_LABELS)):
        cls_indices = np.where(y_train == cid)[0]
        cur_count = len(cls_indices)
        needed = max(0, target_per_class - cur_count)
        if needed == 0:
            continue
        chosen = rng.choice(cls_indices, size=needed, replace=True)
        extra = np.empty((needed, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        for j, src_idx in enumerate(chosen):
            extra[j] = augment_image_6ops(train_200[src_idx], rng)
        aug_imgs.append(extra)
        aug_lbls.append(np.full(needed, cid, dtype=np.int64))

    X_imgs = np.concatenate(aug_imgs, axis=0)
    y_out = np.concatenate(aug_lbls, axis=0)
    perm = rng.permutation(len(y_out))
    return X_imgs[perm], y_out[perm]


def build_bpnn_model(
    hidden_layers: List[int],
    learning_rate: float,
    input_dim: int = len(FEATURE_NAMES),
    num_classes: int = 5,
    model_tag: str = "bpnn",
) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,), name="input_features")
    x = inputs
    for idx, units in enumerate(hidden_layers, start=1):
        x = layers.Dense(units, activation="relu", name=f"hidden_{idx}")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=model_tag)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_binary_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    pos_total = int(np.sum(y_true_bin == 1))
    neg_total = int(np.sum(y_true_bin == 0))
    if pos_total == 0 or neg_total == 0:
        return 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]
    score_sorted = y_score[order]
    distinct_mask = np.r_[np.diff(score_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[distinct_mask].astype(np.float64)
    fps = np.cumsum(1 - y_sorted)[distinct_mask].astype(np.float64)
    tpr = np.r_[0.0, tps / pos_total]
    fpr = np.r_[0.0, fps / neg_total]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 5,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)
    total = len(y_true)

    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    precision = np.divide(tp, tp + fp, out=np.zeros(num_classes, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(num_classes, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    accuracy = float(np.trace(cm)) / total if total else 0.0
    valid_classes = support > 0
    balanced_accuracy = float(np.mean(recall[valid_classes])) if np.any(valid_classes) else 0.0
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(np.sum(f1 * support) / total) if total else 0.0

    aucs = [compute_binary_auc((y_true == cid).astype(np.int64), y_prob[:, cid]) for cid in range(num_classes)]
    macro_auc = float(np.mean(aucs))

    idx = np.arange(num_classes, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / ((num_classes - 1) ** 2)
    hist_true = cm.sum(axis=1).astype(np.float64)
    hist_pred = cm.sum(axis=0).astype(np.float64)
    expected = np.outer(hist_true, hist_pred) / total if total else np.zeros_like(w)
    denom = float(np.sum(w * expected))
    qwk = 1.0 - (float(np.sum(w * cm)) / denom) if denom > 0 else 0.0

    per_class = [
        {
            "class_id": cid,
            "label": CLASS_LABELS[cid],
            "precision": round(float(precision[cid]) * 100.0, 2),
            "recall": round(float(recall[cid]) * 100.0, 2),
            "f1": round(float(f1[cid]) * 100.0, 2),
            "auc": round(float(aucs[cid]), 4),
            "support": int(support[cid]),
        }
        for cid in range(num_classes)
    ]

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "balanced_accuracy": round(balanced_accuracy * 100.0, 2),
        "macro_precision": round(macro_precision * 100.0, 2),
        "macro_recall": round(macro_recall * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "weighted_f1": round(weighted_f1 * 100.0, 2),
        "macro_auc": round(macro_auc, 4),
        "qwk": round(qwk, 4),
        "predicted_class_counts": [int(np.sum(y_pred == cid)) for cid in range(num_classes)],
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def main() -> None:
    if not NPZ_PATH.exists():
        raise FileNotFoundError(f"Dataset '{NPZ_PATH}' tidak ditemukan.")

    set_all_seeds(SEED)
    t_start = time.perf_counter()

    data = np.load(NPZ_PATH)
    all_images = np.concatenate(
        [data["train_images"], data["val_images"], data["test_images"]], axis=0
    ).astype(np.uint8)
    all_labels = np.concatenate(
        [data["train_labels"].ravel(), data["val_labels"].ravel(), data["test_labels"].ravel()], axis=0
    ).astype(np.int64)

    train_idx, val_idx, test_idx = stratified_split_70_10_20(all_labels, seed=SEED)
    train_images, y_train = all_images[train_idx], all_labels[train_idx]
    val_images, y_val = all_images[val_idx], all_labels[val_idx]
    test_images, y_test = all_images[test_idx], all_labels[test_idx]

    print(
        f"Dataset split 70:10:20 (total={len(all_images)}): "
        f"train={len(train_images)}, val={len(val_images)}, test={len(test_images)}",
        flush=True,
    )
    cleaning_report = inspect_data_cleaning(train_images, val_images, test_images)

    # Preprocessing: Crop -> Gaussian Blur 3x3 -> CLAHE -> Resize 200x200x3
    t_prep = time.perf_counter()
    train_200, prep_train_stats = preprocess_split_200(train_images)
    val_200, prep_val_stats = preprocess_split_200(val_images)
    test_200, prep_test_stats = preprocess_split_200(test_images)
    print(
        f"Preprocessing 200x200x3 complete in {time.perf_counter() - t_prep:.2f}s | "
        f"min crop (train)={prep_train_stats['min_cropped_hw']}, avg crop={prep_train_stats['avg_cropped_hw']}",
        flush=True,
    )

    # Balanced Data Augmentation ONLY on Train Set
    orig_train_counts = [int(np.sum(y_train == c)) for c in range(5)]
    train_aug_200, y_train_aug = balanced_augment_training_set(
        train_200, y_train, target_per_class=TARGET_PER_CLASS_TRAIN, seed=SEED
    )
    aug_train_counts = [int(np.sum(y_train_aug == c)) for c in range(5)]
    print(
        f"Balanced augmentation (Train only): {orig_train_counts} -> {aug_train_counts} (total={len(y_train_aug)})",
        flush=True,
    )

    # Extract 6 GLCM features from grayscale of preprocessed 200x200 images
    t_feat = time.perf_counter()
    X_train_raw = extract_features_batch(train_aug_200, already_preprocessed=True)
    X_val_raw = extract_features_batch(val_200, already_preprocessed=True)
    X_test_raw = extract_features_batch(test_200, already_preprocessed=True)
    print(
        f"Extracted 6 GLCM features for {len(X_train_raw) + len(X_val_raw) + len(X_test_raw)} images "
        f"in {time.perf_counter() - t_feat:.2f}s",
        flush=True,
    )

    scaler_mean, scaler_std = fit_scaler(X_train_raw)
    X_train = transform_scaler(X_train_raw, scaler_mean, scaler_std)
    X_val = transform_scaler(X_val_raw, scaler_mean, scaler_std)
    X_test = transform_scaler(X_test_raw, scaler_mean, scaler_std)

    comparison_results: List[Dict[str, Any]] = []
    best_model: Optional[keras.Model] = None
    best_cfg: Optional[Dict[str, Any]] = None
    best_history: Optional[Dict[str, List[float]]] = None
    best_score = (-1.0, -1.0)

    for idx, cfg in enumerate(CONFIGS):
        set_all_seeds(SEED + idx)
        keras.backend.clear_session()

        t_tr = time.perf_counter()
        model = build_bpnn_model(
            hidden_layers=cfg["hidden_layers"],
            learning_rate=cfg["learning_rate"],
            model_tag=cfg["name"].lower().replace(" ", "_"),
        )
        # patience=100 runs all 100 epochs and restores best val_loss weights at the end
        restore_best = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg["max_epochs"],
            restore_best_weights=True,
        )
        history = model.fit(
            X_train,
            y_train_aug,
            validation_data=(X_val, y_val),
            epochs=cfg["max_epochs"],
            batch_size=cfg["batch_size"],
            callbacks=[restore_best],
            verbose=0,
        )
        train_sec = round(time.perf_counter() - t_tr, 2)

        val_prob = model.predict(X_val, batch_size=32, verbose=0)
        test_prob = model.predict(X_test, batch_size=32, verbose=0)
        val_metrics = evaluate_predictions(y_val, val_prob)
        test_metrics = evaluate_predictions(y_test, test_prob)

        epochs_ran = len(history.history["loss"])
        best_val_epoch = int(np.argmin(history.history["val_loss"])) + 1
        total_params = int(model.count_params())

        row_summary = {
            "name": cfg["name"],
            "architecture": cfg["architecture"],
            "hidden_layers": cfg["hidden_layers"],
            "learning_rate": cfg["learning_rate"],
            "max_epochs": cfg["max_epochs"],
            "epochs_ran": epochs_ran,
            "best_val_epoch": best_val_epoch,
            "batch_size": cfg["batch_size"],
            "optimizer": cfg["optimizer"],
            "hidden_activation": cfg["hidden_activation"],
            "output_activation": cfg["output_activation"],
            "total_params": total_params,
            "train_seconds": train_sec,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        comparison_results.append(row_summary)

        print(
            f"\n[{cfg['name']}] {cfg['architecture']} | lr={cfg['learning_rate']} | "
            f"epochs={epochs_ran}/{cfg['max_epochs']} (best={best_val_epoch}) | params={total_params}",
            flush=True,
        )
        print(
            f"  VAL (160) : Acc={val_metrics['accuracy']}% | Macro F1={val_metrics['macro_f1']}% | "
            f"Precision={val_metrics['macro_precision']}% | Recall={val_metrics['macro_recall']}% | "
            f"AUC={val_metrics['macro_auc']} | Preds={val_metrics['predicted_class_counts']}",
            flush=True,
        )
        print(
            f"  TEST (320): Acc={test_metrics['accuracy']}% | Macro F1={test_metrics['macro_f1']}% | "
            f"Precision={test_metrics['macro_precision']}% | Recall={test_metrics['macro_recall']}% | "
            f"AUC={test_metrics['macro_auc']} | Preds={test_metrics['predicted_class_counts']}",
            flush=True,
        )

        score = (val_metrics["macro_f1"], val_metrics["accuracy"])
        if score > best_score:
            best_score = score
            best_cfg = row_summary
            best_history = {
                "loss": [round(float(v), 5) for v in history.history["loss"]],
                "val_loss": [round(float(v), 5) for v in history.history["val_loss"]],
                "accuracy": [round(float(v), 5) for v in history.history["accuracy"]],
                "val_accuracy": [round(float(v), 5) for v in history.history["val_accuracy"]],
            }
            best_model = model
            best_model.save(str(BEST_MODEL_PATH))

    assert best_cfg is not None and best_history is not None

    artifacts = {
        "algorithm": "BPNN (Backpropagation Neural Network)",
        "dataset": "RetinaMNIST (retinamnist_224.npz)",
        "seed": SEED,
        "split_ratio": "70:10:20",
        "split_counts": {
            "train": int(len(train_images)),
            "val": int(len(val_images)),
            "test": int(len(test_images)),
            "total": int(len(all_images)),
        },
        "image_size": IMAGE_SIZE,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "feature_groups": FEATURE_GROUPS,
        "best_model_name": best_cfg["name"],
        "selection_criterion": "Validation Macro F1 (tie-breaker Validation Accuracy)",
        "architecture": best_cfg["architecture"],
        "hidden_layers": best_cfg["hidden_layers"],
        "learning_rate": best_cfg["learning_rate"],
        "max_epochs": best_cfg["max_epochs"],
        "epochs_ran": best_cfg["epochs_ran"],
        "best_val_epoch": best_cfg["best_val_epoch"],
        "batch_size": best_cfg["batch_size"],
        "total_params": best_cfg["total_params"],
        "preprocessing": {
            "steps": [
                "1. Image Cropping (hapus border hitam retina)",
                "2. Image Denoising (Gaussian Blur 3x3)",
                "3. Histogram Equalization (CLAHE LAB)",
                "4. Image Resizing (200 x 200 x 3)",
            ],
            "target_size": [IMAGE_SIZE, IMAGE_SIZE, 3],
            "gaussian_kernel": [3, 3],
            "histogram_equalization": "CLAHE (clipLimit=2.0, tileGridSize=8x8)",
            "glcm_levels": 32,
            "glcm_angles_deg": [0, 45, 90, 135],
            "glcm_distance": 1,
            "split_stats": {
                "train": prep_train_stats,
                "val": prep_val_stats,
                "test": prep_test_stats,
            },
        },
        "data_cleaning": cleaning_report,
        "augmentation": {
            "train_original": int(len(train_images)),
            "train_augmented": int(len(train_aug_200)),
            "target_per_class": TARGET_PER_CLASS_TRAIN,
            "orig_class_counts": orig_train_counts,
            "augmented_class_counts": aug_train_counts,
            "val_count": int(len(val_images)),
            "test_count": int(len(test_images)),
            "operations": [
                "Zoom (0.90x-1.12x)",
                "Rotation (-20..+20 deg)",
                "Flipping (Horizontal & Vertical)",
                "Brightness Adjustment (0.88x-1.12x)",
                "Color Adjustment (HSV Hue & Saturation)",
                "Contrast Adjustment (0.88x-1.12x)",
            ],
        },
        "scaler_mean": [round(float(v), 8) for v in scaler_mean],
        "scaler_std": [round(float(v), 8) for v in scaler_std],
        "comparison_results": comparison_results,
        "best_model_training_history": best_history,
        "total_pipeline_seconds": round(time.perf_counter() - t_start, 2),
    }

    with open(ARTIFACTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(artifacts, fh, indent=2, ensure_ascii=False)

    print(
        f"\nWinner: {best_cfg['name']} ({best_cfg['architecture']}) -> saved '{BEST_MODEL_PATH.name}' "
        f"and '{ARTIFACTS_PATH.name}' in {artifacts['total_pipeline_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
