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
    FEATURE_GROUPS,
    FEATURE_LABELS,
    FEATURE_NAMES,
    extract_features_batch,
    fit_scaler,
    transform_scaler,
)

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
NPZ_PATH = BASE_DIR / "retinamnist_224.npz"
BEST_MODEL_PATH = BASE_DIR / "bpnn_best_model.keras"
ARTIFACTS_PATH = BASE_DIR / "bpnn_artifacts.json"

CLASS_LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "Model 1",
        "hidden_layers": [16],
        "architecture": "16 -> 16 -> 5",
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
        "architecture": "16 -> 32 -> 16 -> 5",
        "learning_rate": 0.001,
        "max_epochs": 150,
        "batch_size": 16,
        "optimizer": "Adam",
        "hidden_activation": "ReLU",
        "output_activation": "Softmax",
    },
    {
        "name": "Model 3",
        "hidden_layers": [32, 16, 8],
        "architecture": "16 -> 32 -> 16 -> 8 -> 5",
        "learning_rate": 0.0005,
        "max_epochs": 200,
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
        expected_shape = bool(imgs.ndim == 4 and tuple(imgs.shape[1:]) == (224, 224, 3))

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
            "shape_valid": expected_shape,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "constant_or_blank_count": constant_images,
            "within_split_duplicates": dup_within,
        }

    report["cross_split_exact_duplicates"] = cross_split_dups
    return report


def augment_training_images(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create 2x augmented variations from training images only (total 3x = 3,240 images):
    random rotation (-15..+15 deg), horizontal flip (50%), and brightness scaling (0.85..1.15).
    Validation and Test splits are NEVER augmented.
    """
    rng = np.random.default_rng(seed)
    n = len(train_images)
    aug1 = np.empty_like(train_images, dtype=np.uint8)
    aug2 = np.empty_like(train_images, dtype=np.uint8)

    h, w = train_images.shape[1], train_images.shape[2]
    center = (w / 2.0, h / 2.0)

    for out_arr in (aug1, aug2):
        for i in range(n):
            img = train_images[i]
            angle = float(rng.uniform(-15.0, 15.0))
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                img,
                rot_mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            if rng.random() < 0.5:
                rotated = cv2.flip(rotated, 1)

            brightness = float(rng.uniform(0.85, 1.15))
            adjusted = np.clip(rotated.astype(np.float32) * brightness, 0.0, 255.0).astype(np.uint8)
            out_arr[i] = adjusted

    combined_imgs = np.concatenate([train_images.astype(np.uint8), aug1, aug2], axis=0)
    combined_lbls = np.concatenate([train_labels, train_labels, train_labels], axis=0)
    return combined_imgs, combined_lbls


def compute_balanced_class_weights(y_train: np.ndarray, num_classes: int = 5) -> Dict[int, float]:
    counts = np.bincount(y_train.astype(np.int64), minlength=num_classes)
    total = float(len(y_train))
    return {
        cid: round(float(total / (num_classes * max(int(counts[cid]), 1))), 6)
        for cid in range(num_classes)
    }


def build_bpnn_model(
    hidden_layers: List[int],
    learning_rate: float,
    input_dim: int = 16,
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


def run_preprocessing_study(
    train_images: np.ndarray,
    y_train: np.ndarray,
    val_images: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[List[Dict[str, Any]], bool, bool]:
    """Compare Raw vs Median vs CLAHE vs Median+CLAHE on Train/Val using Model 2."""
    combos = [
        ("Raw (Normalisasi saja)", False, False),
        ("Median Filter 3x3", True, False),
        ("CLAHE (LAB)", False, True),
        ("Median Filter + CLAHE", True, True),
    ]
    class_weights = compute_balanced_class_weights(y_train)
    study_results: List[Dict[str, Any]] = []

    best_tuple = (True, True)
    best_score = (-1.0, -1.0)

    for label, use_median, use_clahe in combos:
        set_all_seeds(SEED)
        keras.backend.clear_session()

        t0 = time.perf_counter()
        X_tr_raw = extract_features_batch(train_images, use_median=use_median, use_clahe=use_clahe)
        X_va_raw = extract_features_batch(val_images, use_median=use_median, use_clahe=use_clahe)
        mean, std = fit_scaler(X_tr_raw)
        X_tr = transform_scaler(X_tr_raw, mean, std)
        X_va = transform_scaler(X_va_raw, mean, std)

        model = build_bpnn_model(
            hidden_layers=[32, 16],
            learning_rate=0.001,
            model_tag="prep_probe",
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=25,
            restore_best_weights=True,
        )
        hist = model.fit(
            X_tr,
            y_train,
            validation_data=(X_va, y_val),
            epochs=150,
            batch_size=16,
            class_weight=class_weights,
            callbacks=[early_stop],
            verbose=0,
        )
        val_prob = model.predict(X_va, batch_size=32, verbose=0)
        val_metrics = evaluate_predictions(y_val, val_prob)
        elapsed_s = round(time.perf_counter() - t0, 2)

        entry = {
            "label": label,
            "use_median": use_median,
            "use_clahe": use_clahe,
            "epochs_ran": len(hist.history["loss"]),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_auc": val_metrics["macro_auc"],
            "elapsed_sec": elapsed_s,
        }
        study_results.append(entry)
        score = (val_metrics["macro_f1"], val_metrics["accuracy"])
        if score > best_score:
            best_score = score
            best_tuple = (use_median, use_clahe)

    return study_results, best_tuple[0], best_tuple[1]


def main() -> None:
    if not NPZ_PATH.exists():
        raise FileNotFoundError(f"Dataset '{NPZ_PATH}' tidak ditemukan.")

    set_all_seeds(SEED)
    t_start = time.perf_counter()

    data = np.load(NPZ_PATH)
    train_images = data["train_images"].astype(np.uint8)
    y_train = data["train_labels"].ravel().astype(np.int64)
    val_images = data["val_images"].astype(np.uint8)
    y_val = data["val_labels"].ravel().astype(np.int64)
    test_images = data["test_images"].astype(np.uint8)
    y_test = data["test_labels"].ravel().astype(np.int64)

    print(f"Dataset loaded: train={len(train_images)}, val={len(val_images)}, test={len(test_images)}")
    cleaning_report = inspect_data_cleaning(train_images, val_images, test_images)
    print("Data cleaning report:", json.dumps(cleaning_report))

    print("\nRunning preprocessing ablation study (Stages 9-10 on Train/Val)...")
    prep_study, best_use_median, best_use_clahe = run_preprocessing_study(
        train_images, y_train, val_images, y_val
    )
    for row in prep_study:
        print(
            f"  - {row['label']}: Val Acc={row['val_accuracy']}%, "
            f"Val Macro F1={row['val_macro_f1']}%, Val AUC={row['val_macro_auc']}"
        )
    print(f"Selected preprocessing: use_median={best_use_median}, use_clahe={best_use_clahe}")

    print("\nAugmenting training images (Stage 11: 1,080 -> 3,240)...")
    train_aug_imgs, y_train_aug = augment_training_images(train_images, y_train, seed=SEED)

    t_feat = time.perf_counter()
    X_train_raw = extract_features_batch(
        train_aug_imgs, use_median=best_use_median, use_clahe=best_use_clahe
    )
    X_val_raw = extract_features_batch(
        val_images, use_median=best_use_median, use_clahe=best_use_clahe
    )
    X_test_raw = extract_features_batch(
        test_images, use_median=best_use_median, use_clahe=best_use_clahe
    )
    feat_sec = round(time.perf_counter() - t_feat, 2)
    print(f"Extracted 16 features for {len(X_train_raw) + len(X_val_raw) + len(X_test_raw)} images in {feat_sec}s")

    scaler_mean, scaler_std = fit_scaler(X_train_raw)
    X_train = transform_scaler(X_train_raw, scaler_mean, scaler_std)
    X_val = transform_scaler(X_val_raw, scaler_mean, scaler_std)
    X_test = transform_scaler(X_test_raw, scaler_mean, scaler_std)

    class_weights = compute_balanced_class_weights(y_train_aug)
    print("Balanced class weights:", class_weights)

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
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=25,
            restore_best_weights=True,
        )
        history = model.fit(
            X_train,
            y_train_aug,
            validation_data=(X_val, y_val),
            epochs=cfg["max_epochs"],
            batch_size=cfg["batch_size"],
            class_weight=class_weights,
            callbacks=[early_stop],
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
            f"epochs={epochs_ran}/{cfg['max_epochs']} (best={best_val_epoch}) | params={total_params}"
        )
        print(
            f"  VAL : Acc={val_metrics['accuracy']}% | Macro F1={val_metrics['macro_f1']}% | "
            f"Precision={val_metrics['macro_precision']}% | Recall={val_metrics['macro_recall']}% | "
            f"AUC={val_metrics['macro_auc']}"
        )
        print(
            f"  TEST: Acc={test_metrics['accuracy']}% | Macro F1={test_metrics['macro_f1']}% | "
            f"Precision={test_metrics['macro_precision']}% | Recall={test_metrics['macro_recall']}% | "
            f"AUC={test_metrics['macro_auc']} | Pred counts={test_metrics['predicted_class_counts']}"
        )

        # Clean old model reference only if superseded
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
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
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
            "use_median": best_use_median,
            "use_clahe": best_use_clahe,
            "glcm_levels": 32,
            "glcm_angles_deg": [0, 45, 90, 135],
            "glcm_distance": 1,
            "study_results": prep_study,
        },
        "data_cleaning": cleaning_report,
        "augmentation": {
            "train_original": int(len(train_images)),
            "train_augmented": int(len(train_aug_imgs)),
            "val_count": int(len(val_images)),
            "test_count": int(len(test_images)),
            "operations": ["Rotasi +-15 deg", "Horizontal Flip (p=0.5)", "Brightness 0.85x-1.15x"],
        },
        "class_weights": class_weights,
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
        f"and '{ARTIFACTS_PATH.name}' in {artifacts['total_pipeline_seconds']}s"
    )


if __name__ == "__main__":
    main()
