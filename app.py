import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LOCAL_NPZ_PATH = BASE_DIR / "retinamnist_224.npz"

DEFAULT_MODEL_NAME = "mobilenetv2_retinamnist_best.keras"
RAW_MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_NAME)
MODEL_PATH = Path(RAW_MODEL_PATH) if Path(RAW_MODEL_PATH).is_absolute() else (BASE_DIR / RAW_MODEL_PATH)

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB per image
MAX_BATCH_FILES = 50
MAX_NPZ_BYTES = 250 * 1024 * 1024  # 250 MB for .npz dataset uploads
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

CLASS_INFO: List[Dict[str, Any]] = [
    {
        "id": 0,
        "label": "No DR",
        "indonesian_label": "Tidak Ada Retinopati Diabetik",
        "severity_level": "Normal (Tahap 0)",
        "badge_color": "#16a34a",
        "clinical_summary": (
            "Tidak terdeteksi tanda retinopati diabetik pada citra fundus retina. "
            "Struktur pembuluh darah dan area retina tampak bersih tanpa mikroaneurisma atau perdarahan yang menonjol."
        ),
        "recommendation": (
            "Tetap lakukan kontrol gula darah secara rutin dan pemeriksaan mata berkala minimal 1 kali setahun."
        ),
    },
    {
        "id": 1,
        "label": "Mild",
        "indonesian_label": "Retinopati Diabetik Ringan",
        "severity_level": "Ringan (Tahap 1)",
        "badge_color": "#65a30d",
        "clinical_summary": (
            "Terindikasi perubahan awal pada retina berupa kemungkinan mikroaneurisma ringan "
            "(pembengkakan kecil pada pembuluh darah kapiler retina)."
        ),
        "recommendation": (
            "Disarankan pemeriksaan lanjutan oleh dokter spesialis mata serta pengelolaan ketat kadar glukosa darah, tekanan darah, dan kolesterol."
        ),
    },
    {
        "id": 2,
        "label": "Moderate",
        "indonesian_label": "Retinopati Diabetik Sedang",
        "severity_level": "Sedang (Tahap 2)",
        "badge_color": "#d97706",
        "clinical_summary": (
            "Terindikasi gangguan pembuluh darah retina tingkat menengah, seperti perdarahan titik/bercak, "
            "eksudat keras, atau penyumbatan kapiler yang lebih jelas."
        ),
        "recommendation": (
            "Segera jadwalkan konsultasi dengan dokter spesialis mata (oftalmologis) dalam waktu dekat untuk pemantauan lebih intensif."
        ),
    },
    {
        "id": 3,
        "label": "Severe",
        "indonesian_label": "Retinopati Diabetik Parah",
        "severity_level": "Parah (Tahap 3)",
        "badge_color": "#ea580c",
        "clinical_summary": (
            "Terindikasi kerusakan pembuluh darah retina yang luas di beberapa kuadran sehingga suplai oksigen "
            "ke jaringan retina menurun signifikan dan berisiko berkembang ke tahap proliferatif."
        ),
        "recommendation": (
            "Perlu rujukan segera ke dokter spesialis mata untuk evaluasi klinis menyeluruh dan pertimbangan terapi pencegahan komplikasi."
        ),
    },
    {
        "id": 4,
        "label": "Proliferative DR",
        "indonesian_label": "Retinopati Diabetik Proliferatif",
        "severity_level": "Kritis (Tahap 4)",
        "badge_color": "#dc2626",
        "clinical_summary": (
            "Terindikasi tahap lanjut (proliferatif) yang ditandai pertumbuhan pembuluh darah baru abnormal "
            "yang rapuh dan berisiko tinggi menimbulkan perdarahan vitreus atau ablasi retina."
        ),
        "recommendation": (
            "Segera lakukan pemeriksaan darurat/prioritas ke dokter spesialis mata (retina) untuk penanganan medis lanjut seperti fotokoagulasi laser atau terapi anti-VEGF."
        ),
    },
]

_model_state: Dict[str, Any] = {
    "model": None,
    "loaded": False,
    "tensorflow_available": False,
    "load_error": None,
}
_dataset_overview_cache: Optional[Dict[str, Any]] = None
_local_eval_cache: Optional[Dict[str, Any]] = None


def try_load_model() -> Dict[str, Any]:
    """Load the Keras MobileNetV2 model lazily without crashing server startup."""
    global _local_eval_cache
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras

        _model_state["tensorflow_available"] = True
    except ImportError:
        _model_state["model"] = None
        _model_state["loaded"] = False
        _model_state["tensorflow_available"] = False
        _model_state["load_error"] = (
            "Library 'tensorflow' belum terinstal di environment Python saat ini. "
            "Jalankan 'pip install tensorflow' terlebih dahulu."
        )
        return get_health_payload()

    if not MODEL_PATH.exists():
        _model_state["model"] = None
        _model_state["loaded"] = False
        _model_state["load_error"] = (
            f"File model '{MODEL_PATH.name}' belum ditemukan di '{MODEL_PATH.parent}'. "
            "Salin file hasil training dari Google Colab ke folder project lalu klik 'Muat Ulang Model'."
        )
        return get_health_payload()

    try:
        loaded_model = keras.models.load_model(str(MODEL_PATH), compile=False)
        _model_state["model"] = loaded_model
        _model_state["loaded"] = True
        _model_state["load_error"] = None
        _local_eval_cache = None
    except Exception as exc:
        _model_state["model"] = None
        _model_state["loaded"] = False
        _model_state["load_error"] = f"Gagal memuat model '{MODEL_PATH.name}': {exc}"

    return get_health_payload()


def get_health_payload() -> Dict[str, Any]:
    model_exists = MODEL_PATH.exists()
    loaded = bool(_model_state["loaded"])
    tf_ok = bool(_model_state["tensorflow_available"])

    if loaded:
        message = f"Model '{MODEL_PATH.name}' aktif dan siap melakukan klasifikasi."
    elif _model_state["load_error"]:
        message = _model_state["load_error"]
    elif not model_exists:
        message = f"Menunggu file model '{MODEL_PATH.name}' di '{MODEL_PATH.parent}'."
    else:
        message = "Model belum dimuat."

    return {
        "status": "ready" if loaded else "model_unavailable",
        "model_loaded": loaded,
        "model_path": str(MODEL_PATH),
        "model_filename": MODEL_PATH.name,
        "model_file_exists": model_exists,
        "tensorflow_available": tf_ok,
        "local_npz_exists": LOCAL_NPZ_PATH.exists(),
        "tta_enabled": True,
        "tta_views": 4,
        "load_error": _model_state["load_error"],
        "message": message,
    }


def ensure_model_loaded() -> Any:
    if not _model_state["loaded"]:
        try_load_model()

    if not _model_state["loaded"] or _model_state["model"] is None:
        health = get_health_payload()
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "message": health["message"],
                "tensorflow_available": health["tensorflow_available"],
                "model_file_exists": health["model_file_exists"],
                "model_filename": health["model_filename"],
            },
        )
    return _model_state["model"]


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes, convert to RGB, resize to 224x224, and return float32 [0, 255] array.
    Pixel scaling to [-1, 1] is handled inside the saved MobileNetV2 Keras model via layers.Rescaling.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            return np.asarray(rgb_img, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="File yang diunggah bukan gambar yang valid atau rusak.",
        ) from exc


def preprocess_image_array(arr: np.ndarray) -> np.ndarray:
    """Normalize a single numpy image array (H, W) or (H, W, C) to float32 (224, 224, 3) in [0, 255]."""
    img_arr = np.asarray(arr)
    if img_arr.ndim == 2:
        img_arr = np.stack([img_arr] * 3, axis=-1)
    elif img_arr.ndim == 3 and img_arr.shape[-1] == 1:
        img_arr = np.repeat(img_arr, 3, axis=-1)
    elif img_arr.ndim == 3 and img_arr.shape[-1] == 4:
        img_arr = img_arr[:, :, :3]

    if img_arr.dtype != np.uint8:
        max_val = float(np.max(img_arr)) if img_arr.size else 0.0
        if max_val <= 1.0:
            img_arr = np.clip(img_arr * 255.0, 0, 255).astype(np.uint8)
        else:
            img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)

    if img_arr.shape[:2] != (224, 224):
        with Image.fromarray(img_arr) as pil_img:
            pil_img = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            return np.asarray(pil_img, dtype=np.float32)

    return img_arr.astype(np.float32)


def compute_rgb_stats(img_arr: np.ndarray, bins: int = 32) -> Dict[str, Any]:
    """Compute per-channel RGB mean/std and intensity histograms (0..255) for Colab-style EDA."""
    arr = np.clip(np.asarray(img_arr, dtype=np.float32), 0.0, 255.0)
    mean_255 = [round(float(x), 2) for x in arr.mean(axis=(0, 1))]
    std_255 = [round(float(x), 2) for x in arr.std(axis=(0, 1))]
    mean_norm = [round(x / 255.0, 4) for x in mean_255]
    std_norm = [round(x / 255.0, 4) for x in std_255]

    hist_r = np.histogram(arr[:, :, 0], bins=bins, range=(0, 256))[0].tolist()
    hist_g = np.histogram(arr[:, :, 1], bins=bins, range=(0, 256))[0].tolist()
    hist_b = np.histogram(arr[:, :, 2], bins=bins, range=(0, 256))[0].tolist()

    return {
        "mean_255": mean_255,
        "std_255": std_255,
        "mean_norm": mean_norm,
        "std_norm": std_norm,
        "bins": bins,
        "r": [int(v) for v in hist_r],
        "g": [int(v) for v in hist_g],
        "b": [int(v) for v in hist_b],
    }


def array_to_jpeg_data_uri(arr_float32: np.ndarray, size: int = 160) -> str:
    """Encode a (224, 224, 3) float32 [0..255] image into a compact JPEG data URI for dashboard rendering."""
    uint8_img = np.clip(arr_float32, 0, 255).astype(np.uint8)
    with Image.fromarray(uint8_img) as pil_img:
        if size and pil_img.size != (size, size):
            pil_img = pil_img.resize((size, size), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_gradcam_lut() -> np.ndarray:
    """Build 256-entry RGBA Jet/Medical colormap LUT with smooth transparency on low activations."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        r = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 3.0)))
        g = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 2.0)))
        b = max(0.0, min(1.0, 1.5 - abs(4.0 * t - 1.0)))
        alpha = 0.0 if t < 0.08 else (min(1.0, (t - 0.08) / 0.92) ** 0.75) * 235.0
        lut[i] = [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(alpha))]
    return lut


_GRADCAM_LUT_RGBA = _build_gradcam_lut()


def _describe_focus_region(cam_7x7: np.ndarray) -> str:
    peak_idx = int(np.argmax(cam_7x7))
    r, c = divmod(peak_idx, cam_7x7.shape[1])
    if 2 <= r <= 4 and 2 <= c <= 4:
        return "Tengah / Makula"
    if r <= 3 and c <= 3:
        return "Kuadran Kiri Atas"
    if r <= 3:
        return "Kuadran Kanan Atas"
    if c <= 3:
        return "Kuadran Kiri Bawah"
    return "Kuadran Kanan Bawah"


def compute_gradcam_batch(
    batch_arr: np.ndarray,
    target_classes: List[int],
    batch_size: int = 32,
) -> List[Optional[Dict[str, Any]]]:
    """Compute Grad-CAM RGBA heatmaps and overlays for (N, 224, 224, 3) float32 [0..255] images."""
    import tensorflow as tf

    model = ensure_model_loaded()
    try:
        rescale_layer = model.get_layer("mobilenetv2_rescale")
        base_model = model.get_layer("mobilenetv2_1.00_224")
        gap_layer = model.get_layer("global_avg_pool")
        dense_layer = model.get_layer("dense_128")
        pred_layer = model.get_layer("predictions")
    except ValueError:
        return [None] * len(batch_arr)

    n = len(batch_arr)
    feat_chunks = []
    for start in range(0, n, batch_size):
        chunk = tf.convert_to_tensor(batch_arr[start : start + batch_size], dtype=tf.float32)
        scaled = rescale_layer(chunk)
        feats = base_model(scaled, training=False)
        feat_chunks.append(feats.numpy())
    conv_features = np.concatenate(feat_chunks, axis=0)

    gradcams: List[Optional[Dict[str, Any]]] = []
    has_kernel = hasattr(pred_layer, "kernel") and hasattr(pred_layer, "bias")

    for i in range(n):
        target_cls = int(target_classes[i])
        feat_tensor = tf.convert_to_tensor(conv_features[i : i + 1], dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(feat_tensor)
            x = gap_layer(feat_tensor)
            x = dense_layer(x)
            logits = (tf.matmul(x, pred_layer.kernel) + pred_layer.bias) if has_kernel else pred_layer(x)
            class_score = logits[0, target_cls]

        grads = tape.gradient(class_score, feat_tensor)
        if grads is None:
            gradcams.append(None)
            continue

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(feat_tensor[0] * pooled_grads, axis=-1).numpy()
        cam = np.maximum(cam, 0.0)
        max_val = float(np.max(cam))
        cam_norm = (cam / max_val) if max_val > 1e-8 else np.zeros_like(cam)

        focus_region = _describe_focus_region(cam_norm)

        cam_u8 = np.clip(cam_norm * 255.0, 0, 255).astype(np.uint8)
        with Image.fromarray(cam_u8, mode="L") as cam_pil:
            cam_224 = np.asarray(cam_pil.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)

        high_activation_pct = round(float(np.mean(cam_224 >= 128)) * 100.0, 1)
        rgba_heat = _GRADCAM_LUT_RGBA[cam_224]

        # Encode RGBA heatmap PNG (supports real-time opacity slider in frontend)
        with Image.fromarray(rgba_heat, mode="RGBA") as heat_pil:
            png_buf = io.BytesIO()
            heat_pil.save(png_buf, format="PNG")
            heatmap_url = "data:image/png;base64," + base64.b64encode(png_buf.getvalue()).decode("ascii")

            # Also produce pre-composited JPEG overlay (55% alpha blend)
            base_rgb = np.clip(batch_arr[i], 0, 255).astype(np.uint8)
            with Image.fromarray(base_rgb, mode="RGB").convert("RGBA") as base_rgba:
                overlay_rgba = rgba_heat.copy()
                overlay_rgba[:, :, 3] = (overlay_rgba[:, :, 3].astype(np.float32) * 0.65).astype(np.uint8)
                with Image.fromarray(overlay_rgba, mode="RGBA") as ov_pil:
                    blended = Image.alpha_composite(base_rgba, ov_pil).convert("RGB")
                    jpg_buf = io.BytesIO()
                    blended.save(jpg_buf, format="JPEG", quality=88)
                    overlay_url = "data:image/jpeg;base64," + base64.b64encode(jpg_buf.getvalue()).decode("ascii")

        gradcams.append(
            {
                "heatmap_url": heatmap_url,
                "overlay_url": overlay_url,
                "focus_region": focus_region,
                "high_activation_pct": high_activation_pct,
                "target_class": target_cls,
                "target_label": CLASS_INFO[target_cls]["label"],
            }
        )

    return gradcams


def _forward_in_chunks(model: Any, arr: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Run forward pass in chunks to keep memory usage bounded."""
    n = len(arr)
    if n <= batch_size:
        return np.asarray(model(arr, training=False), dtype=np.float64)
    chunks = [
        np.asarray(model(arr[start : start + batch_size], training=False), dtype=np.float64)
        for start in range(0, n, batch_size)
    ]
    return np.vstack(chunks)


def run_batch_inference(
    batch_arr: np.ndarray,
    batch_size: int = 32,
    use_tta: bool = True,
) -> Tuple[np.ndarray, float]:
    """Run vectorized MobileNetV2 inference (with optional 4-view TTA) on (N, 224, 224, 3) float32 [0..255]."""
    model = ensure_model_loaded()
    t0 = time.perf_counter()

    if use_tta:
        views = (
            batch_arr,
            batch_arr[:, :, ::-1, :],
            batch_arr[:, ::-1, :, :],
            batch_arr[:, ::-1, ::-1, :],
        )
        probs = sum(_forward_in_chunks(model, view, batch_size=batch_size) for view in views) / len(views)
    else:
        probs = _forward_in_chunks(model, batch_arr, batch_size=batch_size)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = np.divide(probs, row_sums, out=probs, where=row_sums > 0)
    return probs, total_ms


def build_prediction_item(
    probs_row: np.ndarray,
    source_name: str,
    inference_ms: float,
    true_class: Optional[int] = None,
    thumbnail_url: Optional[str] = None,
    rgb_stats: Optional[Dict[str, Any]] = None,
    gradcam: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pred_idx = int(np.argmax(probs_row))
    pred_info = CLASS_INFO[pred_idx]
    confidence = round(float(probs_row[pred_idx]) * 100.0, 2)

    probabilities_detail = [
        {
            "class_id": cls["id"],
            "label": cls["label"],
            "indonesian_label": cls["indonesian_label"],
            "severity_level": cls["severity_level"],
            "badge_color": cls["badge_color"],
            "probability": round(float(probs_row[cls["id"]]) * 100.0, 2),
        }
        for cls in CLASS_INFO
    ]

    item: Dict[str, Any] = {
        "source_name": source_name,
        "predicted_class": pred_idx,
        "label": pred_info["label"],
        "indonesian_label": pred_info["indonesian_label"],
        "severity_level": pred_info["severity_level"],
        "badge_color": pred_info["badge_color"],
        "confidence": confidence,
        "inference_ms": inference_ms,
        "clinical_summary": pred_info["clinical_summary"],
        "recommendation": pred_info["recommendation"],
        "probabilities": probabilities_detail,
    }

    if thumbnail_url is not None:
        item["thumbnail_url"] = thumbnail_url

    if rgb_stats is not None:
        item["rgb_stats"] = rgb_stats

    if gradcam is not None:
        item["gradcam"] = gradcam

    if true_class is not None and 0 <= int(true_class) < len(CLASS_INFO):
        tc = int(true_class)
        item["true_class"] = tc
        item["true_label"] = CLASS_INFO[tc]["label"]
        item["is_correct"] = pred_idx == tc

    return item


def summarize_batch_results(results: List[Dict[str, Any]], total_ms: float) -> Dict[str, Any]:
    total = len(results)
    class_counts = {str(c["id"]): 0 for c in CLASS_INFO}
    dr_positive_count = 0
    conf_sum = 0.0
    correct_count = 0
    labeled_count = 0

    for item in results:
        cid = item["predicted_class"]
        class_counts[str(cid)] += 1
        if cid > 0:
            dr_positive_count += 1
        conf_sum += float(item["confidence"])
        if "is_correct" in item:
            labeled_count += 1
            if item["is_correct"]:
                correct_count += 1

    summary: Dict[str, Any] = {
        "total": total,
        "class_counts": class_counts,
        "dr_positive_count": dr_positive_count,
        "dr_positive_pct": round((dr_positive_count / total) * 100.0, 1) if total else 0.0,
        "avg_confidence": round(conf_sum / total, 2) if total else 0.0,
        "total_inference_ms": total_ms,
        "avg_ms_per_image": round(total_ms / total, 2) if total else 0.0,
    }
    if labeled_count > 0:
        summary["labeled_count"] = labeled_count
        summary["correct_count"] = correct_count
        summary["batch_accuracy"] = round((correct_count / labeled_count) * 100.0, 2)
    return summary


def run_npz_bytes_prediction(
    raw_bytes: bytes,
    split: str = "test",
    limit: int = 20,
    filename: str = "dataset.npz",
) -> Dict[str, Any]:
    """Extract images (and optional labels) from an uploaded .npz dataset and run batch MobileNetV2 inference."""
    split_key = split.strip().lower()
    if split_key not in {"train", "val", "test"}:
        raise HTTPException(status_code=400, detail="Parameter split harus 'train', 'val', atau 'test'.")

    clamped_limit = max(1, min(int(limit), 100))

    try:
        npz_data = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File .npz tidak dapat dibaca: {exc}") from exc

    available_keys = list(npz_data.files)
    img_key = f"{split_key}_images"
    lbl_key = f"{split_key}_labels"

    if img_key not in available_keys:
        # Fallback to first 4D array in custom .npz files
        fallback_img_keys = [k for k in available_keys if npz_data[k].ndim == 4]
        if not fallback_img_keys:
            raise HTTPException(
                status_code=400,
                detail=f"Key '{img_key}' atau array citra 4D tidak ditemukan dalam {filename}. Keys: {available_keys}",
            )
        img_key = fallback_img_keys[0]
        lbl_key = lbl_key if lbl_key in available_keys else ""

    images_raw = npz_data[img_key]
    total_in_split = int(len(images_raw))
    if total_in_split == 0:
        raise HTTPException(status_code=400, detail=f"Array '{img_key}' kosong.")

    take_n = min(clamped_limit, total_in_split)
    labels_raw = npz_data[lbl_key].ravel() if lbl_key and lbl_key in available_keys else None

    batch_list = [preprocess_image_array(images_raw[i]) for i in range(take_n)]
    batch_arr = np.stack(batch_list, axis=0)

    probs, total_ms = run_batch_inference(batch_arr)
    avg_ms = round(total_ms / take_n, 2)
    pred_classes = np.argmax(probs, axis=1).tolist()
    try:
        gradcams = compute_gradcam_batch(batch_arr, pred_classes, batch_size=32)
    except Exception:
        gradcams = [None] * take_n

    results: List[Dict[str, Any]] = []
    for i in range(take_n):
        true_cls = int(labels_raw[i]) if labels_raw is not None and i < len(labels_raw) else None
        thumb = array_to_jpeg_data_uri(batch_arr[i], size=160)
        results.append(
            build_prediction_item(
                probs_row=probs[i],
                source_name=f"{filename} [{split_key} #{i}]",
                inference_ms=avg_ms,
                true_class=true_cls,
                thumbnail_url=thumb,
                rgb_stats=compute_rgb_stats(batch_arr[i]),
                gradcam=gradcams[i],
            )
        )

    return {
        "dataset_filename": filename,
        "split": split_key,
        "total_in_split": total_in_split,
        "processed_count": take_n,
        "summary": summarize_batch_results(results, total_ms),
        "results": results,
    }


def compute_binary_roc(
    y_true_bin: np.ndarray,
    y_score: np.ndarray,
    max_points: int = 60,
) -> Tuple[List[float], List[float], float]:
    """Compute binary ROC curve (FPR, TPR) and AUC using pure NumPy."""
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    pos_total = int(np.sum(y_true_bin == 1))
    neg_total = int(np.sum(y_true_bin == 0))
    if pos_total == 0 or neg_total == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]
    score_sorted = y_score[order]

    # Group tied scores so ROC steps match standard sklearn behavior
    distinct_mask = np.r_[np.diff(score_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[distinct_mask].astype(np.float64)
    fps = np.cumsum(1 - y_sorted)[distinct_mask].astype(np.float64)

    tpr = np.r_[0.0, tps / pos_total]
    fpr = np.r_[0.0, fps / neg_total]

    roc_auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))

    if len(fpr) > max_points:
        indices = np.unique(np.linspace(0, len(fpr) - 1, max_points, dtype=int))
        fpr = fpr[indices]
        tpr = tpr[indices]

    return (
        [round(float(x), 4) for x in fpr],
        [round(float(y), 4) for y in tpr],
        round(roc_auc, 4),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 5,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute multi-class classification metrics, ROC-AUC, & QWK using pure NumPy."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    total = len(y_true)

    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True).astype(np.float64), 1.0)
    cm_normalized = np.round((cm.astype(np.float64) / row_sums) * 100.0, 1)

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
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(np.sum(f1 * support) / total) if total else 0.0

    # Quadratic Weighted Kappa (QWK)
    idx = np.arange(num_classes, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / ((num_classes - 1) ** 2)
    hist_true = cm.sum(axis=1).astype(np.float64)
    hist_pred = cm.sum(axis=0).astype(np.float64)
    expected = np.outer(hist_true, hist_pred) / total if total else np.zeros_like(w)
    denom = float(np.sum(w * expected))
    qwk = 1.0 - (float(np.sum(w * cm)) / denom) if denom > 0 else 0.0

    per_class = []
    for cid in range(num_classes):
        per_class.append(
            {
                "class_id": cid,
                "label": CLASS_INFO[cid]["label"],
                "badge_color": CLASS_INFO[cid]["badge_color"],
                "precision": round(float(precision[cid]) * 100.0, 2),
                "recall": round(float(recall[cid]) * 100.0, 2),
                "f1": round(float(f1[cid]) * 100.0, 2),
                "support": int(support[cid]),
            }
        )

    result: Dict[str, Any] = {
        "total_samples": int(total),
        "accuracy": round(accuracy * 100.0, 2),
        "balanced_accuracy": round(balanced_accuracy * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "weighted_f1": round(weighted_f1 * 100.0, 2),
        "qwk": round(qwk, 4),
        "confusion_matrix": cm.tolist(),
        "cm_normalized": cm_normalized.tolist(),
        "per_class": per_class,
    }

    if y_prob is not None:
        roc_curves = []
        aucs = []
        for cid in range(num_classes):
            fpr_pts, tpr_pts, auc_val = compute_binary_roc((y_true == cid).astype(np.int64), y_prob[:, cid])
            aucs.append(auc_val)
            roc_curves.append(
                {
                    "class_id": cid,
                    "label": CLASS_INFO[cid]["label"],
                    "badge_color": CLASS_INFO[cid]["badge_color"],
                    "auc": auc_val,
                    "fpr": fpr_pts,
                    "tpr": tpr_pts,
                }
            )
        aucs_arr = np.asarray(aucs, dtype=np.float64)
        result["roc_curves"] = roc_curves
        result["macro_auc"] = round(float(np.mean(aucs_arr)), 4)
        result["weighted_auc"] = round(float(np.sum(aucs_arr * support) / total), 4) if total else 0.0

    return result


def compute_dataset_overview() -> Dict[str, Any]:
    global _dataset_overview_cache
    if _dataset_overview_cache is not None:
        return _dataset_overview_cache

    if not LOCAL_NPZ_PATH.exists():
        return {
            "available": False,
            "filename": LOCAL_NPZ_PATH.name,
            "message": f"File lokal '{LOCAL_NPZ_PATH.name}' tidak ditemukan.",
        }

    data = np.load(LOCAL_NPZ_PATH)
    splits_summary = {}
    total_samples = 0
    for split_name, key in [("train", "train_labels"), ("val", "val_labels"), ("test", "test_labels")]:
        if key in data.files:
            lbls = data[key].ravel().astype(np.int64)
            counts = [int(np.sum(lbls == cid)) for cid in range(len(CLASS_INFO))]
            splits_summary[split_name] = {
                "count": int(len(lbls)),
                "class_counts": counts,
            }
            total_samples += int(len(lbls))

    rgb_summary = None
    if "train_images" in data.files:
        tr_imgs = data["train_images"]
        mean_255 = [round(float(x), 2) for x in tr_imgs.mean(axis=(0, 1, 2))]
        std_255 = [round(float(x), 2) for x in tr_imgs.std(axis=(0, 1, 2))]
        rgb_summary = {
            "mean_255": mean_255,
            "std_255": std_255,
            "mean_norm": [round(x / 255.0, 4) for x in mean_255],
            "std_norm": [round(x / 255.0, 4) for x in std_255],
        }

    _dataset_overview_cache = {
        "available": True,
        "filename": LOCAL_NPZ_PATH.name,
        "size_mb": round(LOCAL_NPZ_PATH.stat().st_size / (1024 ** 2), 2),
        "total_samples": total_samples,
        "image_shape": [224, 224, 3],
        "classes": [{"id": c["id"], "label": c["label"], "badge_color": c["badge_color"]} for c in CLASS_INFO],
        "splits": splits_summary,
        "rgb_stats": rgb_summary,
    }
    return _dataset_overview_cache


def evaluate_local_test_set() -> Dict[str, Any]:
    global _local_eval_cache
    if _local_eval_cache is not None:
        return _local_eval_cache

    if not LOCAL_NPZ_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset lokal '{LOCAL_NPZ_PATH.name}' tidak ditemukan untuk evaluasi test set.",
        )

    data = np.load(LOCAL_NPZ_PATH)
    test_images = data["test_images"].astype(np.float32)
    test_labels = data["test_labels"].ravel().astype(np.int64)

    probs, total_ms = run_batch_inference(test_images, batch_size=32, use_tta=True)
    y_pred = np.argmax(probs, axis=1)

    metrics = compute_metrics(test_labels, y_pred, num_classes=len(CLASS_INFO), y_prob=probs)
    metrics["tta_enabled"] = True
    metrics["tta_views"] = 4
    metrics["inference_ms"] = total_ms
    metrics["avg_ms_per_image"] = round(total_ms / len(test_labels), 2)
    metrics["classes"] = [{"id": c["id"], "label": c["label"], "badge_color": c["badge_color"]} for c in CLASS_INFO]

    # Build 10 stratified sample predictions (2 per true class 0..4) for Colab-style prediction grid
    sample_predictions = []
    for cid in range(len(CLASS_INFO)):
        cls_indices = np.where(test_labels == cid)[0][:2]
        for idx in cls_indices:
            idx_int = int(idx)
            pred_cls = int(y_pred[idx_int])
            sample_predictions.append(
                {
                    "test_index": idx_int,
                    "thumbnail_url": array_to_jpeg_data_uri(test_images[idx_int], size=160),
                    "true_class": cid,
                    "true_label": CLASS_INFO[cid]["label"],
                    "predicted_class": pred_cls,
                    "predicted_label": CLASS_INFO[pred_cls]["label"],
                    "badge_color": CLASS_INFO[pred_cls]["badge_color"],
                    "confidence": round(float(probs[idx_int, pred_cls]) * 100.0, 1),
                    "is_correct": pred_cls == cid,
                }
            )
    metrics["sample_predictions"] = sample_predictions

    _local_eval_cache = metrics
    return _local_eval_cache


app = FastAPI(
    title="RetinaScan AI — Dashboard Klasifikasi Diabetic Retinopathy (MobileNetV2)",
    description="Dashboard & API inferensi tingkat keparahan Diabetic Retinopathy berbasis CNN MobileNetV2.",
    version="2.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def disable_static_asset_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in {"/", "/static/styles.css", "/static/app.js"}:
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.on_event("startup")
def on_startup() -> None:
    try_load_model()


@app.get("/", include_in_schema=False)
def read_root() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Halaman frontend static/index.html tidak ditemukan.")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    if not _model_state["loaded"]:
        return try_load_model()
    return get_health_payload()


@app.post("/api/reload-model")
def reload_model() -> Dict[str, Any]:
    return try_load_model()


@app.get("/api/dataset-overview")
def get_dataset_overview() -> Dict[str, Any]:
    return compute_dataset_overview()


@app.post("/api/evaluate-local-test")
def post_evaluate_local_test() -> Dict[str, Any]:
    return evaluate_local_test_set()


def _validate_image_upload(upload: UploadFile, image_bytes: bytes) -> str:
    filename = upload.filename or "upload.png"
    ext = Path(filename).suffix.lower()
    content_type = (upload.content_type or "").lower()
    if ext and ext not in ALLOWED_EXTENSIONS and not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Format file '{filename}' tidak didukung. Gunakan PNG, JPG, JPEG, WEBP, atau BMP.",
        )
    if not image_bytes:
        raise HTTPException(status_code=400, detail=f"File gambar '{filename}' kosong.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran '{filename}' melebihi batas maksimal 15 MB.",
        )
    return filename


@app.post("/api/predict")
async def predict_single_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    image_bytes = await file.read()
    filename = _validate_image_upload(file, image_bytes)
    img_arr = preprocess_image_bytes(image_bytes)
    batch = np.expand_dims(img_arr, axis=0)

    probs, total_ms = run_batch_inference(batch)
    pred_classes = [int(np.argmax(probs[0]))]
    try:
        gradcam = compute_gradcam_batch(batch, pred_classes, batch_size=1)[0]
    except Exception:
        gradcam = None

    return build_prediction_item(
        probs_row=probs[0],
        source_name=filename,
        inference_ms=total_ms,
        rgb_stats=compute_rgb_stats(img_arr),
        gradcam=gradcam,
    )


@app.post("/api/predict-batch")
async def predict_batch_images(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Harap pilih minimal 1 gambar fundus retina.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Maksimal {MAX_BATCH_FILES} gambar per sekali upload batch.",
        )

    filenames: List[str] = []
    arrays: List[np.ndarray] = []
    for upload in files:
        image_bytes = await upload.read()
        fname = _validate_image_upload(upload, image_bytes)
        filenames.append(fname)
        arrays.append(preprocess_image_bytes(image_bytes))

    batch = np.stack(arrays, axis=0)
    probs, total_ms = run_batch_inference(batch, batch_size=32)
    avg_ms = round(total_ms / len(filenames), 2)
    pred_classes = np.argmax(probs, axis=1).tolist()
    try:
        gradcams = compute_gradcam_batch(batch, pred_classes, batch_size=32)
    except Exception:
        gradcams = [None] * len(filenames)

    results = [
        build_prediction_item(
            probs_row=probs[i],
            source_name=filenames[i],
            inference_ms=avg_ms,
            rgb_stats=compute_rgb_stats(arrays[i]),
            gradcam=gradcams[i],
        )
        for i in range(len(filenames))
    ]

    return {
        "summary": summarize_batch_results(results, total_ms),
        "results": results,
    }


@app.post("/api/predict-npz")
async def predict_npz_dataset(
    file: UploadFile = File(...),
    split: str = Form("test"),
    limit: int = Form(20),
) -> Dict[str, Any]:
    filename = file.filename or "dataset.npz"
    if not filename.lower().endswith(".npz"):
        raise HTTPException(status_code=400, detail="File harus berformat .npz (NumPy archive).")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File .npz kosong.")
    if len(raw_bytes) > MAX_NPZ_BYTES:
        raise HTTPException(status_code=400, detail="Ukuran file .npz melebihi batas maksimal 250 MB.")

    return run_npz_bytes_prediction(raw_bytes=raw_bytes, split=split, limit=limit, filename=filename)
