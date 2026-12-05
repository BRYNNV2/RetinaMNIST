import base64
import io
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

FEATURE_NAMES: List[str] = [
    "rgb_mean_r",
    "rgb_mean_g",
    "rgb_mean_b",
    "rgb_var_r",
    "rgb_var_g",
    "rgb_var_b",
    "hsv_mean_h",
    "hsv_mean_s",
    "hsv_mean_v",
    "hsv_var_h",
    "hsv_var_s",
    "hsv_var_v",
    "glcm_contrast",
    "glcm_correlation",
    "glcm_energy",
    "glcm_homogeneity",
]

FEATURE_LABELS: Dict[str, str] = {
    "rgb_mean_r": "Mean Red (R)",
    "rgb_mean_g": "Mean Green (G)",
    "rgb_mean_b": "Mean Blue (B)",
    "rgb_var_r": "Variance Red (R)",
    "rgb_var_g": "Variance Green (G)",
    "rgb_var_b": "Variance Blue (B)",
    "hsv_mean_h": "Mean Hue (H)",
    "hsv_mean_s": "Mean Saturation (S)",
    "hsv_mean_v": "Mean Value (V)",
    "hsv_var_h": "Variance Hue (H)",
    "hsv_var_s": "Variance Saturation (S)",
    "hsv_var_v": "Variance Value (V)",
    "glcm_contrast": "GLCM Contrast",
    "glcm_correlation": "GLCM Correlation",
    "glcm_energy": "GLCM Energy",
    "glcm_homogeneity": "GLCM Homogeneity",
}

FEATURE_GROUPS: List[str] = [
    "RGB",
    "RGB",
    "RGB",
    "RGB",
    "RGB",
    "RGB",
    "HSV",
    "HSV",
    "HSV",
    "HSV",
    "HSV",
    "HSV",
    "GLCM",
    "GLCM",
    "GLCM",
    "GLCM",
]

_GLCM_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_glcm_grids(levels: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if levels not in _GLCM_CACHE:
        i_idx, j_idx = np.meshgrid(
            np.arange(levels, dtype=np.float64),
            np.arange(levels, dtype=np.float64),
            indexing="ij",
        )
        diff_sq = (i_idx - j_idx) ** 2
        _GLCM_CACHE[levels] = (i_idx, j_idx, diff_sq)
    return _GLCM_CACHE[levels]


def _to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        max_val = float(np.max(arr)) if arr.size else 0.0
        if max_val <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    if arr.shape[:2] != (224, 224):
        arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_LINEAR)

    return arr


def preprocess_for_bpnn(
    img_rgb: np.ndarray,
    use_median: bool = True,
    use_clahe: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply optional noise removal (Median Filter 3x3) and contrast enhancement (LAB CLAHE),
    then produce an 8-bit grayscale image for GLCM texture extraction.
    """
    proc_u8 = _to_uint8_rgb(img_rgb)

    if use_median:
        proc_u8 = cv2.medianBlur(proc_u8, 3)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(proc_u8, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = clahe.apply(l_ch)
        proc_u8 = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    gray_u8 = cv2.cvtColor(proc_u8, cv2.COLOR_RGB2GRAY)
    return proc_u8, gray_u8


def compute_glcm_features(gray_u8: np.ndarray, levels: int = 32) -> Tuple[float, float, float, float]:
    """
    Compute rotation-averaged symmetric GLCM texture features (0, 45, 90, 135 deg, d=1):
    Contrast, Correlation, Energy, and Homogeneity.
    """
    q = np.clip((gray_u8.astype(np.int32) * levels) // 256, 0, levels - 1)
    i_idx, j_idx, diff_sq = _get_glcm_grids(levels)

    pairs = (
        (q[:, :-1], q[:, 1:]),      # 0 deg
        (q[1:, :-1], q[:-1, 1:]),   # 45 deg
        (q[:-1, :], q[1:, :]),      # 90 deg
        (q[:-1, :-1], q[1:, 1:]),   # 135 deg
    )

    contrasts = []
    correlations = []
    energies = []
    homogeneities = []

    for a, b in pairs:
        flat_idx = a.ravel() * levels + b.ravel()
        counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = counts + counts.T
        total = float(sym.sum())
        if total <= 0.0:
            continue
        p = sym / total

        contrast = float(np.sum(p * diff_sq))
        homogeneity = float(np.sum(p / (1.0 + diff_sq)))
        energy = float(np.sqrt(np.sum(p * p)))

        mu_i = float(np.sum(i_idx * p))
        mu_j = float(np.sum(j_idx * p))
        var_i = float(np.sum(((i_idx - mu_i) ** 2) * p))
        var_j = float(np.sum(((j_idx - mu_j) ** 2) * p))
        denom = float(np.sqrt(var_i * var_j))
        correlation = float(np.sum(p * (i_idx - mu_i) * (j_idx - mu_j)) / denom) if denom > 1e-12 else 1.0

        contrasts.append(contrast)
        correlations.append(correlation)
        energies.append(energy)
        homogeneities.append(homogeneity)

    if not contrasts:
        return 0.0, 1.0, 0.0, 1.0

    return (
        float(np.mean(contrasts)),
        float(np.mean(correlations)),
        float(np.mean(energies)),
        float(np.mean(homogeneities)),
    )


def extract_16_features(
    img_rgb: np.ndarray,
    use_median: bool = True,
    use_clahe: bool = True,
    glcm_levels: int = 32,
) -> np.ndarray:
    """
    Extract 16 tabular features from one fundus image:
    6 RGB (mean/variance) + 6 HSV (mean/variance) + 4 GLCM (contrast/correlation/energy/homogeneity).
    """
    proc_u8, gray_u8 = preprocess_for_bpnn(img_rgb, use_median=use_median, use_clahe=use_clahe)

    rgb_norm = proc_u8.astype(np.float32) / 255.0
    rgb_mean = rgb_norm.mean(axis=(0, 1))
    rgb_var = rgb_norm.var(axis=(0, 1))

    hsv_u8 = cv2.cvtColor(proc_u8, cv2.COLOR_RGB2HSV)
    hsv_norm = np.empty_like(hsv_u8, dtype=np.float32)
    hsv_norm[:, :, 0] = hsv_u8[:, :, 0].astype(np.float32) / 179.0
    hsv_norm[:, :, 1] = hsv_u8[:, :, 1].astype(np.float32) / 255.0
    hsv_norm[:, :, 2] = hsv_u8[:, :, 2].astype(np.float32) / 255.0
    hsv_mean = hsv_norm.mean(axis=(0, 1))
    hsv_var = hsv_norm.var(axis=(0, 1))

    contrast, correlation, energy, homogeneity = compute_glcm_features(gray_u8, levels=glcm_levels)

    vec = np.array(
        [
            float(rgb_mean[0]),
            float(rgb_mean[1]),
            float(rgb_mean[2]),
            float(rgb_var[0]),
            float(rgb_var[1]),
            float(rgb_var[2]),
            float(hsv_mean[0]),
            float(hsv_mean[1]),
            float(hsv_mean[2]),
            float(hsv_var[0]),
            float(hsv_var[1]),
            float(hsv_var[2]),
            float(contrast),
            float(correlation),
            float(energy),
            float(homogeneity),
        ],
        dtype=np.float32,
    )
    return vec


def extract_features_batch(
    images_arr: np.ndarray,
    use_median: bool = True,
    use_clahe: bool = True,
    glcm_levels: int = 32,
) -> np.ndarray:
    """Extract (N, 16) float32 feature matrix from a batch of RGB images."""
    n = len(images_arr)
    features = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        features[i] = extract_16_features(
            images_arr[i],
            use_median=use_median,
            use_clahe=use_clahe,
            glcm_levels=glcm_levels,
        )
    return features


def fit_scaler(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler mean and std strictly on training features."""
    X = np.asarray(X_train, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize feature array using precomputed training mean and std."""
    X_f = np.asarray(X, dtype=np.float32)
    mean_f = np.asarray(mean, dtype=np.float32)
    std_f = np.asarray(std, dtype=np.float32)
    std_safe = np.where(std_f < 1e-8, 1.0, std_f)
    return ((X_f - mean_f) / std_safe).astype(np.float32)


def _encode_jpeg_uri(pil_img: Image.Image, size: int = 224) -> str:
    if size and pil_img.size != (size, size):
        pil_img = pil_img.resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def encode_preprocessed_previews(
    img_rgb: np.ndarray,
    use_median: bool = True,
    use_clahe: bool = True,
    size: int = 224,
) -> Dict[str, str]:
    """Return JPEG base64 previews of preprocessed RGB and grayscale images."""
    proc_u8, gray_u8 = preprocess_for_bpnn(img_rgb, use_median=use_median, use_clahe=use_clahe)
    with Image.fromarray(proc_u8, mode="RGB") as proc_pil:
        preprocessed_url = _encode_jpeg_uri(proc_pil, size=size)
    with Image.fromarray(gray_u8, mode="L").convert("RGB") as gray_pil:
        grayscale_url = _encode_jpeg_uri(gray_pil, size=size)
    return {
        "preprocessed_url": preprocessed_url,
        "grayscale_url": grayscale_url,
    }
