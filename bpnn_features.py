import base64
import io
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE: int = 200

FEATURE_NAMES: List[str] = [
    "glcm_max_prob",
    "glcm_entropy",
    "glcm_energy",
    "glcm_correlation",
    "glcm_contrast",
    "glcm_homogeneity",
]

FEATURE_LABELS: Dict[str, str] = {
    "glcm_max_prob": "Maximum Probability",
    "glcm_entropy": "Entropy",
    "glcm_energy": "Energy",
    "glcm_correlation": "Correlation",
    "glcm_contrast": "Contrast",
    "glcm_homogeneity": "Homogeneity",
}

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "glcm_max_prob": "Probabilitas pasangan intensitas piksel tertinggi",
    "glcm_entropy": "Ketidakteraturan / kompleksitas tekstur citra",
    "glcm_energy": "Keseragaman distribusi pasangan intensitas piksel",
    "glcm_correlation": "Korelasi linier intensitas piksel berpasangan",
    "glcm_contrast": "Perbedaan intensitas antar piksel berdekatan",
    "glcm_homogeneity": "Keseragaman tekstur berdasarkan kedekatan intensitas",
}

FEATURE_GROUPS: List[str] = ["GLCM"] * len(FEATURE_NAMES)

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

    return arr


def crop_retina_black_border(img_u8: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Crop surrounding black border so preprocessing focuses on the retinal disc."""
    h, w = img_u8.shape[:2]
    mask = np.max(img_u8, axis=2) > threshold
    active_pixels = int(np.sum(mask))
    if active_pixels < max(1, int(0.05 * h * w)):
        return img_u8

    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    if (y_max - y_min + 1) < 20 or (x_max - x_min + 1) < 20:
        return img_u8

    return img_u8[y_min : y_max + 1, x_min : x_max + 1]


def preprocess_for_bpnn(
    img_rgb: np.ndarray,
    target_size: int = IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocessing pipeline matching revised Project 3 specifications:
    1. Image Cropping (remove black border)
    2. Image Denoising (Gaussian Blur 3x3)
    3. Histogram Equalization (CLAHE on LAB L-channel)
    4. Image Resizing (200 x 200 x 3)
    Returns: (preprocessed_200_rgb, gray_200_u8, cropped_rgb)
    """
    raw_u8 = _to_uint8_rgb(img_rgb)
    cropped = crop_retina_black_border(raw_u8, threshold=10)
    denoised = cv2.GaussianBlur(cropped, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    clahe_rgb = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    resized = cv2.resize(clahe_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    gray_u8 = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    return resized, gray_u8, cropped


def compute_glcm_features(
    gray_u8: np.ndarray,
    levels: int = 32,
) -> Tuple[float, float, float, float, float, float]:
    """
    Compute 6 rotation-averaged symmetric GLCM texture properties (0, 45, 90, 135 deg, d=1):
    Maximum Probability, Entropy, Energy, Correlation, Contrast, Homogeneity.
    """
    q = np.clip((gray_u8.astype(np.int32) * levels) // 256, 0, levels - 1)
    i_idx, j_idx, diff_sq = _get_glcm_grids(levels)

    pairs = (
        (q[:, :-1], q[:, 1:]),      # 0 deg
        (q[1:, :-1], q[:-1, 1:]),   # 45 deg
        (q[:-1, :], q[1:, :]),      # 90 deg
        (q[:-1, :-1], q[1:, 1:]),   # 135 deg
    )

    max_probs = []
    entropies = []
    energies = []
    correlations = []
    contrasts = []
    homogeneities = []

    for a, b in pairs:
        flat_idx = a.ravel() * levels + b.ravel()
        counts = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = counts + counts.T
        total = float(sym.sum())
        if total <= 0.0:
            continue
        p = sym / total

        max_prob = float(np.max(p))
        nz = p[p > 0.0]
        entropy = float(-np.sum(nz * np.log2(nz))) if nz.size else 0.0
        energy = float(np.sqrt(np.sum(p * p)))
        contrast = float(np.sum(p * diff_sq))
        homogeneity = float(np.sum(p / (1.0 + diff_sq)))

        mu_i = float(np.sum(i_idx * p))
        mu_j = float(np.sum(j_idx * p))
        var_i = float(np.sum(((i_idx - mu_i) ** 2) * p))
        var_j = float(np.sum(((j_idx - mu_j) ** 2) * p))
        denom = float(np.sqrt(var_i * var_j))
        correlation = float(np.sum(p * (i_idx - mu_i) * (j_idx - mu_j)) / denom) if denom > 1e-12 else 1.0

        max_probs.append(max_prob)
        entropies.append(entropy)
        energies.append(energy)
        correlations.append(correlation)
        contrasts.append(contrast)
        homogeneities.append(homogeneity)

    if not max_probs:
        return 1.0, 0.0, 1.0, 1.0, 0.0, 1.0

    return (
        float(np.mean(max_probs)),
        float(np.mean(entropies)),
        float(np.mean(energies)),
        float(np.mean(correlations)),
        float(np.mean(contrasts)),
        float(np.mean(homogeneities)),
    )


def extract_6_features_from_rgb200(img_200_u8: np.ndarray, glcm_levels: int = 32) -> np.ndarray:
    """Extract 6 GLCM features from an already-preprocessed 200x200x3 RGB image."""
    gray_u8 = cv2.cvtColor(_to_uint8_rgb(img_200_u8), cv2.COLOR_RGB2GRAY)
    feats = compute_glcm_features(gray_u8, levels=glcm_levels)
    return np.asarray(feats, dtype=np.float32)


def extract_6_features(
    img_rgb: np.ndarray,
    target_size: int = IMAGE_SIZE,
    glcm_levels: int = 32,
) -> np.ndarray:
    """Run full preprocessing (Crop -> Gaussian 3x3 -> CLAHE -> Resize 200x200) and extract 6 GLCM features."""
    _, gray_u8, _ = preprocess_for_bpnn(img_rgb, target_size=target_size)
    feats = compute_glcm_features(gray_u8, levels=glcm_levels)
    return np.asarray(feats, dtype=np.float32)


def extract_features_batch(
    images_arr: np.ndarray,
    target_size: int = IMAGE_SIZE,
    glcm_levels: int = 32,
    already_preprocessed: bool = False,
) -> np.ndarray:
    """Extract (N, 6) float32 GLCM feature matrix from a batch of RGB images."""
    n = len(images_arr)
    features = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        if already_preprocessed:
            features[i] = extract_6_features_from_rgb200(images_arr[i], glcm_levels=glcm_levels)
        else:
            features[i] = extract_6_features(images_arr[i], target_size=target_size, glcm_levels=glcm_levels)
    return features


def _apportion_counts(class_counts: np.ndarray, target_total: int) -> np.ndarray:
    """Hamilton largest-remainder apportionment so stratified split sums exactly to target_total."""
    total = int(class_counts.sum())
    exact = class_counts.astype(np.float64) * (float(target_total) / float(total))
    floors = np.floor(exact).astype(np.int64)
    remainder = target_total - int(floors.sum())
    if remainder > 0:
        order = np.argsort(-(exact - floors), kind="mergesort")
        for cid in order[:remainder]:
            floors[cid] += 1
    return floors


def stratified_split_70_10_20(
    labels: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministically split dataset indices into exact 70% Train / 10% Val / 20% Test
    preserving class proportions.
    """
    y = np.asarray(labels, dtype=np.int64).ravel()
    total = len(y)
    num_classes = int(y.max()) + 1 if total else 5
    rng = np.random.default_rng(seed)

    val_target = int(round(total * 0.10))
    test_target = int(round(total * 0.20))

    class_counts = np.bincount(y, minlength=num_classes)
    val_per_cls = _apportion_counts(class_counts, val_target)
    rem_counts = class_counts - val_per_cls
    test_per_cls = _apportion_counts(rem_counts, test_target)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for cid in range(num_classes):
        cls_indices = np.where(y == cid)[0].copy()
        rng.shuffle(cls_indices)
        nv = int(val_per_cls[cid])
        nt = int(test_per_cls[cid])
        val_idx.extend(cls_indices[:nv].tolist())
        test_idx.extend(cls_indices[nv : nv + nt].tolist())
        train_idx.extend(cls_indices[nv + nt :].tolist())

    train_arr = np.asarray(train_idx, dtype=np.int64)
    val_arr = np.asarray(val_idx, dtype=np.int64)
    test_arr = np.asarray(test_idx, dtype=np.int64)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    rng.shuffle(test_arr)
    return train_arr, val_arr, test_arr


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


def _encode_jpeg_uri(pil_img: Image.Image, size: int = IMAGE_SIZE) -> str:
    if size and pil_img.size != (size, size):
        pil_img = pil_img.resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def encode_preprocessed_previews(
    img_rgb: np.ndarray,
    size: int = IMAGE_SIZE,
) -> Dict[str, str]:
    """Return JPEG base64 previews of 200x200 preprocessed RGB and grayscale images."""
    proc_u8, gray_u8, cropped_u8 = preprocess_for_bpnn(img_rgb, target_size=size)
    with Image.fromarray(proc_u8, mode="RGB") as proc_pil:
        preprocessed_url = _encode_jpeg_uri(proc_pil, size=size)
    with Image.fromarray(gray_u8, mode="L").convert("RGB") as gray_pil:
        grayscale_url = _encode_jpeg_uri(gray_pil, size=size)
    return {
        "preprocessed_url": preprocessed_url,
        "grayscale_url": grayscale_url,
        "cropped_shape": [int(cropped_u8.shape[0]), int(cropped_u8.shape[1])],
    }
