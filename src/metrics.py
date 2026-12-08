import numpy as np


def evaluate_peak_detection(
    detected_indices, ref_indices, fs: float = 125.0, tol_s: float = 0.35
):
    """Computes precision, recall, and F1 against reference breath peaks."""
    det = np.asarray(detected_indices, dtype=float)
    ref = np.asarray(ref_indices, dtype=float)
    tol_samples = tol_s * fs

    if len(det) == 0 and len(ref) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if len(det) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": len(ref)}
    if len(ref) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": len(det), "fn": 0}

    matched_ref = set()
    tp = 0
    for d in det:
        diffs = np.abs(ref - d)
        idx = int(np.argmin(diffs))
        if diffs[idx] <= tol_samples and idx not in matched_ref:
            matched_ref.add(idx)
            tp += 1

    fp = len(det) - tp
    fn = len(ref) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def circular_std(angles: np.ndarray) -> float:
    arr = np.asarray(angles, dtype=float)
    if len(arr) == 0:
        return 0.0
    r_bar = np.abs(np.mean(np.exp(1j * arr)))
    return float(np.sqrt(max(0.0, -2.0 * np.log(max(r_bar, 1e-12)))))