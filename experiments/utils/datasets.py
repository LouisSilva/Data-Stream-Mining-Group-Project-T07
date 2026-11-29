from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from river import datasets


def load_stream_to_numpy(ds, n_max: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Convert a river dataset/stream into NumPy arrays (X, y_int).

    Returns
    -------
    X : (N, d) float
    y_int : (N,) int labels encoded as {0,...,C-1}
    feature_names : list[str] feature key order used for vectorization

    Notes
    -----
    Assumes numeric features. Text datasets require vectorization.
    """
    X_list = []
    y_raw_list = []

    it = ds.__iter__() if hasattr(ds, "__iter__") else iter(ds)

    try:
        x0, y0 = next(it)
    except StopIteration:
        raise RuntimeError("Empty stream/dataset")

    feature_names = list(x0.keys())
    x0_vec = np.array([x0[f] for f in feature_names], dtype=float)
    X_list.append(x0_vec)
    y_raw_list.append(y0)

    for i, (x, y) in enumerate(it, start=1):
        if i >= n_max:
            break
        x_vec = np.array([x[f] for f in feature_names], dtype=float)
        X_list.append(x_vec)
        y_raw_list.append(y)

    X = np.vstack(X_list).astype(float)

    # encode labels to integers
    unique_labels = list(dict.fromkeys(y_raw_list))  # preserves order
    label_to_int = {lab: idx for idx, lab in enumerate(unique_labels)}
    y_int = np.array([label_to_int[lab] for lab in y_raw_list], dtype=int)

    return X, y_int, feature_names


def min_max_scale(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-max scaling to [0, 1]."""
    x_min = X.min(axis=0)
    x_max = X.max(axis=0)
    denom = x_max - x_min
    denom[denom == 0.0] = 1.0
    X_scaled = (X - x_min) / denom
    return X_scaled, x_min, x_max


def online_min_max_scale(X: np.ndarray) -> np.ndarray:
    """
    min-max scaling for data streams.

    Each observation is transformed using only the min/max values observed before the current time step.

    The scaler is updated after transforming each observation.
    """
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("Expected X with shape (n_samples, n_features)")

    X_scaled = np.empty_like(X)
    running_min = np.full(X.shape[1], np.inf)
    running_max = np.full(X.shape[1], -np.inf)

    for t, x_t in enumerate(X):
        if t == 0:
            # No previous observations are available
            X_scaled[t] = 0.0
        else:
            # Use only statistics from observations 0, ..., t-1
            span = running_max - running_min
            denominator = np.where(span > 0.0, span, 1.0)

            x_scaled = np.clip((x_t - running_min) / denominator, 0.0, 1.0)

            # Features with zero previous range: map a new maximum to 1, otherwise to 0
            zero_range = span == 0.0
            x_scaled[zero_range] = (x_t[zero_range] > running_max[zero_range]).astype(float)
            X_scaled[t] = x_scaled

        # Update after transforming the current observation
        running_min = np.minimum(running_min, x_t)
        running_max = np.maximum(running_max, x_t)

    return X_scaled


def build_datasets_from_yaml_config(config: dict, dataset_names: list[str]) -> dict:
    def build_synth_dataset(dataset_config: dict):
        params = dataset_config.get("params", {}).copy()

        for key in ("stream", "drift_stream"):
            if key in dataset_config:
                params[key] = build_synth_dataset(dataset_config[key])

        return getattr(datasets.synth, dataset_config["generator"])(**params)

    result = {}
    for name in dataset_names:
        dataset_config = config["datasets"][name]

        if dataset_config["type"] == "real": result[name] = getattr(datasets, dataset_config["class_name"])()
        elif dataset_config["type"] == "synth": result[name] = build_synth_dataset(dataset_config)
        else: raise ValueError(f"Unknown dataset type: {dataset_config['type']}")

    return result
