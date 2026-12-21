

from __future__ import annotations

import os
import sys
import json
import time
import random
import hashlib
import hmac
import platform
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    balanced_accuracy_score
)
from sklearn.linear_model import LogisticRegression, BayesianRidge
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
@dataclass
class Config:
    DATASET_PATH: str = "Datasets/heart_statlog_cleveland_hungary_final.csv"
    OUTPUT_DIR: str = "ISRT_LSTM_Corrected_Results"
    TARGET_COLUMN: str = "target"
    RANDOM_SEED: int = 42
    DEVELOPMENT_FRACTION: float = 0.80
    CV_FOLDS: int = 5
    EPOCHS: int = 150
    BATCH_SIZE: int = 32
    EARLY_STOPPING_PATIENCE: int = 12
    TO_ROUNDS: int = 100
    TO_CANDIDATES: int = 4  
    TO_ROTATION_DEGREES: float = 120.0
    TO_INNER_VALIDATION: float = 0.20
    USE_ZERO_AS_MISSING: bool = False
    ZERO_MISSING_COLUMNS: Tuple[str, ...] = ("resting bp s", "cholesterol")
    RUN_BASELINES: bool = True
    RUN_ABLATION: bool = True
    RUN_SECURITY_HASH: bool = True
    PLOT_DPI: int = 600


CFG = Config()
OUT = Path(CFG.OUTPUT_DIR)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass


# =============================================================================
# 2. DATA LOADING, SCHEMA HARMONIZATION AND DUPLICATE REMOVAL
# =============================================================================
def harmonize_dataset_schema(raw: pd.DataFrame, target_col: str) -> pd.DataFrame:
    aliases = {
        "age": "age", "sex": "sex", "cp": "chest pain type",
        "chest pain type": "chest pain type", "trestbps": "resting bp s",
        "resting blood pressure": "resting bp s", "resting bp s": "resting bp s",
        "chol": "cholesterol", "serum cholesterol": "cholesterol",
        "cholesterol": "cholesterol", "fbs": "fasting blood sugar",
        "fasting blood sugar": "fasting blood sugar", "restecg": "resting ecg",
        "resting ecg": "resting ecg", "thalach": "max heart rate",
        "maximum heart rate": "max heart rate", "max heart rate": "max heart rate",
        "exang": "exercise angina", "exercise angina": "exercise angina",
        "oldpeak": "oldpeak", "slope": "st slope", "st slope": "st slope",
        "ca": "number of major vessels", "thal": "thal",
    }
    target_aliases = {"target", "num", "condition", "heart disease",
                      "heart disease presence", "heart_disease", "presence"}
    rename = {}
    for col in raw.columns:
        key = " ".join(str(col).strip().lower().replace("_", " ").split())
        if key in aliases:
            rename[col] = aliases[key]
        elif key in target_aliases:
            rename[col] = target_col
    out = raw.rename(columns=rename)
    if out.columns.duplicated().any():
        dups = out.columns[out.columns.duplicated()].tolist()
        raise ValueError(f"Schema harmonization created duplicate columns: {dups}")
    return out


def load_and_clean_data(path: str, target_col: str):
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset not found: {path_obj.resolve()}")

    raw = pd.read_csv(path_obj)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = harmonize_dataset_schema(raw, target_col)
    if target_col not in raw.columns:
        possible = [c for c in raw.columns if str(c).lower() in
                    {"target", "num", "condition", "heart_disease", "presence"}]
        if len(possible) != 1:
            raise ValueError(f"Target '{target_col}' not found. Columns: {list(raw.columns)}")
        target_col = possible[0]

    original_count = len(raw)
    duplicate_mask = raw.duplicated(keep="first")
    removed_duplicates = raw.loc[duplicate_mask].copy()
    clean = raw.drop_duplicates(keep="first").reset_index(drop=True)

    X = clean.drop(columns=[target_col]).copy()
    y_raw = clean[target_col].copy()
    category_maps: Dict[str, Dict[str, int]] = {}
    for col in X.columns:
        values = X[col]
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().sum() == values.notna().sum():
            X[col] = numeric.astype(float)
        else:
            enc = LabelEncoder()
            valid = values.notna()
            X[col] = np.nan
            if valid.any():
                encoded = enc.fit_transform(values.loc[valid].astype(str))
                X.loc[valid, col] = encoded.astype(float)
                category_maps[col] = {str(v): int(i) for i, v in enumerate(enc.classes_)}

    if y_raw.isna().any():
        raise ValueError("Target column contains missing values.")
    if y_raw.dtype == object or not set(pd.Series(y_raw).unique()).issubset({0, 1}):
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(y_raw.astype(str)), name=target_col)
        target_map = {str(v): int(i) for i, v in enumerate(encoder.classes_)}
    else:
        y = y_raw.astype(int).reset_index(drop=True).rename(target_col)
        target_map = {str(v): int(v) for v in sorted(y.unique())}

    if y.nunique() != 2:
        raise ValueError(f"Binary classification expected; found classes {sorted(y.unique())}")

    zero_counts = {c: int((X[c] == 0).sum()) for c in CFG.ZERO_MISSING_COLUMNS if c in X}
    if CFG.USE_ZERO_AS_MISSING:
        for col in CFG.ZERO_MISSING_COLUMNS:
            if col in X:
                X.loc[X[col] == 0, col] = np.nan

    if X.shape[1] != 11:
        warnings.warn(f"Expected 11 clinical attributes from manuscript; found {X.shape[1]}. "
                      "Check the dataset schema before interpreting results.")

    audit = {
        "original_records": original_count,
        "duplicate_records_removed": int(duplicate_mask.sum()),
        "unique_records": len(clean),
        "feature_count": X.shape[1],
        "class_0_count": int((y == 0).sum()),
        "class_1_count": int((y == 1).sum()),
        "zero_missing_recode_enabled": CFG.USE_ZERO_AS_MISSING,
        **{f"zero_count_before_optional_recode__{k}": v for k, v in zero_counts.items()},
    }
    pd.DataFrame([audit]).to_csv(OUT / "data_audit.csv", index=False)
    removed_duplicates.to_csv(OUT / "removed_duplicate_records.csv", index=False)
    canonical = X.copy()
    canonical[target_col] = y.to_numpy()
    canonical.to_csv(OUT / "deduplicated_dataset.csv", index=False)
    with open(OUT / "categorical_label_encoding.json", "w", encoding="utf-8") as f:
        json.dump(category_maps, f, indent=2)
    with open(OUT / "target_label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(target_map, f, indent=2)
    with open(OUT / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump({"ordered_features": list(X.columns), "target_column": target_col,
                   "feature_count": int(X.shape[1])}, f, indent=2)

    print("\nDATA AUDIT")
    print(pd.Series(audit).to_string())
    return X.reset_index(drop=True), y.reset_index(drop=True), canonical


# ========================
# 3. DGPN PREPROCESSOR
# ========================
class DynamicGaussianPiecewiseNormalizer(BaseEstimator, TransformerMixin):

    def __init__(self, max_components=3, random_state=42, em_tolerance=1e-3,
                 em_max_iter=100, imputation_iterations=10):
        self.max_components = max_components
        self.random_state = random_state
        self.em_tolerance = em_tolerance
        self.em_max_iter = em_max_iter
        self.imputation_iterations = imputation_iterations

    def _initial_fill(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=float).copy()
        self.fill_values_ = []
        self.missing_masks_ = []
        for j in range(arr.shape[1]):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                fill = 0.0
            else:
                skew = pd.Series(finite).skew()
                fill = float(np.nanmedian(finite) if not np.isfinite(skew) or abs(skew) > 1
                             else np.nanmean(finite))
            mask = ~np.isfinite(col)
            self.fill_values_.append(fill)
            self.missing_masks_.append(mask)
            arr[mask, j] = fill
        return arr

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        filled = self._initial_fill(arr)
        self.imputation_models_ = [None] * arr.shape[1]
        for _ in range(self.imputation_iterations):
            for j, mask in enumerate(self.missing_masks_):
                observed = ~mask
                predictors = [k for k in range(arr.shape[1]) if k != j]
                if not np.any(mask) or len(predictors) == 0 or observed.sum() < 3:
                    continue
                reg = BayesianRidge()
                reg.fit(filled[observed][:, predictors], arr[observed, j])
                filled[mask, j] = reg.predict(filled[mask][:, predictors])
                self.imputation_models_[j] = reg

        self.minmax_ = MinMaxScaler(feature_range=(0, 1), clip=True)
        scaled = self.minmax_.fit_transform(filled)
        self.mixtures_ = []
        self.gmm_bic_ = []
        for j in range(scaled.shape[1]):
            col = scaled[:, j].reshape(-1, 1)
            best_model, best_bic = None, np.inf
            max_k = min(self.max_components, max(1, len(col) // 10))
            for k in range(1, max_k + 1):
                try:
                    gm = GaussianMixture(
                        n_components=k, covariance_type="full", init_params="kmeans",
                        tol=self.em_tolerance, max_iter=self.em_max_iter,
                        reg_covar=1e-5, random_state=self.random_state, n_init=3
                    )
                    gm.fit(col)
                    bic = gm.bic(col)
                    if bic < best_bic:
                        best_model, best_bic = gm, bic
                except Exception:
                    continue
            self.mixtures_.append(best_model)
            self.gmm_bic_.append(float(best_bic) if best_model is not None else None)
        return self

    def transform(self, X):
        from scipy.special import ndtr
        arr = np.asarray(X, dtype=float).copy()
        masks = []
        for j in range(arr.shape[1]):
            mask = ~np.isfinite(arr[:, j])
            masks.append(mask)
            arr[mask, j] = self.fill_values_[j]
        for j, mask in enumerate(masks):
            reg = self.imputation_models_[j]
            predictors = [k for k in range(arr.shape[1]) if k != j]
            if reg is not None and np.any(mask) and predictors:
                arr[mask, j] = reg.predict(arr[mask][:, predictors])
        scaled = self.minmax_.transform(arr)
        output = np.zeros_like(scaled, dtype=float)
        for j, gm in enumerate(self.mixtures_):
            if gm is None:
                output[:, j] = scaled[:, j]
                continue
            col = scaled[:, j]
            assignment = np.argmax(gm.predict_proba(col.reshape(-1, 1)), axis=1)
            means = gm.means_.reshape(-1)
            stds = np.sqrt(np.maximum(gm.covariances_.reshape(-1), 1e-10))
            for component in range(gm.n_components):
                mask = assignment == component
                if np.any(mask):
                    output[mask, j] = ndtr((col[mask] - means[component]) / stds[component])
        return np.clip(output, 0.0, 1.0)


class SimpleFoldPreprocessor(BaseEstimator, TransformerMixin):
   
    def fit(self, X, y=None):
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = MinMaxScaler(feature_range=(0, 1), clip=True)
        self.imputer_.fit(X)
        self.scaler_.fit(self.imputer_.transform(X))
        return self

    def transform(self, X):
        return self.scaler_.transform(self.imputer_.transform(X))


def make_preprocessor(use_dgpn: bool, seed: int):
    if use_dgpn:
        return DynamicGaussianPiecewiseNormalizer(random_state=seed)
    return SimpleFoldPreprocessor()

def build_isrt_lstm(input_dim: int, learning_rate: float = 1e-3,
                    dropout: float = 0.30, use_capsules: bool = True,
                    use_se: bool = True, use_residual: bool = True,
                    lstm_units: int = 128):
    import tensorflow as tf

    class PrimaryCapsuleProjection(tf.keras.layers.Layer):
        def __init__(self, capsule_dim=16, **kwargs):
            super().__init__(**kwargs)
            self.proj = tf.keras.layers.Dense(capsule_dim)

        def call(self, inputs):
            v = self.proj(inputs)
            norm_sq = tf.reduce_sum(tf.square(v), axis=-1, keepdims=True)
            return (norm_sq / (0.5 + norm_sq)) * v / tf.sqrt(norm_sq + 1e-7)

    class DynamicRoutingCapsule(tf.keras.layers.Layer):
        def __init__(self, num_output_capsules, capsule_dim=16,
                     routing_iterations=3, **kwargs):
            super().__init__(**kwargs)
            self.num_output_capsules = int(num_output_capsules)
            self.capsule_dim = int(capsule_dim)
            self.routing_iterations = int(routing_iterations)

        def build(self, input_shape):
            n_in = int(input_shape[1])
            dim_in = int(input_shape[2])
            self.W = self.add_weight(
                name="capsule_transform_matrices",
                shape=(n_in, self.num_output_capsules, dim_in, self.capsule_dim),
                initializer="glorot_uniform", trainable=True
            )
            super().build(input_shape)

        @staticmethod
        def squash(value):
            norm_sq = tf.reduce_sum(tf.square(value), axis=-1, keepdims=True)
            return (norm_sq / (0.5 + norm_sq)) * value / tf.sqrt(norm_sq + 1e-7)

        def call(self, inputs):
            votes = tf.einsum("bid,ijdo->bijo", inputs, self.W)
            logits = tf.zeros(tf.shape(votes)[:3], dtype=votes.dtype)
            for _ in range(self.routing_iterations):
                coupling = tf.nn.softmax(logits, axis=-1)
                summed = tf.reduce_sum(coupling[..., None] * votes, axis=1)
                outputs = self.squash(summed)
                agreement = tf.reduce_sum(votes * outputs[:, None, :, :], axis=-1)
                logits = logits + agreement
            return outputs

    inputs = tf.keras.Input(shape=(input_dim, 1), name="clinical_attributes_11x1")
    z = tf.keras.layers.Dense(16, activation="relu", name="clinical_feature_embedding")(inputs)

    if use_capsules:
        z = PrimaryCapsuleProjection(16, name="primary_capsules_16d")(z)
        z = DynamicRoutingCapsule(input_dim, 16, 3, name="dynamic_routing_capsule_1")(z)
        z = DynamicRoutingCapsule(input_dim, 16, 3, name="dynamic_routing_capsule_2")(z)

    z = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(64, activation="relu"), name="feature_projection"
    )(z)

    if use_se:
        squeeze = tf.keras.layers.GlobalAveragePooling1D(name="se_squeeze")(z)
        excitation = tf.keras.layers.Dense(16, activation="relu", name="se_reduce")(squeeze)
        excitation = tf.keras.layers.Dense(64, activation="sigmoid", name="se_expand")(excitation)
        excitation = tf.keras.layers.Reshape((1, 64))(excitation)
        z = tf.keras.layers.Multiply(name="se_excite")([z, excitation])

    z = tf.keras.layers.Dropout(dropout, name="feature_dropout")(z)
    h = tf.keras.layers.LSTM(lstm_units, return_sequences=True, name="residual_lstm")(z)
    if use_residual:
        shortcut = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(lstm_units), name="residual_projection"
        )(z)
        h = tf.keras.layers.Add(name="residual_add")([h, shortcut])
    h = tf.keras.layers.LayerNormalization(name="residual_layer_norm")(h)
    h = tf.keras.layers.GlobalAveragePooling1D(name="sequence_pooling")(h)
    h = tf.keras.layers.Dropout(dropout, name="classifier_dropout")(h)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="two_class_softmax")(h)

    model = tf.keras.Model(inputs, outputs, name="ISRT_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def build_standalone_lstm(input_dim: int, learning_rate=0.001,
                          dropout=0.30, units=64):
    import tensorflow as tf
    inputs = tf.keras.Input(shape=(input_dim, 1))
    h = tf.keras.layers.LSTM(units)(inputs)
    h = tf.keras.layers.Dropout(dropout)(h)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    model = tf.keras.Model(inputs, outputs, name="Standalone_LSTM_Baseline")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def triangle_vertices(center, lower, upper, rng, rotation_degrees=120.0,
                      triangle_scale=1.0):
    center = np.asarray(center, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    span = upper - lower
    v1 = np.clip(center + rng.uniform(-0.5, 0.5, len(center)) * span * triangle_scale,
                 lower, upper)
    v2 = np.clip(center + rng.uniform(-0.5, 0.5, len(center)) * span * triangle_scale,
                 lower, upper)
    direction = v2 - v1
    rotated = direction.copy()
    if len(direction) >= 2:
        radius = float(np.hypot(direction[0], direction[1]))
        angle = float(np.arctan2(direction[1], direction[0]))
        angle += np.deg2rad(rotation_degrees)
        rotated[0] = radius * np.cos(angle)
        rotated[1] = radius * np.sin(angle)
    v3 = np.clip(v1 + rotated, lower, upper)
    return v1, v2, v3



def triangular_optimization(X_dev, y_dev, *, use_dgpn=True, use_capsules=True,
                            use_se=True, use_residual=True, lstm_units=128,
                            output_prefix="Full_ISRT_LSTM") -> Dict[str, float]:
   
    import tensorflow as tf
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=CFG.TO_INNER_VALIDATION,
        random_state=CFG.RANDOM_SEED, stratify=y_dev
    )
    prep = make_preprocessor(use_dgpn, CFG.RANDOM_SEED)
    A = prep.fit_transform(X_train)
    B = prep.transform(X_val)

    lower = np.array([1e-4, 0.10, 16.0])
    upper = np.array([3e-3, 0.50, 64.0])
    incumbent = np.array([1e-3, 0.30, 32.0])
    rng = np.random.default_rng(CFG.RANDOM_SEED)
    best_score = -np.inf
    history = []

    for iteration in range(CFG.TO_ROUNDS):
        scale = max(0.10, 1.0 - 0.90 * iteration / max(1, CFG.TO_ROUNDS - 1))
        vertices = triangle_vertices(incumbent, lower, upper, rng,
                                     CFG.TO_ROTATION_DEGREES, scale)
        candidates = [incumbent.copy(), *vertices]
        iteration_best, iteration_score = None, -np.inf

        for candidate_id, candidate in enumerate(candidates, start=1):
            lr, drop, batch_float = candidate
            batch = int(min([16, 24, 32, 48, 64], key=lambda v: abs(v - batch_float)))
            model = build_isrt_lstm(A.shape[1], float(lr), float(drop),
                                    use_capsules=use_capsules, use_se=use_se,
                                    use_residual=use_residual, lstm_units=lstm_units)
            callback = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=CFG.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True
            )
            model.fit(A[..., None], np.asarray(y_train, dtype=int),
                      validation_data=(B[..., None], np.asarray(y_val, dtype=int)),
                      epochs=CFG.EPOCHS, batch_size=batch, verbose=0,
                      callbacks=[callback])
            probabilities = model.predict(B[..., None], verbose=0)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            score = f1_score(y_val, predictions, average="weighted", zero_division=0)
            history.append({"iteration": iteration + 1, "candidate": candidate_id,
                            "triangle_scale": scale, "learning_rate": float(lr),
                            "dropout": float(drop), "batch_size": batch,
                            "inner_validation_weighted_f1": float(score)})
            if score > iteration_score:
                iteration_score, iteration_best = score, candidate.copy()
            del model
            tf.keras.backend.clear_session()

        if iteration_score > best_score:
            best_score = iteration_score
            incumbent = iteration_best
        else:
            incumbent = np.clip(0.8 * incumbent + 0.2 * iteration_best, lower, upper)

        if (iteration + 1) % 10 == 0:
            print(f"TO iteration {iteration + 1}/{CFG.TO_ROUNDS}; best inner F1={best_score:.4f}")

    lr, drop, batch_float = incumbent
    batch = int(min([16, 24, 32, 48, 64], key=lambda v: abs(v - batch_float)))
    selected = {"learning_rate": float(lr), "dropout": float(drop), "batch_size": batch}
    pd.DataFrame(history).to_csv(OUT / f"{output_prefix}_TO_search_history.csv", index=False)
    with open(OUT / f"{output_prefix}_TO_selected_configuration.json", "w", encoding="utf-8") as f:
        json.dump({"selected_parameters": selected,
                   "best_inner_validation_weighted_f1": float(best_score),
                   "development_set_only": True, "iterations": CFG.TO_ROUNDS,
                   "architecture_flags": {"use_dgpn": use_dgpn, "use_capsules": use_capsules,
                                          "use_se": use_se, "use_residual": use_residual,
                                          "lstm_units": lstm_units},
                   "candidate_count_per_iteration": CFG.TO_CANDIDATES,
                   "objective": "inner-validation weighted F1-score",
                   "bounds": {"learning_rate": [1e-4, 3e-3],
                              "dropout": [0.10, 0.50], "batch_size": [16, 64]},
                   "rotation_degrees": CFG.TO_ROTATION_DEGREES,
                  f, indent=2)
    return selected



# 6. METRICS AND PLOTS

def calculate_metrics(y_true, probabilities) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 2:
        positive_probability = probabilities[:, 1]
        prediction = np.argmax(probabilities, axis=1)
    else:
        positive_probability = probabilities.astype(float).ravel()
        prediction = (positive_probability >= 0.5).astype(int)
    result = {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, prediction, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, positive_probability))
        result["pr_auc"] = float(average_precision_score(y_true, positive_probability))
    else:
        result["roc_auc"] = np.nan
        result["pr_auc"] = np.nan
    return result


def save_confusion_matrix(y_true, probabilities, name="ISRT_LSTM"):
    probabilities = np.asarray(probabilities)
    prediction = (probabilities >= 0.5).astype(int) if probabilities.ndim == 1 else np.argmax(probabilities, axis=1)
    cm = confusion_matrix(y_true, prediction, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(7, 6), dpi=CFG.PLOT_DPI)
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["No disease", "Disease"])
    ax.set_yticks([0, 1], ["No disease", "Disease"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=16, fontweight="bold")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"{name}_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)
    return cm


def save_roc_pr(y_true, positive_probability, prefix="ISRT_LSTM"):
    fpr, tpr, _ = roc_curve(y_true, positive_probability)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=CFG.PLOT_DPI)
    ax.plot(fpr, tpr, linewidth=2.5, label=f"ROC-AUC={roc_auc_score(y_true, positive_probability):.4f}")
    ax.plot([0, 1], [0, 1], "--", linewidth=1.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"{prefix}_ROC.png", bbox_inches="tight")
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_true, positive_probability)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=CFG.PLOT_DPI)
    ax.plot(recall, precision, linewidth=2.5,
            label=f"PR-AUC={average_precision_score(y_true, positive_probability):.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"{prefix}_PR.png", bbox_inches="tight")
    plt.close(fig)


def create_data_plots(X: pd.DataFrame, y: pd.Series):
    for column in X.columns:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=CFG.PLOT_DPI)
        for cls, label in [(0, "No disease"), (1, "Disease")]:
            values = X.loc[y == cls, column].dropna()
            ax.hist(values, bins=18, alpha=0.55, label=label)
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(OUT / "plots" / f"distribution_{column.replace(' ', '_')}.png", bbox_inches="tight")
        plt.close(fig)

    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 5), dpi=CFG.PLOT_DPI)
    ax.bar(["No disease", "Disease"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_ylabel("Number of records")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    if "sex" in X.columns:
       
        sex_counts = X["sex"].map({0: "Female (sex=0)", 1: "Male (sex=1)"})
        sex_counts = sex_counts.value_counts().reindex(["Female (sex=0)", "Male (sex=1)"], fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 6), dpi=CFG.PLOT_DPI)
        ax.bar(sex_counts.index, sex_counts.values)
        ax.set_xlabel("Sex category")
        ax.set_ylabel("Number of records")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(OUT / "plots" / "sex_distribution_corrected_legend.png", bbox_inches="tight")
        plt.close(fig)


def cross_validate_isrt(X_eval, y_eval, params, use_dgpn=True,
                        use_capsules=True, use_se=True, use_residual=True,
                        lstm_units=128, output_prefix="ISRT_LSTM"):
    import tensorflow as tf
    X_eval = np.asarray(X_eval, dtype=float)
    y_eval = np.asarray(y_eval, dtype=int)
    splitter = StratifiedKFold(n_splits=CFG.CV_FOLDS, shuffle=True,
                               random_state=CFG.RANDOM_SEED)
    oof_probability = np.full(len(y_eval), np.nan)
    fold_rows, fold_details = [], []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_eval, y_eval), start=1):
        X_train, X_valid = X_eval[train_idx], X_eval[valid_idx]
        y_train, y_valid = y_eval[train_idx], y_eval[valid_idx]
        preprocessor = make_preprocessor(use_dgpn, CFG.RANDOM_SEED + fold)
        X_train_p = preprocessor.fit_transform(X_train)
        X_valid_p = preprocessor.transform(X_valid)

        inner_train_idx, early_val_idx = train_test_split(
            np.arange(len(y_train)), test_size=0.15,
            random_state=CFG.RANDOM_SEED + fold, stratify=y_train
        )
        model = build_isrt_lstm(
            X_train_p.shape[1], params["learning_rate"], params["dropout"],
            use_capsules=use_capsules, use_se=use_se,
            use_residual=use_residual, lstm_units=lstm_units
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=CFG.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True
            ),
            tf.keras.callbacks.CSVLogger(str(OUT / f"{output_prefix}_fold_{fold}_history.csv"))
        ]
        model.fit(
            X_train_p[inner_train_idx][..., None], y_train[inner_train_idx],
            validation_data=(X_train_p[early_val_idx][..., None], y_train[early_val_idx]),
            epochs=CFG.EPOCHS, batch_size=int(params["batch_size"]),
            verbose=0, callbacks=callbacks
        )
        probability = model.predict(X_valid_p[..., None], verbose=0)[:, 1]
        oof_probability[valid_idx] = probability
        fold_metrics = calculate_metrics(y_valid, probability)
        fold_metrics.update({"fold": fold, "n_validation": len(valid_idx), "n_training": len(train_idx)})
        fold_rows.append(fold_metrics)

        pred = (probability >= 0.5).astype(int)
        cm = confusion_matrix(y_valid, pred, labels=[0, 1])
        fold_details.append({
            "fold": fold,
            "training_indices_in_184_pool": train_idx.tolist(),
            "validation_indices_in_184_pool": valid_idx.tolist(),
            "training_class_0": int((y_train == 0).sum()),
            "training_class_1": int((y_train == 1).sum()),
            "validation_class_0": int((y_valid == 0).sum()),
            "validation_class_1": int((y_valid == 1).sum()),
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        })
        print(f"{output_prefix} fold {fold}: n={len(valid_idx)}, "
              f"accuracy={fold_metrics['accuracy']:.4f}, F1={fold_metrics['f1']:.4f}")

        model.save_weights(OUT / "models" / f"{output_prefix}_fold_{fold}.weights.h5")
        with open(OUT / "models" / f"{output_prefix}_fold_{fold}_architecture.txt", "w", encoding="utf-8") as f:
            model.summary(print_fn=lambda line: f.write(line + "\n"))
        del model
        tf.keras.backend.clear_session()

    if np.isnan(oof_probability).any():
        raise RuntimeError("Missing out-of-fold probabilities: CV did not cover every record.")

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(OUT / f"{output_prefix}_fold_metrics.csv", index=False)
    with open(OUT / f"{output_prefix}_fold_details.json", "w", encoding="utf-8") as f:
        json.dump(fold_details, f, indent=2)
    pd.DataFrame({"cv_pool_row": np.arange(len(y_eval)), "y_true": y_eval,
                  "probability_disease": oof_probability,
                  "prediction": (oof_probability >= 0.5).astype(int)}).to_csv(
                      OUT / f"{output_prefix}_out_of_fold_predictions.csv", index=False)

    pooled_metrics = calculate_metrics(y_eval, oof_probability)
    metric_names = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc"]
    summary_rows = []
    for metric in metric_names:
        summary_rows.append({
            "metric": metric,
            "mean_fold": float(fold_df[metric].mean()),
            "sd_fold_population": float(fold_df[metric].std(ddof=0)),
            "sd_fold_sample": float(fold_df[metric].std(ddof=1)),
            "pooled_oof": float(pooled_metrics[metric]),
        })
    pd.DataFrame(summary_rows).to_csv(OUT / f"{output_prefix}_cv_summary.csv", index=False)
    save_confusion_matrix(y_eval, oof_probability, output_prefix)
    save_roc_pr(y_eval, oof_probability, output_prefix)
    with open(OUT / f"{output_prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_eval, (oof_probability >= 0.5).astype(int), zero_division=0))
    return oof_probability, fold_rows, pooled_metrics



ABLATION_CONFIGS = {
    "Baseline_LSTM": {"dgpn": False, "capsule": False, "residual": False, "se": False, "to": False, "units": 64},
    "LSTM_DGPN": {"dgpn": True, "capsule": False, "residual": False, "se": False, "to": False, "units": 64},
    "DGPN_Capsule": {"dgpn": True, "capsule": True, "residual": False, "se": False, "to": False, "units": 128},
    "DGPN_Capsule_Residual": {"dgpn": True, "capsule": True, "residual": True, "se": False, "to": False, "units": 128},
    "SE_Only": {"dgpn": False, "capsule": False, "residual": False, "se": True, "to": False, "units": 64},
    "TO_Only": {"dgpn": False, "capsule": False, "residual": False, "se": False, "to": True, "units": 64},
    "SE_TO": {"dgpn": False, "capsule": False, "residual": False, "se": True, "to": True, "units": 64},
    "DGPN_Capsule_Residual_SE": {"dgpn": True, "capsule": True, "residual": True, "se": True, "to": False, "units": 128},
    "Full_ISRT_LSTM": {"dgpn": True, "capsule": True, "residual": True, "se": True, "to": True, "units": 128},
}


def run_ablation_study(X_dev, y_dev, X_eval, y_eval, full_to_params):
  
    results = []
    for config_name, flags in ABLATION_CONFIGS.items():
        print(f"\nStarting ablation configuration: {config_name}")
       
        if flags["to"]:
            if config_name == "Full_ISRT_LSTM":
                params = dict(full_to_params)
            else:
                params = triangular_optimization(
                    X_dev, y_dev, use_dgpn=flags["dgpn"],
                    use_capsules=flags["capsule"], use_se=flags["se"],
                    use_residual=flags["residual"], lstm_units=flags["units"],
                    output_prefix=f"Ablation_{config_name}"
                )
        else:
            params = {"learning_rate": 0.001, "dropout": 0.30, "batch_size": 32}
        oof, fold_rows, pooled = cross_validate_isrt(
            X_eval, y_eval, params,
            use_dgpn=flags["dgpn"],
            use_capsules=flags["capsule"],
            use_se=flags["se"],
            use_residual=flags["residual"],
            lstm_units=flags["units"],
            output_prefix=f"Ablation_{config_name}"
        )
        fold_df = pd.DataFrame(fold_rows)
        row = {
            "configuration": config_name,
            "DGPN": flags["dgpn"],
            "Capsule": flags["capsule"],
            "Residual_LSTM": flags["residual"],
            "SE": flags["se"],
            "TO": flags["to"],
        }
        for metric in ["accuracy", "precision", "recall", "f1"]:
            row[f"{metric}_mean_fold"] = float(fold_df[metric].mean())
            row[f"{metric}_sd_fold"] = float(fold_df[metric].std(ddof=1))
            row[f"{metric}_pooled_oof"] = float(pooled[metric])
        results.append(row)
        pd.DataFrame(results).to_csv(OUT / "Table13_ablation_results.csv", index=False)

    with open(OUT / "Table13_ablation_configuration_manifest.json", "w", encoding="utf-8") as f:
        json.dump(ABLATION_CONFIGS, f, indent=2)
    return results



#  BASELINE CLASSIFIER COMPARISON

def evaluate_baselines(X_eval, y_eval):
    models = {
        "Logistic_Regression": LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000),
        "SVM_RBF": SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
                       random_state=CFG.RANDOM_SEED),
        "Random_Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=2,
            min_samples_leaf=1, max_features="sqrt",
            random_state=CFG.RANDOM_SEED, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            objective="binary:logistic", eval_metric="logloss",
            random_state=CFG.RANDOM_SEED, n_jobs=-1
        )
    except ImportError:
        print("XGBoost is not installed; skipping XGBoost baseline.")

    splitter = StratifiedKFold(n_splits=CFG.CV_FOLDS, shuffle=True,
                               random_state=CFG.RANDOM_SEED)
    rows = []
    for name, estimator in models.items():
        oof = np.full(len(y_eval), np.nan)
        for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_eval, y_eval), start=1):
            prep = DynamicGaussianPiecewiseNormalizer(random_state=CFG.RANDOM_SEED + fold)
            A = prep.fit_transform(X_eval[train_idx])
            B = prep.transform(X_eval[valid_idx])
            model = clone(estimator)
            model.fit(A, y_eval[train_idx])
            if hasattr(model, "predict_proba"):
                oof[valid_idx] = model.predict_proba(B)[:, 1]
            else:
                scores = model.decision_function(B)
                oof[valid_idx] = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        metrics = calculate_metrics(y_eval, oof)
        rows.append({"model": name, **metrics})
        pd.DataFrame({"y_true": y_eval, "probability": oof,
                      "prediction": (oof >= 0.5).astype(int)}).to_csv(
                          OUT / f"{name}_out_of_fold_predictions.csv", index=False)

   
    import tensorflow as tf
    lstm_oof = np.full(len(y_eval), np.nan)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_eval, y_eval), start=1):
        prep = DynamicGaussianPiecewiseNormalizer(random_state=CFG.RANDOM_SEED + fold)
        A = prep.fit_transform(X_eval[train_idx])
        B = prep.transform(X_eval[valid_idx])
        inner_idx, early_val_idx = train_test_split(
            np.arange(len(train_idx)), test_size=0.15,
            random_state=CFG.RANDOM_SEED + fold, stratify=y_eval[train_idx]
        )
        model = build_standalone_lstm(A.shape[1], 0.001, 0.30, 64)
        callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=CFG.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True
        )
        model.fit(A[inner_idx][..., None], y_eval[train_idx][inner_idx],
                  validation_data=(A[early_val_idx][..., None], y_eval[train_idx][early_val_idx]),
                  epochs=CFG.EPOCHS, batch_size=32, verbose=0, callbacks=[callback])
        lstm_oof[valid_idx] = model.predict(B[..., None], verbose=0).ravel()
        del model
        tf.keras.backend.clear_session()
    rows.append({"model": "Standalone_LSTM_64", **calculate_metrics(y_eval, lstm_oof)})
    pd.DataFrame({"y_true": y_eval, "probability": lstm_oof,
                  "prediction": (lstm_oof >= 0.5).astype(int)}).to_csv(
                      OUT / "Standalone_LSTM_64_out_of_fold_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "baseline_comparison.csv", index=False)
    return rows





def canonical_record_bytes(record: Dict[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str).encode("utf-8")


def sha256_digest(record: Any) -> str:
    payload = record if isinstance(record, bytes) else canonical_record_bytes(record) if isinstance(record, dict) else str(record).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_sha256(record: Any, trusted_digest: str) -> bool:
    return hmac.compare_digest(sha256_digest(record), str(trusted_digest).lower())


def newton_raphson_root(function, derivative, initial_guess=1.5,
                        tolerance=1e-8, max_iterations=5):
   
    x = float(initial_guess)
    trace = []
    for iteration in range(max_iterations):
        fx = float(function(x))
        dfx = float(derivative(x))
        if abs(dfx) < 1e-12:
            raise ZeroDivisionError("Newton-Raphson derivative is near zero.")
        new_x = x - fx / dfx
        trace.append({"iteration": iteration + 1, "x": new_x,
                      "f_x": float(function(new_x))})
        if abs(new_x - x) < tolerance:
            return new_x, trace
        x = new_x
    return x, trace


def run_hash_integrity(dataset: pd.DataFrame):
    reference_rows = []
    for record_index, row in dataset.reset_index(drop=True).iterrows():
        reference_rows.append({"record_index": int(record_index),
                               "trusted_sha256": sha256_digest(row.to_dict())})
    reference_path = OUT / "trusted_reference_sha256.csv"
    pd.DataFrame(reference_rows).to_csv(reference_path, index=False)
    trusted_map = {r["record_index"]: r["trusted_sha256"] for r in reference_rows}

    verification_rows = []
    for record_index, row in dataset.reset_index(drop=True).iterrows():
        record = row.to_dict()
        calculated = sha256_digest(record)
        trusted = trusted_map[int(record_index)]
        verification_rows.append({
            "record_index": int(record_index),
            "calculated_sha256": calculated,
            "trusted_sha256": trusted,
            "integrity_verified": verify_sha256(record, trusted)
        })
    pd.DataFrame(verification_rows).to_csv(
        OUT / "sha256_record_integrity_verification.csv", index=False)

    first_record = dataset.reset_index(drop=True).iloc[0].to_dict()
    first_trusted = trusted_map[0]
    modified = dict(first_record)
    first_key = next(iter(modified))
    modified[first_key] = str(modified[first_key]) + "_tampered"
    report = {
        "original_digest": sha256_digest(first_record),
        "original_verification": verify_sha256(first_record, first_trusted),
        "modified_digest": sha256_digest(modified),
        "modified_verification": verify_sha256(modified, first_trusted),
        "verified_records": int(sum(r["integrity_verified"] for r in verification_rows))
       
    }
    with open(OUT / "sha256_integrity_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    root, trace = newton_raphson_root(
        lambda value: value * value - 2.0,
        lambda value: 2.0 * value,
        initial_guess=1.5,
        max_iterations=5
    )
    with open(OUT / "newton_raphson_numerical_demo.json", "w", encoding="utf-8") as f:
        json.dump({"equation": "x^2 - 2 = 0", "root_approximation": root,
                   "iterations": trace,
                    f, indent=2)


def save_environment_report():
    versions = {"python": sys.version, "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import sklearn
        versions["scikit_learn"] = sklearn.__version__
    except Exception:
        pass
    try:
        import tensorflow as tf
        versions["tensorflow"] = tf.__version__
    except Exception:
        versions["tensorflow"] = "not installed"
    with open(OUT / "environment_versions.json", "w", encoding="utf-8") as f:
        json.dump(versions, f, indent=2)


def main():
    set_seed(CFG.RANDOM_SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plots").mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.weight": "bold",
        "axes.labelweight": "bold", "font.size": 13,
        "axes.spines.top": True, "axes.spines.right": True,
    })
    save_environment_report()
    with open(OUT / "run_configuration.json", "w", encoding="utf-8") as f:
        json.dump(asdict(CFG), f, indent=2)

    X, y, clean_dataset = load_and_clean_data(CFG.DATASET_PATH, CFG.TARGET_COLUMN)
    create_data_plots(X, y)

    X_dev, X_eval, y_dev, y_eval = train_test_split(
        X.to_numpy(dtype=float), y.to_numpy(dtype=int),
        test_size=1.0 - CFG.DEVELOPMENT_FRACTION,
        random_state=CFG.RANDOM_SEED, stratify=y.to_numpy(dtype=int)
    )
    split_report = {
        "unique_records": len(X), "development_records": len(X_dev),
        "five_fold_cv_pool_records": len(X_eval),
        "development_class_counts": {str(k): int(v) for k, v in pd.Series(y_dev).value_counts().sort_index().items()},
        "cv_pool_class_counts": {str(k): int(v) for k, v in pd.Series(y_eval).value_counts().sort_index().items()},
        "random_seed": CFG.RANDOM_SEED
    }
    with open(OUT / "development_cv_split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2)
    

    print("\nSelecting TO parameters using only the development subset...")
    to_params = triangular_optimization(X_dev, y_dev)
   
    print("\nRunning full ISRT-LSTM five-fold cross-validation...")
    full_oof, full_fold_rows, full_metrics = cross_validate_isrt(
        X_eval, y_eval, to_params,
        use_dgpn=True, use_capsules=True, use_se=True,
        use_residual=True, lstm_units=128, output_prefix="Full_ISRT_LSTM"
    )

    if CFG.RUN_ABLATION:
        print("\nRunning  ablation configurations...")
        run_ablation_study(X_dev, y_dev, X_eval, y_eval, to_params)

    if CFG.RUN_BASELINES:
        print("\nRunning baseline model comparison...")
        evaluate_baselines(X_eval, y_eval)

    if CFG.RUN_SECURITY_HASH:
        print("\nRunning SHA-256 integrity demonstration...")
        run_hash_integrity(clean_dataset)

    

if __name__ == "__main__":
    main()
