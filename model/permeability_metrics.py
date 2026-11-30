from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


CLASSIFICATION_THRESHOLD = -6.0


def get_cindex(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pair_count = 0
    concordant = 0.0
    for i in range(1, len(y_true)):
        for j in range(0, i):
            if y_true[i] > y_true[j]:
                pair_count += 1
                concordant += float(y_pred[i] > y_pred[j])
                concordant += 0.5 * float(y_pred[i] == y_pred[j])
    return concordant / pair_count if pair_count else 0.0


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    ci = float(get_cindex(y_true, y_pred))

    y_cls_true = (y_true >= CLASSIFICATION_THRESHOLD).astype(int)
    y_cls_pred = (y_pred >= CLASSIFICATION_THRESHOLD).astype(int)

    accuracy = float(accuracy_score(y_cls_true, y_cls_pred))
    precision = float(precision_score(y_cls_true, y_cls_pred, zero_division=0))
    recall = float(recall_score(y_cls_true, y_cls_pred, zero_division=0))
    f1 = float(f1_score(y_cls_true, y_cls_pred, zero_division=0))
    auc = 0.0
    if len(np.unique(y_cls_true)) > 1:
        auc = float(roc_auc_score(y_cls_true, y_pred))
    consistency = float(np.mean(y_cls_true == y_cls_pred))

    return {
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "ci": ci,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "consistency": consistency,
    }


def make_prediction_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_index: Sequence[int] | np.ndarray | None = None,
    smiles: Sequence[str] | None = None,
    molecule_class: Sequence[int] | np.ndarray | None = None,
    assay_type: Sequence[int] | np.ndarray | None = None,
    conformer_success: Sequence[bool] | np.ndarray | None = None,
    n_conformers: Sequence[int] | np.ndarray | None = None,
    forcefield_used: Sequence[str] | None = None,
    forcefield_fallback: Sequence[bool] | np.ndarray | None = None,
    aggregation_mode_used: Sequence[str] | None = None,
    aggregation_fallback: Sequence[bool] | np.ndarray | None = None,
    exposure_method_used: Sequence[str] | None = None,
    exposure_method_fallback: Sequence[bool] | np.ndarray | None = None,
    hbond_geometry_mode_used: Sequence[str] | None = None,
    hbond_geometry_fallback: Sequence[bool] | np.ndarray | None = None,
) -> pd.DataFrame:
    y_cls_true = (y_true >= CLASSIFICATION_THRESHOLD).astype(int)
    y_cls_pred = (y_pred >= CLASSIFICATION_THRESHOLD).astype(int)
    frame = pd.DataFrame(
        {
            "true_reg": y_true,
            "pred_reg": y_pred,
            "abs_error": np.abs(y_pred - y_true),
            "squared_error": np.square(y_pred - y_true),
            "true_cls": y_cls_true,
            "pred_cls": y_cls_pred,
            "pred_score": y_pred,
        }
    )

    if sample_index is not None:
        frame.insert(0, "sample_index", list(sample_index))
    if smiles is not None:
        insert_at = 1 if "sample_index" in frame.columns else 0
        frame.insert(insert_at, "canonical_smiles", list(smiles))
    if molecule_class is not None:
        frame["molecule_class_id"] = list(molecule_class)
    if assay_type is not None:
        frame["assay_type_id"] = list(assay_type)
    if conformer_success is not None:
        frame["conformer_success"] = list(conformer_success)
    if n_conformers is not None:
        frame["n_conformers"] = list(n_conformers)
    if forcefield_used is not None:
        frame["forcefield_used"] = list(forcefield_used)
    if forcefield_fallback is not None:
        frame["forcefield_fallback"] = list(forcefield_fallback)
    if aggregation_mode_used is not None:
        frame["aggregation_mode_used"] = list(aggregation_mode_used)
    if aggregation_fallback is not None:
        frame["aggregation_fallback"] = list(aggregation_fallback)
    if exposure_method_used is not None:
        frame["exposure_method_used"] = list(exposure_method_used)
    if exposure_method_fallback is not None:
        frame["exposure_method_fallback"] = list(exposure_method_fallback)
    if hbond_geometry_mode_used is not None:
        frame["hbond_geometry_mode_used"] = list(hbond_geometry_mode_used)
    if hbond_geometry_fallback is not None:
        frame["hbond_geometry_fallback"] = list(hbond_geometry_fallback)

    return frame
