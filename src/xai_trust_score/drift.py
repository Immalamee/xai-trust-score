from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .scoring import flatten_summary_row, json_float, safe_float


DEFAULT_CDR_SCALES = {
    "deletion_auc": 0.20,
    "insertion_auc": 0.20,
    "morf_auc": 0.20,
    "lerf_auc": 0.20,
    "morf_lerf_gap": 0.20,
    "morf_aopc": 0.20,
    "morf_random_gap": 0.20,
    "infidelity": 5.0,
    "sparsity": 0.20,
    "sufficiency": 0.20,
    "comprehensiveness": 0.20,
    "robustness_score": 0.20,
    "robust_corr_mean": 0.20,
    "robust_topk_iou_mean": 0.20,
    "latency_s": 2.0,
    "heat_valid": 1.0,
}


def compute_method_cdr(
    current_row: Dict[str, Any],
    previous_row: Optional[Dict[str, Any]],
    metric_scales: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    if metric_scales is None:
        metric_scales = dict(DEFAULT_CDR_SCALES)

    if previous_row is None:
        return {
            "cdr": None,
            "components": {},
            "missing_previous": True,
        }

    components: Dict[str, float] = {}

    for metric_name, scale in metric_scales.items():
        curr = safe_float(current_row.get(metric_name, np.nan))
        prev = safe_float(previous_row.get(metric_name, np.nan))
        if not np.isfinite(curr) or not np.isfinite(prev):
            continue

        scale = max(float(scale), 1e-8)
        diff = abs(curr - prev) / scale
        components[metric_name] = float(np.clip(diff, 0.0, 1.0))

    if components:
        cdr = float(np.mean(list(components.values())))
    else:
        cdr = float("nan")

    return {
        "cdr": json_float(cdr),
        "components": {k: json_float(v) for k, v in components.items()},
        "missing_previous": False,
    }


def compute_cdr_by_method(
    current_summary_by_method: Dict[str, Dict[str, Any]],
    previous_summary_by_method: Optional[Dict[str, Dict[str, Any]]],
    metric_scales: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Any]]:
    current_flat = {
        method: flatten_summary_row(stats)
        for method, stats in current_summary_by_method.items()
    }

    previous_flat = {}
    if previous_summary_by_method is not None:
        previous_flat = {
            method: flatten_summary_row(stats)
            for method, stats in previous_summary_by_method.items()
        }

    cdr_by_method: Dict[str, Optional[float]] = {}
    details: Dict[str, Any] = {}

    for method, current_row in current_flat.items():
        previous_row = previous_flat.get(method)
        detail = compute_method_cdr(
            current_row=current_row,
            previous_row=previous_row,
            metric_scales=metric_scales,
        )
        details[method] = detail
        cdr_by_method[method] = detail["cdr"]

    return cdr_by_method, details
