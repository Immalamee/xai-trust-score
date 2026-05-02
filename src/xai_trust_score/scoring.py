from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def safe_float(x: Any) -> float:
    try:
        value = float(x)
    except Exception:
        return float("nan")
    if not np.isfinite(value):
        return float("nan")
    return value


def json_float(x: Any):
    value = safe_float(x)
    if not np.isfinite(value):
        return None
    return float(value)


def nanmean(values: List[Any]) -> float:
    arr = np.array([safe_float(v) for v in values], dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


def clip01(x: Any) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(value, 0.0, 1.0))


def lower_better_01(x: Any) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(1.0 - value, 0.0, 1.0))


def exp_decay_score(x: Any, scale: float) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    scale = max(float(scale), 1e-8)
    return float(math.exp(-max(value, 0.0) / scale))


def signed_gap_score(x: Any) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    return float(np.clip(0.5 + 0.5 * value, 0.0, 1.0))


def positive_growth_score(x: Any, scale: float) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    if value <= 0:
        return 0.0
    scale = max(float(scale), 1e-8)
    return float(1.0 - math.exp(-value / scale))


def mid_preference_score(x: Any, target: float = 0.15, width: float = 0.25) -> float:
    value = safe_float(x)
    if not np.isfinite(value):
        return float("nan")
    width = max(float(width), 1e-8)
    score = 1.0 - min(abs(value - target) / width, 1.0)
    return float(np.clip(score, 0.0, 1.0))


def flatten_summary_row(stats: Dict[str, Any]) -> Dict[str, float]:
    row: Dict[str, float] = {"count": float(stats.get("count", 0))}
    for key, value in stats.items():
        if key == "count":
            continue
        if isinstance(value, dict) and "mean" in value:
            row[key] = safe_float(value.get("mean"))
        else:
            row[key] = safe_float(value)
    return row


def compute_explainability_score(row: Dict[str, Any], weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    if weights is None:
        weights = {
            "faithfulness": 0.55,
            "coherence": 0.15,
            "stability": 0.20,
            "understandability": 0.10,
        }

    deletion_auc = safe_float(row.get("deletion_auc", np.nan))
    insertion_auc = safe_float(row.get("insertion_auc", np.nan))
    morf_auc = safe_float(row.get("morf_auc", np.nan))
    lerf_auc = safe_float(row.get("lerf_auc", np.nan))
    morf_lerf_gap = safe_float(row.get("morf_lerf_gap", np.nan))
    morf_aopc = safe_float(row.get("morf_aopc", np.nan))
    morf_random_gap = safe_float(row.get("morf_random_gap", np.nan))
    infidelity = safe_float(row.get("infidelity", np.nan))
    sparsity = safe_float(row.get("sparsity", np.nan))
    heat_valid = safe_float(row.get("heat_valid", 1.0))
    comprehensiveness = safe_float(row.get("comprehensiveness", np.nan))
    sufficiency = safe_float(row.get("sufficiency", np.nan))

    robustness_score = safe_float(row.get("robustness_score", np.nan))
    robust_corr_mean = safe_float(row.get("robust_corr_mean", np.nan))
    robust_topk_iou_mean = safe_float(row.get("robust_topk_iou_mean", np.nan))

    faithfulness = nanmean([
        lower_better_01(deletion_auc),
        clip01(insertion_auc),
        lower_better_01(morf_auc),
        clip01(lerf_auc),
        signed_gap_score(morf_lerf_gap),
        positive_growth_score(morf_aopc, scale=0.20),
        positive_growth_score(morf_random_gap, scale=0.10),
        exp_decay_score(infidelity, scale=3.0),
        clip01(comprehensiveness),
        lower_better_01(sufficiency),
    ])

    coherence = nanmean([
        clip01(heat_valid),
        mid_preference_score(sparsity, target=0.15, width=0.25),
        signed_gap_score(insertion_auc - deletion_auc),
    ])

    stability = nanmean([
        clip01(robustness_score),
        clip01(robust_corr_mean),
        clip01(robust_topk_iou_mean),
    ])

    understandability = nanmean([
        clip01(heat_valid),
        mid_preference_score(sparsity, target=0.12, width=0.20),
    ])

    components = {
        "faithfulness": faithfulness,
        "coherence": coherence,
        "stability": stability,
        "understandability": understandability,
    }

    weighted_sum = 0.0
    used_weight = 0.0
    for name, score in components.items():
        if np.isfinite(score):
            weight = float(weights.get(name, 0.0))
            weighted_sum += weight * score
            used_weight += weight

    score = float(weighted_sum / used_weight) if used_weight > 0 else float("nan")
    return {
        "score": json_float(score),
        "components": {k: json_float(v) for k, v in components.items()},
        "weights": {k: float(v) for k, v in weights.items()},
    }


def compute_robustness_index(row: Dict[str, Any], weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    if weights is None:
        weights = {
            "adversarial_like": 0.20,
            "noise_like": 0.20,
            "explanation": 0.60,
        }

    prediction_class_stability = safe_float(row.get("prediction_class_stability", np.nan))
    prediction_conf_delta_mean = safe_float(row.get("prediction_conf_delta_mean", np.nan))
    robust_corr_mean = safe_float(row.get("robust_corr_mean", np.nan))
    robust_topk_iou_mean = safe_float(row.get("robust_topk_iou_mean", np.nan))

    adversarial_like = clip01(prediction_class_stability)
    noise_like = exp_decay_score(prediction_conf_delta_mean, scale=0.05)
    explanation = nanmean([
        clip01(robust_corr_mean),
        clip01(robust_topk_iou_mean),
    ])

    components = {
        "adversarial_like": adversarial_like,
        "noise_like": noise_like,
        "explanation": explanation,
    }

    weighted_sum = 0.0
    used_weight = 0.0
    for name, score in components.items():
        if np.isfinite(score):
            weight = float(weights.get(name, 0.0))
            weighted_sum += weight * score
            used_weight += weight

    score = float(weighted_sum / used_weight) if used_weight > 0 else float("nan")
    return {
        "score": json_float(score),
        "components": {k: json_float(v) for k, v in components.items()},
        "weights": {k: float(v) for k, v in weights.items()},
    }


def compute_efficiency_score(row: Dict[str, Any], latency_scale: float = 2.0) -> Dict[str, Any]:
    latency_s = safe_float(row.get("latency_s", np.nan))
    score = exp_decay_score(latency_s, scale=latency_scale)
    return {
        "score": json_float(score),
        "latency_s": json_float(latency_s),
        "latency_scale": float(latency_scale),
    }


def compute_trust_score_from_flat_row(
    row: Dict[str, Any],
    es_weights: Optional[Dict[str, float]] = None,
    ri_weights: Optional[Dict[str, float]] = None,
    trust_weights: Optional[Dict[str, float]] = None,
    cdr_value: Optional[float] = None,
    latency_scale: float = 2.0,
    gamma: float = 5.0,
) -> Dict[str, Any]:
    if trust_weights is None:
        trust_weights = {
            "explainability": 0.55,
            "robustness": 0.30,
            "efficiency": 0.15,
        }

    es = compute_explainability_score(row, weights=es_weights)
    ri = compute_robustness_index(row, weights=ri_weights)
    efficiency = compute_efficiency_score(row, latency_scale=latency_scale)

    components: Dict[str, float] = {}
    weight_pool: Dict[str, float] = {}

    es_score = safe_float(es.get("score"))
    if np.isfinite(es_score):
        components["explainability"] = es_score
        weight_pool["explainability"] = float(trust_weights.get("explainability", 0.0))

    ri_score = safe_float(ri.get("score"))
    if np.isfinite(ri_score):
        robust_term = ri_score
        cdr = safe_float(cdr_value)
        if np.isfinite(cdr):
            robust_term = float(ri_score * math.exp(-float(gamma) * max(cdr, 0.0)))
        components["robustness"] = robust_term
        weight_pool["robustness"] = float(trust_weights.get("robustness", 0.0))

    efficiency_score = safe_float(efficiency.get("score"))
    if np.isfinite(efficiency_score):
        components["efficiency"] = efficiency_score
        weight_pool["efficiency"] = float(trust_weights.get("efficiency", 0.0))

    used_weight = sum(weight_pool.values())
    if used_weight > 0:
        normalized_weights = {k: v / used_weight for k, v in weight_pool.items()}
        trust_score = float(sum(normalized_weights[k] * components[k] for k in components.keys()))
    else:
        normalized_weights = {}
        trust_score = float("nan")

    return {
        "trust_score": json_float(trust_score),
        "components": {k: json_float(v) for k, v in components.items()},
        "es": es,
        "ri": ri,
        "efficiency": efficiency,
        "cdr": json_float(cdr_value),
        "gamma": float(gamma),
        "trust_weights_used": normalized_weights,
    }


def compute_trust_score_from_summary(
    summary_by_method: Dict[str, Dict[str, Any]],
    cdr_by_method: Optional[Dict[str, Optional[float]]] = None,
    es_weights: Optional[Dict[str, float]] = None,
    ri_weights: Optional[Dict[str, float]] = None,
    trust_weights: Optional[Dict[str, float]] = None,
    latency_scale: float = 2.0,
    gamma: float = 5.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    results: Dict[str, Any] = {}

    for method, stats in summary_by_method.items():
        flat_row = flatten_summary_row(stats)
        cdr_value = None
        if isinstance(cdr_by_method, dict):
            cdr_value = cdr_by_method.get(method)

        trust = compute_trust_score_from_flat_row(
            row=flat_row,
            es_weights=es_weights,
            ri_weights=ri_weights,
            trust_weights=trust_weights,
            cdr_value=cdr_value,
            latency_scale=latency_scale,
            gamma=gamma,
        )

        results[method] = {
            "count": int(flat_row.get("count", 0)),
            "source_means": {
                k: json_float(v)
                for k, v in flat_row.items()
                if k != "count"
            },
            "trust_score": trust.get("trust_score"),
            "trust": trust,
        }

    ranking: List[Dict[str, Any]] = []
    for method, block in results.items():
        ranking.append({
            "method": method,
            "trust_score": block.get("trust_score"),
            "count": int(block.get("count", 0)),
        })

    ranking.sort(
        key=lambda item: (
            float("inf") if item["trust_score"] is None else -float(item["trust_score"]),
            item["method"],
        )
    )

    winner = {
        "winner_method": ranking[0]["method"] if ranking else None,
        "winner_trust_score": ranking[0]["trust_score"] if ranking else None,
        "top_candidates": ranking[:3],
    }

    return results, ranking, winner
