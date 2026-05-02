from __future__ import annotations

from typing import Any, Dict, List

from .scoring import safe_float


def _fmt(value: Any, ndigits: int = 4):
    number = safe_float(value)
    if number != number:
        return None
    return round(float(number), ndigits)


def build_meta_report(trust_results: Dict[str, Any]) -> Dict[str, Any]:
    report: Dict[str, Any] = {}

    for method, block in trust_results.items():
        trust = block.get("trust", {}) or {}
        es = trust.get("es", {}) or {}
        ri = trust.get("ri", {}) or {}
        efficiency = trust.get("efficiency", {}) or {}

        trust_score = _fmt(trust.get("trust_score"))
        es_score = _fmt(es.get("score"))
        ri_score = _fmt(ri.get("score"))
        latency = _fmt(efficiency.get("latency_s"))

        strengths = []
        weaknesses = []

        if trust_score is not None and trust_score >= 0.75:
            strengths.append("high overall trust-score")
        if es_score is not None and es_score >= 0.70:
            strengths.append("strong explainability score")
        if ri_score is not None and ri_score >= 0.70:
            strengths.append("stable explanation behaviour")
        if latency is not None and latency <= 0.20:
            strengths.append("low explanation latency")

        if trust_score is not None and trust_score < 0.60:
            weaknesses.append("low overall trust-score")
        if es_score is not None and es_score < 0.55:
            weaknesses.append("weak explainability score")
        if ri_score is not None and ri_score < 0.55:
            weaknesses.append("limited robustness")
        if latency is not None and latency > 5.0:
            weaknesses.append("high explanation latency")

        report[method] = {
            "trust_score": trust_score,
            "explainability_score": es_score,
            "robustness_index": ri_score,
            "latency_s": latency,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "reason_text": (
                f"Method '{method}' received trust-score={trust_score}, "
                f"ES={es_score}, RI={ri_score}, latency={latency}."
            ),
        }

    return report


def build_winner_report(ranking: List[Dict[str, Any]], trust_results: Dict[str, Any]) -> Dict[str, Any]:
    if not ranking:
        return {
            "winner_method": None,
            "winner_reason": "No methods available for ranking.",
            "top_candidates": [],
        }

    winner_method = ranking[0]["method"]
    winner_block = trust_results.get(winner_method, {})
    winner_trust = winner_block.get("trust", {}) or {}

    return {
        "winner_method": winner_method,
        "winner_trust_score": ranking[0].get("trust_score"),
        "winner_es_score": (winner_trust.get("es", {}) or {}).get("score"),
        "winner_ri_score": (winner_trust.get("ri", {}) or {}).get("score"),
        "top_candidates": ranking[:3],
    }
