from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple, List

from .drift import compute_cdr_by_method
from .report import build_meta_report, build_winner_report
from .scoring import compute_trust_score_from_summary


def load_summary(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected summary_by_method dict, got {type(data).__name__}")
    return data


def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_trust_score_outputs(
    summary_by_method: Dict[str, Dict[str, Any]],
    output_dir: str,
    previous_summary_by_method: Optional[Dict[str, Dict[str, Any]]] = None,
    run_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)

    cdr_by_method = None
    if previous_summary_by_method is not None:
        cdr_by_method, cdr_details = compute_cdr_by_method(
            current_summary_by_method=summary_by_method,
            previous_summary_by_method=previous_summary_by_method,
        )
        save_json(os.path.join(output_dir, "cdr_by_method.json"), cdr_by_method)
        save_json(os.path.join(output_dir, "cdr_details_by_method.json"), cdr_details)

    trust_results, ranking, winner = compute_trust_score_from_summary(
        summary_by_method=summary_by_method,
        cdr_by_method=cdr_by_method,
    )

    meta = build_meta_report(trust_results)
    winner_report = build_winner_report(ranking, trust_results)
    winner_report.update(winner)

    save_json(os.path.join(output_dir, "trust_report.json"), trust_results)
    save_json(os.path.join(output_dir, "trust_ranking.json"), ranking)
    save_json(os.path.join(output_dir, "meta_report.json"), meta)
    save_json(os.path.join(output_dir, "winner.json"), winner_report)

    if run_id:
        save_json(os.path.join(output_dir, f"trust_report_run_{run_id}.json"), trust_results)
        save_json(os.path.join(output_dir, f"trust_ranking_run_{run_id}.json"), ranking)
        save_json(os.path.join(output_dir, f"winner_run_{run_id}.json"), winner_report)

    return trust_results, ranking, winner_report
