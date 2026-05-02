from xai_trust_score import compute_trust_score_from_summary


def test_compute_trust_score_from_summary():
    summary = {
        "ig": {
            "count": 1,
            "deletion_auc": {"mean": 0.18, "std": 0.0},
            "insertion_auc": {"mean": 0.70, "std": 0.0},
            "infidelity": {"mean": 1.5, "std": 0.0},
            "sparsity": {"mean": 0.18, "std": 0.0},
            "robustness_score": {"mean": 0.78, "std": 0.0},
            "prediction_class_stability": {"mean": 1.0, "std": 0.0},
            "prediction_conf_delta_mean": {"mean": 0.02, "std": 0.0},
            "robust_corr_mean": {"mean": 0.80, "std": 0.0},
            "robust_topk_iou_mean": {"mean": 0.61, "std": 0.0},
            "latency_s": {"mean": 0.15, "std": 0.0},
        }
    }

    results, ranking, winner = compute_trust_score_from_summary(summary)

    assert "ig" in results
    assert ranking[0]["method"] == "ig"
    assert winner["winner_method"] == "ig"
    assert winner["winner_trust_score"] is not None
