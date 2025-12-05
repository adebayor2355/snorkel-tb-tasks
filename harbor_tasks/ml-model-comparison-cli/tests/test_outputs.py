# This is a template test file. Each of these functions will be called
# by the test harness to evaluate the final state of the terminal

from pathlib import Path
import json


RESULTS_PATH = Path("/app/results.json")


def _load_results() -> dict:
    assert RESULTS_PATH.exists(), "/app/results.json was not created by the solution"
    data = json.loads(RESULTS_PATH.read_text())
    assert isinstance(data, dict), "results.json must contain a JSON object"
    return data


def test_top_level_keys_present():
    """results.json must expose the core sections of the evaluation report."""
    data = _load_results()
    for key in ["metadata", "folds", "summary", "statistics"]:
        assert key in data, f"Missing top-level key: {key}"


def test_metadata_fields():
    """Metadata should describe dataset, models, and CV scheme."""
    data = _load_results()
    meta = data["metadata"]
    for key in [
        "data_path",
        "n_samples",
        "n_features",
        "feature_names",
        "random_seed",
        "model_a",
        "model_b",
        "cv_scheme",
    ]:
        assert key in meta, f"Missing metadata field: {key}"

    assert isinstance(meta["n_samples"], int) and meta["n_samples"] > 0
    assert isinstance(meta["n_features"], int) and meta["n_features"] > 0
    assert isinstance(meta["feature_names"], list)
    assert len(meta["feature_names"]) == meta["n_features"]


def test_folds_structure_and_length():
    """We expect exactly 10 folds for a 5x2 CV scheme and specific metrics."""
    data = _load_results()
    folds = data["folds"]
    assert isinstance(folds, list), "folds must be a list"
    assert len(folds) == 10, f"Expected 10 folds for 5x2 CV, got {len(folds)}"

    required = [
        "outer_iter",
        "fold_index",
        "model_a_roc_auc",
        "model_a_f1",
        "model_b_roc_auc",
        "model_b_f1",
        "roc_auc_diff",
        "f1_diff",
    ]
    for idx, fold in enumerate(folds):
        for key in required:
            assert key in fold, f"Missing {key} in fold #{idx}"
        # Metric sanity checks
        for metric_key in [
            "model_a_roc_auc",
            "model_b_roc_auc",
            "model_a_f1",
            "model_b_f1",
        ]:
            val = fold[metric_key]
            assert 0.0 <= val <= 1.0, f"{metric_key} out of [0,1] range: {val}"


def test_summary_and_statistics():
    """summary must expose per-model means and BCa CIs; statistics exposes p-values."""
    data = _load_results()
    summary = data["summary"]
    assert "model_a" in summary and "model_b" in summary, (
        "summary must have both models"
    )

    for mk in ["model_a", "model_b"]:
        m = summary[mk]
        for key in ["name", "roc_auc_mean", "roc_auc_ci", "f1_mean", "f1_ci"]:
            assert key in m, f"Missing {key} in summary[{mk}]"
        for ci_key in ["roc_auc_ci", "f1_ci"]:
            ci = m[ci_key]
            assert isinstance(ci, list) or isinstance(ci, tuple)
            assert len(ci) == 2, f"{ci_key} for {mk} must have length 2"

    stats = data["statistics"]
    assert "dietterich_5x2cv" in stats, "statistics must include Dietterich test entry"
    assert "delong_auc" in stats, "statistics must include DeLong-style test entry"

    for key in ["dietterich_5x2cv", "delong_auc"]:
        entry = stats[key]
        assert "metric" in entry
        assert "p_value" in entry
        p = entry["p_value"]
        assert 0.0 <= p <= 1.0, f"{key} p_value must lie in [0,1], got {p}"
