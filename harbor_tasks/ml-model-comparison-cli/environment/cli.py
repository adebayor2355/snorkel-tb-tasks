#!/usr/bin/env python
"""
CLI to compare two classifiers on a binary dataset using a 5x2 stratified CV scheme.

It writes a JSON report with per-fold ROC-AUC and F1 scores, bootstrap BCa CIs,
and simple significance tests (Dietterich-style for F1 and bootstrap-based for AUC).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass
class FoldMetrics:
    outer_iter: int
    fold_index: int
    model_a_roc_auc: float
    model_a_f1: float
    model_b_roc_auc: float
    model_b_f1: float
    roc_auc_diff: float
    f1_diff: float


@dataclass
class ModelSummary:
    name: str
    roc_auc_mean: float
    roc_auc_ci: Tuple[float, float]
    f1_mean: float
    f1_ci: Tuple[float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two classifiers with 5x2 stratified CV and statistical tests.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="/app/data.csv",
        help="Path to CSV file containing features and a 'target' column.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="/app/results.json",
        help="Where to write the JSON report.",
    )
    parser.add_argument(
        "--model-a",
        type=str,
        default="logreg",
        help="Name of the first model (e.g. 'logreg').",
    )
    parser.add_argument(
        "--model-b",
        type=str,
        default="random_forest",
        help="Name of the second model (e.g. 'random_forest').",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility.",
    )
    return parser.parse_args()


def load_data(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    if "target" not in df.columns:
        raise ValueError("Expected a 'target' column in the input CSV.")
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["target"].to_numpy()
    return X, y, feature_cols


def build_model(name: str, random_state: int):
    name = name.lower()
    if name in {"logreg", "logistic_regression"}:
        return LogisticRegression(
            solver="liblinear",
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    if name in {"rf", "random_forest"}:
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model name: {name}")


def _bca_ci(
    values: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """
    Compute a BCa bootstrap confidence interval for the mean of `values`.

    This is a light-weight implementation suitable for small sample sizes.
    """
    values = np.asarray(values, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)

    n = values.shape[0]
    if n < 2:
        # Not enough data for jackknife; just return the value itself.
        return float(values.mean()), float(values.mean())

    # Observed statistic
    theta_hat = float(values.mean())

    # Bootstrap distribution of the statistic
    boot_stats = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_stats[b] = float(values[idx].mean())
    boot_stats.sort()

    # Bias-correction term z0
    prop_less = (boot_stats < theta_hat).mean()
    # Clip to avoid infinities
    prop_less = min(max(prop_less, 1e-6), 1 - 1e-6)
    z0 = stats.norm.ppf(prop_less)

    # Jackknife estimates for acceleration
    jack_stats = np.empty(n, dtype=float)
    for i in range(n):
        jack_sample = np.delete(values, i)
        jack_stats[i] = float(jack_sample.mean())
    jack_mean = jack_stats.mean()
    num = np.sum((jack_mean - jack_stats) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack_stats) ** 2) ** 1.5)
    if den == 0.0:
        a = 0.0
    else:
        a = num / den

    # Helper to compute adjusted alpha value
    def _alpha_bca(alpha_raw: float) -> float:
        z = stats.norm.ppf(alpha_raw)
        adj = z0 + (z0 + z) / max(1e-12, (1.0 - a * (z0 + z)))
        return float(stats.norm.cdf(adj))

    alpha_low = _alpha_bca(alpha / 2.0)
    alpha_high = _alpha_bca(1.0 - alpha / 2.0)

    def _percentile(arr: np.ndarray, q: float) -> float:
        q = min(max(q, 0.0), 1.0)
        # use linear interpolation between points
        pos = q * (len(arr) - 1)
        lower = int(np.floor(pos))
        upper = int(np.ceil(pos))
        if lower == upper:
            return float(arr[lower])
        weight = pos - lower
        return float(arr[lower] * (1.0 - weight) + arr[upper] * weight)

    ci_low = _percentile(boot_stats, alpha_low)
    ci_high = _percentile(boot_stats, alpha_high)
    return ci_low, ci_high


def dietterich_5x2cv_ttest(diffs: np.ndarray) -> float:
    """
    Approximate Dietterich's 5x2cv paired t-test.

    `diffs` should be a 1D array of length 10 containing score differences
    for (model_b - model_a) across the 5x2 folds.
    """
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size != 10:
        raise ValueError(f"Expected 10 differences for 5x2cv, got {diffs.size}")

    # Pair the differences: for each iteration i we have two folds
    d_i1 = diffs[0::2]
    d_i2 = diffs[1::2]

    # Numerator: sum of first-fold differences
    numerator = d_i1.sum()

    # Denominator: sqrt( (1/5) * sum( d_i1^2 + d_i2^2 ) )
    denom_terms = d_i1**2 + d_i2**2
    denom = np.sqrt((1.0 / 5.0) * denom_terms.sum())
    if denom == 0.0:
        # No variability, treat as non-significant
        return 1.0

    t_stat = numerator / denom
    # Degrees of freedom = number of iterations (5)
    df = 5
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df))
    return float(p_value)


def bootstrap_auc_p_value(
    auc_a: np.ndarray,
    auc_b: np.ndarray,
    n_bootstrap: int = 4000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Simple paired bootstrap significance test for AUC difference.

    This is not a full analytic DeLong implementation, but provides a
    reasonable approximation using resampling of per-fold AUC differences.
    """
    auc_a = np.asarray(auc_a, dtype=float)
    auc_b = np.asarray(auc_b, dtype=float)
    if auc_a.shape != auc_b.shape:
        raise ValueError("auc_a and auc_b must have the same shape")

    if rng is None:
        rng = np.random.default_rng(123)

    diffs = auc_b - auc_a
    observed = float(diffs.mean())
    n = diffs.size
    if n < 2:
        return 1.0

    boot_means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(diffs[idx].mean())

    # Two-sided p-value: fraction of bootstrap means at least as extreme
    extreme = np.mean(np.abs(boot_means) >= abs(observed))
    return float(extreme)


def nested_5x2_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_a_name: str,
    model_b_name: str,
    random_seed: int,
) -> Tuple[List[FoldMetrics], Dict]:
    """
    Run a 5x2 stratified CV scheme and collect per-fold metrics and statistics.
    """
    rng = np.random.default_rng(random_seed)

    folds: List[FoldMetrics] = []
    auc_a_list: List[float] = []
    auc_b_list: List[float] = []
    f1_a_list: List[float] = []
    f1_b_list: List[float] = []
    f1_diffs: List[float] = []

    n_splits_outer = 5

    for outer_iter in range(n_splits_outer):
        # For each iteration we draw a different shuffle split (2 folds)
        sss = StratifiedShuffleSplit(
            n_splits=2,
            test_size=0.5,
            random_state=random_seed + outer_iter,
        )

        fold_idx = 0
        for train_idx, test_idx in sss.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Build fresh models each time
            model_a = build_model(
                model_a_name,
                random_state=random_seed + outer_iter * 10 + fold_idx,
            )
            model_b = build_model(
                model_b_name,
                random_state=random_seed + outer_iter * 10 + fold_idx + 1,
            )

            model_a.fit(X_train, y_train)
            model_b.fit(X_train, y_train)

            # Probabilities for ROC-AUC
            prob_a = model_a.predict_proba(X_test)[:, 1]
            prob_b = model_b.predict_proba(X_test)[:, 1]

            # Hard predictions for F1
            pred_a = (prob_a >= 0.5).astype(int)
            pred_b = (prob_b >= 0.5).astype(int)

            auc_a = roc_auc_score(y_test, prob_a)
            auc_b = roc_auc_score(y_test, prob_b)
            f1_a = f1_score(y_test, pred_a)
            f1_b = f1_score(y_test, pred_b)

            auc_a_list.append(float(auc_a))
            auc_b_list.append(float(auc_b))
            f1_a_list.append(float(f1_a))
            f1_b_list.append(float(f1_b))
            f1_diff = float(f1_b - f1_a)
            f1_diffs.append(f1_diff)

            folds.append(
                FoldMetrics(
                    outer_iter=outer_iter,
                    fold_index=fold_idx,
                    model_a_roc_auc=float(auc_a),
                    model_a_f1=float(f1_a),
                    model_b_roc_auc=float(auc_b),
                    model_b_f1=float(f1_b),
                    roc_auc_diff=float(auc_b - auc_a),
                    f1_diff=f1_diff,
                )
            )

            fold_idx += 1

    auc_a_arr = np.asarray(auc_a_list, dtype=float)
    auc_b_arr = np.asarray(auc_b_list, dtype=float)
    f1_a_arr = np.asarray(f1_a_list, dtype=float)
    f1_b_arr = np.asarray(f1_b_list, dtype=float)
    f1_diffs_arr = np.asarray(f1_diffs, dtype=float)

    # Summaries with BCa CIs
    ci_auc_a = _bca_ci(auc_a_arr, rng=rng)
    ci_auc_b = _bca_ci(auc_b_arr, rng=rng)
    ci_f1_a = _bca_ci(f1_a_arr, rng=rng)
    ci_f1_b = _bca_ci(f1_b_arr, rng=rng)

    summary_a = ModelSummary(
        name=model_a_name,
        roc_auc_mean=float(auc_a_arr.mean()),
        roc_auc_ci=ci_auc_a,
        f1_mean=float(f1_a_arr.mean()),
        f1_ci=ci_f1_a,
    )
    summary_b = ModelSummary(
        name=model_b_name,
        roc_auc_mean=float(auc_b_arr.mean()),
        roc_auc_ci=ci_auc_b,
        f1_mean=float(f1_b_arr.mean()),
        f1_ci=ci_f1_b,
    )

    # Tests
    dietterich_p = dietterich_5x2cv_ttest(f1_diffs_arr)
    delong_like_p = bootstrap_auc_p_value(auc_a_arr, auc_b_arr, rng=rng)

    stats_dict = {
        "dietterich_5x2cv": {"metric": "f1", "p_value": float(dietterich_p)},
        "delong_auc": {"metric": "roc_auc", "p_value": float(delong_like_p)},
    }

    summary_dict = {
        "model_a": asdict(summary_a),
        "model_b": asdict(summary_b),
    }

    return folds, {"summary": summary_dict, "statistics": stats_dict}


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_path)
    output_path = Path(args.output_path)

    X, y, feature_names = load_data(data_path)

    folds, stats_summary = nested_5x2_cv(
        X=X,
        y=y,
        model_a_name=args.model_a,
        model_b_name=args.model_b,
        random_seed=args.random_seed,
    )

    report: Dict = {
        "metadata": {
            "data_path": str(data_path),
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "feature_names": list(feature_names),
            "random_seed": int(args.random_seed),
            "model_a": args.model_a,
            "model_b": args.model_b,
            "cv_scheme": "stratified 5x2 shuffle split",
        },
        "folds": [asdict(f) for f in folds],
        "summary": stats_summary["summary"],
        "statistics": stats_summary["statistics"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote JSON report to {output_path}")


if __name__ == "__main__":
    main()
