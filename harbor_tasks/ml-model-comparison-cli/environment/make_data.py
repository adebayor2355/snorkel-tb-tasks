#!/usr/bin/env python
"""
Utility script to create a synthetic binary classification dataset at /app/data.csv.

This is used by the oracle solution so that the task is self-contained.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic binary dataset.")
    parser.add_argument(
        "--output-path",
        type=str,
        default="/app/data.csv",
        help="Where to write the generated CSV.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of samples to generate.",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=20,
        help="Number of total features.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    X, y = make_classification(
        n_samples=args.n_samples,
        n_features=args.n_features,
        n_informative=10,
        n_redundant=5,
        n_repeated=0,
        n_clusters_per_class=2,
        weights=[0.7, 0.3],
        flip_y=0.01,
        class_sep=1.0,
        random_state=args.random_seed,
    )

    feature_names = [f"feature_{i}" for i in range(args.n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Wrote dataset with shape {df.shape} to {output_path}")


if __name__ == "__main__":
    main()
