"""Fit the selected SVD configuration and export the item-side serving data."""

import argparse
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD


def train(data_dir):
    ratings = pd.read_csv(
        data_dir / "zee-ratings.dat", sep="::", engine="python", encoding="latin-1",
        header=0, names=["UserID", "MovieID", "Rating", "Timestamp"],
    )
    movies = pd.read_csv(
        data_dir / "zee-movies.dat", sep="::", engine="python", encoding="latin-1",
        header=0, names=["MovieID", "Title", "Genres"],
    ).set_index("MovieID")
    if not movies.index.is_unique:
        raise ValueError("The movie catalog contains duplicate MovieIDs.")
    ratings = (
        ratings.dropna().loc[
            lambda x: x["Rating"].between(1, 5)
            & x["Timestamp"].gt(0)
            & x["MovieID"].isin(movies.index)
        ]
        .sort_values("Timestamp", kind="stable")
        .drop_duplicates(["UserID", "MovieID"], keep="last")
        .sort_index()
    )
    data = Dataset.load_from_df(ratings[["UserID", "MovieID", "Rating"]], Reader(rating_scale=(1, 5)))
    trainset = data.build_full_trainset()
    model = SVD(n_factors=32, reg_all=0.05, n_epochs=30, random_state=42).fit(trainset)
    ids = [trainset.to_raw_iid(i) for i in range(trainset.n_items)]
    catalog = movies.loc[ids]
    return {
        "version": 1,
        "titles": catalog["Title"].tolist(),
        "genres": catalog["Genres"].tolist(),
        "movie_ids": ids,
        "item_factors": np.asarray(model.qi),
        "item_bias": np.asarray(model.bi),
        "global_mean": float(trainset.global_mean),
        "counts": ratings["MovieID"].value_counts().reindex(ids).to_numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("model"))
    parser.add_argument("--format", choices=("joblib", "pickle", "both"), default="joblib")
    args = parser.parse_args()

    bundle = train(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.format in ("joblib", "both"):
        path = args.output_dir / "zee_model.joblib"
        joblib.dump(bundle, path, compress=3)
        print(f"Saved {path}")
    if args.format in ("pickle", "both"):
        path = args.output_dir / "zee_model.pkl"
        with path.open("wb") as file:
            pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
