# 🎬 Zee Recommender Systems: Personalised Movie Recommendations

A recommender system built on the **MovieLens 1M** dataset (1,000,209 ratings, 6,040 users, 3,952 movies). It compares four collaborative-filtering approaches and shows personalised top-N movie suggestions.

## Problem statement
Create a recommender system that shows personalised movie recommendations based on the ratings a user has given and on the ratings of other, similar users, in order to improve user experience.

## Approaches implemented
| # | Approach | Technique |
|---|----------|-----------|
| 1 | Item-based CF | Pearson correlation on a movie x user pivot table |
| 2 | Item-based CF | Cosine similarity matrices, CSR sparse matrix, KNN (`sklearn.neighbors.NearestNeighbors`) |
| 3 | Matrix factorisation | `Surprise` SVD with d = 4 latent factors, evaluated with RMSE and MAPE |
| 4 | Embedding-based similarity | Item-item and user-user cosine similarity on MF embeddings; d = 2 visualisation (direct, PCA, t-SNE) |
| 5 | User-based CF | Pearson similarity between a new user and the 100 users with most movies in common; weighted-rating scoring |

## Project structure
```
.
├── zee_recommender_system.py   # full, commented solution (also usable cell-by-cell in Jupyter)
├── README.md
├── data/                       # put movies.dat, ratings.dat, users.dat here (not committed)
└── outputs/                    # generated plots
```

## Dataset
Download MovieLens 1M (`movies.dat`, `ratings.dat`, `users.dat`) and place the files in `data/`. Files are `::` separated and encoded in `ISO-8859-1`.

## Setup & run
```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn scikit-surprise
python zee_recommender_system.py --data_dir data --out_dir outputs
```

## Workflow
1. **Load & merge**: `pd.read_csv(sep="::", engine="python", encoding="ISO-8859-1")`, then merge ratings, users and movies into one dataframe.
2. **EDA & cleaning**: shape, dtypes, nulls, duplicates, rating range, consistency checks.
3. **Feature engineering**: `ReleaseYear` (regex from title), `Decade`, `RatingYear`, `MovieAge`, readable age and occupation labels, primary genre.
4. **Aggregation**: average rating and number of ratings per movie.
5. **Pivot table**: users x movie titles. NaN is kept for Pearson (pairwise-complete correlation) and imputed with 0 for cosine similarity.
6. **Recommenders**: Pearson, cosine/KNN, MF, MF-embedding similarity, user-based.
7. **Evaluation**: 80/20 random hold-out of individual ratings; RMSE and MAPE on the hidden ratings.

## Results
Run the script to reproduce these and fill in your own numbers.

| Metric | Value |
|--------|-------|
| MF (d=4) RMSE | _fill from script output_ |
| MF (d=4) MAPE | _fill from script output_ |

Example recommendations for *Liar Liar (1997)*: _paste the top results for each method._

## Train/test split for matrix factorisation
A user x item matrix cannot be split by whole rows or columns without creating cold-start users or items. Instead, a random fraction of individual ratings is held out. Alternatives are leave-one-out per user and a time-based split (train on older ratings, test on the newest), which best mimics production.

## Key learnings
- Pearson on NaN-aware pivots avoids treating "not watched" as "disliked"; a minimum co-rater threshold removes spurious correlations.
- Cosine similarity on sparse data benefits from CSR storage.
- MF embeddings are dense and low-dimensional, which gives less noisy similarity than raw rating vectors.
- Recommendation quality is best judged by both error metrics and qualitative sanity checks.

## Possible extensions
Hybrid models using genres and demographics, implicit-feedback models (ALS), time-aware splits, hyper-parameter tuning, ranking metrics (Precision@K, NDCG).

## Tech stack
Python, pandas, NumPy, SciPy, scikit-learn, Surprise, Matplotlib, Seaborn.