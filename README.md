# Zee Recommender Systems

This project builds and evaluates movie recommendations from the supplied MovieLens 1M data. The notebook is the business-case analysis. The Streamlit app lets a new viewer rate familiar movies and get recommendations.

## Project files

| Path | Purpose |
|---|---|
| `Zee_Recommender_System_Updated.ipynb` | EDA, preprocessing, recommendation models, evaluation, stakeholder summary and questionnaire |
| `data/zee-*.dat` | Copies of the supplied ratings, users and movie files |
| `train_export.py` | Train the selected SVD configuration and export the serving bundle |
| `model/zee_model.joblib` | Model bundle used by the Streamlit app |
| `model/zee_model.pkl` | Equivalent bundle in standard-library pickle format |
| `app.py` | Streamlit entry point |
| `requirements.txt` | Lightweight cloud and local app dependencies |
| `requirements-analysis.txt` | Notebook and training dependencies, including the app requirements |
| `SETUP_AND_DEPLOY.md` | Beginner walkthrough for setup, exports, and Streamlit Community Cloud |
| `APPROACH_REVIEW.md` | Audit of the original analysis and README |

The local copies have headers, use `::` field separators and are read as ISO-8859-1. There are **1,000,209 ratings**, **6,040 users**, and **3,883 catalog entries**. **3,706 titles** have ratings and enter the collaborative-filtering matrix. Its sparsity is **95.53%**.

## Methods and results

The notebook implements item-based Pearson with pairwise co-ratings and minimum support, raw and mean-centred item/user cosine, sparse nearest neighbours, user-based recommendations, Surprise SVD with tuning, latent embeddings, and a `cmfrec` experiment with genre side information.

| Experiment | RMSE | MAPE |
|---|---:|---:|
| Original four-factor SVD example, separate 80/20 split | 0.8714 | 26.38% |
| Global mean, common hold-out | 1.1197 | 38.3037% |
| Item Pearson KNN, common hold-out | 0.8888 | 27.1575% |
| Item cosine KNN, common hold-out | 0.8931 | 27.4711% |
| Tuned SVD, 32 factors, regularization 0.05, common hold-out | 0.8642 | 26.4825% |

The common comparison uses a 70/10/20 random rating split, validates hyperparameters on the middle 10%, and refits on the first 80% before scoring the final 20%. On held-out rated titles, tuned SVD achieved **0.7635 Precision@10** and **0.6420 Recall@10** under the notebook’s candidate and relevance rules. The fixed four-factor temporal check scored **0.9367 RMSE**. Nearly half of later ratings came from users unseen during training. In a separate comparison, the genre-assisted `cmfrec` run scored **0.8634 RMSE** at full coverage. Offline results describe this historical dataset. Engagement and retention would need an online experiment.

For *Liar Liar (1997)*, the original item Pearson example returns *Life (1999)*, *Oliver & Company (1988)*, and *Spy Hard (1996)*. Item cosine KNN returns *Mrs. Doubtfire (1993)*, *Ace Ventura: Pet Detective (1994)*, and *Dumb & Dumber (1994)*.

The demo refits the selected 32-factor model on all valid ratings, exports item-side parameters and estimates a new viewer’s profile from their input with regularized least squares. It removes supplied titles from the results and considers movies with at least 50 historical ratings. Its onboarding recommendations have separate behavior from the notebook’s hold-out experiments.

## Run the app locally

From this folder in Terminal, using Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For the full notebook, install `requirements-analysis.txt` and run `python -m jupyterlab`. See [Setup and deployment](SETUP_AND_DEPLOY.md) for the full workflow.
