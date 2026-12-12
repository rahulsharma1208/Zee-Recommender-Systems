"""Serve personalized recommendations from a locally trained artifact."""

from pathlib import Path

import joblib
import numpy as np
import streamlit as st


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def recommend(model, rated_indices, ratings, limit):
    """Estimate a new user's bias and factors with regularized least squares."""
    factors = model["item_factors"]
    baseline = model["global_mean"] + model["item_bias"]
    # Regularization stabilizes the estimates for users with only a few ratings.
    features = np.column_stack((np.ones(len(factors)), factors))
    rated_features = features[rated_indices]
    targets = np.asarray(ratings) - baseline[rated_indices]
    penalty = np.eye(features.shape[1]) * 0.5
    user_weights = np.linalg.solve(
        rated_features.T @ rated_features + penalty, rated_features.T @ targets
    )
    scores = baseline + features @ user_weights
    eligible = model["counts"] >= 50
    eligible[rated_indices] = False
    candidates = np.flatnonzero(eligible)
    top = candidates[np.argsort(-scores[candidates], kind="stable")[:limit]]
    return [
        {"Movie": model["titles"][i], "Genres": model["genres"][i],
         "Predicted rating": round(float(np.clip(scores[i], 1, 5)), 2)}
        for i in top
    ]


st.set_page_config(page_title="Zee Movie Recommendations", page_icon="🎬")
st.title("Zee Movie Recommendations")
st.write("Choose at least three movies you’ve seen and rate them to get suggestions.")
model_path = Path(__file__).resolve().parent / "model" / "zee_model.joblib"
if not model_path.is_file():
    st.error("Missing model/zee_model.joblib. Run train_export.py or add the supplied model.")
    st.stop()

model = load_model(model_path)
title_order = sorted(range(len(model["titles"])), key=lambda i: model["titles"][i].casefold())
selected = st.multiselect("Movies you’ve seen", title_order, format_func=model["titles"].__getitem__)
if len(selected) < 3:
    st.info("Select at least three movies to continue.")
    st.stop()

with st.form("ratings"):
    ratings = [
        st.slider(model["titles"][index], 1, 5, 4, key=f"rating-{index}")
        for index in selected
    ]
    limit = st.select_slider("Number of recommendations", options=[5, 10, 15, 20], value=10)
    submitted = st.form_submit_button("Recommend movies")

if submitted:
    rows = recommend(model, selected, ratings, limit)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No eligible titles remain after removing the movies you selected.")
