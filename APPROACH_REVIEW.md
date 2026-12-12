# Zee business-case approach review

I compared the 10-page approach PDF with the code, narrative, and saved outputs in the original Jupyter notebook. The notebook implements the core recommender work and answers all ten questionnaire items. Data cleanup, user profile integration, evaluation definitions, and the stakeholder-facing synthesis were the main gaps. The supplied notebook is the analysis file, and the revised deliverable uses the same format required by the brief.

## 1. Problem statement and exploratory data analysis

| PDF requirement | Original coverage | Revision |
|---|---|---|
| 1a. Define the problem and success criteria | Met. The notebook links personalized recommendations to accuracy, relevance and engagement. | Preserved. |
| 1b. Explore ratings, demographics, genres and activity | Met. It reports descriptive statistics, data types, rating range, distributions and counts per movie and user. | Preserved. |
| 1c. Explore relationships and anomalies | Met. It includes an age-by-genre heatmap, rating comparisons by demographic group, a rating-count versus average-rating scatter, and high-variance films. | Preserved. |
| 1d. Record initial insights and data limitations | Met. It identifies score skew, long-tail activity, demographic patterns and sparsity. | Preserved, with cleaning counts reported explicitly. |

## 2. Data preprocessing

| PDF requirement | Original coverage | Revision |
|---|---|---|
| 2a. Clean and format the data | Mostly met. The notebook reports anomalous rows, parses timestamps, maps codes, and normalizes ratings for cosine. Its diagnostic checks did not filter invalid or duplicate interactions before modeling. | Clean invalid, unmatched, and repeated rating records before merging. Preserve ZIP codes as strings and verify lookup joins. |
| 2b. Encode categories and build the user-item matrix | Met. Genre multi-hot, demographic one-hot and label encoding, plus user-by-movie pivots, are present. | Preserved. |
| 2c. Engineer profiles and explore time, geography and genres | Mostly met. Time and state features, rating aggregates and genre-level user profiles were present in separate tables. | Add a combined ratings-and-demographics user profile and yearly rating summaries. Full-data profiles remain descriptive. The genre-based encoding is also tested as side information. |
| 2d. Measure and handle sparsity | Met. The original quantifies sparsity, demonstrates CSR, and uses appropriate missing-value treatments for Pearson, cosine, and MF. | Reuse co-rating counts to avoid redundant dense computation. |

## 3. Model building and evaluation

| PDF requirement | Original coverage | Revision |
|---|---|---|
| 3a. Pearson collaborative filtering | Met. It creates a pivot, compares co-rated movies and recommends unseen titles to a specified user. | Preserve missing entries for pairwise Pearson and retain minimum co-rater support. |
| 3b. Cosine collaborative filtering | Met. It computes item and user cosine matrices, mean-centred variants, and sparse KNN. It also includes user-based recommendations. | Preserved. |
| 3c. Matrix factorization | Met. Surprise SVD includes the four-factor example, multiple dimensions, RMSE and MAPE. The extra `cmfrec` experiment compares ratings-only and ratings-plus-genre inputs. | Preserved. |
| 3d. Evaluate and tune the models | Mostly met. The notebook compares models and baselines on unseen ratings. Its ranking metric counted a returned movie only if its prediction crossed a score threshold, and the temporal check reused hyperparameters from random tuning. | Rank the held-out rated candidates by score and use true relevance for hits. Report the number of evaluated users. Use a fixed four-factor specification for the temporal experiment and report cold-start rates. |
| 3e. Embedding similarities, visualization and interpretation | Mostly met. Item and user similarities, direct 2D, PCA and t-SNE are present. The original narrative predicted improvements from centring, although its own results showed a slight decline for four-factor embeddings. | Explain the genre overlap, limited separation and exploratory role of the plots in terms of the observed comparisons. |

## 4. Results and stakeholder presentation

| PDF requirement | Original coverage | Revision |
|---|---|---|
| 4a. Relate results to Zee’s business goals | Met. The original discusses engagement, satisfaction, retention, catalogue discovery and online KPI measurement. | Keep the business hypotheses explicit. |
| 4b. Present key metrics, insights and implications | Partly met. The original includes charts and a qualitative summary, but the main metrics are scattered across the notebook. | Add an integrated stakeholder summary with ranking and rating metrics, temporal results, and an online pilot plan. |
| 4c. Discuss model performance and relative strengths | Met, with a caveat. The original compared methods but some commentary read as a prediction about how the metrics should turn out. | Distinguish the evidence from separate rating, ranking, and genre-relevance checks. |
| 4d. Recommend improvements and ongoing monitoring | Met. The original covers feedback, time-awareness, drift, retraining, and testing. | Preserved. |
| 4e. Discuss future work and scale | Met. It covers cold start, catalogue extensions, scalability and transferability. | Preserved. |

## Questionnaire and submission

All ten questions are present, including both valid method-specific answers for *Liar Liar*, the ratings-only cosine range caveat, the four-factor MF metrics, and the CSR components. The course asks for a PDF printed from the notebook and submitted on its platform. The setup guide covers printing the revised notebook. Course submission is a separate step.

## README review

The original README references a Python script that is absent, uses a data folder and filenames that differ from the actual project, lists four approaches in the introduction and five rows in the table, and leaves results as placeholders despite saved results in the notebook. Its package list also omits `cmfrec` and `zipcodes`. The replacement README documents the notebook, actual data layout and catalog counts, dependency files, measured results, and the Streamlit demo.
