# Set up, export, and deploy the Zee recommender

## 1. Open the new project

1. Extract the ZIP in Finder. It contains a folder called `zee`. The three source data files are already copied into its `data/` folder.
2. Open **Terminal** on your Mac. Type `cd ` with a trailing space, drag the extracted `zee` folder from Finder into Terminal, and press **Return**.
3. Run `ls`. You should see `app.py`, `data`, `model`, and the two requirements files.
4. Run `python3.13 --version`. If the command is missing, install Python 3.13 from the official download page, then reopen Terminal. [Python downloads](https://www.python.org/downloads/)

## 2. Create and use your virtual environment

Run these commands one line at a time from the extracted project folder.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-analysis.txt
python -m pip check
```

`.venv` holds Python packages. `data/` holds your input files alongside it in the same project. `model/` holds the exported files. Your prompt will usually start with `(.venv)` after activation. Run `which python` to confirm it points inside the project’s `.venv/bin/` directory. In a new Terminal window, return to the project folder and run `source .venv/bin/activate` again. Run `deactivate` when you are done.

For the local app only, install `requirements.txt` instead. If the optional `cmfrec` experiment fails to install, check the package build output. On Mac, Xcode Command Line Tools may be needed to build native dependencies. The main notebook and export can run with the other packages installed. To skip the optional experiment, omit the `cmfrec` line in a copy of the analysis requirements and skip the notebook cell under the `cmfrec` heading.

To open the notebook, run `python -m jupyterlab`. Open `Zee_Recommender_System_Updated.ipynb`, choose **Kernel → Restart Kernel and Run All Cells**, then save. The full notebook builds several dense similarity matrices and runs a tuning grid. Allow time and memory for those steps. For the course submission, export the executed notebook to HTML, open it in Chrome, and choose **Print → Save as PDF**.

```bash
python -m jupyter nbconvert --to html Zee_Recommender_System_Updated.ipynb
```

## 3. Create a Joblib or pickle file

The project already includes both exports. To rebuild them, keep the virtual environment active and run one of the following commands from the project folder.

```bash
# Both files
python train_export.py --data-dir data --output-dir model --format both

# Joblib only, for the app
python train_export.py --data-dir data --output-dir model --format joblib

# Standard-library pickle only
python train_export.py --data-dir data --output-dir model --format pickle
```

The script reads the ratings and catalog, fits the selected SVD configuration, aligns its item factors with the movie IDs, and saves the fields the app needs. These include item factors, item biases, titles, genres, rating counts, and the global mean. The bundle excludes user IDs, demographics and individual ratings. To confirm that each file loads and contains the same catalog and factors, run this check.

```bash
python - <<'PY'
import pickle
import joblib
import numpy as np

joblib_model = joblib.load("model/zee_model.joblib")
with open("model/zee_model.pkl", "rb") as file:
    pickle_model = pickle.load(file)

assert joblib_model["movie_ids"] == pickle_model["movie_ids"]
np.testing.assert_array_equal(joblib_model["item_factors"], pickle_model["item_factors"])
print(len(joblib_model["titles"]), "titles in both files")
PY
```

If you specifically want to save the fitted Surprise estimator from the notebook, run it through the cell that defines `tuned_svd`, then add the following cell to a working copy. This is a separate local experiment file. Surprise estimators carry their training set, so keep those files local. Use matching Python and dependency versions when loading a serialized object. Load pickle and Joblib files only when you trust their source. [Model persistence documentation](https://scikit-learn.org/stable/model_persistence.html)

```python
from pathlib import Path
import pickle
import joblib

Path("local_models").mkdir(exist_ok=True)
joblib.dump(tuned_svd, "local_models/tuned_surprise.joblib", compress=3)
with open("local_models/tuned_surprise.pkl", "wb") as file:
    pickle.dump(tuned_svd, file, protocol=pickle.HIGHEST_PROTOCOL)

estimator = joblib.load("local_models/tuned_surprise.joblib")
print(estimator.predict(1, 1193).est)
# For pickle, use pickle.load() on the .pkl file opened in "rb" mode.
```

## 4. Run Streamlit locally

1. Run `python -m streamlit run app.py`.
2. Open `http://localhost:8501` if the browser does not open automatically.
3. Select three or more movies, set the sliders, and click **Recommend movies**. Confirm that the selected movies are excluded from the results.
4. Press **Control+C** in Terminal to stop the local server.

## 5. Deploy on Streamlit Community Cloud

1. Sign in to GitHub, click **+ → New repository**, enter a name such as `zee-streamlit-demo`, choose its visibility, and initialize it with a README. Click **Create repository**. [GitHub repository documentation](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
2. From the extracted project folder, make a small folder containing only the files needed for deployment.

   ```bash
   mkdir -p cloud-upload/model
   cp app.py requirements.txt cloud-upload/
   cp model/zee_model.joblib cloud-upload/model/
   open cloud-upload
   ```

   On GitHub, choose **Add file → Upload files**. In the Finder window that opens, drag the two files and the `model` subfolder into the upload area. Commit to `main`. If the GitHub file picker does not preserve the subfolder, drag it from Finder into the upload area. [GitHub upload instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
3. Confirm that the GitHub repository shows exactly these required paths.

   ```text
   app.py
   requirements.txt
   model/zee_model.joblib
   ```

4. Sign in to Streamlit Community Cloud with GitHub. Click **Create app**, then **Yup, I have an app**. [Community Cloud workspace](https://share.streamlit.io/)
5. Choose your GitHub repository, enter branch `main`, and set the main file path to `app.py`.
6. Open **Advanced settings**, select **Python 3.13**, and save. Click **Deploy**. The URL appears on the `streamlit.app` domain. [Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
7. Test the hosted app with at least three rated titles. If the model is missing, verify its exact filename and path on GitHub. If dependencies fail to install, check the cloud logs and confirm that the root `requirements.txt` is the app versions file. [Streamlit dependency instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

For an update, commit the new app file or regenerated Joblib bundle to the deployed branch. Keep the raw data, virtual environment, and local estimator exports in your local project. The cloud app reads the compact Joblib file and needs no training job or secrets.
