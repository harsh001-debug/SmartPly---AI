# SmartPly AI · Predictive maintenance

An independent B.Tech portfolio project for a manufacturing AI interview. A Streamlit app reads six operating conditions, scores a reading for machine failure, and saves predictions in SQLite. The training script compares three classifiers. A Jupyter notebook explains how each step works.

![Maintenance overview](docs/overview.png)

## What problem does it solve?

A maintenance engineer may have hundreds of readings to review. A classifier can help prioritise readings that resemble previous failures. A missed failure and an unnecessary inspection have different costs. This project makes both visible.

The source is the **synthetic** [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project includes the original CSV. Its product types L, M and H describe quality variants in the benchmark. They are unrelated to plywood grades.

This is a classification demo using the failure label at each observation. The records contain no usable event timestamps, forecast horizon or time to failure. No actual factory data is available. SmartPly has no official connection to CenturyPly. Simulated plywood production, quality analytics and OEE belong to a future module.

## Run on Windows

Use PowerShell inside the SmartPly-AI folder. Python 3.13.7 was used for development. The project runs locally without a cloud service or API key.

For a fresh checkout, prepare the environment and train once.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
```

For everyday use, start the dashboard with this one command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://127.0.0.1:8501) and use Ctrl+C in the terminal to stop a foreground run. The existing workspace already has the packages and a trained model. A fresh clone needs the setup steps above. The environment, generated model, report and local database are excluded from Git.

To study the code, start Jupyter and choose **Run All Cells**.

```powershell
.\.venv\Scripts\jupyter-notebook.exe notebooks\ML_Walkthrough.ipynb
```

To run the automated checks, use the same Python environment.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

If the CSV is missing, training attempts a one-time download. For manual setup, [download the official ZIP](https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip) and extract `ai4i2020.csv` into `data/`. After setup, training and predictions can run offline.

## A two-minute demo

1. In **Overview**, start with the 2,000 test readings. The model raised 34 alerts. Of those, 31 were correct and 3 were false alarms. It missed 37 failures. Scroll down to explore the full dataset of 10,000 readings.
2. Choose **Check a reading**, select **Sample reading 1** and click **Check risk**. Repeat with **Sample reading 1392**. Both examples load only the six measurements. The saved model calculates the score each time you submit.
3. In **Prediction history**, filter by risk level, open a result to review its inputs, or download the matching rows as CSV. Times are in UTC.
4. In **Model performance**, switch between Dummy and Random Forest. Compare the number of missed failures and open **What do the scores mean?** to explain why accuracy alone is misleading.

![Prediction form](docs/prediction.png)

## How the files work together

```text
UCI CSV → data_processing.py → train_model.py → saved pipeline + metrics
                                      ↓                    ↓
                                model_info          Streamlit app
                                                           ↓
                         prediction_history ← database ← prediction.py
```

| File | What to explain |
| --- | --- |
| `config.py` | Shared paths, six features, target, random seed and thresholds |
| `data_processing.py` | Read the CSV and reject missing values, invalid types, invalid readings and duplicate rows or IDs |
| `train_model.py` | Split, compare, refit, evaluate, save and register the selected model |
| `prediction.py` | Verify model files, validate a reading, obtain a score and assign risk |
| `database.py` | Create and query the two local tables with SQLAlchemy |
| `app.py` | Render the four Streamlit views and Plotly charts |
| `styles.css` | Set typography, spacing, colours and phone layouts separately from Python |
| `notebooks/ML_Walkthrough.ipynb` | Follow the same functions in ten steps, with tables and charts |
| `tests/test_module1.py` | Check data, leakage prevention, model results, thresholds, bad inputs, saved artifacts and database writes |
| `.streamlit/config.toml` | Configure colours and appearance |
| `requirements.txt` | Install Python libraries used by the app, tests and notebook |

### How training works

- Read the five numeric measurements in Kelvin, rpm, Nm and minutes, plus product type. The binary target is **Machine failure**. IDs and the five flags TWF, HDF, PWF, OSF and RNF never enter the feature matrix. Those flags describe failure modes and would reveal information about the answer.
- Split 80/20 with stratification and seed 42. Keep 2,000 test rows separate. In each of three training folds, fit the preprocessing pipeline only on that fold's training subset.
- One-hot encode product type. Standardise numeric inputs for Logistic Regression. Trees use the raw numeric values. Both trained models use balanced class weights to give failures more influence. The Dummy classifier always predicts the majority class.
- Choose the trained classifier with the highest mean validation F1. Break a tie with validation recall. Refit on all 8,000 training records, evaluate once on the held-out set and save the selected pipeline using Joblib.
- The app loads `models/best_model.pkl` and `models/metrics.json`. The report holds dataset and model checksums, validation scores, chart data, training ranges, training time and model version. Only load artifacts trained locally from trusted code.

### Measured results

The table shows one reproducible run with the included CSV and default thresholds. CV F1 is the mean across training folds. The other columns use the held-out test set.

| Classifier | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.000 | 96.60% | 0.00% | 0.00% | 0.000 | 0.500 |
| Logistic Regression | 0.234 | 82.45% | 14.18% | 82.35% | 0.242 | 0.907 |
| **Random Forest** | **0.556** | **98.00%** | **91.18%** | **45.59%** | **0.608** | **0.964** |

The Dummy model produces no alerts, so its undefined precision is reported as zero. Random Forest correctly identified **31 of 68 failures**, missed **37** and raised **3 false alarms**. Logistic Regression found 56 failures but raised 339 false alarms. If detecting more failures were the primary business requirement, this comparison would justify revisiting selection criteria and the alert threshold using validation data.

![Evaluation and feature importance](docs/performance.png)

### What the score means

The model's positive-class score comes from `predict_proba`. For the forest it averages the trees' class probability estimates. It has no real-world calibration. A score of 0.8 cannot establish an 80% future failure probability.

| Score | Band | Predicted class |
| --- | --- | --- |
| Below 0.25 | Low | Normal |
| 0.25 to below 0.50 | Medium | Normal |
| 0.50 or above | High | Failure |

The default 0.50 is a conventional binary decision boundary. Half that value creates a visible early-review band for the demonstration. Both cutoffs are illustrative. A factory would need validated costs for false alarms and missed failures. To change the defaults, edit `MEDIUM` and `HIGH` in `config.py`, rerun training to refresh all metrics and restart Streamlit. Input limits are observed training ranges, not engineering safety limits.

### Interview questions

**Why use F1?** It is the harmonic mean of precision and recall. It rewards catching failures while keeping false alerts under control. Accuracy can be misleading because only 3.39% of rows are failures.

**What is leakage?** Giving the model information that would be unavailable when making a prediction. Failure-mode labels are an example. Fitting preprocessing on all rows before splitting also exposes test information.

**Why use a pipeline?** It applies the same learned transformations during training and prediction and fits them separately for each validation fold.

**What does feature importance tell us?** In this run, speed and torque contributed most to the forest's splits. Importance is a global summary that can favour continuous features. It cannot explain the cause of a specific failure.

**Why keep SQLite?** It preserves submitted readings and model versions across restarts without a separate database server. History is local to the app and shared by anyone using that instance. Restoring or retraining a model preserves history.

## Maintenance and limitations

- If the dataset or a saved artifact changes, run `train_model.py` again. Back up `data/smartply.db` before resetting history. With the app stopped, renaming the database keeps the old records and lets the app initialise a fresh database on startup.
- The random split measures performance within this benchmark. Related observations may occur in both sets. Real deployment would require machine identifiers, time-ordered validation, sensor checks and calibration on representative data.
- The next useful experiments are validation-based threshold selection, comparing false-alarm costs and checking probability calibration. Keep an independent test set for future comparisons.
