# SmartPly AI

A Streamlit dashboard for classifying machine failure risk from six operating inputs. It displays alerts, compares models and saves predictions in SQLite.

[Dashboard preview](docs/overview.png) · [Prediction form](docs/prediction.png) · [Model performance](docs/performance.png) · [Jupyter walkthrough](notebooks/ML_Walkthrough.ipynb)

## Quick start

Use PowerShell in the project folder with Python 3.13.

**First-time setup**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The repository includes the trained model and evaluation report. No training is required on first launch.

**Start the dashboard**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501). To try a sample, select **Check a reading → Sample reading 1392 → Check risk**.

**Run tests**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Dataset and training

- **Source** — [UCI AI4I 2020](https://doi.org/10.24432/C5HS5C), 10,000 synthetic readings under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Inputs** — Product type, air temperature, process temperature, rotational speed, torque and tool wear.
- **Leakage prevention** — Record IDs, product IDs and failure-mode flags excluded.
- **Evaluation** — Stratified split with 8,000 training and 2,000 test readings.
- **Selection** — Random Forest achieved the highest mean F1 score in three-fold cross-validation.

## Test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy baseline | 96.60% | 0.00% | 0.00% | 0.000 | 0.500 |
| Logistic Regression | 82.45% | 14.18% | 82.35% | 0.242 | 0.907 |
| **Random Forest** | **98.00%** | **91.18%** | **45.59%** | **0.608** | **0.964** |

Random Forest detected **31 of 68 failures**, missed **37** and raised **3 false alarms**.

## Risk scores

| Risk | Score | Prediction |
| --- | --- | --- |
| Low | Below 0.25 | Normal |
| Medium | 0.25 to below 0.50 | Normal |
| High | 0.50 or higher | Failure |

The score classifies the current reading. It cannot estimate when a machine will fail or provide a calibrated probability of future failure.

## Usage notes

- Rerun `train_model.py` after changing the dataset or thresholds in [config.py](config.py).
- Prediction history is shared across users of the same app instance. Filter by risk level or export matching rows as CSV.
- Independent academic project using synthetic data. No affiliation with CenturyPly.
