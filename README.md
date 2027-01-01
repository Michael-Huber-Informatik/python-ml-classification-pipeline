# End-to-End Machine Learning Classification Pipeline

A reproducible Python project demonstrating feature engineering, preprocessing,
model comparison, cross-validation, evaluation, model persistence, and CSV inference
using pandas, NumPy, scikit-learn, Matplotlib, and Seaborn. The included example
uses UFC fighter statistics to classify heuristic **Striker** and **Grappler** profiles.

> **Important limitation:** the dataset does not contain official fighting-style labels. The labels in this project are transparent pseudo-labels derived from striking and grappling volume. The reported metrics measure how well a model reproduces that heuristic from other features; they are not validation against real-world fighter styles.

## Project contents

- `data/raw/ufc_fighters.csv` — 4,111 fighters and 18 columns of record, physical, striking, and grappling statistics.
- `src/data_loader.py` — CSV loading and dataset inspection.
- `src/exploration.py` — exploratory plots and summary analysis.
- `src/features.py` — feature engineering and reproducible pseudo-label creation.
- `src/model.py` — preprocessing, model comparison, evaluation, and persistence.
- `src/inference.py` and `predict.py` — saved-model predictions from a CSV.
- `tests/test_features.py` — focused feature and label tests.

## Setup

From the project directory:

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash
# .venv\Scripts\activate           # Windows PowerShell
pip install -r requirements.txt
```

## Run the full project

```bash
python main.py
```

This loads and inspects the data, generates EDA plots, trains and evaluates both candidate models, and writes artifacts to `outputs/`.

## Predict with the saved model

```bash
python predict.py data/raw/ufc_fighters.csv --output outputs/predictions.csv
```

The input CSV must contain the model's raw feature columns. The three label-defining volume columns are optional for prediction. The output contains the predicted style and both class probabilities.

## Methodology

1. **Engineer features:** win rate, total fights, BMI, age at a fixed reference date (`2024-01-01`), and reach-to-height ratio.
2. **Create pseudo-labels:** calculate grappling volume per minute as `(takedowns landed + submissions attempted) / 4`, then calculate `style_score = significant strikes landed per minute - grappling volume per minute`.
3. **Handle inactivity:** exclude fighters with no recorded striking, takedown, or submission activity (743 rows).
4. **Split before labeling:** use an 80/20 train/test split with `random_state=42`; calculate the style-score median from the training split only.
5. **Avoid direct label leakage:** exclude the three volume columns used to calculate `style_score` from the model inputs.
6. **Preprocess:** median imputation and scaling for numeric features, most-frequent imputation and one-hot encoding for stance.
7. **Select and evaluate:** compare random forest and logistic regression using five-fold stratified cross-validation on the training data. Select by mean CV macro F1, then report metrics on the untouched test set.

## Results

| Model | Training CV macro F1 | Test accuracy | Test macro F1 | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Random forest | 0.781 | 0.779 | 0.777 | 0.864 |
| Logistic regression | 0.778 | 0.782 | 0.781 | 0.860 |

The random forest was selected by training-only cross-validation. On the 674-fighter test set, its confusion matrix (rows: actual Grappler/Striker; columns: predicted Grappler/Striker) is:

```text
[[292,  72],
 [ 77, 233]]
```

![Model comparison](outputs/figures/model_comparison.png)

![Held-out confusion matrix](outputs/figures/confusion_matrix.png)

Full metrics are available in `outputs/metrics.json`; additional EDA and permutation-importance plots are in `outputs/figures/`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

- Replace heuristic labels with manually annotated or fight-outcome-derived labels for a production-style project.
- Investigate zero values and missing physical measurements; zeros may mean unavailable statistics rather than true zero activity.
- Add a fight-level dataset if the goal is to predict actual fight outcomes rather than reproduce a style heuristic.
- The serialized model and prediction CSV are generated artifacts and are ignored by Git; rerun `python main.py` after cloning to recreate them.
