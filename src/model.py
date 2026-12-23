"""Train, evaluate, and persist the fighter style classifier."""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import (
    CATEGORICAL_MODEL_FEATURES,
    LABELS,
    MODEL_FEATURES,
    NUMERIC_MODEL_FEATURES,
    REFERENCE_DATE,
    engineer_features,
    make_style_labels,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_FILENAME = "fighter_style_model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing that is fitted only on the training data."""

    numeric = [column for column in NUMERIC_MODEL_FEATURES if column in features]
    categorical = [
        column for column in CATEGORICAL_MODEL_FEATURES if column in features
    ]
    transformers = []
    if numeric:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    return ColumnTransformer(transformers)


def build_model(model_name: str, features: pd.DataFrame) -> Pipeline:
    """Create one of the candidate classification pipelines."""

    if model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        [
            ("preprocessor", build_preprocessor(features)),
            ("classifier", classifier),
        ]
    )


def evaluate_model(
    model: Pipeline, features: pd.DataFrame, labels: pd.Series
) -> tuple[dict, np.ndarray]:
    """Evaluate a fitted pipeline and return metrics and predictions."""

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["classifier"].classes_)
    striker_probability = probabilities[:, classes.index("Striker")]
    binary_labels = labels.eq("Striker").astype(int)
    matrix = confusion_matrix(labels, predictions, labels=LABELS)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "roc_auc": float(roc_auc_score(binary_labels, striker_probability)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }
    return metrics, predictions


def save_confusion_matrix(
    labels: pd.Series, predictions: np.ndarray, path: Path, model_name: str
) -> None:
    matrix = confusion_matrix(labels, predictions, labels=LABELS)
    display = ConfusionMatrixDisplay(matrix, display_labels=LABELS)
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_name}: held-out confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_feature_importance(
    model: Pipeline, features: pd.DataFrame, labels: pd.Series, path: Path
) -> None:
    result = permutation_importance(
        model,
        features,
        labels,
        scoring="f1_macro",
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    importances = result.importances_mean
    order = np.argsort(importances)
    feature_names = np.asarray(MODEL_FEATURES)[order]
    plt.figure(figsize=(10, 7))
    plt.barh(feature_names, importances[order])
    plt.xlabel("Mean decrease in macro F1 when permuted")
    plt.title("Held-out permutation feature importance")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_model_comparison(results: dict, path: Path) -> None:
    names = list(results)
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(
        x - width / 2,
        [results[name]["accuracy"] for name in names],
        width,
        label="Accuracy",
    )
    plt.bar(
        x + width / 2,
        [results[name]["macro_f1"] for name in names],
        width,
        label="Macro F1",
    )
    plt.xticks(x, names)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Test metrics (model selection uses training CV)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def train_and_evaluate(
    fighters: pd.DataFrame, output_dir: Path = DEFAULT_OUTPUT_DIR
) -> dict:
    """Run the complete training workflow and save model artifacts."""

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    featured = engineer_features(fighters)
    active = featured.loc[featured["has_recorded_activity"]].copy()
    if len(active) < 20:
        raise ValueError("Not enough active fighters to train a model")

    train, test = train_test_split(
        active,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    # The threshold is learned from training data only.
    threshold = float(train["style_score"].median())
    y_train = make_style_labels(train, threshold)
    y_test = make_style_labels(test, threshold)
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both classes must be present in train and test splits")

    X_train = train[MODEL_FEATURES]
    X_test = test[MODEL_FEATURES]
    results = {}
    fitted_models = {}
    predictions = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for model_name in ["random_forest", "logistic_regression"]:
        cv_scores = cross_val_score(
            build_model(model_name, X_train),
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        model = build_model(model_name, X_train)
        model.fit(X_train, y_train)
        metrics, model_predictions = evaluate_model(model, X_test, y_test)
        metrics["cv_macro_f1_mean"] = float(cv_scores.mean())
        metrics["cv_macro_f1_std"] = float(cv_scores.std())
        results[model_name] = metrics
        fitted_models[model_name] = model
        predictions[model_name] = model_predictions

    # Select using training-only CV; the test set remains held out.
    best_name = max(
        results,
        key=lambda name: results[name]["cv_macro_f1_mean"],
    )
    best_model = fitted_models[best_name]

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": MODEL_FEATURES,
        "label_threshold": threshold,
        "label_definition": {
            "style_score": "significant_strikes_landed_per_minute - (average_takedowns_landed_per_15_minutes + average_submissions_attempted_per_15_minutes) / 4",
            "striker_rule": "style_score > training median style_score",
            "label_columns_excluded_from_features": [
                "significant_strikes_landed_per_minute",
                "average_takedowns_landed_per_15_minutes",
                "average_submissions_attempted_per_15_minutes",
            ],
        },
        "reference_date": REFERENCE_DATE.strftime("%Y-%m-%d"),
        "metrics": results[best_name],
    }
    model_path = output_dir / MODEL_FILENAME
    joblib.dump(artifact, model_path)

    payload = {
        "best_model": best_name,
        "model_selection": "5-fold stratified CV macro F1 on training data",
        "active_fighters": int(len(active)),
        "excluded_inactive_fighters": int(len(featured) - len(active)),
        "label_threshold": threshold,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_label_counts": {
            str(key): int(value) for key, value in y_train.value_counts().items()
        },
        "test_label_counts": {
            str(key): int(value) for key, value in y_test.value_counts().items()
        },
        "models": results,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    save_confusion_matrix(
        y_test,
        predictions[best_name],
        figures_dir / "confusion_matrix.png",
        best_name,
    )
    save_feature_importance(
        best_model, X_test, y_test, figures_dir / "feature_importance.png"
    )
    save_model_comparison(results, figures_dir / "model_comparison.png")

    print("\n" + "=" * 50)
    print("FIGHTER STYLE CLASSIFICATION")
    print("=" * 50)
    print(f"Active fighters: {len(active)}; excluded inactive: {len(featured) - len(active)}")
    print(f"Training style-score threshold: {threshold:.4f}")
    for name, metrics in results.items():
        print(
            f"{name}: cv_macro_f1={metrics['cv_macro_f1_mean']:.3f}, "
            f"test_accuracy={metrics['accuracy']:.3f}, "
            f"test_macro_f1={metrics['macro_f1']:.3f}, "
            f"test_roc_auc={metrics['roc_auc']:.3f}"
        )
    print(f"Selected model: {best_name} (highest training CV macro F1)")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    return payload
