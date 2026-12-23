"""Load a trained fighter style model and predict styles from CSV data."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .features import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ufc_fighters.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "fighter_style_model.joblib"


def load_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run 'python main.py' first."
        )
    return joblib.load(model_path)


def predict_fighters(
    fighters: pd.DataFrame, artifact: dict
) -> pd.DataFrame:
    """Predict styles for a DataFrame using a saved model artifact."""

    featured = engineer_features(fighters)
    features = featured.loc[:, artifact["feature_columns"]]
    model = artifact["model"]
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["classifier"].classes_)
    striker_probability = probabilities[:, classes.index("Striker")]

    result = pd.DataFrame(index=fighters.index)
    if "name" in fighters.columns:
        result["name"] = fighters["name"]
    result["predicted_style"] = predictions
    result["striker_probability"] = striker_probability.round(4)
    result["grappler_probability"] = (1 - striker_probability).round(4)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="CSV with the fighter dataset schema (defaults to the raw dataset)",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, help="Optional prediction CSV path")
    args = parser.parse_args()

    fighters = pd.read_csv(args.csv)
    artifact = load_artifact(args.model)
    predictions = predict_fighters(fighters, artifact)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
        print(f"Saved {len(predictions)} predictions to {args.output}")
    else:
        print(predictions.head(20).to_string(index=False))
        if len(predictions) > 20:
            print(f"... {len(predictions) - 20} more rows; use --output to save all")


if __name__ == "__main__":
    main()
