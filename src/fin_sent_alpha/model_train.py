from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fin_sent_alpha.factor_builder import SENTIMENT_MODEL_COLUMNS, TECHNICAL_FACTOR_COLUMNS


def default_feature_sets(dataset: pd.DataFrame) -> dict[str, list[str]]:
    technical = [col for col in TECHNICAL_FACTOR_COLUMNS if col in dataset.columns]
    sentiment = [col for col in SENTIMENT_MODEL_COLUMNS if col in dataset.columns]
    technical_z = [f"{col}_z" for col in TECHNICAL_FACTOR_COLUMNS if f"{col}_z" in dataset.columns]
    combined = [*technical_z, *sentiment]
    return {
        "technical_only": technical_z or technical,
        "sentiment_only": sentiment,
        "technical_plus_sentiment": combined,
    }


def run_model_experiments(
    dataset: pd.DataFrame,
    target_col: str = "target_direction_1d",
    split_ratio: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_sets = default_feature_sets(dataset)
    rows = []
    prediction_frames = []
    for name, features in feature_sets.items():
        features = [col for col in features if col in dataset.columns]
        if not features:
            continue
        train, test = temporal_train_test_split(dataset, target_col=target_col, split_ratio=split_ratio)
        x_train = train[features].replace([np.inf, -np.inf], np.nan)
        y_train = train[target_col].astype(int)
        x_test = test[features].replace([np.inf, -np.inf], np.nan)
        y_test = test[target_col].astype(int)

        model = make_classifier(name)
        model.fit(x_train, y_train)
        probabilities = _predict_probability(model, x_test)
        predictions = (probabilities >= 0.5).astype(int)
        metrics = classification_metrics(y_test, predictions, probabilities)
        metrics.update({"feature_set": name, "n_features": len(features), "train_rows": len(train), "test_rows": len(test)})
        rows.append(metrics)

        prediction_frames.append(
            test[["date", "ticker", target_col, "future_return_1d", "future_excess_return_1d"]]
            .assign(feature_set=name, predicted_probability=probabilities, prediction=predictions)
        )

    metrics_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    return metrics_df, predictions_df


def temporal_train_test_split(
    dataset: pd.DataFrame,
    target_col: str,
    split_ratio: float = 0.75,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = dataset.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col]).copy()
    data["date"] = pd.to_datetime(data["date"])
    unique_dates = np.array(sorted(data["date"].unique()))
    if len(unique_dates) < 10:
        raise ValueError("Not enough unique dates for temporal train/test split.")
    split_index = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * split_ratio)))
    split_date = unique_dates[split_index]
    train = data.loc[data["date"] < split_date].copy()
    test = data.loc[data["date"] >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test set.")
    return train, test


def make_classifier(seed_name: str = "model"):
    imputer = SimpleImputer(strategy="median")
    if hasattr(imputer, "set_output"):
        imputer = imputer.set_output(transform="pandas")
    try:
        from lightgbm import LGBMClassifier

        return Pipeline(
            steps=[
                ("imputer", imputer),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=180,
                        learning_rate=0.04,
                        max_depth=3,
                        num_leaves=15,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        random_state=abs(hash(seed_name)) % 10_000,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        return Pipeline(
            steps=[
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        )


def classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba) if y_true.nunique() == 2 else np.nan,
    }


def _predict_probability(model, x_test: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    decision = model.decision_function(x_test)
    return 1.0 / (1.0 + np.exp(-decision))
