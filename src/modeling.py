"""Model factories, evaluation and inference helpers."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURE_COLUMNS, PRIORITIES, TARGET_COLUMN

TEXT_COLUMN = "text"
CATEGORICAL_COLUMNS = ["channel", "customer_tier", "product_area", "is_production", "has_workaround"]
NUMERIC_COLUMNS = ["affected_users", "account_age_days"]


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return data[FEATURE_COLUMNS].copy(), data[TARGET_COLUMN].copy()


def _text_preprocessor(max_text_features: int, ngram_range: tuple[int, int] = (1, 2)) -> ColumnTransformer:
    return ColumnTransformer(
        [("text", TfidfVectorizer(ngram_range=ngram_range, max_features=max_text_features, min_df=2), TEXT_COLUMN)],
        remainder="drop",
    )


def build_dummy_model() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", _text_preprocessor(max_text_features=1000, ngram_range=(1, 1))),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]
    )


def build_naive_bayes_model(max_text_features: int = 5000, alpha: float = 0.6) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", _text_preprocessor(max_text_features=max_text_features)),
            ("classifier", MultinomialNB(alpha=alpha)),
        ]
    )


def build_text_logistic_model(max_text_features: int = 5000, c_value: float = 1.0, max_iter: int = 1200) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", _text_preprocessor(max_text_features=max_text_features)),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def build_full_logistic_model(max_text_features: int = 5000, c_value: float = 1.5, max_iter: int = 1200) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=max_text_features, min_df=2), TEXT_COLUMN),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def build_experiment_models(model_config: dict[str, Any]) -> dict[str, Pipeline]:
    max_features = int(model_config["max_text_features"])
    max_iter = int(model_config["max_iter"])
    return {
        "dummy_most_frequent": build_dummy_model(),
        "tfidf_naive_bayes": build_naive_bayes_model(
            max_text_features=max_features,
            alpha=float(model_config["naive_bayes_alpha"]),
        ),
        "tfidf_logistic_regression": build_text_logistic_model(
            max_text_features=max_features,
            c_value=float(model_config["text_logistic_C"]),
            max_iter=max_iter,
        ),
        "tfidf_structured_logistic_regression": build_full_logistic_model(
            max_text_features=max_features,
            c_value=float(model_config["full_logistic_C"]),
            max_iter=max_iter,
        ),
    }


def evaluate_model(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    start = perf_counter()
    predictions = model.predict(x_test)
    predict_ms = (perf_counter() - start) * 1000
    labels = list(PRIORITIES)
    report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, predictions, average="weighted")), 4),
        "prediction_time_ms": round(float(predict_ms), 3),
        "mean_prediction_time_ms": round(float(predict_ms / max(len(x_test), 1)), 4),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "labels": labels,
    }


def fit_and_evaluate(model: Any, x_train: pd.DataFrame, y_train: pd.Series, x_eval: pd.DataFrame, y_eval: pd.Series) -> dict[str, Any]:
    start = perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = perf_counter() - start
    metrics = evaluate_model(model, x_eval, y_eval)
    metrics["fit_time_seconds"] = round(float(fit_seconds), 4)
    return metrics


def validate_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        raise ValueError("At least one ticket is required")
    frame = pd.DataFrame.from_records(records)
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing input fields: {sorted(missing)}")
    return frame[FEATURE_COLUMNS].copy()


def predict_records(model: Any, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = validate_records(records)
    labels = model.predict(frame)
    probabilities = model.predict_proba(frame) if hasattr(model, "predict_proba") else None
    classes = [str(item) for item in getattr(model, "classes_", [])]

    results: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        item: dict[str, Any] = {"priority": str(label)}
        if probabilities is not None and classes:
            probability_map = {
                class_name: round(float(value), 4)
                for class_name, value in zip(classes, probabilities[index])
            }
            item["probabilities"] = probability_map
            item["confidence"] = round(float(np.max(probabilities[index])), 4)
        results.append(item)
    return results
