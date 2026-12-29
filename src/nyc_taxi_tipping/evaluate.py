"""Phase 8: shared validation, the same test for every model."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nyc_taxi_tipping.config import PROCESSED_DIR, ROOT

def load_training_data():
    trips = pd.read_parquet(PROCESSED_DIR / "trips_clean.parquet")
    trips = trips[trips["split"] == "train"]
    return trips.sort_values("tpep_pickup_datetime").reset_index(drop=True)


def weekly_folds(times):
    days = (times - pd.Timestamp("2024-09-01")).dt.days
    weeks = (days // 7 + 1).clip(upper=8).to_numpy()

    folds = []
    for test_week in [5, 6, 7, 8]:
        train_rows = np.flatnonzero(weeks < test_week)
        test_rows = np.flatnonzero(weeks == test_week)
        folds.append((train_rows, test_rows))
    return folds


def evaluate_model(model, X, y, times):
    y = np.asarray(y)
    classes = np.unique(y)
    scores = []
    confusion = np.zeros((len(classes), len(classes)), dtype=int)

    for train_rows, test_rows in weekly_folds(times):
        fitted = clone(model).fit(X.iloc[train_rows], y[train_rows])
        truth = y[test_rows]
        guesses = fitted.predict(X.iloc[test_rows])
        probabilities = fitted.predict_proba(X.iloc[test_rows])

        scores.append({
            "log_loss": log_loss(truth, probabilities, labels=classes),
            "macro_f1": f1_score(truth, guesses, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(truth, guesses),
        })
        confusion += confusion_matrix(truth, guesses, labels=classes)

    scores = pd.DataFrame(scores)
    confusion = pd.DataFrame(confusion, index=classes, columns=classes)
    return scores, confusion

def build_pipeline(model, numeric, categorical):
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(prepare, model)

def save_result(model_name, feature_set, scores):
    row = {"model": model_name, "feature_set": feature_set}
    for name in scores.columns:
        row[name + "_mean"] = round(scores[name].mean(), 4)
        row[name + "_sd"] = round(scores[name].std(), 4)
    table = pd.DataFrame([row])

    path = ROOT / "report" / "results_table.csv"
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        same = (old["model"] == model_name) & (old["feature_set"] == feature_set)
        table = pd.concat([old[~same], table], ignore_index=True)

    path.parent.mkdir(exist_ok=True)
    table.to_csv(path, index=False)
    return table


if __name__ == "__main__":
    train = load_training_data()
    baseline = DummyClassifier(strategy="prior")
    scores, confusion = evaluate_model(
        baseline, train[["trip_distance"]], train["tip_choice"], train["tpep_pickup_datetime"]
    )
    print(confusion)
    print(save_result("baseline", "none", scores).to_string(index=False))