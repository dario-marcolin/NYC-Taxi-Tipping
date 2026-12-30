"""Phase 10: a small neural network for tip_choice.

What is in this file
--------------------
- EarlyStoppedMLP: scikit-learn's MLPClassifier, trained one epoch at a
  time, that stops when the log-loss on the MOST RECENT trips of its
  training data stops improving, and keeps the weights of its best epoch.
- GRID and run_grid(): the 18 settings of the plan, tested with the weekly
  cross-validation of Phase 8 (evaluate.py). Results are written to
  report/neural_net_grid.csv after every setting, so a stopped run can go on.
- choose_setting(): the one-standard-error rule, as for Elastic Net.

Why not MLPClassifier(early_stopping=True)?
-------------------------------------------
Its built-in early stopping (1) holds out a RANDOM 10% of the training rows,
so the network is stopped on trips mixed in time with the ones it learns
from, and (2) judges each epoch by ACCURACY. Here more than half of the
trips are "20% button": accuracy is almost flat whatever the network
learns, so it stops at a nearly arbitrary epoch. We stop on log-loss, the
main score of the project (Phase 8), measured on the last part of the
training weeks, i.e. on trips that come after the ones the network learns
from, like the validation week itself.

Usage:
    uv run python -m nyc_taxi_tipping.neural_net          # full grid on set D
"""

import time
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

from nyc_taxi_tipping.config import ROOT, SEED
from nyc_taxi_tipping.evaluate import build_pipeline, evaluate_model

REPORT_DIR = ROOT / "report"
GRID_PATH = REPORT_DIR / "neural_net_grid.csv"

# The grid of the plan: 3 sizes x 3 penalties x 2 learning rates = 18 settings
GRID = {
    "hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
    "alpha": [1e-5, 1e-4, 1e-3],
    "learning_rate_init": [1e-3, 1e-4],
}


class EarlyStoppedMLP(ClassifierMixin, BaseEstimator):
    """MLPClassifier with early stopping on the log-loss of the latest trips.

    The rows given to fit() must be sorted by time (they are: the training
    table is sorted by pickup time and the folds keep that order). The last
    `validation_fraction` of the rows is kept aside; the network learns on
    the rest, one epoch (one pass over the data in mini-batches) at a time.
    After each epoch we compute the log-loss on the kept-aside rows. When it
    has not improved by at least `tol` for `patience` epochs, training stops
    and the weights of the best epoch are put back.
    """

    def __init__(
        self,
        hidden_layer_sizes=(64, 32),
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=256,
        max_epochs=200,
        patience=5,
        tol=1e-4,
        validation_fraction=0.15,
        random_state=SEED,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.tol = tol
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        start = time.perf_counter()
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        # Latest rows = validation (time order), earlier rows = learning
        n_val = max(1, int(len(y) * self.validation_fraction))
        X_fit, y_fit = X[:-n_val], y[:-n_val]
        X_val, y_val = X[-n_val:], y[-n_val:]

        net = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            batch_size=self.batch_size,
            learning_rate_init=self.learning_rate_init,
            shuffle=True,
            random_state=self.random_state,
        )

        best_loss, best_net, best_epoch, waited = np.inf, None, 0, 0
        history = []
        for epoch in range(1, self.max_epochs + 1):
            net.partial_fit(X_fit, y_fit, classes=self.classes_)
            val_loss = log_loss(y_val, net.predict_proba(X_val), labels=self.classes_)
            history.append({"epoch": epoch, "train_loss": net.loss_, "val_log_loss": val_loss})

            if val_loss < best_loss - self.tol:
                best_loss, best_net, best_epoch, waited = val_loss, deepcopy(net), epoch, 0
            else:
                waited += 1
                if waited >= self.patience:
                    break

        self.net_ = best_net
        self.history_ = pd.DataFrame(history)
        self.best_epoch_ = best_epoch
        self.n_epochs_ = len(history)
        self.fit_seconds_ = time.perf_counter() - start
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(X)

    def predict(self, X):
        return self.net_.predict(X)


def count_parameters(n_inputs, hidden_layer_sizes, n_outputs=5):
    """Number of weights + biases: (inputs x outputs + outputs) per layer."""
    sizes = [n_inputs, *hidden_layer_sizes, n_outputs]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def grid_settings():
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in product(*GRID.values())]


def setting_name(setting):
    layers = "-".join(str(n) for n in setting["hidden_layer_sizes"])
    return f"layers {layers}, alpha {setting['alpha']:g}, lr {setting['learning_rate_init']:g}"


def evaluate_setting(setting, train, numbers, categories):
    """Weekly CV of one setting. Returns the scores of each fold."""
    model = build_pipeline(EarlyStoppedMLP(**setting), numbers, categories)
    start = time.perf_counter()
    scores, confusion = evaluate_model(
        model, train[numbers + categories], train["tip_choice"], train["tpep_pickup_datetime"]
    )
    return scores, confusion, time.perf_counter() - start


def run_grid(train, numbers, categories, feature_set="D", path=GRID_PATH):
    """Test every setting of GRID; skip the ones already in the file."""
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["setting"])
    n_inputs = build_pipeline(EarlyStoppedMLP(), numbers, categories)[0].fit(
        train[numbers + categories]
    ).transform(train[numbers + categories].head()).shape[1]

    for i, setting in enumerate(grid_settings(), start=1):
        name = setting_name(setting)
        if name in set(done["setting"]):
            print(f"{i:2d}/18 {name}: already done")
            continue

        scores, _, seconds = evaluate_setting(setting, train, numbers, categories)
        row = {
            "setting": name,
            "feature_set": feature_set,
            "hidden_layer_sizes": "-".join(map(str, setting["hidden_layer_sizes"])),
            "alpha": setting["alpha"],
            "learning_rate_init": setting["learning_rate_init"],
            "n_parameters": count_parameters(n_inputs, setting["hidden_layer_sizes"]),
            "log_loss_mean": scores["log_loss"].mean(),
            "log_loss_sd": scores["log_loss"].std(),
            "macro_f1_mean": scores["macro_f1"].mean(),
            "balanced_accuracy_mean": scores["balanced_accuracy"].mean(),
            "cv_seconds": round(seconds),
        }
        for k, value in enumerate(scores["log_loss"], start=1):
            row[f"log_loss_fold{k}"] = value

        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        path.parent.mkdir(exist_ok=True)
        done.to_csv(path, index=False)
        print(f"{i:2d}/18 {name}: log-loss {row['log_loss_mean']:.4f} "
              f"(sd {row['log_loss_sd']:.4f}), {row['cv_seconds']} s")
    return done


def choose_setting(grid):
    """One-standard-error rule, as for Elastic Net in Phase 9.

    Among the settings whose mean log-loss is within one SD of the best,
    take the simplest: fewest parameters first, then the strongest L2
    penalty (largest alpha).
    """
    best = grid.loc[grid["log_loss_mean"].idxmin()]
    limit = best["log_loss_mean"] + best["log_loss_sd"]
    good = grid[grid["log_loss_mean"] <= limit]
    chosen = good.sort_values(["n_parameters", "alpha"], ascending=[True, False]).iloc[0]
    return best, limit, good, chosen


def setting_from_row(row):
    return {
        "hidden_layer_sizes": tuple(int(n) for n in str(row["hidden_layer_sizes"]).split("-")),
        "alpha": float(row["alpha"]),
        "learning_rate_init": float(row["learning_rate_init"]),
    }


if __name__ == "__main__":
    from nyc_taxi_tipping.feature_sets import FEATURE_SETS, load_model_table

    train = load_model_table()
    numbers, categories = FEATURE_SETS["D"]
    grid = run_grid(train, numbers, categories)
    best, limit, good, chosen = choose_setting(grid)
    print("\nBest:  ", best["setting"], round(best["log_loss_mean"], 4))
    print("Chosen:", chosen["setting"], round(chosen["log_loss_mean"], 4))
