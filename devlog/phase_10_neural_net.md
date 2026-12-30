# Phase 10: Neural network

## Status
- **Done** (30 December 2026). Lead: Wahiba.
- Branch **`wahiba-phase10`**, built on `Hiba-phase-9` with `dario-phase7` merged in (see "Branch" below).

## Files
- **Script**: `src/nyc_taxi_tipping/neural_net.py` (the network, its training and stopping rule, the grid, the one-SE rule).
- **Script**: `src/nyc_taxi_tipping/feature_sets.py` (feature sets A-D, shared by Phases 9, 10 and 11).
- **Notebook**: `notebooks/10_neural_net.ipynb` (runs top to bottom in about 3-5 minutes; reads the saved grid).
- **Map of the network**: `docs/neural_network_map.html` (interactive page, light/dark) and `docs/neural_network_map.png`. Rebuild with `uv run python docs/build_neural_network_map.py`.
- **Results**: `report/results_table.csv` (rows `neural_net` B and D), `report/neural_net_grid.csv` (the 18 settings, score of every week).
- **Final model**: `models/neural_net_D.joblib` (preprocessing + network, 80 KB). Load with `joblib.load`.
- **Figures**: `figures/10_learning_curve.png`, `figures/10_grid_search.png`, `figures/10_model_comparison.png`.
- **No new package**: `MLPClassifier` is in scikit-learn; `joblib` comes with it.

## How to run
```
uv run python -m nyc_taxi_tipping.zone_activity   # Phase 7, if trips_features_activity.parquet is missing
uv run python -m nyc_taxi_tipping.neural_net      # the 18 settings, about 20-30 minutes
```
Then run `notebooks/10_neural_net.ipynb` (Run All). It reads `report/neural_net_grid.csv`; set `RUN_GRID = True` in the first cell to recompute the grid inside the notebook. `run_grid` writes the file after each setting, so a stopped run goes on where it stopped.

## Branch
- Phase 10 needs the shared functions of Phase 8 (`evaluate.py`), the feature sets of Phase 9 and the activity scores of Phase 7 (feature set D). On 30 December none of them was merged into `main`, and Phase 7 had no pull request.
- So `wahiba-phase10` starts from `Hiba-phase-9` (which contains Phase 8) and merges `dario-phase7`. The only conflict was `pyproject.toml` / `uv.lock`: both branches added `scikit-learn`, Phase 9 also `statsmodels`. Phase 9's version was kept (`uv lock --check` passes).
- **To merge cleanly**: merge PR #4 (Phase 8), #5 (Phase 9) and Phase 7 into `main` first. This branch then only adds Phase 10.

## Design (plan) and what was kept

| Part | Plan | Done |
|---|---|---|
| Inputs | same columns as Elastic Net | Same: set D = 57 inputs, set B = 22, imported from `feature_sets.py` |
| Hidden layers | 2 layers, e.g. 64 and 32, ReLU | Grid over (32), (64, 32), (128, 64), ReLU |
| Output | 5 neurons, softmax | Same |
| Loss | cross-entropy | Same |
| Training | Adam, mini-batches, early stopping | Adam, mini-batches of 256, early stopping **changed** (below) |
| Against overfitting | L2 penalty α, early stopping | Same |
| Tool | scikit-learn MLPClassifier | Same (wrapped in `EarlyStoppedMLP`) |
| Grid | sizes × α {1e-5, 1e-4, 1e-3} × lr {1e-3, 1e-4} | Same 18 settings, weekly CV of Phase 8 |
| Feature sets | B and D | Same; grid tuned on D, chosen setting reused for B (as Elastic Net in Phase 9) |

## Changes to the plan, and why

1. **Early stopping on the log-loss of the most recent trips, instead of `early_stopping=True`.**
   - scikit-learn's built-in version holds out a **random** 10% of the rows and scores each epoch by **accuracy** (checked in the scikit-learn 1.10 source: `MLPClassifier._score` uses `accuracy_score`).
   - Accuracy is almost flat here, because 54% of the trips are "20% button" and every model predicts that choice. So it stops at a nearly arbitrary epoch.
   - `EarlyStoppedMLP` trains one epoch at a time (`partial_fit`). It scores each epoch with **log-loss**, the main score of the project, on the **latest 15%** of the training weeks (about the last 4-5 days, since the rows are sorted by time). It stops after 5 epochs without a gain of 0.0001 and keeps the weights of the best epoch.
   - This also solves the plan's "watch out": validation trips now come after the trips the network learns from, as in the weekly CV, without PyTorch.
2. **Choice of the setting with the one-standard-error rule**, as for Elastic Net: among the settings within one SD of the best, take the fewest parameters, then the largest α. The plan did not say how to pick among the 18.
3. **Feature sets in a shared file** (`feature_sets.py`). Phases 9, 10 and 11 must use exactly the same columns. The lists are copied from notebook 09 unchanged, and the Phase 9 benchmark is reproduced exactly with them (logistic D: 1.1208 ± 0.0038). Notebook 09 itself is not changed.
4. **Week-by-week comparison and a seed check** (notebook, section 6). Every model is tested on the same 4 weeks, and some weeks are harder for every model. So the difference between two models week by week is far less noisy than each model's own SD.
5. **Checked, not adopted: retraining on all the weeks after early stopping.** The latest 15% are used only to choose when to stop, so the network never learns from them. Retraining on all the weeks for the chosen number of epochs changed week 5 by +0.0009 and week 8 by −0.0010: no gain, so the simpler version was kept.

## The network, in one picture

![Neural network map](../docs/neural_network_map.png)

Each trip goes through preprocessing (median + standardise, one-hot, learned on the fold only), then a hidden layer of ReLU neurons, then 5 softmax outputs (one probability per choice). The cross-entropy with the true choice, plus the L2 penalty, is backpropagated and Adam updates the weights. Early stopping watches the log-loss of the latest trips.

## Results

### Grid (set D, log-loss, mean of 4 weeks)

| Hidden layers | Best | Worst | Comment |
|---|---:|---:|---|
| (32) | 1.1229 | 1.1232 | stable, whatever α and learning rate |
| (64, 32) | **1.1226** | 1.1232 | best setting: α 1e-5, lr 0.001 |
| (128, 64) | 1.1236 | 1.1255 | overfits fastest with lr 0.001 |

- **All 18 settings are within one SD of the best** (limit 1.1266). The grid is flat: size, penalty and learning rate hardly matter.
- **Chosen (one-SE rule)**: 1 hidden layer of **32 neurons, α = 0.001, learning rate 0.001**, 2,021 parameters. Log-loss 1.1231 ± 0.0042.
- Learning rate 0.0001 never helps and takes 3-4 times longer (60-105 s per setting instead of 20-30 s).

### Results table (log-loss, lower is better; baseline 1.1316)

| Set | Plain logistic | Elastic Net | Neural network |
|---|---:|---:|---:|
| B: time, trip, price, vendor | 1.1265 ± 0.0044 | 1.1277 ± 0.0042 | 1.1263 ± 0.0046 |
| D: B + location, census, activity | **1.1208 ± 0.0038** | 1.1229 ± 0.0040 | 1.1231 ± 0.0042 |

### Week by week, set D

| Validation week | Logistic D | Network D | Network − logistic |
|---:|---:|---:|---:|
| 5 | 1.1227 | 1.1261 | +0.0033 |
| 6 | 1.1165 | 1.1183 | +0.0018 |
| 7 | 1.1187 | 1.1208 | +0.0021 |
| 8 | 1.1250 | 1.1270 | +0.0020 |
| **Mean** | **1.1208** | **1.1231** | **+0.0023 (SD 0.0007)** |

- Other random seeds: means **1.1229** (seed 1) and **1.1224** (seed 2), also worse than the logistic in every week.
- Time for the 4 folds: **26 s** for the network, **15 s** for the logistic regression. The grid took about 16 minutes of training.

## Findings
- **The network does not beat the linear model.** On set D it is slightly worse in each of the 4 weeks and with 3 seeds. The gap (+0.0023) is smaller than one SD (rule of Phase 11), but it is systematic. On set B the two are tied.
- **Phase 11 decision**: following the plan's rule (network kept only if better by more than one SD), the **final model is the plain logistic regression on set D**.
- **Economic reading**: a network is built to find combinations of factors (night × nightlife zone × short trip). It finds none that the logistic misses. Within our variables, the choice is a strong default (the 20% button) with small additive shifts (weekend, trips to Queens, education of the dropoff zone, Phase 9). This supports the main story: the screen's default does most of the work.
- **The network overfits quickly**: best epoch after about 7-15 epochs; the training loss keeps falling, the log-loss on recent trips does not.
- **Macro-F1 higher (0.162 vs 0.149), log-loss worse.** The network predicts "custom" more often: 1,932 custom trips right over the 4 weeks, against 638 for the logistic, at the price of more false alarms. Its probabilities are less accurate overall, and log-loss (main score) measures probabilities.
- **The network is slower and harder to read**: 2,021 weights, no coefficient to interpret.

## For the report
- Notebook section 9 explains in simple terms the forward pass, softmax, cross-entropy, backpropagation, Adam, and why the L2 penalty and early stopping reduce overfitting.
- Useful remark: a network with no hidden layer is exactly the multinomial logistic regression of Phase 9, so Phase 10 asks whether adding hidden layers helps. Here it does not.
- Figures for the oral: `10_model_comparison.png` (all models on the same weeks) and the network map.

## Limits
- Only feedforward networks of up to 2 layers, as planned; no dropout (PyTorch was not needed).
- The latest 15% of each training fold are used to stop, not to learn (retraining on them was checked: no gain).
- Scores depend a little on the random start (seed 42; seeds 1 and 2 checked).
- The preprocessing (scaling) is learned on the whole training fold, including the days used for stopping. They contain no target information, so this is not a leak.
- Same limits as Phase 9: card payers only, associations not causes, zone variables describe areas, not passengers.

## For Phase 11
- Final model: **plain logistic regression on set D** (network not better by more than one SD).
- The network stays useful for the interpretation step: compare permutation importance by block (`BLOCKS` in `feature_sets.py`) for both models, and use partial dependence (e.g. hour × `PC1_nightlife`) to show that no strong combination is missed.
- Load it with: `joblib.load(ROOT / "models" / "neural_net_D.joblib")`, then `predict_proba` on the raw columns of set D.
- November is still untouched.

## Done when
- The network's results are in the table next to Elastic Net: done (`neural_net` B and D).
