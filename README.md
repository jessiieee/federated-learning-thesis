# Federated learning experiments (thesis)

Federated learning simulation conducted on the *Diabetes 130-US Hospitals (1999–2008)* dataset (UCI Machine Learning Repository), with four models: LR, MLP, linear SVM and XGBoost, trained and evaluated under statistical heterogeneity (IID vs. Dirichlet non-IID splits), system heterogeneity, and a client selection strategy (**CS strategy**) 
compared with random selection.
Built with [Flower](https://flower.ai).

## Repository structure

```
common/                          shared code used by all four Flower apps
  dataset.py                     IID / Dirichlet partitioning of data
  straggler.py                   simulated system heterogeneity
  bucketing.py                   Bucketing Algorithm (DP + local search)
  bucketManager.py               managing buckets (grouping, shares, profile updates, regrouping)
  clientSelector.py              CS strategy
  strategies/
    customFedAvg.py              CustomFedAvg: FedAvg with random selection (baseline), used for client scaling, statistical and system heterogeneity
    clientSelectionStrategy.py   ClientSelectionStrategy: extends CustomFedAvg with the implementation of the CS strategy
    customFedXgbBagging.py       XGBoost version of the baseline
    clientSelectionXgbBagging.py XGBoost version of the CS strategy
federated_experiments/           one Flower app per model
  federated_logistic_regression/ federated_multi_layer_perceptron/
  federated_support_vector_machines/ federated_xgboost/
scripts/
  run_experiments.py             runs all experiments one after another
  runs_log.csv                   log of all runs
notebooks/
  01_dataset_preprocessing       Analysis and Preprocessing of the Dataset
  02_hyperparameter_tuning       Hyperparameter tuning for each model
  03_centralized_training        Centralized training + Visualization of Results
  04_federated_data_split_visualization   Visualizations of the Data Partitioning
  05_results_analysis            Visualization of Federated learning results
  hyperparameter_tuning_params/  best parameters per model (written by notebook 02, used by 03)
data/
  raw/                           diabetic_data.csv, IDS_mapping.csv (original dataset)
  preprocessed/preprocessed_data_v4.csv   full preprocessed dataset
  splits/                        created by notebook 01
results/
  raw/<run>/                     one folder per federated run: metrics.csv (one row per round),
                                 clients.csv (selected clients, delays, replies), config.json,
                                 profiling.csv (CS strategy only)
  centralized_runs.csv           centralized baseline
figures/                         all figures (PDF), created by notebooks 03–05
```

## CS strategy in short

1. **Profiling round:** every client trains once; its training time, number of samples and positive-class
   ratio form its profile.
2. **Core buckets:** clients with similar training time are grouped into buckets of
   `sel-core-frac × clients per round` clients (`BucketManager`).
3. **Every round:** the bucket whose clients are owed the most rounds is chosen. Clients that do not slow the
   round down are added until the round has as many clients as random selection, with a class ratio within
   `sel-eps` of the global one (`ClientSelector`).
4. **After every round:** profiles are updated with the measured times. Buckets are regrouped when that
   lowers the cost. Clients that crash repeatedly are excluded.

Settings: `bucket-*` (core buckets), `sel-*` (fillers) and `profiling-timeout` in each app's `pyproject.toml`.

## Setup

Tested with Python 3.12 and flwr 1.32.1, flwr-datasets 0.6.0, datasets 4.8.5, scikit-learn 1.9.0,
xgboost 3.3.0, wandb 0.30.0, numpy 2.5.3, pandas 3.0.3, matplotlib 3.11.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install "flwr[simulation]" flwr-datasets scikit-learn xgboost wandb pandas matplotlib jupyter
wandb login
```

## Reproducing the results

1. **Data split:** run `notebooks/01_dataset_preprocessing.ipynb` (creates `data/splits/`).
2. **Experiments:** `python scripts/run_experiments.py` runs every phase.
   `--phase` / `--model` / `--seed` select a subset.

   | Phase | Data | System | Selection | Run folder, e.g. |
   |---|---|---|---|---|
   | `iid` | IID | homogeneous | random | `lr-iid-0.1-10` |
   | `noniid` | Dirichlet α = 0.6 / 2.0 | homogeneous | random | `lr-non-iid-0.1-10-0.6` |
   | `stragglers` | Dirichlet α = 0.6 / 2.0 | stragglers | random | `lr-non-iid-0.1-10-0.6-straggler` |
   | `dropout` | Dirichlet α = 0.6 / 2.0 | stragglers + 7 % dropouts | random | `lr-non-iid-0.1-10-0.6-dropout` |
   | `cs-strategy` | Dirichlet α = 0.6 / 2.0 | stragglers | CS strategy | `lr-non-iid-0.1-10-0.6-cs-strategy` |

   Every phase runs all four models with seeds 10, 22, 42, 90 and client fractions 0.1, 0.25, 0.5, 0.75, 1.0
   (`cs-strategy`: 0.1, 0.25, 0.5). Run folder name: `<model>-<iid|non-iid>-<fraction>-<seed>[-<alpha>][-<tag>]`.

   A single run by hand, e.g. LR with the CS strategy:
   ```bash
   flwr run federated_experiments/federated_logistic_regression \
     --run-config 'strategy="cs"' --run-config 'iid=false' --run-config 'dirichlet-alpha=0.6' \
     --run-config 'straggler-alpha=0.4' --run-config 'spike-prob=0.01' \
     --federation-config 'num-supernodes=40'
   ```
3. **Centralized baseline and figures:** notebooks 02 and 03 (centralized), 04 (data split figures),
   05 (all federated results).
