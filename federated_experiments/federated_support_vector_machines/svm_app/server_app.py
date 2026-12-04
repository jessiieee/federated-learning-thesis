"""Federated Learning with Support Vector Machines"""

import joblib
import pandas as pd
import numpy as np

from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from sklearn.metrics import accuracy_score, log_loss, recall_score, precision_score, f1_score, roc_auc_score
from svm_app.task import create_svm_and_instantiate_parameters, get_model_params, set_model_params
from common.dataset import SPLITS
from common.strategies import CustomFedAvg, ClientSelectionStrategy


def get_evaluate_fn(model):

    df = pd.read_csv(SPLITS / "test_data.csv")

    y_test = df["readmitted"].to_numpy()
    x_test = df.drop(columns=["readmitted"]).to_numpy()
    

    def evaluate(server_round: int, arrays: ArrayRecord):
        parameters = arrays.to_numpy_ndarrays()
        set_model_params(model, parameters)
        pred = model.predict(x_test)
        y_scores = model.decision_function(x_test)

        precision = precision_score(y_test, pred, zero_division=0)
        recall = recall_score(y_test, pred, zero_division=0)
        f1score = f1_score(y_test, pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_scores)

        accuracy = accuracy_score(y_test, pred)
        y_signed = 2 * y_test - 1
        loss = np.mean(np.maximum(0, 1 - y_signed * y_scores))
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1score,
            "roc_auc": roc_auc,
            "loss": loss,
            }

    return evaluate

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    num_rounds: int = context.run_config["num-server-rounds"]
    iid: bool = context.run_config["iid"]
    fraction_train: float = context.run_config["fraction_train"]
    seed: int = context.run_config["seed"]

    l1_ratio = context.run_config["l1-ratio"]
    c_value = context.run_config["C"]
    model = create_svm_and_instantiate_parameters(l1_ratio, c_value)


    arrays = ArrayRecord(get_model_params(model))

    strategy_name = context.run_config["strategy"]

    common_args = dict(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_train,
        seed=seed,
        straggler_alpha=context.run_config["straggler-alpha"],
        size_intervals=context.run_config["size-intervals"],
        max_delay=context.run_config["max-delay"],
        jitter=context.run_config["jitter"],
        change_every=context.run_config["change-every"],
        change_share=context.run_config["change-share"],
        spike_prob=context.run_config["spike-prob"],
        dropout_prob=context.run_config["dropout-prob"],
    )

    if strategy_name == "cs":
        strategy = ClientSelectionStrategy(
            lam=context.run_config["bucket-lam"],
            min_share=context.run_config["bucket-min-share"],
            window=context.run_config["bucket-window"],
            min_gap=context.run_config["bucket-min-gap"],
            regroup_margin=context.run_config["bucket-regroup-margin"],
            use_refine=context.run_config["bucket-use-refine"],
            eps=context.run_config["sel-eps"],
            beta=context.run_config["sel-beta"],
            tol=context.run_config["sel-tol"],
            core_frac=context.run_config["sel-core-frac"],
            pool_factor=context.run_config["sel-pool-factor"],
            ema=context.run_config["sel-ema"],
            profiling_timeout=context.run_config["profiling-timeout"],
            **common_args
        )
    elif strategy_name == "default":
        strategy = CustomFedAvg(**common_args)
    else:
        raise ValueError(f"Unknown strategy '{strategy_name}' (expected 'default' or 'cs')")
    print(
        f"\nStarting FL with Support Vector Machine | "
        f"Setting: {'IID' if iid else 'non-IID'} | "
        f"Rounds: {num_rounds} | "
        )
    result = strategy.start(
        model="Support Vector Machine",
        iid=iid,
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
        evaluate_fn=get_evaluate_fn(model),
        dirichlet_alpha=context.run_config["dirichlet-alpha"],
        experiment=context.run_config["experiment"],
    )

    if context.run_config["save-model"]:
        print("\nSaving final model to disk...")
        ndarrays = result.arrays.to_numpy_ndarrays()
        set_model_params(model, ndarrays)
        joblib.dump(model, "logreg_model.pkl")
