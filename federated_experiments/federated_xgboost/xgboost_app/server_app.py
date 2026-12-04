"""Federated Learning with XGBoost."""

import numpy as np
import pandas as pd
import xgboost as xgb
from flwr.app import ArrayRecord, Context
from flwr.common.config import unflatten_dict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedXgbBagging
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from common.dataset import SPLITS
from common.strategies.customFedXgbBagging import CustomFedXgbBagging
from common.strategies.clientSelectionXgbBagging import ClientSelectionXgbBagging
from xgboost_app.task import replace_keys

def get_evaluate_fn(params):

    df = pd.read_csv(SPLITS / "test_data.csv")

    y_test = df["readmitted"].to_numpy().astype(np.float32)
    x_test = df.drop(columns=["readmitted"]).to_numpy().astype(np.float32)

    test_dmatrix = xgb.DMatrix(x_test, label=y_test)

    def evaluate(server_round: int, arrays: ArrayRecord):
            
            global_model = bytearray(arrays["0"].numpy().tobytes())
            if len(global_model) == 0:
                return {
                    "loss": 0.0,
                    "accuracy": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1_score": 0.0,
                    "roc_auc": 0.0,
                }
            bst = xgb.Booster(params=params)
            if len(global_model) > 0:
                bst.load_model(global_model)

            pred_proba = bst.predict(test_dmatrix)
            pred = (pred_proba >= 0.5).astype(int)

            precision = precision_score(y_test, pred, zero_division=0)
            accuracy = accuracy_score(y_test, pred)
            f1score = f1_score(y_test, pred, zero_division=0)
            loss = log_loss(y_test, pred_proba)
            recall = recall_score(y_test, pred, zero_division=0)
            roc = roc_auc_score(y_test, pred_proba)

            return {
                "precision": precision, 
                "accuracy": accuracy,
                "f1_score": f1score,
                "loss": loss,
                "recall": recall, 
                "roc_auc": roc
                }
    

    return evaluate

app = ServerApp()
@app.main()
def main(grid: Grid, context: Context) -> None:
    # Read run config
    num_rounds = context.run_config["num-server-rounds"]
    fraction_train = context.run_config["fraction-train"]
    iid: bool = context.run_config["iid"]
    seed: int = context.run_config["seed"]

    # Flatted config dict and replace "-" with "_"
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    # Init global model
    # Init with an empty object; the XGBooster will be created
    # and trained on the client side.
    global_model = b""
    # Note: we store the model as the first item in a list into ArrayRecord,
    # which can be accessed using index ["0"].
    arrays = ArrayRecord([np.frombuffer(global_model, dtype=np.uint8)])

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
        strategy = ClientSelectionXgbBagging(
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
        strategy = CustomFedXgbBagging(**common_args)
    else:
        raise ValueError(f"Unknown strategy '{strategy_name}' (expected 'default' or 'cs')")

    print(
        f"\nStarting FL with XGBoost | "
        f"Setting: {'IID' if iid else 'non-IID'} | "
        f"Rounds: {num_rounds} | "
        )
    # Start strategy, run FedXgbBagging for `num_rounds`
    result = strategy.start(
        model="XGBoost",
        iid=iid,
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
        evaluate_fn=get_evaluate_fn(params),
        dirichlet_alpha=context.run_config["dirichlet-alpha"],
        experiment=context.run_config["experiment"],
    )

    if context.run_config["save-model"]:
        # Save final model to disk
        bst = xgb.Booster(params=params)
        global_model = bytearray(result.arrays["0"].numpy().tobytes())

        # Load global model into booster
        bst.load_model(global_model)

        # Save model
        print("\nSaving final model to disk...")
        bst.save_model("final_model.json")
