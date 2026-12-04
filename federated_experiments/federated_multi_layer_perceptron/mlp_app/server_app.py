"""Federated Learning with Multilayer Perceptron."""

import joblib
import pandas as pd

from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from sklearn.metrics import accuracy_score, log_loss, recall_score, precision_score, f1_score, roc_auc_score
from mlp_app.task import create_mlp_and_instantiate_parameters, get_model_params, set_model_params
from common.dataset import SPLITS
from common.strategies import CustomFedAvg, ClientSelectionStrategy

app = ServerApp()

def get_evaluate_fn(model):

    df = pd.read_csv(SPLITS / "test_data.csv")

    y_test = df["readmitted"].to_numpy()
    x_test = df.drop(columns=["readmitted"]).to_numpy()
    

    def evaluate(server_round: int, arrays: ArrayRecord):
        parameters = arrays.to_numpy_ndarrays()
        set_model_params(model, parameters)
        pred = model.predict(x_test)
        pred_proba = model.predict_proba(x_test)

        precision = precision_score(y_test, pred, zero_division=0)
        recall = recall_score(y_test, pred, zero_division=0)
        f1score = f1_score(y_test, pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, pred_proba[:, 1],)

        accuracy = accuracy_score(y_test, pred)
        loss = log_loss(y_test, pred_proba)
        return {
            "loss": loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1score,
            "roc_auc": roc_auc
            }

    return evaluate



@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    num_rounds: int = context.run_config["num-server-rounds"]
    iid: bool = context.run_config["iid"]
    fraction_train: float = context.run_config["fraction_train"]
    seed: int = context.run_config["seed"]
    activation = context.run_config["activation"]
    alpha = context.run_config["alpha"]
    hidden_layer_size = tuple(int(x) for x in context.run_config["hidden-layer-size"].split(","))
    learning_rate = context.run_config["learning-rate"]

    straggler_alpha: float = context.run_config["straggler-alpha"]
    max_delay: float = context.run_config["max-delay"]
    size_intervals = context.run_config["size-intervals"]
    jitter: float = context.run_config["jitter"]
    change_every: float = context.run_config["change-every"]
    change_share: float = context.run_config["change-share"]
    spike_prob: float = context.run_config["spike-prob"]
    dropout_prob = context.run_config["dropout-prob"]
    

    model = create_mlp_and_instantiate_parameters(activation, alpha, hidden_layer_size, learning_rate)
    arrays = ArrayRecord(get_model_params(model))

    strategy_name = context.run_config["strategy"]

    common_args = dict(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_train,
        seed=seed,
        straggler_alpha=straggler_alpha,
        size_intervals=size_intervals,
        max_delay=max_delay,
        jitter=jitter,
        change_every=change_every,
        change_share=change_share,
        spike_prob=spike_prob,
        dropout_prob=dropout_prob,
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
        f"\nStarting FL with Multilayer Perceptron | "
        f"Setting: {'IID' if iid else 'non-IID'} | "
        f"Rounds: {num_rounds} | "
        )
    result = strategy.start(
        model="Multi Layer Perceptron",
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
