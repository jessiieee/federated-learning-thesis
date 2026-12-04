"""Federated Learning with XGBoost."""

import time
import warnings

import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.config import unflatten_dict
from sklearn.metrics import accuracy_score, roc_auc_score


from xgboost_app.task import load_data, replace_keys

warnings.filterwarnings("ignore", category=UserWarning)

app = ClientApp()


def _local_boost(bst_input, num_local_round, train_dmatrix):
    # Update trees based on local training data.
    for i in range(num_local_round):
        bst_input.update(train_dmatrix, bst_input.num_boosted_rounds())

    # Bagging: extract the last N=num_local_round trees for sever aggregation
    bst = bst_input[
        bst_input.num_boosted_rounds()
        - num_local_round : bst_input.num_boosted_rounds()
    ]
    return bst


@app.train()
def train(msg: Message, context: Context) -> Message:
    t_start = time.perf_counter()

    delay = float(msg.content["config"].get("delay-seconds", 0.0))
    time.sleep(delay)

    # Load model and data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    iid = context.run_config["iid"]
    seed = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]
    

    train_dmatrix, _, num_train, _ = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    # Read from run config
    num_local_round = context.run_config["local-epochs"]
    # Flatted config dict and replace "-" with "_"
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    global_round = msg.content["config"]["server-round"]
    if global_round == 1 or global_round == 0:
        bst = xgb.train(
            params,
            train_dmatrix,
            num_boost_round=num_local_round,
        )
    else:
        bst = xgb.Booster(params=params)
        global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())

        # Load global model into booster
        bst.load_model(global_model)

        # Local training
        bst = _local_boost(bst, num_local_round, train_dmatrix)

    # Save model
    local_model = bst.save_raw("json")
    model_np = np.frombuffer(local_model, dtype=np.uint8)

    # Construct reply message
    # Note: we store the model as the first item in a list into ArrayRecord,
    # which can be accessed using index ["0"].
    model_record = ArrayRecord([model_np])
    metrics = {
        "partition_id": partition_id,
        "num-examples": num_train,
        "delay": delay,
        "class-ratio": float((train_dmatrix.get_label() == 1).mean()),
        "train-time": time.perf_counter() - t_start
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    # Load model and data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    iid = context.run_config["iid"]
    seed = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]

    _, valid_dmatrix, _, num_val = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    # Load config
    cfg = replace_keys(unflatten_dict(context.run_config))
    params = cfg["params"]

    # Load global model
    bst = xgb.Booster(params=params)
    global_model = bytearray(msg.content["arrays"]["0"].numpy().tobytes())
    bst.load_model(global_model)

    y_true = valid_dmatrix.get_label()
    pred_proba = bst.predict(valid_dmatrix)
    pred = (pred_proba >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, pred)
    auc = roc_auc_score(y_true, pred_proba)
    
    # Construct and return reply Message
    metrics = {
        "accuracy": accuracy,
        "auc": auc,
        "num-examples": num_val,
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.query()
def client_info(msg: Message, context: Context) -> Message:
    """Partition-id query, or one normal training round returning only the profiling information."""
    if msg.content["config"].get("query-type") == "partition-id":
        record = MetricRecord({"partition-id": int(context.node_config["partition-id"])})
        return Message(content=RecordDict({"metrics": record}), reply_to=msg)

    train_metrics = train(msg, context).content["metrics"]

    profile = MetricRecord({
        "partition_id": train_metrics["partition_id"],
        "num-examples": train_metrics["num-examples"],
        "class-ratio": train_metrics["class-ratio"],
        "delay": train_metrics["delay"],
        "train-time": train_metrics["train-time"],
    })
    return Message(content=RecordDict({"metrics": profile}), reply_to=msg)
