"""Federated Learning with Multilayer Perceptron."""

import warnings
import time

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from sklearn.metrics import log_loss, recall_score, precision_score, f1_score, roc_auc_score

from mlp_app.task import (
    UNIQUE_LABELS,
    create_mlp_and_instantiate_parameters,
    get_model_params,
    load_data,
    set_model_params,
)

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    t_start = time.perf_counter()

    activation = context.run_config["activation"]
    alpha = context.run_config["alpha"]
    hidden_layer_size = tuple(int(x) for x in context.run_config["hidden-layer-size"].split(","))
    learning_rate = context.run_config["learning-rate"]
    iid = context.run_config["iid"]
    seed: int = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]

    model = create_mlp_and_instantiate_parameters(activation, alpha, hidden_layer_size, learning_rate)

    ndarrays = msg.content["arrays"].to_numpy_ndarrays()
    set_model_params(model, ndarrays)

    config = msg.content["config"]
    delay = float(config.get("delay-seconds", 0.0))

    time.sleep(delay)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    X_train, y_train, _, _ = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    model.partial_fit(X_train, y_train, classes=UNIQUE_LABELS)

    y_train_pred_proba = model.predict_proba(X_train)
    y_train_pred = model.predict(X_train)

    train_logloss = log_loss(y_train, y_train_pred_proba, labels=UNIQUE_LABELS)
    accuracy = model.score(X_train, y_train)
    precision = precision_score(y_train, y_train_pred, zero_division=0)
    recall = recall_score(y_train, y_train_pred, zero_division=0)
    f1score = f1_score(y_train, y_train_pred, zero_division=0)
    roc_auc = roc_auc_score(y_train, y_train_pred_proba[:, 1],)

    ndarrays = get_model_params(model)
    model_record = ArrayRecord(ndarrays)

    metrics = {
        "partition_id": partition_id,
        "num-examples": len(X_train),
        "loss": train_logloss,
        "accuracy": accuracy,
        "f1_score": f1score,
        "precision": precision,
        "recall": recall,
        "auc": roc_auc,
        "delay": delay,
        "class-ratio": float((y_train == 1).mean()),
        "train-time": time.perf_counter() - t_start,

    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({
        "arrays": model_record, 
        "metrics": metric_record
    })

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    activation = context.run_config["activation"]
    alpha = context.run_config["alpha"]
    hidden_layer_size = tuple(int(x) for x in context.run_config["hidden-layer-size"].split(","))
    learning_rate = context.run_config["learning-rate"]
    iid = context.run_config["iid"]
    seed: int = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]

    model = create_mlp_and_instantiate_parameters(activation, alpha, hidden_layer_size, learning_rate)

    ndarrays = msg.content["arrays"].to_numpy_ndarrays()
    set_model_params(model, ndarrays)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    _, _, X_test, y_test = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    y_test_pred = model.predict(X_test)
    y_test_pred_proba = model.predict_proba(X_test)

    accuracy = model.score(X_test, y_test)
    loss = log_loss(y_test, y_test_pred_proba, labels=UNIQUE_LABELS)
    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall = recall_score(y_test, y_test_pred, zero_division=0)
    f1score = f1_score(y_test, y_test_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_test_pred_proba[:, 1],)

    metrics = {
        "partition_id": partition_id,
        "num-examples": len(X_test),
        "loss": loss,
        "accuracy": accuracy,
        "f1_score": f1score,
        "precision": precision,
        "recall": recall,
        "auc": roc_auc
    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.query()
def client_info(msg: Message, context: Context) -> Message:
    """Run one normal training round and return only the information needed for profiling."""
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