"""Federated Learning with Support Vector Machines"""

import time
import warnings
import numpy as np

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from sklearn.metrics import accuracy_score, log_loss, recall_score, precision_score, f1_score, roc_auc_score


from svm_app.task import (
    UNIQUE_LABELS,
    create_svm_and_instantiate_parameters,
    get_model_params,
    load_data,
    set_model_params,
)

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    t_start = time.perf_counter()

    l1_ratio = context.run_config["l1-ratio"]
    c_value = context.run_config["C"]
    iid = context.run_config["iid"]
    seed = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]

    model = create_svm_and_instantiate_parameters(l1_ratio, c_value)

    ndarrays = msg.content["arrays"].to_numpy_ndarrays()
    set_model_params(model, ndarrays)

    config = msg.content["config"]
    delay = float(config.get("delay-seconds", 0.0))

    time.sleep(delay)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    X_train, y_train, _, _ = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    model.partial_fit(
            X_train,
            y_train,
            classes=np.array(UNIQUE_LABELS),
    )

    y_train_pred = model.predict(X_train)
    y_scores = model.decision_function(X_train)

    y_signed = 2 * y_train - 1
    hinge_loss = np.mean(
        np.maximum(0, 1 - y_signed * y_scores)
    )

    accuracy = accuracy_score(y_train, y_train_pred)
    precision = precision_score(y_train, y_train_pred, zero_division=0)
    recall = recall_score(y_train, y_train_pred, zero_division=0)
    f1score = f1_score(y_train, y_train_pred, zero_division=0)
    roc_auc = roc_auc_score(y_train, y_scores)

    ndarrays = get_model_params(model)
    model_record = ArrayRecord(ndarrays)

    metrics = {
        "partition_id": partition_id,
        "num-examples": len(X_train),
        "loss": hinge_loss,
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

    l1_ratio = context.run_config["l1-ratio"]
    c_value = context.run_config["C"]
    iid = context.run_config["iid"]
    seed = context.run_config["seed"]
    dirichlet_alpha = context.run_config["dirichlet-alpha"]


    model = create_svm_and_instantiate_parameters(l1_ratio, c_value)

    ndarrays = msg.content["arrays"].to_numpy_ndarrays()
    set_model_params(model, ndarrays)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    _, _, X_test, y_test = load_data(partition_id, num_partitions, iid, seed, dirichlet_alpha)


    y_pred = model.predict(X_test)
    y_scores = model.decision_function(X_test)

    y_signed = 2 * y_test - 1
    hinge_loss = np.mean(
        np.maximum(0, 1 - y_signed * y_scores)
    )

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test,y_scores)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1score = f1_score(y_test, y_pred, zero_division=0)

    metrics = {
        "partition_id": partition_id,
        "num-examples": len(X_test),
        "loss": hinge_loss,
        "accuracy": accuracy,
        "f1_score": f1score,
        "precision": precision,
        "recall": recall,
        "auc": auc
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