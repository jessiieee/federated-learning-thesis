import numpy as np
import pandas as pd

from flwr.common import NDArrays
from sklearn.neural_network import MLPClassifier
from common.dataset import get_data_splits

UNIQUE_LABELS = [0, 1]


def get_model_params(model: MLPClassifier) -> NDArrays:
    return model.coefs_ + model.intercepts_


def set_model_params(model: MLPClassifier, params: NDArrays) -> MLPClassifier:
    """Set the parameters of a sklean MLPClassifier model."""
    num_layers = len(params) // 2
    
    model.coefs_ = params[:num_layers]
    model.intercepts_ = params[num_layers:]
    return model


def set_initial_params(model: MLPClassifier, n_classes: int, n_features: int):
    X_dummy = np.zeros((1, n_features))
    y_dummy = np.array([0])
    
    model.partial_fit(
        X_dummy,
        y_dummy,
        classes=np.arange(n_classes),
    )
    
    return model


def create_mlp_and_instantiate_parameters(activation, alpha, hidden_layer_size, learning_rate):

    model = MLPClassifier(
        activation=activation,
        alpha=alpha,
        hidden_layer_sizes=hidden_layer_size,
        learning_rate_init=learning_rate,
        max_iter=1,
    )

    set_initial_params(model, n_features=58, n_classes=2)
    return model


df = None
partitioner = None
def load_data(partition_id: int, num_partitions: int, iid: bool, seed: int, dirichlet_alpha: float):

    X_train, X_test, y_train, y_test = get_data_splits(partition_id, num_partitions, iid, seed, dirichlet_alpha)

    return X_train.values, y_train.values, X_test.values, y_test.values

