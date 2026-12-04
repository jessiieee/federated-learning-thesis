import numpy as np

from flwr.common import NDArrays
from sklearn.linear_model import LogisticRegression
from common.dataset import get_data_splits

UNIQUE_LABELS = [0, 1]


def get_model_params(model: LogisticRegression) -> NDArrays:
    if model.fit_intercept:
        params = [
            model.coef_,
            model.intercept_,
        ]
    else:
        params = [
            model.coef_,
        ]
    return params


def set_model_params(model: LogisticRegression, params: NDArrays) -> LogisticRegression:
    model.coef_ = params[0]
    if model.fit_intercept:
        model.intercept_ = params[1]
    return model


def set_initial_params(model: LogisticRegression, n_classes: int, n_features: int):

    model.classes_ = np.array([i for i in range(n_classes)])

    # n_rows=1 becausae coef_ is of shape (1, n_features) when the given problem is binary
    n_rows = 1 if n_classes == 2 else n_classes

    model.coef_ = np.zeros((n_rows, n_features))
    if model.fit_intercept:
        model.intercept_ = np.zeros((n_rows,))


def create_log_reg_and_instantiate_parameters(l1_ratio, c_value):
    model = LogisticRegression(
        l1_ratio=l1_ratio,
        C=c_value,
        max_iter=1,
        warm_start=True,
        solver="lbfgs",
    ) 
    set_initial_params(model, n_features=58, n_classes=len(UNIQUE_LABELS))
    return model


def load_data(partition_id: int, num_partitions: int, iid: bool, seed: int, dirichlet_alpha: float):

    X_train, X_test, y_train, y_test = get_data_splits(partition_id, num_partitions, iid, seed, dirichlet_alpha)
 
    return X_train.values, y_train.values, X_test.values, y_test.values