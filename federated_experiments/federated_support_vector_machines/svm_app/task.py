import numpy as np

from flwr.common import NDArrays
from sklearn.linear_model import SGDClassifier
from common.dataset import get_data_splits

UNIQUE_LABELS = [0, 1]

def get_model_params(model: SGDClassifier) -> NDArrays:
    return [
        model.coef_,
        model.intercept_,
    ]


def set_model_params(model: SGDClassifier, params: NDArrays) -> SGDClassifier:
    model.coef_ = params[0]
    if model.fit_intercept:
        model.intercept_ = params[1]
    return model


def set_initial_params(model: SGDClassifier, n_classes: int, n_features: int):
    model.classes_ = np.array(UNIQUE_LABELS)

    n_rows = 1 if n_classes == 2 else n_classes

    model.coef_ = np.zeros((n_rows, n_features))
    model.intercept_ = np.zeros((n_rows,))


def create_svm_and_instantiate_parameters(l1_ratio, c_value):
    model = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha= 0.00001,
        learning_rate="optimal",
        max_iter=1,
        warm_start=True,
    )
    
    set_initial_params(model, n_features=58, n_classes=len(UNIQUE_LABELS))
    return model


df = None
partitioner = None
def load_data(partition_id: int, num_partitions: int, iid: bool, seed: int, dirichlet_alpha: float):
    
    X_train, X_test, y_train, y_test = get_data_splits(partition_id, num_partitions, iid, seed, dirichlet_alpha)
 
    return X_train.values, y_train.values, X_test.values, y_test.values

