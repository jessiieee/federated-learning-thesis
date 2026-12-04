import numpy as np
import xgboost as xgb
from common.dataset import get_data_splits

df = None
partitioner = None
def load_data(partition_id : int, num_clients : int, iid: bool, seed: int, dirichlet_alpha: float):
    
    X_train, X_test, y_train, y_test = get_data_splits(partition_id, num_clients, iid, seed, dirichlet_alpha)
   
    train_dmatrix = xgb.DMatrix(
        X_train.values.astype(np.float32),
        label=y_train.values.astype(np.float32),
    )

    valid_dmatrix = xgb.DMatrix(
        X_test.values.astype(np.float32),
        label=y_test.values.astype(np.float32),
    )

    num_train = len(X_train)
    num_val = len(X_test)

    return train_dmatrix, valid_dmatrix, num_train, num_val


def replace_keys(input_dict, match="-", target="_"):
    """Recursively replace match string with target string in dictionary keys."""
    new_dict = {}
    for key, value in input_dict.items():
        new_key = key.replace(match, target)
        if isinstance(value, dict):
            new_dict[new_key] = replace_keys(value, match, target)
        else:
            new_dict[new_key] = value
    return new_dict

