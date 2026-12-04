"""

Data partitioning and train-test splitting functionality.

Using Flower Datasets partitioners to partition IID and non-IID
client data distributions. Non-IID partitions are created using a
Dirichlet distribution over the target label.

Each client partition is split into training and test sets using
a reproducible random seed. Stratified splitting is used when
the client partition contains sufficient samples from each class.
"""

from pathlib import Path

import pandas as pd

from flwr_datasets.partitioner import Partitioner
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.partitioner import DirichletPartitioner

from sklearn.model_selection import train_test_split
from datasets import Dataset
    
SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"

df = None
partitioner = None


# initialize the partitioner and load the dataset, each client loads its assigned partition
def get_data_splits(partition_id: int, num_partitions: int, iid: bool, seed: int, dirichlet_alpha: float):
    global df, partitioner

    if df is None:
            partitioner = get_partitioner(iid, num_partitions, seed, dirichlet_alpha)
            df = pd.read_csv(SPLITS / "client_data.csv")
            dataset = Dataset.from_pandas(df)
            partitioner.dataset = dataset
    dataset = partitioner.load_partition(partition_id).with_format("pandas")[:]

    X = dataset.drop(columns=["readmitted"])
    y = dataset["readmitted"]

    # using stratified splitting when each class has enough samples to preserve the local class distribution in the train and test sets.
    class_counts = y.value_counts()
    if class_counts.min() < 2:
        stratify_target = None  
    else:
        stratify_target = y     

    return train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=seed,
    stratify=stratify_target
    )


# configure the client data distribution. IID partitions or label-based non-IID Dirichlet partitions.
def get_partitioner(iid: bool, num_partitions: int, seed: int, dirichlet_alpha: float) -> Partitioner:

    if  iid:
         partitioner = IidPartitioner(num_partitions=num_partitions)
    else:
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="readmitted",
            alpha=dirichlet_alpha,
            min_partition_size=100, 
            seed=seed, 
            self_balancing=False)
    return partitioner

