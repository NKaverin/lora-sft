from datasets import load_dataset

DATASET_ID = "b-mc2/sql-create-context"
EVAL_SIZE = 200
SPLIT_SEED = 42

def load_splits():
    dataset = load_dataset(DATASET_ID, split="train")
    return dataset.train_test_split(test_size=EVAL_SIZE, seed=SPLIT_SEED)
