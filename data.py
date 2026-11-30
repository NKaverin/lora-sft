from datasets import load_dataset

DATASET_ID = "b-mc2/sql-create-context"
EVAL_SIZE = 200
SPLIT_SEED = 42
SYSTEM_PROMPT = (
    "Write one SQLite query that answers the question."
    "Reply with the query only."
)

def load_splits():
    dataset = load_dataset(DATASET_ID, split="train")
    return dataset.train_test_split(test_size=EVAL_SIZE, seed=SPLIT_SEED)

def to_example(row):
    user = row["context"] + "\n\n" + row["question"]
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}
        ],
        "completion": [{"role": "assistant", "content": row["answer"]}],
    }