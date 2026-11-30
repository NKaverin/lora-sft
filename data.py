from datasets import load_dataset

DATASET_ID = "b-mc2/sql-create-context"
EVAL_SIZE = 200
SPLIT_SEED = 42
SYSTEM_PROMPT = (
    "Write one SQLite query that answers the question. "
    "Reply with the query only."
)

def load_splits():
    dataset = load_dataset(DATASET_ID, split="train")
    splits = dataset.train_test_split(test_size=EVAL_SIZE, seed=SPLIT_SEED)
    eval_questions = set(splits["test"]["question"])
    splits["train"] = splits["train"].filter(
        lambda row: row["question"] not in eval_questions
    )
    return splits


def to_example(row):
    user = row["context"] + "\n\n" + row["question"]
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}
        ],
        "completion": [{"role": "assistant", "content": row["answer"]}],
        "chat_template_kwargs": {"enable_thinking": False},
    }