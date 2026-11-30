import sqlite3
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import load_splits, to_example

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 256

def answer(model, tokenizer, messages, **generate_kwargs):
    # Thinking level puts an empty block in the prompt
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, **generate_kwargs
    )
    # Generate returns prompt and answer, keep only answer
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

def normalise(sql):
    # Models often wrap code in a markdown fence
    if "```" in sql:
        sql = sql.split("```")[1].removeprefix("sql")
    sql = sql.strip().rstrip(";")
    return " ".join(sql.split()).lower()

def is_valid(sql, context):
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(context)
        connection.execute("EXPLAIN " + sql)
        return True
    except sqlite3.Error:
        return False
    finally:
        connection.close()

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    splits = load_splits()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to(device)
    print("params", model.num_parameters())
    mb = torch.cuda.memory_allocated() / 2**20
    print("GPU MB", mb)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    print("peak GPU MB", peak_mb)
    exact = 0
    valid = 0
    for row in tqdm(splits["test"]):
        messages = to_example(row)["prompt"]
        prediction = answer(model, tokenizer, messages, do_sample=False)
        sql = normalise(prediction)
        exact += sql == normalise(row["answer"])
        valid += is_valid(sql, row["context"])
    n = len(splits["test"])
    print("exact match", exact / n)
    print("valid", valid / n)


if __name__ == "__main__":
    main()
