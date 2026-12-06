import json
import sqlite3
import sys
from pathlib import Path
import torch
from peft import PeftConfig, PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from data import load_splits, to_example

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 256
RESULTS_DIR = Path("results")

def load_model(model_id):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    quantization = None
    # Only the 0.6B fits in bfloat16
    if model_id != MODEL_ID:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_storage="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map=device,
    )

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

def evaluate(model, tokenizer, rows):
    exact = 0
    valid = 0
    predictions = []
    for row in tqdm(rows):
        messages = to_example(row)["prompt"]
        prediction = answer(model, tokenizer, messages, do_sample=False)
        sql = normalise(prediction)
        exact += sql == normalise(row["answer"])
        valid += is_valid(sql, row["context"])
        predictions.append(
            {"question": row["question"], "gold": row["answer"], "prediction": prediction}
        )
    n = len(rows)
    return {"exact_match": exact / n, "valid": valid / n, "predictions": predictions}

def main():
    # An adapter folder
    adapter = sys.argv[1] if len(sys.argv) > 1 else None
    model_id = MODEL_ID
    if adapter:
        # Which base model it was trained on
        model_id = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    splits = load_splits()
    model = load_model(model_id)
    name = "baseline"
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
        name = Path(adapter).name
    print("params", model.num_parameters())
    mb = torch.cuda.memory_allocated() / 2**20
    print("GPU MB", mb)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    print("peak GPU MB", peak_mb)
    results = evaluate(model, tokenizer, splits["test"])
    print("exact match", results["exact_match"])
    print("valid", results["valid"])
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / (name + ".json")
    path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
