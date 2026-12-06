import json
import sys
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer
from data import load_splits
from main import MODEL_ID, RESULTS_DIR, evaluate, load_model

def main():
    adapter = Path(sys.argv[1])
    name = adapter.name + "-merged"
    output = adapter.parent / name
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_model(MODEL_ID)
    model = PeftModel.from_pretrained(model, adapter)
    # Adds the scaled B * A into each W and removes the LoRA layers
    model = model.merge_and_unload()
    print("params", model.num_parameters())
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    splits = load_splits()
    results = evaluate(model, tokenizer, splits["test"])
    print("exact match", results["exact_match"])
    path = RESULTS_DIR / (name + ".json")
    path.write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()