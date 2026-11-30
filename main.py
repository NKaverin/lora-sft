import torch
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    ids = tokenizer("Fine-tuning changes the weights")["input_ids"]
    print("ids", ids)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    print("tokens", tokens)
    text = tokenizer.decode(ids)
    print("text", text)

if __name__ == "__main__":
    main()
