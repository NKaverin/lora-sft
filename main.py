import torch
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    messages = [
        {"role": "user", "content": "Explain what a LoRA adapter in a senttence."}
    ]
    

if __name__ == "__main__":
    main()
