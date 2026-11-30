import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    messages = [
        {"role": "user", "content": "Explain what a LoRA adapter in a senttence."}
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16
    ).to(device)
    print("params", model.num_parameters())
    mb = torch.cuda.memory_allocated() / 2**20
    print("GPU MB", mb)
    

if __name__ == "__main__":
    main()
