import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 200
SEED = 42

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
    greedy = answer(model, tokenizer, messages, do_sample=False)
    print("greedy", greedy)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    print("peak GPU MB", peak_mb)
    set_seed(SEED)
    sampled = answer(
        model, tokenizer, messages,
        do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
    )
    print("sampled", sampled)
    

if __name__ == "__main__":
    main()
