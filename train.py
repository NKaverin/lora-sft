import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from data import load_splits, to_example
from main import MODEL_ID, RESULTS_DIR

TRAIN_SIZE = 5000
MAX_LENGTH = 256
RUNS_DIR = Path("runs")

def plot_loss(log, name):
    # The last entry is the run summary, no loss key
    points = [entry for entry in log if "loss" in entry]
    steps = [entry["step"] for entry in points]
    losses = [entry["loss"] for entry in points]
    plt.plot(steps, losses)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.savefig(RESULTS_DIR / ("loss-" + name +".png"))

def main():
    # Alpha follows the rank
    rank = int(sys.argv[1])
    name = "r" + str(rank)
    splits = load_splits()
    train = splits["train"].select(range(TRAIN_SIZE))
    train = train.map(to_example, remove_columns=train.column_names)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    peft_config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=RUNS_DIR / name,
        max_length=MAX_LENGTH,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        num_train_epochs=1,
        logging_steps=10,
        save_strategy="no",
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(RUNS_DIR / name)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    print("peak GPU MB", peak_mb)
    RESULTS_DIR.mkdir(exist_ok=True)
    log = trainer.state.log_history
    path = RESULTS_DIR / ("train_" + name + ".json")
    path.write_text(json.dumps(log, indent=2))
    plot_loss(log, name)


if __name__ == "__main__":
    main()