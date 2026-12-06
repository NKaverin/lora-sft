# lora-sft

Supervised fine-tuning of Qwen3 with LoRA and QLoRA (TRL, PEFT) for text to SQL, on 4GB

Data: [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC BY 4.0). Each row is a question and the `CREATE TABLE` statements of its tables; the answer is one SQLite query. 200 rows are held out for evaluation; training uses 5,000 others, with any row asking a held-out question removed.

## Results

Greedy decoding on the 200 questions, exact match after normalising. Quote blind (`'x'` and `"x"` are equal). Valid means SQLite compiles.

| model | exact match | quote-blind | valid |
|---|---|---|---|
| baseline | 0.02 | 0.29 | 0.685 |
| r4 | 0.725 | 0.73 | 0.975 |
| lora | 0.755 | 0.76 | 0.975 |
| r64 | 0.765 | 0.765 | 0.975 |
| lora-merged | 0.76 | 0.76 | 0.975 |
| qwen3-1.7b-r16 | 0.785 | 0.785 | 0.98 |

- `lora` is rank 16, `r4` and `r64` are rank 4 and 64, with alpha = rank * 2, McNemar's test gives p = 0.15 and p = 0.77 for ranks 4 and 64 accordingly.
- A lot of misses of a base model are quotes 2% vs 29% quote blind.
- Merging the adapter into the weights changed 1 of 200 answers.
- Qwen3-1.7B with a 4-bit base 0.785 against 0.76 for 0.6B, McNemar p = 0.29.
- No adapters differ significantly from another.

![Training loss, rank 16 on Qwen3-0.6B](results/loss.png)

## Run

```
uv run train.py 16                    # LoRA rank 16 on Qwen3-0.6B, saved to runs/r16
uv run train.py 16 Qwen/Qwen3-1.7B    # QLoRA on Qwen3-1.7B
uv run main.py runs/r16               # evaluate, results/r16.json
uv run compare.py baseline r16        # paired comparison of two result files
uv run merge.py runs/r16              # merge an adapter into Qwen3-0.6B
uv run report.py                      # results table
```