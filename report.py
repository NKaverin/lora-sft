import json
from compare import quote_blind_score
from main import RESULTS_DIR

NAMES = ["baseline", "r4", "lora", "r64", "lora-merged", "qwen3-1.7b-r16"]

def main():
    print("| model | exact match | quote-blind | valid |")
    print("|---|---|---|---|")
    for name in NAMES:
        path = RESULTS_DIR / (name + ".json")
        results = json.loads(path.read_text())
        quote_blind = quote_blind_score(results["predictions"])
        print("|", name, "|", results["exact_match"], "|", quote_blind, "|", results["valid"], "|")

if __name__ == "__main__":
    main()