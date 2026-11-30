import json
import sys
from collections import Counter
from main import RESULTS_DIR, normalise

def load(name):
    path = RESULTS_DIR / (name + ".json")
    return json.loads(path.read_text())["predictions"]

def quote_blind(sql):
    # Gold quotes strings with "x"
    return normalise(sql).replace("'", '"')

def main():
    before = load(sys.argv[1])
    after = load(sys.argv[2])
    counts = Counter()
    wrong = []
    for old, new in zip(before, after):
        gold = normalise(new["gold"])
        old_right = normalise(old["prediction"]) == gold
        new_right = normalise(new["prediction"]) == gold
        counts[(old_right, new_right)] += 1
        if not new:
            wrong.append(new)
    print("fixed", counts[(False, True)])
    print("broke", counts[(True, False)])
    print("both right", counts[(True, True)])
    print("both wrong", counts[(False, False)])
    for name, rows in [(sys.argv[1], before), (sys.argv[2], after)]:
        hits = sum(quote_blind(row["prediction"]) == quote_blind(row["gold"]) for row in rows)
        print(name, "quote-blind exact match", hits / len(rows))
    for row in wrong[:3]:
        print("question", row["question"])
        print("gold", row["gold"])
        print("prediction", row["prediction"])

if __name__ == "__main__":
    main()