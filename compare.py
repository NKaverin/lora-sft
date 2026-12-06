import json
import math
import sys
from collections import Counter
from main import RESULTS_DIR, normalise

def load(name):
    path = RESULTS_DIR / (name + ".json")
    return json.loads(path.read_text())["predictions"]

def quote_blind(sql):
    # Gold quotes strings with "x"
    return normalise(sql).replace("'", '"')

def quote_blind_score(rows):
    hits = sum(quote_blind(row["prediction"]) == quote_blind(row["gold"]) for row in rows)
    return hits / len(rows)

def mcnemar(fixed, broke):
    n = fixed + broke
    tail = sum(math.comb(n, k) for k in range(min(fixed, broke) + 1)) / 2**n
    return min(1.0, 2 * tail)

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
        if not new_right:
            wrong.append(new)
    print("fixed", counts[(False, True)])
    print("broke", counts[(True, False)])
    print("both right", counts[(True, True)])
    print("both wrong", counts[(False, False)])
    p = mcnemar(counts[(False, True)], counts[(True, False)])
    print("mcnemar p", p)
    for name, rows in [(sys.argv[1], before), (sys.argv[2], after)]:
        print(name, "quote-blind exact match", quote_blind_score(rows))
    for row in wrong[:3]:
        print("question", row["question"])
        print("gold", row["gold"])
        print("prediction", row["prediction"])

if __name__ == "__main__":
    main()