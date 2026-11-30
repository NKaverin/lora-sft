import json
import sys
from collections import Counter
from main import RESULTS_DIR, normalise

def load(name):
    path = RESULTS_DIR / (name + ".json")
    return json.loads(path.read_text())["predictions"]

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

if __name__ == "__main__":
    main()