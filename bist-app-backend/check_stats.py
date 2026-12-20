"""Read frozen V2 development and test results without access to training data."""
import json
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent / "reports"
    scores = json.loads((folder/"v2_results.json").read_text())
    data = json.loads((folder/"v2_data.json").read_text())
    print(data["start"], data["end"], data["stocks"], "stocks")
    print(data["audit"])
    print("Validation choice:", scores["policy"]["model"], scores["policy"]["buy_weight"])
    print("Split", scores["train"], scores["validation_count"], scores["test_count"])
    print(f"{'Sample / method':<18} {'n':>8}  Accuracy  Macro F1  AL precision  AL recall     AL F1")
    for name, row in {**scores["alternatives"], "selected":scores["test"], **scores["populations"]}.items():
        buy = row["classes"]["AL"]
        print(f"{name:<18} {row['rows']:>8} {row['accuracy']:>9.2%} {row['macro_f1']:>9.2%} "
              f"{buy['precision']:>13.2%} {buy['recall']:>10.2%} {buy['f1']:>9.2%}")
    print("One-session price MAPE", {k:v["mape"] for k,v in scores["next_close"].items()})


if __name__ == "__main__":
    main()
