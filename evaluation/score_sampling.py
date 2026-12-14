"""Post-hoc scoring from independent annotations, after all sampling has finished."""
import argparse
import json
from pathlib import Path


def score(directory, references):
    windows = references.get("evidence_windows", [])
    if any(len(w) != 2 or not 0 <= w[0] < w[1] for w in windows):
        raise ValueError("Evidence windows must be nonempty half-open second ranges")
    report = {}
    for arm in "ABCD":
        result = json.loads((directory / f"{arm}.json").read_text())
        if "frames" not in result:
            continue
        times = [f["timestamp_seconds"] for f in result["frames"]]
        grades = references.get("correct_by_question", {}).get(arm, [])
        if any(type(g) is not bool for g in grades):
            raise ValueError("Question-level grades must be boolean")
        report[arm] = {
            "evidence_coverage": sum(any(lo <= t < hi for t in times) for lo, hi in windows)
                                 / len(windows) if windows else None,
            "accuracy": sum(grades) / len(grades) if grades and result["vqa_calls"] else None,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    scores = score(args.directory, json.loads(args.references.read_text()))
    (args.directory / "offline_scores.json").write_text(json.dumps(scores, indent=2))
