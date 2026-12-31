"""Score archived predictions with the Python standard library."""
import json
from pathlib import Path


def evaluate(data):
    """Return (exact matches, examples, abstentions) for each split."""
    report, scores = data['report'], data['scores']
    if not report or report.keys() != scores.keys():
        raise ValueError("The prediction groups and score groups must match")
    results = {}
    for name, rows in report.items():
        if not rows:
            raise ValueError(f"{name} has no predictions")
        exact = silent = 0
        for index, row in enumerate(rows, start=1):
            match = row['y'] == row['pred']
            if row['ok'] is not match:
                raise ValueError(f"{name} row {index} has an inconsistent match flag")
            exact += match
            silent += row['pred'] is None
        counts = (exact, len(rows), silent)
        if list(counts) != scores[name]:
            raise ValueError(f"{name} expected {scores[name]}, recomputed {counts}")
        results[name] = counts
    return results


if __name__ == '__main__':
    archive = Path(__file__).with_name('results.json')
    for name, (correct, total, silent) in evaluate(json.loads(archive.read_text(encoding='utf-8'))).items():
        print(f'{name:14} {correct}/{total} exact ({correct/total:.1%}), {silent} abstentions')
