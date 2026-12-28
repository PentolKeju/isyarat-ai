"""Recompute exact-match counts from archived predictions without dependencies."""
import json
from pathlib import Path
data = json.loads(Path(__file__).with_name('results.json').read_text())
for name, rows in data['report'].items():
    correct = sum(r['y'] == r['pred'] for r in rows)
    silent = sum(r['pred'] is None for r in rows)
    assert [correct, len(rows), silent] == data['scores'][name]
    print(f'{name:14} {correct}/{len(rows)} exact, {silent} abstentions')
