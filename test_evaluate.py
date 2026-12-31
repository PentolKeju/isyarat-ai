import json
from pathlib import Path
import unittest

from evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))

    def test_original_and_held_out_groups_stay_separate(self):
        counts = evaluate(self.data)
        self.assertEqual(counts['legacy'], (196, 200, 0))
        self.assertEqual(counts['wl'], (129, 230, 0))

    def test_silence_depends_on_the_target(self):
        counts = evaluate(self.data)
        self.assertEqual(counts['suggest'], (87, 107, 20))
        self.assertEqual(counts['rejectOther'], (213, 230, 213))

    def test_order_matters_even_with_the_same_signs(self):
        data = {'report': {'pair': [{'y': [1, 2], 'pred': [2, 1], 'ok': False}]},
                'scores': {'pair': [0, 1, 0]}}
        self.assertEqual(evaluate(data)['pair'], (0, 1, 0))

    def test_missing_group(self):
        del self.data['report']['wl']
        with self.assertRaisesRegex(ValueError, 'groups'):
            evaluate(self.data)

    def test_inconsistent_flag(self):
        self.data['report']['wl'][0]['ok'] = False
        with self.assertRaisesRegex(ValueError, 'wl row 1'):
            evaluate(self.data)

    def test_stale_total(self):
        self.data['scores']['dyn'][1] += 1
        with self.assertRaisesRegex(ValueError, 'dyn expected'):
            evaluate(self.data)
