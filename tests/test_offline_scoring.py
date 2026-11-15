"""Regression test for CPU scoring of the published 100-sample predictions."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class OfflineScoringTest(unittest.TestCase):
    def test_both_selection_rules_and_parse_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / 'predictions.json'
            shutil.copy2(ROOT / 'results' / 'predictions.json', predictions)
            environment = os.environ.copy()
            environment['OMP_NUM_THREADS'] = '1'
            environment['OPENBLAS_NUM_THREADS'] = '1'
            for mode, ciou, miou in [('last', 0.689492, 0.721123),
                                      ('model_iou', 0.711879, 0.745602)]:
                subprocess.run(
                    [sys.executable, str(ROOT / 'segagent/evaltools/eval_result_iou.py'),
                     '--input_json', str(predictions), '--selection', mode],
                    check=True, env=environment, capture_output=True, text=True,
                )
                report = (Path(directory) / f'predictions_sel{mode}_clickNone.txt').read_text()
                def metric(name):
                    match = re.search(rf'^{re.escape(name)}: ([0-9.]+)', report, re.MULTILINE)
                    self.assertIsNotNone(match, name)
                    return float(match.group(1))
                self.assertAlmostEqual(metric('class_iou (cIoU)'), ciou, places=5)
                self.assertAlmostEqual(metric('global_iou (mean IoU)'), miou, places=5)
                self.assertIn('samples_scored: 100', report)
                if mode == 'model_iou':
                    self.assertIn("'steps_parsed': 700", report)
                    self.assertIn("'steps_total': 700", report)


if __name__ == '__main__':
    unittest.main()
