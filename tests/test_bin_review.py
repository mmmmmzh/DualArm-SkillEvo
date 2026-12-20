"""The bin repair profile exposes motion literals, never predicate code."""
from pathlib import Path
import tempfile
import unittest
from rsi_loop.review import review_program


class BinReviewTests(unittest.TestCase):
    def test_motion_ranges_and_frozen_success_guards(self):
        root = Path(__file__).resolve().parents[1]/'runs/test-tmp'
        root.mkdir(parents=True, exist_ok=True)
        source = 'GRIP_RAISE = 0.06\nAPPROACHES = (0.10, 0.05, 0.03)\nLIFT_MIN = 0.04\n'
        policy = {'generated_strict': True, 'generated_profile': 'bin-motion-parameters-v1',
                  'allowed_sites': ['assignment:GRIP_RAISE','assignment:APPROACHES']}
        cases = [(source.replace('0.06','0.04'), True),
                 (source.replace('0.06',"float('nan')"), False),
                 (source.replace('0.06','0.0'), False),
                 (source.replace('(0.10, 0.05, 0.03)','(0.10,)'), False),
                 (source.replace('LIFT_MIN = 0.04','LIFT_MIN = 0.0'), False)]
        with tempfile.TemporaryDirectory(dir=root) as folder:
            parent, candidate = Path(folder)/'parent.py', Path(folder)/'candidate.py'
            parent.write_text(source, encoding='utf-8')
            for text, passed in cases:
                candidate.write_text(text, encoding='utf-8')
                self.assertEqual(review_program(parent,candidate,policy)['passed'], passed)
