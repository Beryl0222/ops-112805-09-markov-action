"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertAlmostEqual(sum(d["initial"]), 1)
        self.assertEqual(tuple(d["rates"][1][1:3]), tuple(d["rates"][2][1:3]))
        self.assertNotIn("absorbed", {e[1] for e in d["rates"]})
        self.assertIn(0, d["params"].values())
        self.assertGreater(d["observations"][-1][0], d["observations"][1][0])
