import unittest
import torch
import numpy as np
from context import FrameHead, auc
from views import views, compare


class TestViews(unittest.TestCase):
    def test_complement(self):
        a = np.full((2, 8, 8, 3), 9, dtype=np.uint8)
        v = views(a, [0, 0, 0], (2, 6))
        np.testing.assert_array_equal(v["central"] + v["border"], a)
        self.assertEqual(v["central"].sum(), 2 * 4 * 4 * 3 * 9)
        self.assertEqual(v["border"][0, 3, 3].sum(), 0)

    def test_compare(self):
        m = FrameHead(16, 0.)
        x = torch.randn(8, 2, 512)
        e = {"full": x, "border": x, "central": x * 0}
        y = np.array([0, 1] * 4)
        s = ["calibration"] * 4 + ["evaluation"] * 4
        r = compare(m, e, y, s, np.arange(8))
        self.assertEqual(r["border"]["flips"], 0)
        self.assertEqual(r["central"]["auc"], 0.5)
        self.assertEqual(auc(y, y), 1.)
        with self.assertRaises(ValueError):
            compare(m, e, y, s, [1] * 8)
