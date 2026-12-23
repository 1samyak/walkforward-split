import unittest
from walkforward import split


class SplitTests(unittest.TestCase):
    def test_expanding(self):
        folds = list(split(12, 4, 2, gap=1))
        self.assertEqual([(f.train_start, f.train_stop, f.test_start, f.test_stop) for f in folds],
                         [(0, 4, 5, 7), (0, 6, 7, 9), (0, 8, 9, 11)])

    def test_rolling(self):
        folds = list(split(12, 4, 2, gap=1, expanding=False))
        self.assertEqual([list(f.train) for f in folds],
                         [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]])

    def test_gap_and_nonoverlap(self):
        folds = list(split(100, 20, 7, gap=3))
        for f in folds:
            self.assertEqual(f.test_start - f.train_stop, 3)
            self.assertFalse(set(f.train) & set(f.test))
            self.assertLessEqual(f.test_stop, 100)
        for earlier, later in zip(folds, folds[1:]):
            self.assertLessEqual(earlier.test_stop, later.test_start)

    def test_step(self):
        folds = list(split(20, 5, 3, step=6))
        self.assertEqual([f.test_start for f in folds], [5, 11, 17])

    def test_exact_fold(self):
        self.assertEqual(len(list(split(5, 3, 2))), 1)

    def test_insufficient(self):
        with self.assertRaises(ValueError):
            list(split(5, 3, 2, gap=1))

    def test_bad_parameters(self):
        for kwargs in ({"gap": -1}, {"step": 1}, {"step": 0}, {"gap": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(split(20, 5, 3, **kwargs))

    def test_boolean_rejected(self):
        with self.assertRaises(ValueError):
            list(split(True, 3, 2))


if __name__ == "__main__":
    unittest.main()
