import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from walkforward import (Fold, Observation, audit_folds, read_observations,
                         split, timeline_html)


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


def point(day, label_day, ready=None, feature=None):
    def utc(d):
        return f"2026-01-{d:02}T09:00:00Z"
    return Observation(utc(day), utc(label_day),
                       utc(ready) if ready is not None else None,
                       utc(feature) if feature is not None else None)


class AuditTests(unittest.TestCase):
    def test_rows_cleared_by_label_purging(self):
        rows = [point(1, 2), point(2, 5), point(3, 4), point(4, 4),
                point(5, 7), point(6, 7)]
        fold = Fold(0, 3, 4, 6)
        (r,) = audit_folds(rows, [fold])
        self.assertEqual(r.late_label_rows, (1,))
        self.assertEqual(r.train, (0, 2))
        self.assertEqual(r.purged_rows, (1,))
        self.assertEqual(r.unknown_feature_rows, (0, 1, 2, 4, 5))

    def test_publication_delay_after_horizon(self):
        rows = [point(1, 2, ready=5), point(2, 2, ready=3),
                point(4, 5)]
        (r,) = audit_folds(rows, [Fold(0, 2, 2, 3)])
        self.assertEqual(r.late_label_rows, (0,))
        self.assertEqual(r.train, (1,))

    def test_future_feature_flags_and_unknown(self):
        rows = [point(1, 1, feature=2), point(2, 2, feature=2),
                point(3, 3, feature=4), point(4, 4)]
        (r,) = audit_folds(rows, [Fold(0, 2, 2, 4)])
        self.assertEqual(r.train, (1,))
        self.assertEqual(r.late_feature_train_rows, (0,))
        self.assertEqual(r.late_feature_test_rows, (2,))
        self.assertEqual(r.unknown_feature_rows, (3,))
        self.assertTrue(r.has_warnings)

    def test_equality_is_conservative(self):
        rows = [point(1, 3), point(2, 2), point(3, 3)]
        (r,) = audit_folds(rows, [Fold(0, 2, 2, 3)])
        self.assertEqual(r.purged_rows, (0,))

    def test_no_remaining_training_rows(self):
        rows = [point(1, 3), point(2, 3)]
        (r,) = audit_folds(rows, [Fold(0, 1, 1, 2)])
        self.assertTrue(r.as_dict()["empty_after_purge"])
        self.assertEqual(r.train, ())

    def test_timestamp_timezone_validation(self):
        row = Observation("2026-01-01T10:00:00+01:00", "2026-01-01T12:00:00Z")
        self.assertEqual(row.timestamp,
                         datetime(2026, 1, 1, 9, tzinfo=timezone.utc))
        self.assertEqual(row.label_available_at, row.label_end)
        with self.assertRaises(ValueError):
            Observation("2026-01-01T09:00:00", "2026-01-01T10:00:00Z")
        with self.assertRaises(ValueError):
            point(1, 3, ready=2)
        with self.assertRaises(ValueError):
            point(3, 1)

    def test_duplicate_or_unsorted_timestamp_rejected(self):
        for rows in ([point(1, 1), point(1, 1)],
                     [point(2, 2), point(1, 1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(audit_folds(rows, [Fold(0, 1, 1, 2)]))

    def test_bad_fold_rejected(self):
        rows = [point(1, 1), point(2, 2)]
        with self.assertRaises(ValueError):
            list(audit_folds(rows, [Fold(0, 2, 1, 2)]))

    def test_csv_shape_and_bad_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("timestamp,label_end\n2026-01-01T09:00:00Z\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV line 2"):
                read_observations(path)

    def test_html_is_local_and_has_exact_boundaries(self):
        class Parser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.svg_count = 0
                self.external = []

            def handle_starttag(self, tag, attrs):
                if tag == "svg":
                    self.svg_count += 1
                self.external.extend((tag, value) for key, value in attrs
                                     if key in ("src", "href") and value)

        rows = [point(1, 4), point(2, 2), point(3, 3)]
        audits = list(audit_folds(rows, [Fold(0, 2, 2, 3)]))
        markup = timeline_html(rows, audits)
        parser = Parser()
        parser.feed(markup)
        self.assertEqual(parser.svg_count, 1)
        self.assertEqual(parser.external, [])
        self.assertIn("Candidate train <code>[0,2)</code>", markup)
        self.assertIn("label not available strictly before fit cutoff", markup)

    def test_cli_example_and_exit_codes(self):
        directory = Path(__file__).resolve().parent
        command = [sys.executable, str(directory / "walkforward.py"),
                   "--csv", str(directory / "example_observations.csv"),
                   "--train", "4", "--test", "2", "--gap", "1"]
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "audit.html"
            result = subprocess.run(command + ["--html", str(report)],
                                    capture_output=True, text=True, check=True)
            folds = json.loads(result.stdout)
            self.assertEqual(len(folds), 3)
            self.assertEqual(sum(len(f["purged_train_indices"]) for f in folds), 6)
            self.assertTrue(report.is_file())
            checked = subprocess.run(command + ["--fail-on-leakage"],
                                     capture_output=True, text=True)
            self.assertEqual(checked.returncode, 1)

    def test_row_only_cli_backward_compatible(self):
        path = Path(__file__).resolve().parent / "walkforward.py"
        result = subprocess.run([sys.executable, str(path), "--n", "6",
                                 "--train", "3", "--test", "2", "--gap", "1"],
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), [{"train": [0, 3], "test": [4, 6]}])


if __name__ == "__main__":
    unittest.main()
