# Walkforward Split

A conventional time-series split gives you distinct train and test row numbers. That doesn't prove the training labels were available when the test period began. This splitter checks decision times, label release times and feature availability as well as row ranges, producing an offline timeline and JSON findings.

![Three fold timelines from the bundled synthetic report, showing six purged training row-instances.](example-preview.svg)

[View the example report source](example_audit.html) — download and open locally to interact with or view the complete report.

## Try a split with real timing metadata

Python 3.10+; no dependencies.

```sh
git clone https://github.com/1samyak/walkforward-split.git
cd walkforward-split
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1 --html audit.html
python -m unittest -v
```

Open `audit.html` in your browser. The [example report](example_audit.html) contains a local SVG timeline with half-open intervals and tables that identify why candidate rows were removed. It makes no external requests.

Suppose the first test decision is January 7 at 09:00 UTC. Even if the final training row is January 4, the target might only finish at January 7 at 16:00. A one-row gap doesn't help; fitting on that target would see information from the future. Labels may also be published after their horizon ends, so the actual release time matters.

### What the bundled 12-row example shows

```sh
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1
```

| Fold | Candidate training | Test | Retained training indices | Removed |
|---|---|---|---|---:|
| 1 | [0, 4) | [5, 7) | 0, 1 | 2 |
| 2 | [0, 6) | [7, 9) | 0, 1, 2, 4 | 2 |
| 3 | [0, 8) | [9, 11) | 0, 1, 2, 4, 5, 7 | 2 |

All folds already have disjoint train/test row ranges. Yet the audit removes 6 of 18 candidate training row-instances and flags one late test feature in fold 1. A row can appear in multiple expanding folds, so this denominator isn't a unique observation count. Unknown feature timing remains separately reported (row 4 in folds 2 and 3).

The fixture uses synthetic irregular timestamps and release delays, not market data.

## How to describe your observations

| CSV column | Required | Meaning |
|---|---|---|
| `timestamp` | yes | Decision/prediction time |
| `label_end` | yes | End of the label's information horizon |
| `label_available_at` | no | Actual release time, defaults to `label_end` |
| `features_ready_at` | no | Latest availability of any feature; blank means unknown |

Use ISO 8601 offset-aware timestamps, such as `2026-01-07T09:00:00Z` or `2026-01-07T10:00:00+01:00`. The rows must be strictly chronological, with equal decision times excluded. For panel data, split by time groups at a higher layer. Extra CSV columns are ignored and omitted from reports.

A training label must be available strictly before the first test decision (equal times are excluded conservatively). Features must be ready by their own observation's decision time. The tool removes the union of known training violations. Late test features are flagged rather than silently dropped. Unknown timing is never automatically certified safe.

JSON includes candidate/test ranges, cutoff, retained/purged indices, each violation type, unknown features and whether purging exhausted the training set.

```sh
# Fail with code 1 on known timing violations, or 2 on invalid input
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1 --fail-on-leakage
```

Unknown availability alone does not trigger code 1. A zero exit status isn't a formal leakage certificate.

## Python usage

```python
from walkforward import audit_folds, read_observations, split

rows = read_observations("example_observations.csv")
folds = split(len(rows), 4, 2, gap=1)
for result in audit_folds(rows, folds):
    if not result.train or result.late_feature_test_rows:
        continue  # review before evaluating this fold
    print(result.train, tuple(result.fold.test))
```

You can still use the original row-only interface:

```sh
python walkforward.py --n 12 --train 4 --test 2 --gap 1
```

```python
from walkforward import split
for fold in split(100, 30, 10, gap=2, expanding=False):
    print(list(fold.train), list(fold.test))
```

The splitter uses zero-based half-open intervals. Expanding is default; `--rolling` fixes the training window size. Step defaults to test size and cannot be smaller; incomplete tails are omitted. Row-only mode doesn't check timing metadata.

## What still needs your attention

- Supply genuine release times; if the data has missing or incorrect availability metadata, leakage can slip through.
- This is single-series forward-only splitting. It is not combinatorial purged cross-validation, a random/group splitter, or a complete pipeline audit.
- The model fit cutoff is assumed to be the first test decision. If fitting must happen earlier, enforce an earlier external cutoff.
- Fit scaling, imputers, selection and tuning inside suitable training folds; nested validation may be necessary.
- The audit cannot detect revised datasets, future-dependent transformations, inappropriate feature construction, execution latency, costs or future returns.
- Expanding windows store per-fold row indices and can grow large. Reports also contain row-level timestamps, so avoid sharing private metadata.

MIT license. Reproducible edge cases are welcome.
