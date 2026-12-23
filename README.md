# Walkforward Split

**A one-row gap is not a point-in-time guarantee.** Inspect a time-series split
against the actual time at which each target and feature was available, before
fitting your model. Dependency-free, deterministic Python, with a local
HTML/SVG timeline and machine-readable audit.

## Quick start (Python 3.10+)

Clone this repository, then run:

```sh
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1 --html audit.html
python -m unittest -v
```

Open `audit.html` in a browser. It is completely offline, with no CDN,
scripts, external API, or model training. A generated example is included as
[`example_audit.html`](example_audit.html); regenerate to explore other gaps.
The SVG displays exact half-open row ranges; flagged-row tables show
timestamps and the reason a row was removed.

## Why this is useful

A normal walk-forward splitter prevents index overlap. But suppose the first
test observation is January 7 at 09:00 UTC, and the final training observation
is January 4. A fixed one-row gap still permits a training target whose
horizon ends January 7 at 16:00 UTC. Training with that target would reveal
future information relative to the first test decision.

A label can also finish on one date and be published later. The audit checks
the actual **label availability** timestamp, not only the horizon end.

### Reproducible synthetic example

The 12-row included CSV deliberately contains irregular timestamps, variable
label horizons, publication delays, late features and unknown feature timing.
These are synthetic values, not a real-market dataset.

```sh
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1
```

| Fold | Gap-only training | Test interval | Audited training indices | Removed |
|---|---|---|---|---:|
| 1 | [0, 4) | [5, 7) | 0, 1 | 2 |
| 2 | [0, 6) | [7, 9) | 0, 1, 2, 4 | 2 |
| 3 | [0, 8) | [9, 11) | 0, 1, 2, 4, 5, 7 | 2 |

All candidate folds have disjoint train/test row indices. Yet the timestamp
audit removes 6 of 18 candidate training **row-instances** across these
expanding windows and flags one late test feature in fold 1. The same row can
appear in more than one training fold, so the denominator is not a unique
dataset row count. Unknown feature availability (row 4 in folds 2 and 3)
is reported separately.

## CSV contract

| Column | Required | Meaning |
|---|---|---|
| `timestamp` | yes | Decision/prediction time for this observation |
| `label_end` | yes | End of the label's information horizon |
| `label_available_at` | no | Actual label release/availability; defaults to `label_end` |
| `features_ready_at` | no | Latest time any feature became available for this row; blank means unknown |

Timestamps are ISO 8601 with explicit timezone (e.g.
`2026-01-07T09:00:00Z` or `2026-01-07T10:00:00+01:00`); converted to UTC.
Rows must be strictly chronological, with no equal decision timestamps. For
panel data, use time-grouped splitting at a higher layer; do not break ties
by arbitrary ordering. Additional CSV columns are ignored and not retained in
the report. Blank label release assumes the horizon end; enter the actual
release time when possible.

## Audit rules and output

For each chronological fold, the fit cutoff is the first test decision.
A candidate training label must be available **strictly before** that cutoff.
Equal release/decision times are conservatively excluded. A feature's
availability must be no later than the row's own decision time. The union of
known training violations is removed from the retained indices. A late test
feature is reported, not silently removed. Unknown feature timing remains
unknown, not certified safe.

The JSON output includes the candidate training interval, test interval, fit
cutoff, retained and removed indices, violation classes, unknown features,
and whether purging emptied the training set. Empty audited training sets are
not usable for fitting. Review test-feature flags before evaluating a fold.

```sh
# Return nonzero when any known target/feature timing violation is uncovered.
# Exit 0 = no known violations, 1 = known violations, 2 = invalid input.
python walkforward.py --csv example_observations.csv --train 4 --test 2 --gap 1 --fail-on-leakage
```

This mode does not fail on unknown availability alone, so a return code of 0
is not a formal leakage certificate.

## Python API

```python
from walkforward import audit_folds, read_observations, split

rows = read_observations("example_observations.csv")
folds = split(len(rows), 4, 2, gap=1)
for result in audit_folds(rows, folds):
    if not result.train or result.late_feature_test_rows:
        continue  # review before fitting/evaluating
    train_indices = result.train
    test_indices = tuple(result.fold.test)
    print(train_indices, test_indices)
```

Use retained indices to select rows from your real feature/label arrays.
The module never fits model preprocessing. In production you should also
resolve unknown feature availability before relying on metrics.

### Backward-compatible row-only splitter

The original API and row-only CLI output are unchanged:

```sh
python walkforward.py --n 12 --train 4 --test 2 --gap 1
```

```python
from walkforward import split
for fold in split(100, 30, 10, gap=2, expanding=False):
    print(list(fold.train), list(fold.test))
```

Half-open indices are zero-based. Expanding is default; `--rolling` fixes
training window length. Step defaults to test size and cannot be smaller,
preventing overlapping test windows. Incomplete tails are omitted. Row-only
mode does not audit timestamp metadata.

## Limitations

- The declared timestamps must be accurate. Missing/incorrect availability
  metadata can conceal leakage. Feature timing flags only supplied release times.
- This is a single-series, forward-only splitter, not combinatorial purged
  cross-validation, random/group split or complete pipeline audit.
- Target availability is checked at the first test time, assuming model fit
  happens at that cutoff. A production system with earlier fit or slower
  computation needs stricter external cutoffs.
- Fit scalers, imputation, feature selection and tuning within appropriate
  training folds. Nested validation may still be needed.
- This audit does not inspect restated data, future-dependent transformations,
  data snooping, model execution latency, costs, or investment performance.
- The audit and report keep per-fold index lists. Large expanding datasets
  can generate large reports; use an appropriate window and scope. The report
  itself contains row-level timestamps, so treat private input metadata as
  private when sharing.

MIT licensed. Contributions, test cases and issue reports are welcome.
