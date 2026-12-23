# Walkforward Split

Dependency-free chronological cross-validation for time-series machine learning, forecasting experiments and educational backtests.

Random train/test splitting can accidentally put future observations in the training data. Walkforward Split generates deterministic expanding or rolling windows, optionally excluding a gap before each test interval.

## Quick start

Requires Python 3.10+.

```sh
python walkforward.py --n 12 --train 4 --test 2 --gap 1
python -m unittest -v
```

The example produces training and test index ranges `[0,4) → [5,7)`, `[0,6) → [7,9)`, and `[0,8) → [9,11)`. Pass `--rolling` to keep a fixed training window.

## Python API

```python
from walkforward import split

for fold in split(100, 30, 10, gap=2, expanding=False):
    print(list(fold.train), list(fold.test))
```

The input indices must correspond to chronologically sorted observations. Indices are zero-based, with exclusive stops. The test size is fixed; incomplete tail folds are omitted. Step defaults to test size and must not be smaller, so test folds never overlap.

## Important limitations

A chronological gap alone does not eliminate leakage. Fit preprocessing and feature selection inside each training fold, use data available at the time of the prediction, and select an appropriate gap for the label horizon. This tool does not model market execution, costs, or investment returns.

MIT licensed. Contributions and issue reports welcome.
