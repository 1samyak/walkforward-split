"""Generate deterministic chronological train/test folds with a configurable gap."""
import argparse
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_stop: int
    test_start: int
    test_stop: int

    @property
    def train(self):
        return range(self.train_start, self.train_stop)

    @property
    def test(self):
        return range(self.test_start, self.test_stop)


def split(n, train_size, test_size, *, gap=0, step=None, expanding=True):
    """Yield half-open index ranges for sorted observations, with no shuffle.

    By default test windows do not overlap. A final incomplete test window is
    omitted. The caller is responsible for chronological ordering and fitting
    all preprocessing exclusively on each fold's training data.
    """
    step = test_size if step is None else step
    for name, value in {"n": n, "train_size": train_size, "test_size": test_size,
                        "gap": gap, "step": step}.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if n < 0 or train_size <= 0 or test_size <= 0 or gap < 0 or step <= 0:
        raise ValueError("sizes / step must be positive; n and gap nonnegative")
    if step < test_size:
        raise ValueError("step must be >= test_size to avoid overlapping test windows")
    if train_size + gap + test_size > n:
        raise ValueError("not enough observations for one complete fold")
    train_stop = train_size
    while train_stop + gap + test_size <= n:
        test_start = train_stop + gap
        yield Fold(0 if expanding else train_stop - train_size,
                   train_stop, test_start, test_start + test_size)
        train_stop += step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--train", type=int, required=True)
    p.add_argument("--test", type=int, required=True)
    p.add_argument("--gap", type=int, default=0)
    p.add_argument("--step", type=int)
    p.add_argument("--rolling", action="store_true")
    args = p.parse_args()
    try:
        folds = list(split(args.n, args.train, args.test, gap=args.gap,
                           step=args.step, expanding=not args.rolling))
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps([{"train": [f.train_start, f.train_stop],
                       "test": [f.test_start, f.test_stop]} for f in folds], indent=2))


if __name__ == "__main__":
    main()
