"""Deterministic chronological folds and point-in-time label availability audits."""
import argparse
import csv
import html
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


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
    """Yield half-open index ranges for ordered observations, with no shuffle.

    Test windows cannot overlap. An incomplete final window is omitted.
    A row gap does not establish that training labels are available in time;
    audit with real timestamps before fitting a model.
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


def _instant(value, field):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{field}: invalid ISO 8601 timestamp") from exc
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field}: expected a timezone-aware timestamp")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Observation:
    """Decision time, end of target horizon and optional actual release times.

    label_available_at defaults to label_end when no publication delay is known.
    Missing features_ready_at means feature availability was not checked.
    All timestamps are normalized to UTC.
    """

    timestamp: datetime
    label_end: datetime
    label_available_at: datetime | None = None
    features_ready_at: datetime | None = None

    def __post_init__(self):
        timestamp = _instant(self.timestamp, "timestamp")
        end = _instant(self.label_end, "label_end")
        ready = _instant(self.label_available_at, "label_available_at") if (
            self.label_available_at is not None
        ) else end
        features = _instant(self.features_ready_at, "features_ready_at") if (
            self.features_ready_at is not None
        ) else None
        if not timestamp <= end <= ready:
            raise ValueError("require timestamp <= label_end <= label_available_at")
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "label_end", end)
        object.__setattr__(self, "label_available_at", ready)
        object.__setattr__(self, "features_ready_at", features)


def read_observations(path):
    """Read observations from UTF-8 CSV, preserving row order.

    Required headers: timestamp,label_end. Optional: label_available_at,
    features_ready_at. Blank optional fields are treated as missing.
    Additional data columns are ignored and never copied to the report.
    """
    observations = []
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"timestamp", "label_end"}
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not required <= set(names):
            raise ValueError("CSV requires distinct timestamp and label_end headers")
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("wrong number of fields")
                observations.append(Observation(
                    row["timestamp"], row["label_end"],
                    row.get("label_available_at") or None,
                    row.get("features_ready_at") or None,
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    return observations


@dataclass(frozen=True)
class FoldAudit:
    fold: Fold
    cutoff: datetime
    train: tuple[int, ...]
    late_label_rows: tuple[int, ...]
    late_feature_train_rows: tuple[int, ...]
    late_feature_test_rows: tuple[int, ...]
    unknown_feature_rows: tuple[int, ...]
    purged_rows: tuple[int, ...]

    @property
    def has_warnings(self):
        return bool(self.purged_rows or self.late_feature_test_rows)

    def as_dict(self):
        f = self.fold
        return {
            "train_candidate": [f.train_start, f.train_stop],
            "test": [f.test_start, f.test_stop],
            "test_cutoff_utc": self.cutoff.isoformat(),
            "retained_train_indices": self.train,
            "purged_train_indices": self.purged_rows,
            "late_label_rows": self.late_label_rows,
            "late_feature_train_rows": self.late_feature_train_rows,
            "late_feature_test_rows": self.late_feature_test_rows,
            "unknown_feature_rows": self.unknown_feature_rows,
            "candidate_train_count": len(f.train),
            "retained_train_count": len(self.train),
            "empty_after_purge": not self.train,
        }


def audit_folds(observations, folds):
    """Audit chronological candidates against a conservative fit-time cutoff.

    A training target must become available strictly *before* the first test
    decision. A feature must be available no later than its own decision time.
    The retained train tuple excludes both known violations; unknown feature
    availability is reported, not treated as proof of safety.
    """
    rows = tuple(observations)
    if not rows or not all(isinstance(row, Observation) for row in rows):
        raise ValueError("observations must be a nonempty sequence of Observation")
    if any(a.timestamp >= b.timestamp for a, b in zip(rows, rows[1:])):
        raise ValueError("timestamps must be strictly increasing; aggregate ties first")
    for fold in folds:
        if not isinstance(fold, Fold) or not (
            0 <= fold.train_start < fold.train_stop <= fold.test_start
            < fold.test_stop <= len(rows)
        ):
            raise ValueError("invalid chronological fold boundaries")
        cutoff = rows[fold.test_start].timestamp

        def late_feature(i):
            ready = rows[i].features_ready_at
            return ready is not None and ready > rows[i].timestamp

        late_labels = tuple(i for i in fold.train
                            if rows[i].label_available_at >= cutoff)
        bad_train = tuple(i for i in fold.train if late_feature(i))
        bad_test = tuple(i for i in fold.test if late_feature(i))
        unknown = tuple(i for i in (*fold.train, *fold.test)
                        if rows[i].features_ready_at is None)
        rejected = set(late_labels) | set(bad_train)
        yield FoldAudit(
            fold, cutoff, tuple(i for i in fold.train if i not in rejected),
            late_labels, bad_train, bad_test, unknown, tuple(sorted(rejected)),
        )


def timeline_html(observations, audits):
    """Generate a local, static HTML/SVG audit report with exact row ranges."""
    rows = tuple(observations)
    reports = tuple(audits)
    if not rows or not reports:
        raise ValueError("report requires observations and audited folds")
    n = len(rows)
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Walkforward Split audit</title><style>',
        ':root{color-scheme:light;--ink:#172b3a;--paper:#fcfdfd}',
        'body{max-width:1100px;margin:auto;padding:32px 20px;font:16px/1.55 system-ui;background:var(--paper);color:var(--ink)}',
        'h1{line-height:1.15;letter-spacing:-.03em}h2{margin-top:36px}',
        '.note{padding:16px;background:#fff4df;border-left:5px solid #b45309}',
        '.summary{display:flex;gap:20px;flex-wrap:wrap;margin:20px 0}',
        '.metric{border:1px solid #cbd5e1;border-radius:8px;padding:12px;flex:1;min-width:150px}',
        '.metric b{font-size:28px;display:block}',
        '.panel{border:1px solid #cbd5e1;border-radius:10px;padding:18px;margin:16px 0}',
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px;border-bottom:1px solid #cbd5e1;text-align:left;vertical-align:top}',
        '.scroll{overflow-x:auto}svg{width:100%;min-width:400px;height:65px;display:block}',
        'code{overflow-wrap:anywhere}.legend span{display:inline-block;margin:8px 14px 8px 0}',
        '.key{display:inline-block;width:12px;height:12px;margin-right:5px}',
        'footer{margin:32px 0;font-size:13px;color:#475569}</style>',
        '<main><h1>Walkforward Split · availability audit</h1>',
        '<p>Candidate row-based folds compared with timestamp-aware train purging.</p>',
        '<div class="summary">',
    ]
    purged = sum(len(r.purged_rows) for r in reports)
    candidate = sum(len(r.fold.train) for r in reports)
    bad_tests = sum(len(r.late_feature_test_rows) for r in reports)
    unknown = sum(len(r.unknown_feature_rows) for r in reports)
    for count, label in (
        (len(reports), "folds"), (candidate, "candidate training row-instances"),
        (purged, "purged training row-instances"), (bad_tests, "late test features"),
        (unknown, "unknown feature timing row-instances")
    ):
        parts.append(f'<div class="metric"><b>{count}</b>{label}</div>')
    parts.append('</div><p class="note"><b>Read this first:</b> row gaps are not a guarantee of '
                 'point-in-time availability. Purging checks supplied metadata only. Unknown '
                 'feature timing, upstream transformations and data revisions still require review. '
                 'Repeated training rows in expanding folds are counted once per fold, not once per dataset.</p>')
    colors = {"retained": "#087f5b", "purged": "#b45309", "gap": "#a5b4c4",
              "test": "#2563eb", "unused": "#edf2f7"}
    parts.append('<div class="legend" aria-label="Timeline legend">')
    for label, color in colors.items():
        parts.append(f'<span><i class="key" style="background:{color}"></i>{label}</span>')
    parts.append('</div><p>Timeline scale: row index 0 through ' + str(n) +
                 ' (exclusive), not elapsed time. Tables provide UTC timestamps.</p>')

    def iso(value):
        return html.escape(value.isoformat()) if value is not None else "unknown"

    def indices(values):
        return ", ".join(str(value) for value in values) or "none"

    for number, report in enumerate(reports, 1):
        f = report.fold
        parts.append(f'<section class="panel"><h2>Fold {number}</h2>')
        parts.append(f'<p>Candidate train <code>[{f.train_start},{f.train_stop})</code> · '
                     f'gap <code>[{f.train_stop},{f.test_start})</code> · '
                     f'test <code>[{f.test_start},{f.test_stop})</code><br>'
                     f'Test cutoff: <b>{iso(report.cutoff)}</b> · '
                     f'<b>{len(report.purged_rows)} purged</b></p>')
        parts.append('<div class="scroll"><svg role="img" aria-label="Fold '
                     f'{number} row timeline" viewBox="0 0 1000 65" preserveAspectRatio="none">')
        parts.append(f'<rect width="1000" height="35" fill="{colors["unused"]}"/>')
        width = 1000 / n
        # Consecutive blocks are combined to avoid one SVG element per row.
        rejected = set(report.purged_rows)
        states = [(i, "purged" if i in rejected else "retained")
                  for i in f.train]
        states.extend((i, "gap") for i in range(f.train_stop, f.test_start))
        states.extend((i, "test") for i in f.test)
        if states:
            start, prev, state = states[0][0], states[0][0], states[0][1]
            for i, kind in states[1:] + [(states[-1][0] + 1, "")]:
                if kind != state or i != prev + 1:
                    parts.append(f'<rect x="{start * width:.8f}" y="0" '
                                 f'width="{(prev - start + 1) * width:.8f}" height="35" '
                                 f'fill="{colors[state]}"><title>{state} [{start},{prev + 1})</title></rect>')
                    start, state = i, kind
                prev = i
        parts.append('<text x="0" y="57" font-size="15">0</text>'
                     f'<text x="1000" y="57" text-anchor="end" font-size="15">{n}</text></svg></div>')
        parts.append(f'<p>Retained training indices: <code>{indices(report.train)}</code><br>'
                     f'Late training labels: {indices(report.late_label_rows)}<br>'
                     f'Late training features: {indices(report.late_feature_train_rows)}<br>'
                     f'Late test features: {indices(report.late_feature_test_rows)}<br>'
                     f'Unknown feature timing: {indices(report.unknown_feature_rows)}</p>')
        if not report.train:
            parts.append('<p class="note">No retained training rows. Do not fit this fold.</p>')
        affected = sorted(set(report.purged_rows) | set(report.late_feature_test_rows))
        if affected:
            parts.append('<div class="scroll"><table><caption>Flagged rows only</caption>'
                         '<thead><tr><th>Row</th><th>Decision UTC</th><th>Label end UTC</th>'
                         '<th>Label available UTC</th><th>Features ready UTC</th>'
                         '<th>Reason</th></tr></thead><tbody>')
            for i in affected:
                row = rows[i]
                reason = []
                if i in report.late_label_rows:
                    reason.append("label not available strictly before fit cutoff")
                if i in report.late_feature_train_rows or i in report.late_feature_test_rows:
                    reason.append("features available after decision")
                parts.append(f'<tr><td>{i}</td><td>{iso(row.timestamp)}</td>'
                             f'<td>{iso(row.label_end)}</td><td>{iso(row.label_available_at)}</td>'
                             f'<td>{iso(row.features_ready_at)}</td><td>{html.escape("; ".join(reason))}</td></tr>')
            parts.append('</tbody></table></div>')
        parts.append('</section>')
    parts.append('<footer>Local report · no remote scripts, model training, or data transfer.</footer></main></html>')
    return "".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--n", type=int, help="legacy row-only split")
    source.add_argument("--csv", type=Path, help="timestamped observations for leakage audit")
    p.add_argument("--train", type=int, required=True)
    p.add_argument("--test", type=int, required=True)
    p.add_argument("--gap", type=int, default=0)
    p.add_argument("--step", type=int)
    p.add_argument("--rolling", action="store_true")
    p.add_argument("--html", type=Path, help="write static HTML audit (requires --csv)")
    p.add_argument("--fail-on-leakage", action="store_true",
                   help="exit 1 for known violations, even after purging (requires --csv)")
    args = p.parse_args()
    if args.csv is None and (args.html or args.fail_on_leakage):
        p.error("--html and --fail-on-leakage require --csv")
    try:
        observations = read_observations(args.csv) if args.csv else None
        n = len(observations) if observations is not None else args.n
        folds = list(split(n, args.train, args.test, gap=args.gap,
                           step=args.step, expanding=not args.rolling))
        if observations is None:
            print(json.dumps([{"train": [f.train_start, f.train_stop],
                               "test": [f.test_start, f.test_stop]} for f in folds], indent=2))
            return 0
        audits = list(audit_folds(observations, folds))
        if args.html:
            args.html.write_text(timeline_html(observations, audits), encoding="utf-8")
        print(json.dumps([report.as_dict() for report in audits], indent=2))
        return 1 if args.fail_on_leakage and any(report.has_warnings for report in audits) else 0
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
