"""Recompute an error budget from sampled request logs (command line)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .estimate import estimate
from .model import Dataset, DatasetError, load_records
from .report import render_json, render_text
from .stats import StatsError

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="errbudget",
        description=(
            "Recompute per-period error counts from sampled request logs, "
            "with exact uncertainty and replay of late/duplicate log batches."
        ),
    )
    parser.add_argument(
        "records",
        nargs="?",
        type=Path,
        help="JSON file with a list of batch objects (reads stdin when omitted)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        metavar="FILE",
        help="alternative to the positional records file",
    )
    parser.add_argument(
        "--budgets",
        type=Path,
        metavar="FILE",
        help='JSON object mapping period -> error budget, e.g. {"2026-12-01T00:00/15m": 100}',
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="confidence level for intervals (default: 0.95)",
    )
    parser.add_argument(
        "--window",
        metavar="PERIOD",
        help="only report this period (others still replay internally)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="output format (default: text)",
    )
    return parser


def _load_json(path: Path | None) -> Any:
    if path is None:
        return json.load(sys.stdin)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dataset_info(dataset: Dataset) -> dict[str, Any]:
    unknown_rates = sorted(
        b.batch_id for b in dataset.effective_batches() if b.sampling_rate is None
    )
    return {
        "delivered_batches": len(dataset.delivered),
        "effective_batches": len(dataset.effective_batches()),
        "duplicates": [b.batch_id for b in dataset.duplicates],
        "superseded": list(dataset.superseded),
        "unknown_rate_batches": unknown_rates,
        "warnings": list(dataset.warnings),
    }


def _confidence_was_given(argv: list[str] | None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    return any(
        arg == "--confidence" or arg.startswith("--confidence=") for arg in args
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    records_path = args.input if args.input is not None else args.records

    try:
        raw_records = _load_json(records_path)
    except OSError as exc:
        print(f"error: cannot read records: {exc}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as exc:
        print(f"error: records are not valid JSON: {exc}", file=sys.stderr)
        return 2

    envelope_budgets: dict[str, Any] | None = None
    envelope_confidence: Any = None
    if isinstance(raw_records, dict):
        if "records" not in raw_records:
            print(
                "error: a records file must be a list of batches or an object "
                "with a 'records' list",
                file=sys.stderr,
            )
            return 2
        envelope_budgets = raw_records.get("budgets")
        envelope_confidence = raw_records.get("confidence")
        raw_records = raw_records["records"]

    confidence = args.confidence
    if envelope_confidence is not None and not _confidence_was_given(argv):
        if (
            isinstance(envelope_confidence, bool)
            or not isinstance(envelope_confidence, (int, float))
        ):
            print("error: confidence in records file must be a number", file=sys.stderr)
            return 2
        confidence = float(envelope_confidence)

    source_budgets: dict[str, Any] = {}
    if args.budgets is not None:
        try:
            loaded = _load_json(args.budgets)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read budgets: {exc}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print(
                "error: budgets must be a JSON object of period -> number",
                file=sys.stderr,
            )
            return 2
        source_budgets = loaded
    elif envelope_budgets is not None:
        if not isinstance(envelope_budgets, dict):
            print("error: budgets in records file must be a JSON object", file=sys.stderr)
            return 2
        source_budgets = envelope_budgets

    budgets: dict[str, float] = {}
    for period, value in source_budgets.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            print(
                f"error: budget for {period!r} must be a non-negative number",
                file=sys.stderr,
            )
            return 2
        budgets[str(period)] = float(value)

    try:
        batches = load_records(raw_records)
        dataset = Dataset.build(batches)
        estimates = estimate(dataset, budgets=budgets, confidence=confidence)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except StatsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.window is not None:
        if args.window not in estimates:
            known = ", ".join(sorted(estimates)) or "(none)"
            print(
                f"error: period {args.window!r} not present; known periods: {known}",
                file=sys.stderr,
            )
            return 2
        estimates = {args.window: estimates[args.window]}

    info = _dataset_info(dataset)
    if args.format == "json":
        sys.stdout.write(render_json(estimates, info))
    else:
        sys.stdout.write(render_text(estimates, info))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
