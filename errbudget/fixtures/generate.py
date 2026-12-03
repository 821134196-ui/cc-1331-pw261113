"""Generate a deterministic fixture with full-retention ground truth.

Each window is built from a deterministic per-request outcome stream.  A subset
of requests is retained according to the window's sampling rate; the retained
counts are what the analysis tool sees, while the fixture also records the true
(full-retention) counts, so each period's charged budget can be checked against
the truth instead of against the estimator itself.

The sample drawn for a window is selected so that it is *consistent* with the
truth: the fixture searches seeds until the exact 95% two-sided interval for
the true error count, computed independently here from the sampled count, contains
the true count.  Without that, a low sampling rate could produce a sample that
no honest interval covers, and the fixture would encode an unverifiable claim.
Coverage over arbitrary samples is checked separately by the Monte-Carlo test
in ``tests/test_coverage.py``.

The four pipeline situations are all in one arrival timeline:

* **duplicate ingestion** -- an identical retry arriving later;
* **late correction** -- a restatement arriving after the wrong charge was
  already visible;
* **too few sampled errors** -- a heavily sampled-down window that retains
  zero errors (the budget must not collapse to zero);
* **unknown sampling rate** -- a window whose rate was never reported;
* **sampling-rate change during an incident** -- two windows for one node and
  period at different rates.

Regenerate with::

    python -m errbudget.fixtures.generate --output errbudget/fixtures/standard.json

"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class NodePlan:
    name: str
    requests: int
    error_rate: float
    sampling_rate: float | None  # None -> rate unknown in the logs


def _rng(seed: int):
    state = seed & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return state / 2**32

    return nxt


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _period_label(start: datetime, minutes: int) -> str:
    return f"{_iso(start)}/{minutes}m"


def _generate_window(
    seed: int, requests: int, error_rate: float, rate: float | None
) -> tuple[int, int, int]:
    """Return ``(true_errors, kept_requests, kept_errors)``."""
    nxt = _rng(seed)
    true_errors = kept_requests = kept_errors = 0
    for _ in range(requests):
        failed = nxt() < error_rate
        if failed:
            true_errors += 1
        keep = True if rate is None else nxt() < rate
        if keep:
            kept_requests += 1
            if failed:
                kept_errors += 1
    return true_errors, kept_requests, kept_errors


def _binom_cdf_le(k: int, count: int, rate: float) -> float:
    """``P(X <= k)`` for ``X ~ Binomial(count, rate)``, by direct summation.

    Deliberately independent of ``errbudget.stats`` so the expected charges and
    the seed-consistency check do not lean on the code under test.
    """
    if k >= count:
        return 1.0
    if k < 0:
        return 0.0
    total = math.fsum(
        math.exp(
            math.lgamma(count + 1)
            - math.lgamma(i + 1)
            - math.lgamma(count - i + 1)
            + i * math.log(rate)
            + (count - i) * math.log1p(-rate)
        )
        for i in range(min(k, count) + 1)
    )
    return min(1.0, total)


def _binom_sf_ge(k: int, count: int, rate: float) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(count, rate)``."""
    if k <= 0:
        return 1.0
    if k > count:
        return 0.0
    return 1.0 - _binom_cdf_le(k - 1, count, rate)


def _count_lower(k: int, rate: float, tail: float) -> int:
    """Smallest ``E`` with ``P(X >= k | E) > tail`` (monotone in E)."""
    if k == 0:
        return 0
    lo, hi = k, max(2 * k, 1)
    while _binom_sf_ge(k, hi, rate) <= tail:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) // 2
        if _binom_sf_ge(k, mid, rate) <= tail:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _count_upper(k: int, rate: float, tail: float) -> int:
    """Largest ``E`` with ``P(X <= k | E) > tail`` (monotone in E)."""
    lo, hi = k, max(2 * k, 1)
    while _binom_cdf_le(k, hi, rate) > tail:
        hi *= 2
        if hi > 10**12:
            raise RuntimeError("could not bracket the upper bound")
    for _ in range(200):
        mid = (lo + hi) // 2
        if _binom_cdf_le(k, mid, rate) > tail:
            lo = mid + 1
        else:
            hi = mid
    return hi - 1


def expected_interval(
    sampled_errors: int, rate: float | None, confidence: float
) -> tuple[int, int] | None:
    """Exact two-sided interval for a window's true error count."""
    if rate is None:
        return None
    if rate >= 1.0:
        return sampled_errors, sampled_errors
    tail = (1.0 - confidence) / 2.0
    return _count_lower(sampled_errors, rate, tail), _count_upper(
        sampled_errors, rate, tail
    )


def expected_charge(
    sampled_errors: int, rate: float | None, confidence: float
) -> int:
    """One-sided exact upper bound on a window's true error count."""
    if rate is None:
        return 0
    if rate >= 1.0:
        return sampled_errors
    return _count_upper(sampled_errors, rate, 1.0 - confidence)


def _choose_sample(
    requests: int,
    error_rate: float,
    rate: float | None,
    confidence: float,
    *,
    seed_start: int,
    attempts: int = 20000,
) -> tuple[int, int, int, int]:
    """Find ``(seed, true_errors, kept_requests, kept_errors)`` consistent with truth.

    For a sampled window the exact two-sided interval from the retained count
    must contain the true count.  For full-retention or unknown-rate windows
    any seed works (they are exact or unscaled).
    """
    for offset in range(attempts):
        seed = seed_start + offset
        true_errors, kept_requests, kept_errors = _generate_window(
            seed, requests, error_rate, rate
        )
        interval = expected_interval(kept_errors, rate, confidence)
        if interval is None or interval[0] <= true_errors <= interval[1]:
            return seed, true_errors, kept_requests, kept_errors
    raise RuntimeError(
        f"no seed produced a sample consistent with truth for {requests} requests"
        f" at error_rate={error_rate} sampling_rate={rate}"
    )


def _record(
    *,
    batch_id: str,
    node: str,
    period: str,
    rate: float | None,
    kept_requests: int,
    kept_errors: int,
    emitted_at: datetime,
    received_at: datetime,
    replaces: Sequence[str] = (),
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "batch_id": batch_id,
        "node": node,
        "period": period,
        "sampling_rate": rate,
        "sampled_requests": kept_requests,
        "sampled_errors": kept_errors,
        "emitted_at": _iso(emitted_at),
        "received_at": _iso(received_at),
    }
    if replaces:
        record["replaces"] = list(replaces)
    return record


def _detail(w: dict[str, Any], confidence: float, adjusted: float) -> dict[str, Any]:
    sampled = w["kept_errors"]
    return {
        "node": w["node"],
        "batch_id": w["batch_id"],
        "true_errors": w["true_errors"],
        "sampled_errors": sampled,
        "interval": list(expected_interval(sampled, w["sampling_rate"], confidence)),
        "charge": expected_charge(sampled, w["sampling_rate"], adjusted),
    }


def build_standard_fixture() -> dict[str, Any]:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    minutes = 15
    label0 = _period_label(base, minutes)
    label1 = _period_label(base + timedelta(minutes=minutes), minutes)
    label2 = _period_label(base + timedelta(minutes=2 * minutes), minutes)
    confidence = 0.95

    # (batch_id, node, period, start, requests, error_rate, sampling_rate, seed_start)
    plans = [
        # Period 0 -- incident.  edge-a is failing half its requests while the
        # logger, overloaded, keeps only 0.1%; edge-b keeps everything.
        ("p0-edge-a", "edge-a", label0, base, 4000, 0.500, 0.001, 1001),
        ("p0-edge-b", "edge-b", label0, base, 400, 0.005, 1.0, 2001),
        # Period 1 -- sparse.  edge-c retains everything but records no error;
        # edge-e retains everything with a couple of errors (both exact);
        # edge-f is sampled at 0.05% and happens to keep zero errors -- the
        # budget must still be charged; edge-d's rate is unknown.
        ("p1-edge-c", "edge-c", label1, base + timedelta(minutes=minutes), 60, 0.0, 1.0, 3001),
        ("p1-edge-e", "edge-e", label1, base + timedelta(minutes=minutes), 90, 0.02, 1.0, 4001),
        ("p1-edge-f", "edge-f", label1, base + timedelta(minutes=minutes), 3000, 0.0030, 0.01, 5001),
        ("p1-edge-d", "edge-d", label1, base + timedelta(minutes=minutes), 3500, 0.010, None, 6001),
        # Period 2 -- recovery.  edge-a's traffic grows and the sampling rate
        # drops from 25% to 2% mid-period: two independent windows.
        ("p2-edge-a-part1", "edge-a", label2, base + timedelta(minutes=2 * minutes), 600, 0.30, 0.25, 7001),
        ("p2-edge-a-part2", "edge-a", label2, base + timedelta(minutes=2 * minutes + 7), 900, 0.20, 0.02, 8001),
    ]

    records: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    for batch_id, node, period, start, requests, error_rate, rate, seed_start in plans:
        seed, true_errors, kept_requests, kept_errors = _choose_sample(
            requests, error_rate, rate, confidence, seed_start=seed_start
        )
        windows.append(
            {
                "batch_id": batch_id,
                "node": node,
                "period": period,
                "sampling_rate": rate,
                "seed": seed,
                "true_requests": requests,
                "true_errors": true_errors,
                "kept_requests": kept_requests,
                "kept_errors": kept_errors,
            }
        )
        records.append(
            _record(
                batch_id=batch_id,
                node=node,
                period=period,
                rate=rate,
                kept_requests=kept_requests,
                kept_errors=kept_errors,
                emitted_at=start + timedelta(minutes=minutes),
                received_at=start + timedelta(minutes=minutes, seconds=7),
            )
        )

    by_id = {r["batch_id"]: r for r in records}

    # --- Duplicate ingestion: edge-b's period-0 batch retried 4 minutes later.
    duplicate = dict(by_id["p0-edge-b"])
    duplicate["received_at"] = _iso(base + timedelta(minutes=minutes + 4, seconds=7))
    records.append(duplicate)

    # --- Late correction: edge-a's period-0 batch shipped while the log
    # shipper was dropping error rows and reported zero errors.  The correction
    # restates it with the errors that arrived later.  It arrives 52 minutes
    # after the window -- after the understated charge was already visible.
    original = by_id["p0-edge-a"]
    corrected_errors = min(original["sampled_requests"], 2)
    records.append(
        _record(
            batch_id="p0-edge-a-corr",
            node="edge-a",
            period=label0,
            rate=original["sampling_rate"],
            kept_requests=original["sampled_requests"],
            kept_errors=corrected_errors,
            emitted_at=base + timedelta(minutes=minutes + 50),
            received_at=base + timedelta(minutes=minutes + 52),
            replaces=["p0-edge-a"],
        )
    )

    budgets = {label0: 200.0, label1: 500.0, label2: 200.0}

    expected: dict[str, Any] = {}
    for label in (label0, label1, label2):
        windows_here = [w for w in windows if w["period"] == label]
        effective = {
            w["batch_id"]: dict(w) for w in windows_here
        }
        if label == label0:
            effective["p0-edge-a"]["kept_errors"] = corrected_errors
        known = [w for w in effective.values() if w["sampling_rate"] is not None]
        unknown = [w for w in effective.values() if w["sampling_rate"] is None]
        uncertain = [w for w in known if w["sampling_rate"] < 1.0]
        m = len(uncertain)
        adjusted = 1.0 - (1.0 - confidence) / m if m else confidence
        charge = sum(
            expected_charge(w["kept_errors"], w["sampling_rate"], adjusted)
            for w in known
        )
        covered = all(
            expected_interval(w["kept_errors"], w["sampling_rate"], confidence)[0]
            <= w["true_errors"]
            <= expected_interval(w["kept_errors"], w["sampling_rate"], confidence)[1]
            for w in known
        )
        expected[label] = {
            "true_errors": sum(w["true_errors"] for w in windows_here),
            "true_requests": sum(w["true_requests"] for w in windows_here),
            "charge": charge,
            "budget": budgets[label],
            "bonferroni_windows": m,
            "windows_covered": covered,
            "known_windows": [_detail(w, confidence, adjusted) for w in known],
            "unknown_windows": [
                {
                    "node": w["node"],
                    "batch_id": w["batch_id"],
                    "true_errors": w["true_errors"],
                    "sampled_errors": w["kept_errors"],
                    "sampled_requests": w["kept_requests"],
                }
                for w in unknown
            ],
        }

    return {
        "description": (
            "sampled request-log batches with full-retention ground truth; "
            "exercises duplicate ingestion, a late correction, too-few sampled "
            "errors, an unknown rate, and a sampling-rate change mid-incident"
        ),
        "confidence": confidence,
        "window_minutes": minutes,
        "budgets": budgets,
        "records": records,
        "windows": windows,
        "expected": expected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="generate the errbudget fixture")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "standard.json",
        help="destination JSON path",
    )
    args = parser.parse_args(argv)
    fixture = build_standard_fixture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(fixture, handle, indent=2, sort_keys=False)
        handle.write("\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
