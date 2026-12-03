"""Recompute an error budget from sampled request logs.

The tool turns log batches into per-period error estimates with honest
uncertainty, and reconciles them against error budgets.

Windows and periods
-------------------
Each *batch* is one window: a node reports the counts it retained for a slice of
time at one sampling rate.  A node whose sampling rate changes mid-period sends
several batches for the same period; they are independent windows and their
error counts add.  Periods exist only to group windows for budget accounting.

Replay
------
``replay`` walks the *arrival timeline*.  At each event it rebuilds the view of
the data that was available at that moment and reports how much budget would
have been charged then.  This makes late corrections, duplicate deliveries and
re-estimation visible instead of silently averaged away:

* at each ``received_at`` the estimate is recomputed from everything received
  so far (duplicates collapsed, corrections applied);
* a later view supersedes an earlier one, but the per-view charges are kept so
  the history of what was charged is auditable;
* the *final* view is the reconciled budget for the period.

Estimation
----------
Only windows with a known sampling rate are scaled.  A window with an unknown
rate is reported separately with its observed counts and is never folded into
the known-rate total: pretending its rate were 1 would understate the budget,
and inventing a rate would be worse.

For a known rate the sampled-error count is inverted exactly (see
``stats.py``); the point estimate is ``sampled_errors / rate``.  The same
construction degenerates to the observed count when the rate is 1 (nodes that
retain every request).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from .model import Batch, Dataset, DatasetError, period_order
from .stats import (
    StatsError,
    aggregate_count_intervals,
    cp_count_interval,
    cp_count_upper,
    cp_rate_interval,
)


@dataclass(frozen=True)
class WindowEstimate:
    """One batch/window with a known sampling rate."""

    batch_id: str
    node: str
    period: str
    sampling_rate: float
    sampled_requests: int
    sampled_errors: int
    estimated_errors: float
    lower: int
    upper: int
    one_sided_upper: int

    @property
    def error_rate(self) -> float | None:
        if self.sampled_requests == 0:
            return None
        return self.sampled_errors / self.sampled_requests


@dataclass(frozen=True)
class UnknownRateWindow:
    """A window whose sampling rate was missing; deliberately not scaled."""

    batch_id: str
    node: str
    period: str
    sampled_requests: int
    sampled_errors: int

    @property
    def error_rate(self) -> float | None:
        if self.sampled_requests == 0:
            return None
        return self.sampled_errors / self.sampled_requests


@dataclass(frozen=True)
class ReplayStep:
    """The budget charge computed at one point on the arrival timeline."""

    received_at: datetime
    trigger_batches: tuple[str, ...]
    effective_batch_count: int
    known_windows: int
    unknown_windows: int
    estimated_errors: float
    lower: int
    upper: int
    one_sided_upper: int
    budget: float | None
    changed: bool
    note: str = ""
    duplicate_batches: tuple[str, ...] = ()
    superseded_batches: tuple[str, ...] = ()

    @property
    def over_budget(self) -> bool:
        if self.budget is None:
            return False
        return self.one_sided_upper > self.budget


@dataclass(frozen=True)
class PeriodEstimate:
    """Error-budget accounting for one period under the final view."""

    period: str
    estimated_errors: float
    lower: int
    upper: int
    one_sided_upper: int
    budget: float | None
    window_count: int
    error_rate: float | None
    error_rate_lower: float | None
    error_rate_upper: float | None
    known_windows: tuple[WindowEstimate, ...]
    unknown_windows: tuple[UnknownRateWindow, ...]
    duplicate_batches: tuple[str, ...]
    superseded_batches: tuple[str, ...]
    warnings: tuple[str, ...]
    replay_steps: tuple[ReplayStep, ...] = ()

    @property
    def budget_usage(self) -> float | None:
        if self.budget is None or self.budget == 0:
            return None
        return self.one_sided_upper / self.budget

    @property
    def over_budget(self) -> bool:
        if self.budget is None:
            return False
        return self.one_sided_upper > self.budget

    @property
    def has_unknown_windows(self) -> bool:
        return bool(self.unknown_windows)

    @property
    def charge(self) -> int:
        """Budget units charged: the prudent one-sided upper bound."""
        return self.one_sided_upper


def _validate_confidence(confidence: float) -> None:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise StatsError("confidence must be a number")
    if not (0.0 < float(confidence) < 1.0):
        raise StatsError("confidence must be in (0, 1)")


def _estimate_windows(
    batches: Sequence[Batch], confidence: float
) -> tuple[list[WindowEstimate], list[UnknownRateWindow]]:
    known: list[WindowEstimate] = []
    unknown: list[UnknownRateWindow] = []
    for batch in batches:
        if batch.sampling_rate is None:
            unknown.append(
                UnknownRateWindow(
                    batch_id=batch.batch_id,
                    node=batch.node,
                    period=batch.period,
                    sampled_requests=batch.sampled_requests,
                    sampled_errors=batch.sampled_errors,
                )
            )
            continue
        rates = batch.sampling_rate
        if rates >= 1.0:
            lower = upper = one_sided = batch.sampled_errors
            point = float(batch.sampled_errors)
        else:
            lower, upper = cp_count_interval(
                batch.sampled_errors, rates, confidence
            )
            one_sided = cp_count_upper(batch.sampled_errors, rates, confidence)
            point = batch.sampled_errors / rates
        known.append(
            WindowEstimate(
                batch_id=batch.batch_id,
                node=batch.node,
                period=batch.period,
                sampling_rate=rates,
                sampled_requests=batch.sampled_requests,
                sampled_errors=batch.sampled_errors,
                estimated_errors=point,
                lower=lower,
                upper=upper,
                one_sided_upper=one_sided,
            )
        )
    return known, unknown


def _combine(
    known: Sequence[WindowEstimate], confidence: float
) -> tuple[int, int, int]:
    if not known:
        return 0, 0, 0
    lower, upper, one_sided, _ = aggregate_count_intervals(
        [(w.sampled_errors, w.sampling_rate) for w in known], confidence
    )
    return lower, upper, one_sided


def estimate(
    dataset: Dataset,
    budgets: dict[str, float] | None = None,
    confidence: float = 0.95,
) -> dict[str, PeriodEstimate]:
    """Estimate per-period error spend from the final view of ``dataset``."""
    budgets = dict(budgets or {})
    _validate_confidence(confidence)

    final_batches = dataset.effective_batches()
    periods = period_order([b.period for b in final_batches])
    out: dict[str, PeriodEstimate] = {}
    for period in periods:
        period_batches = [b for b in final_batches if b.period == period]
        known, unknown = _estimate_windows(period_batches, confidence)
        lower, upper, one_sided = _combine(known, confidence)

        total_requests = sum(w.sampled_requests for w in known)
        total_errors = sum(w.sampled_errors for w in known)
        if total_requests > 0:
            rate_lower, rate_upper = cp_rate_interval(
                total_errors, total_requests, confidence
            )
            error_rate: float | None = total_errors / total_requests
        else:
            rate_lower = rate_upper = None
            error_rate = None

        warnings = list(dataset.warnings)
        if unknown:
            warnings.append(
                f"{len(unknown)} window(s) in {period} have an unknown sampling rate "
                "and are reported separately; they are excluded from the budget charge"
            )

        budget = budgets.get(period)
        out[period] = PeriodEstimate(
            period=period,
            estimated_errors=sum(w.estimated_errors for w in known),
            lower=lower,
            upper=upper,
            one_sided_upper=one_sided,
            budget=budget,
            window_count=len(known),
            error_rate=error_rate,
            error_rate_lower=rate_lower,
            error_rate_upper=rate_upper,
            known_windows=tuple(known),
            unknown_windows=tuple(unknown),
            duplicate_batches=tuple(d.batch_id for d in dataset.duplicates),
            superseded_batches=dataset.superseded,
            warnings=tuple(warnings),
            replay_steps=_replay(dataset, period, budget, confidence),
        )
    return out


def _replay(
    dataset: Dataset,
    period: str,
    budget: float | None,
    confidence: float,
) -> tuple[ReplayStep, ...]:
    """Rebuild the period estimate after each arrival event touching it.

    Each prefix is rebuilt from the raw delivered set filtered by arrival time
    because a correction may replace a batch that arrived before *or* after it.
    Events that do not concern ``period`` are skipped, but they still shape the
    dataset the next relevant event sees.
    """
    steps: list[ReplayStep] = []
    previous: tuple[Any, ...] | None = None
    arrivals: list[Batch] = list(dataset.delivered) + list(dataset.duplicates)
    for deadline in sorted({b.received_at for b in arrivals}):
        view = dataset.received_by(deadline)
        arrivals_now = [
            b
            for b in view.delivered
            if b.received_at == deadline
        ] + [d for d in view.duplicates if d.received_at == deadline]
        if not any(b.period == period for b in arrivals_now):
            continue
        view_batches = [b for b in view.effective_batches() if b.period == period]
        known, unknown = _estimate_windows(view_batches, confidence)
        lower, upper, one_sided = _combine(known, confidence)
        estimated = sum(w.estimated_errors for w in known)
        triggers = tuple(sorted(b.batch_id for b in arrivals_now))
        duplicates_now = tuple(
            sorted(d.batch_id for d in view.duplicates if d.received_at == deadline)
        )
        corrections = [
            b for b in arrivals_now if b.replaces and b not in view.duplicates
        ]
        superseded_now = tuple(
            sorted(
                {
                    target
                    for b in corrections
                    for target in b.replaces
                    if target in {x.batch_id for x in view.delivered}
                }
            )
        )
        note = ""
        if duplicates_now:
            note = "duplicate collapsed"
        if corrections:
            note = "correction applied" if not note else note + "; correction applied"

        fingerprint = (
            tuple(sorted(b.batch_id for b in view_batches)),
            estimated,
            one_sided,
            len(unknown),
        )
        changed = fingerprint != previous
        previous = fingerprint
        steps.append(
            ReplayStep(
                received_at=deadline,
                trigger_batches=triggers,
                effective_batch_count=len(view_batches),
                known_windows=len(known),
                unknown_windows=len(unknown),
                estimated_errors=estimated,
                lower=lower,
                upper=upper,
                one_sided_upper=one_sided,
                budget=budget,
                changed=changed,
                note=note,
                duplicate_batches=duplicates_now,
                superseded_batches=superseded_now,
            )
        )
    return tuple(steps)
