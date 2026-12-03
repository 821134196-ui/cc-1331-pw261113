"""Report formatting for errbudget."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from .estimate import PeriodEstimate, ReplayStep


def _fmt_count(value: float) -> str:
    if value != int(value):
        return f"{value:.2f}"
    return str(int(value))


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.4f}%"


def _fmt_interval(lo: int, hi: int) -> str:
    return f"[{lo}, {hi}]"


def period_to_dict(est: PeriodEstimate) -> dict[str, Any]:
    return {
        "period": est.period,
        "estimated_errors": est.estimated_errors,
        "interval": [est.lower, est.upper],
        "one_sided_upper": est.one_sided_upper,
        "charge": est.charge,
        "budget": est.budget,
        "budget_usage": est.budget_usage,
        "over_budget": est.over_budget,
        "window_count": est.window_count,
        "error_rate": est.error_rate,
        "error_rate_interval": [est.error_rate_lower, est.error_rate_upper],
        "known_windows": [
            {
                "node": w.node,
                "period": w.period,
                "sampling_rate": w.sampling_rate,
                "sampled_requests": w.sampled_requests,
                "sampled_errors": w.sampled_errors,
                "estimated_errors": w.estimated_errors,
                "interval": [w.lower, w.upper],
                "one_sided_upper": w.one_sided_upper,
            }
            for w in est.known_windows
        ],
        "unknown_windows": [
            {
                "node": w.node,
                "period": w.period,
                "batch_id": w.batch_id,
                "sampled_requests": w.sampled_requests,
                "sampled_errors": w.sampled_errors,
                "error_rate": w.error_rate,
                "note": "sampling rate unknown; reported separately, not charged",
            }
            for w in est.unknown_windows
        ],
        "duplicate_batches": list(est.duplicate_batches),
        "superseded_batches": list(est.superseded_batches),
        "warnings": list(est.warnings),
        "replay": [step_to_dict(s) for s in est.replay_steps],
    }


def step_to_dict(step: ReplayStep) -> dict[str, Any]:
    return {
        "received_at": step.received_at.isoformat().replace("+00:00", "Z"),
        "trigger_batches": list(step.trigger_batches),
        "effective_batch_count": step.effective_batch_count,
        "known_windows": step.known_windows,
        "unknown_windows": step.unknown_windows,
        "estimated_errors": step.estimated_errors,
        "interval": [step.lower, step.upper],
        "one_sided_upper": step.one_sided_upper,
        "budget": step.budget,
        "over_budget": step.over_budget,
        "changed": step.changed,
        "note": step.note,
        "duplicate_batches": list(step.duplicate_batches),
        "superseded_batches": list(step.superseded_batches),
    }


def render_text(
    estimates: Mapping[str, PeriodEstimate],
    dataset_info: Mapping[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    if dataset_info:
        lines.append("dataset")
        lines.append(f"  effective batches: {dataset_info.get('effective_batches', '?')}")
        duplicates = dataset_info.get("duplicates") or []
        superseded = dataset_info.get("superseded") or []
        if duplicates:
            lines.append(f"  duplicates collapsed: {', '.join(duplicates)}")
        if superseded:
            lines.append(f"  superseded by corrections: {', '.join(superseded)}")
        unknown_rates = dataset_info.get("unknown_rate_batches") or []
        if unknown_rates:
            lines.append(
                "  unknown sampling rate: " + ", ".join(unknown_rates)
            )
        for warning in dataset_info.get("warnings") or []:
            lines.append(f"  warning: {warning}")
        lines.append("")

    for period, est in estimates.items():
        lines.append(f"period {period}")
        lines.append(
            f"  estimated errors: {_fmt_count(est.estimated_errors)}   "
            f"95% interval {_fmt_interval(est.lower, est.upper)}   "
            f"prudent charge: {est.charge}"
        )
        if est.budget is not None:
            usage = est.budget_usage
            usage_text = "n/a" if usage is None else f"{usage * 100:.1f}%"
            flag = "  OVER BUDGET" if est.over_budget else ""
            lines.append(
                f"  budget: {_fmt_count(est.budget)}   used: {usage_text}{flag}"
            )
        if est.error_rate is not None:
            lo = _fmt_rate(est.error_rate_lower)
            hi = _fmt_rate(est.error_rate_upper)
            lines.append(
                f"  observed error rate: {_fmt_rate(est.error_rate)} "
                f"(95% interval {lo} .. {hi}) over {est.window_count} window(s)"
            )
        for window in est.known_windows:
            lines.append(
                f"    {window.node} s={_fmt_rate(window.sampling_rate)} "
                f"errors {window.sampled_errors}/{window.sampled_requests} -> "
                f"{_fmt_count(window.estimated_errors)} "
                f"{_fmt_interval(window.lower, window.upper)}"
            )
        for window in est.unknown_windows:
            lines.append(
                f"    {window.node} sampling rate UNKNOWN; observed "
                f"{window.sampled_errors}/{window.sampled_requests} errors, "
                f"rate {_fmt_rate(window.error_rate)} (not charged)"
            )
        if est.replay_steps:
            lines.append("  replay:")
            for step in est.replay_steps:
                when = step.received_at.isoformat().replace("+00:00", "Z")
                marker = "*" if step.changed else " "
                note = f"  {step.note}" if step.note else ""
                over = " OVER" if step.over_budget else ""
                lines.append(
                    f"   {marker} {when} {', '.join(step.trigger_batches)}: "
                    f"charge {step.one_sided_upper} "
                    f"{_fmt_interval(step.lower, step.upper)}{over}{note}"
                )
        for warning in est.warnings:
            if warning not in (dataset_info or {}).get("warnings", ()):
                lines.append(f"  warning: {warning}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_json(
    estimates: Mapping[str, PeriodEstimate],
    dataset_info: Mapping[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {"periods": [period_to_dict(e) for e in estimates.values()]}
    if dataset_info:
        payload["dataset"] = dict(dataset_info)
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"
