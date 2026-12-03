"""Log-batch data model: validation, duplicate removal and corrections.

A *batch* is one report from a node about one time window (``period``).  It
states how many requests were retained in the request log (``sampled_requests``),
how many of those failed (``sampled_errors``) and the sampling rate that
produced them.  ``sampling_rate`` may be ``null`` when the rate is unknown for
that window; such batches are never scaled into an error estimate.

Two pipeline hazards are modelled explicitly:

* **Duplicate ingestion** -- the same ``batch_id`` delivered more than once.
  Identical deliveries collapse to one; deliveries with the same id but a
  different payload are rejected as a conflict.
* **Late batch corrections** -- a batch that reports a corrected version of an
  earlier batch lists the earlier ``batch_id`` in ``replaces``.  Every batch
  named there is dropped from the effective dataset in favour of the
  correction, regardless of arrival order.

Wrong guesses are prevented by validating the records up front instead of
silently producing a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence


class DatasetError(ValueError):
    """Raised when input records are malformed or mutually inconsistent."""


def parse_timestamp(value: Any, field_name: str) -> datetime:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{field_name} must be a non-empty ISO-8601 string")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise DatasetError(f"{field_name} is not valid ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        raise DatasetError(f"{field_name} must include a timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def _period_sort_key(period: str) -> tuple[int, Any]:
    """Sort by the start of an ``ISO-start/width`` label, then by width."""
    text = period
    start_text, _, width = text.partition("/")
    if start_text.endswith("Z"):
        start_text = start_text[:-1] + "+00:00"
    try:
        start = datetime.fromisoformat(start_text)
    except ValueError:
        return (1, text)
    width_value = 0.0
    if width:
        unit = width[-1].lower()
        try:
            number = float(width[:-1])
        except ValueError:
            return (1, text)
        width_value = number * {"m": 1.0, "h": 60.0, "s": 1.0 / 60.0}.get(unit, 0.0)
    return (0, (start, width_value))


@dataclass(frozen=True)
class Batch:
    """One validated log batch from a node about a period."""

    batch_id: str
    node: str
    period: str
    sampling_rate: float | None
    sampled_requests: int
    sampled_errors: int
    emitted_at: datetime
    received_at: datetime
    replaces: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Batch":
        if not isinstance(raw, Mapping):
            raise DatasetError(f"a batch must be an object, got {type(raw).__name__}")

        def text(key: str) -> str:
            value = raw.get(key)
            if not isinstance(value, str) or not value.strip():
                raise DatasetError(f"{key} must be a non-empty string")
            return value.strip()

        def count(key: str) -> int:
            value = raw.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DatasetError(f"{key} must be a non-negative integer, got {value!r}")
            return value

        batch_id = text("batch_id")
        node = text("node")
        period = text("period")
        requests = count("sampled_requests")
        errors = count("sampled_errors")
        if errors > requests:
            raise DatasetError(
                f"batch {batch_id!r}: sampled_errors ({errors}) exceeds "
                f"sampled_requests ({requests})"
            )

        rate_raw = raw.get("sampling_rate")
        if rate_raw is None:
            rate: float | None = None
        else:
            if isinstance(rate_raw, bool) or not isinstance(rate_raw, (int, float)):
                raise DatasetError(
                    f"batch {batch_id!r}: sampling_rate must be a number or null"
                )
            rate = float(rate_raw)
            if not (0.0 < rate <= 1.0):
                raise DatasetError(
                    f"batch {batch_id!r}: sampling_rate must be in (0, 1], got {rate!r}"
                )

        replaces_raw = raw.get("replaces", [])
        if replaces_raw is None:
            replaces_raw = []
        if not isinstance(replaces_raw, (list, tuple)):
            raise DatasetError(
                f"batch {batch_id!r}: replaces must be a list of batch ids"
            )
        replaces: list[str] = []
        for target in replaces_raw:
            if not isinstance(target, str) or not target.strip():
                raise DatasetError(
                    f"batch {batch_id!r}: replaces entries must be non-empty strings"
                )
            replaces.append(target.strip())

        return cls(
            batch_id=batch_id,
            node=node,
            period=period,
            sampling_rate=rate,
            sampled_requests=requests,
            sampled_errors=errors,
            emitted_at=parse_timestamp(
                raw.get("emitted_at"), f"batch {batch_id!r} emitted_at"
            ),
            received_at=parse_timestamp(
                raw.get("received_at"), f"batch {batch_id!r} received_at"
            ),
            replaces=tuple(replaces),
        )

    def payload_key(self) -> tuple[Any, ...]:
        """Identity of the report content, ignoring when it was received.

        A retry of the same batch may carry a different ``received_at`` and is
        still a duplicate; a different payload under the same ``batch_id`` is a
        pipeline bug, not a retry.
        """
        return (
            self.batch_id,
            self.node,
            self.period,
            self.sampling_rate,
            self.sampled_requests,
            self.sampled_errors,
            self.emitted_at,
            self.replaces,
        )


@dataclass(frozen=True)
class Dataset:
    """Delivered batches plus the effective set after dedupe and corrections."""

    delivered: tuple[Batch, ...]
    duplicates: tuple[Batch, ...]
    superseded: tuple[str, ...]
    warnings: tuple[str, ...]

    @classmethod
    def build(cls, records: Iterable[Batch | Mapping[str, Any]]) -> "Dataset":
        unique: dict[str, Batch] = {}
        duplicates: list[Batch] = []
        for raw in records:
            batch = raw if isinstance(raw, Batch) else Batch.from_dict(raw)
            existing = unique.get(batch.batch_id)
            if existing is not None:
                if existing.payload_key() != batch.payload_key():
                    raise DatasetError(
                        f"batch_id {batch.batch_id!r} was delivered twice with "
                        "different payloads; refusing to guess which one is correct"
                    )
                duplicates.append(batch)
                continue
            unique[batch.batch_id] = batch

        warnings: list[str] = []
        superseded: set[str] = set()
        for batch in unique.values():
            if batch.batch_id in batch.replaces:
                raise DatasetError(f"batch {batch.batch_id!r} replaces itself")
            for target in batch.replaces:
                if target in unique:
                    superseded.add(target)
                else:
                    warnings.append(
                        f"batch {batch.batch_id!r} replaces unknown batch {target!r}; "
                        "the replacement is kept but nothing was dropped"
                    )

        return cls(
            delivered=tuple(unique.values()),
            duplicates=tuple(duplicates),
            superseded=tuple(sorted(superseded)),
            warnings=tuple(warnings),
        )

    def effective_batches(self) -> tuple[Batch, ...]:
        superseded_ids = set(self.superseded)
        return tuple(b for b in self.delivered if b.batch_id not in superseded_ids)

    def received_by(self, deadline: datetime) -> "Dataset":
        """Point-in-time view as of ``deadline``.

        Corrections are applied to the batches that had *arrived* by the
        deadline, so a correction that arrives later does not retroactively
        rewrite an earlier view.  Duplicate deliveries are retained with their
        own arrival time so the replay can show them being collapsed.
        """
        raw_here = [
            b for b in self.delivered if b.received_at <= deadline
        ] + [d for d in self.duplicates if d.received_at <= deadline]
        return Dataset.build(raw_here)

    def warnings_for(self) -> tuple[str, ...]:
        return self.warnings


def load_records(raw_records: Any) -> list[Batch]:
    """Validate a JSON list of batch objects into batches."""
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
        raise DatasetError("records must be a list of batch objects")
    out: list[Batch] = []
    for index, raw in enumerate(raw_records):
        try:
            out.append(Batch.from_dict(raw))
        except DatasetError as exc:
            raise DatasetError(f"record #{index}: {exc}") from exc
    return out


def period_order(periods: Iterable[str]) -> list[str]:
    """Sort period labels chronologically when they parse as ISO-8601."""
    return sorted(set(periods), key=_period_sort_key)
