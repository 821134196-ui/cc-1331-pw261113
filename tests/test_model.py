"""Tests for batch validation, duplicate handling and corrections."""

from __future__ import annotations

import unittest

from errbudget.model import Batch, Dataset, DatasetError, load_records, period_order


def _batch(**overrides):
    base = {
        "batch_id": "b1",
        "node": "edge-a",
        "period": "2026-12-01T00:00:00Z/15m",
        "sampling_rate": 0.1,
        "sampled_requests": 100,
        "sampled_errors": 4,
        "emitted_at": "2026-12-01T00:15:00Z",
        "received_at": "2026-12-01T00:15:07Z",
    }
    base.update(overrides)
    return base


class ValidationTest(unittest.TestCase):
    def test_accepts_null_rate(self) -> None:
        batch = Batch.from_dict(_batch(sampling_rate=None))
        self.assertIsNone(batch.sampling_rate)

    def test_rejects_errors_over_requests(self) -> None:
        with self.assertRaises(DatasetError):
            Batch.from_dict(_batch(sampled_errors=101))

    def test_rejects_rate_out_of_range(self) -> None:
        for bad in (0, -1, 1.0001, 2):
            with self.assertRaises(DatasetError):
                Batch.from_dict(_batch(sampling_rate=bad))

    def test_rejects_boolean_counts(self) -> None:
        with self.assertRaises(DatasetError):
            Batch.from_dict(_batch(sampled_requests=True))

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(DatasetError):
            Batch.from_dict(_batch(received_at="2026-12-01T00:15:07"))

    def test_rejects_unknown_timestamp_format(self) -> None:
        with self.assertRaises(DatasetError):
            Batch.from_dict(_batch(emitted_at="yesterday"))

    def test_accepts_offset_timestamps(self) -> None:
        batch = Batch.from_dict(_batch(received_at="2026-12-01T01:15:07+01:00"))
        self.assertEqual(batch.received_at.hour, 0)


class DuplicateTest(unittest.TestCase):
    def test_identical_duplicate_collapses(self) -> None:
        first = Batch.from_dict(_batch(received_at="2026-12-01T00:15:07Z"))
        second = Batch.from_dict(_batch(received_at="2026-12-01T00:19:07Z"))
        dataset = Dataset.build([first, second])
        self.assertEqual(len(dataset.effective_batches()), 1)
        self.assertEqual(len(dataset.duplicates), 1)
        self.assertEqual(dataset.duplicates[0].received_at.hour, 0)

    def test_conflicting_duplicate_is_rejected(self) -> None:
        first = Batch.from_dict(_batch())
        second = Batch.from_dict(_batch(sampled_errors=9))
        with self.assertRaises(DatasetError):
            Dataset.build([first, second])

    def test_payload_key_ignores_received_at(self) -> None:
        a = Batch.from_dict(_batch(received_at="2026-12-01T00:15:07Z"))
        b = Batch.from_dict(_batch(received_at="2026-12-01T01:15:07Z"))
        self.assertEqual(a.payload_key(), b.payload_key())


class CorrectionTest(unittest.TestCase):
    def test_correction_supersedes_target_regardless_of_order(self) -> None:
        original = Batch.from_dict(_batch(batch_id="orig", sampled_errors=2))
        correction = Batch.from_dict(
            _batch(
                batch_id="corr",
                sampled_errors=5,
                replaces=["orig"],
                received_at="2026-12-01T01:00:00Z",
            )
        )
        for records in ([original, correction], [correction, original]):
            dataset = Dataset.build(records)
            effective = dataset.effective_batches()
            self.assertEqual([b.batch_id for b in effective], ["corr"])
            self.assertEqual(dataset.superseded, ("orig",))

    def test_unknown_replacement_target_warns(self) -> None:
        correction = Batch.from_dict(_batch(batch_id="corr", replaces=["ghost"]))
        dataset = Dataset.build([correction])
        self.assertEqual(len(dataset.effective_batches()), 1)
        self.assertIn("ghost", dataset.warnings[0])

    def test_self_replacement_rejected(self) -> None:
        with self.assertRaises(DatasetError):
            Dataset.build([Batch.from_dict(_batch(replaces=["b1"]))])

    def test_received_by_applies_only_arrived_corrections(self) -> None:
        original = Batch.from_dict(_batch(batch_id="orig", sampled_errors=2))
        correction = Batch.from_dict(
            _batch(
                batch_id="corr",
                sampled_errors=5,
                replaces=["orig"],
                received_at="2026-12-01T01:00:00Z",
            )
        )
        full = Dataset.build([original, correction])
        early = full.received_by(
            __import__("datetime").datetime(
                2026, 12, 1, 0, 30, tzinfo=__import__("datetime").timezone.utc
            )
        )
        self.assertEqual([b.batch_id for b in early.effective_batches()], ["orig"])
        late = full.received_by(
            __import__("datetime").datetime(
                2026, 12, 1, 2, 0, tzinfo=__import__("datetime").timezone.utc
            )
        )
        self.assertEqual([b.batch_id for b in late.effective_batches()], ["corr"])


class LoadRecordsTest(unittest.TestCase):
    def test_reports_record_index(self) -> None:
        records = [_batch(), _batch(batch_id="b2", sampled_errors=101)]
        with self.assertRaises(DatasetError) as ctx:
            load_records(records)
        self.assertIn("record #1", str(ctx.exception))

    def test_requires_list(self) -> None:
        with self.assertRaises(DatasetError):
            load_records({"records": []})


class PeriodOrderTest(unittest.TestCase):
    def test_sorts_iso_labels(self) -> None:
        labels = [
            "2026-12-01T00:30:00Z/15m",
            "2026-12-01T00:00:00Z/15m",
            "2026-12-01T00:15:00Z/15m",
        ]
        self.assertEqual(
            period_order(labels),
            [
                "2026-12-01T00:00:00Z/15m",
                "2026-12-01T00:15:00Z/15m",
                "2026-12-01T00:30:00Z/15m",
            ],
        )

    def test_keeps_non_iso_labels(self) -> None:
        self.assertEqual(period_order(["b", "a"]), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
