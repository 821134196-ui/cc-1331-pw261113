"""End-to-end fixture replay: check budget charges against full-retention truth.

The fixture in ``errbudget/fixtures/standard.json`` carries, for every window,
the *true* (all-requests) error count and the retained (sampled) counts.  The
tests here replay that fixture through the tool and check that

* each period's charged budget equals the independently computed expected
  charge (derived from the truth counts by the fixture generator);
* every sampled window's interval covers its window's true error count;
* the replay timeline shows the wrong charge, the duplicate collapse and the
  correction, and the reconciled charge is the corrected one.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from errbudget.estimate import estimate
from errbudget.model import Dataset, load_records

FIXTURE = Path(__file__).resolve().parents[1] / "errbudget" / "fixtures" / "standard.json"


def _load() -> dict:
    with FIXTURE.open(encoding="utf-8") as handle:
        return json.load(handle)


class FixtureReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = _load()
        cls.dataset = Dataset.build(load_records(cls.fixture["records"]))
        cls.estimates = estimate(
            cls.dataset,
            budgets=cls.fixture["budgets"],
            confidence=cls.fixture["confidence"],
        )

    def test_periods_present(self) -> None:
        expected_periods = set(self.fixture["expected"])
        self.assertEqual(set(self.estimates), expected_periods)

    def test_fixture_covers_all_situations(self) -> None:
        self.assertTrue(self.dataset.duplicates, "fixture must contain a duplicate")
        self.assertTrue(self.dataset.superseded, "fixture must contain a correction")
        self.assertTrue(
            any(
                est.unknown_windows for est in self.estimates.values()
            ),
            "fixture must contain an unknown-rate window",
        )
        self.assertTrue(
            any(
                len(est.known_windows) > 1
                and {w.node for w in est.known_windows} == {"edge-a"}
                for est in self.estimates.values()
            ),
            "fixture must contain a mid-period sampling-rate change",
        )

    def test_charges_match_truth_expectation(self) -> None:
        for period, expected in self.fixture["expected"].items():
            with self.subTest(period=period):
                est = self.estimates[period]
                self.assertEqual(
                    est.charge,
                    expected["charge"],
                    msg=(
                        f"{period}: charged {est.charge}, truth-consistent "
                        f"expectation {expected['charge']}"
                    ),
                )

    def test_known_windows_cover_true_counts(self) -> None:
        for period, expected in self.fixture["expected"].items():
            est_seen = {
                w.batch_id: w for w in self.estimates[period].known_windows
            }
            for window in expected["known_windows"]:
                with self.subTest(period=period, batch=window["batch_id"]):
                    # The corrected batch replaces the original; the tool sees
                    # only the correction under supersede semantics.
                    seen_id = (
                        "p0-edge-a-corr"
                        if window["batch_id"] == "p0-edge-a"
                        else window["batch_id"]
                    )
                    seen = est_seen[seen_id]
                    self.assertGreaterEqual(seen.lower, seen.sampled_errors)
                    self.assertLessEqual(
                        seen.lower,
                        window["true_errors"],
                        msg=f"{seen_id}: lower {seen.lower} exceeds truth "
                        f"{window['true_errors']}",
                    )
                    self.assertGreaterEqual(
                        seen.upper,
                        window["true_errors"],
                        msg=f"{seen_id}: upper {seen.upper} below truth "
                        f"{window['true_errors']}",
                    )

    def test_period_interval_covers_period_truth(self) -> None:
        # The interval covers the summed true counts of the known windows of
        # the period (unknown-rate windows are outside the charged scope).
        for period, expected in self.fixture["expected"].items():
            est = self.estimates[period]
            charged_truth = sum(w["true_errors"] for w in expected["known_windows"])
            self.assertLessEqual(est.lower, charged_truth)
            self.assertGreaterEqual(est.upper, charged_truth)

    def test_unknown_rate_windows_reported_separately(self) -> None:
        for period, expected in self.fixture["expected"].items():
            est = self.estimates[period]
            if not expected["unknown_windows"]:
                self.assertEqual(est.unknown_windows, ())
                continue
            self.assertEqual(len(est.unknown_windows), len(expected["unknown_windows"]))
            for seen, truth in zip(est.unknown_windows, expected["unknown_windows"]):
                self.assertIsNone(
                    next(
                        r["sampling_rate"]
                        for r in self.fixture["records"]
                        if r["batch_id"] == seen.batch_id
                    )
                )
                # Observed counts are reported but not scaled into the budget.
                self.assertEqual(seen.sampled_errors, truth["sampled_errors"])
                self.assertEqual(seen.sampled_requests, truth["sampled_requests"])
                self.assertGreater(truth["true_errors"], 0)
            self.assertTrue(any("unknown sampling rate" in w for w in est.warnings))


class ReplayTimelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = _load()
        cls.dataset = Dataset.build(load_records(cls.fixture["records"]))
        cls.estimates = estimate(
            cls.dataset,
            budgets=cls.fixture["budgets"],
            confidence=cls.fixture["confidence"],
        )

    def _incident(self):
        return self.fixture["expected"]["2026-12-01T00:00:00Z/15m"]

    def test_duplicate_arrival_does_not_change_the_charge(self) -> None:
        est = self.estimates["2026-12-01T00:00:00Z/15m"]
        steps = [s for s in est.replay_steps]
        duplicate_steps = [s for s in steps if s.duplicate_batches]
        self.assertTrue(duplicate_steps)
        original = steps[0]
        for step in duplicate_steps:
            self.assertEqual(step.one_sided_upper, original.one_sided_upper)
            self.assertFalse(step.changed)

    def test_late_correction_supersedes_earlier_charge(self) -> None:
        est = self.estimates["2026-12-01T00:00:00Z/15m"]
        steps = est.replay_steps
        initial = steps[0]
        final = steps[-1]
        self.assertTrue(final.superseded_batches)
        self.assertTrue(final.changed)
        self.assertGreater(final.one_sided_upper, initial.one_sided_upper)
        self.assertEqual(final.one_sided_upper, est.charge)
        self.assertEqual(final.one_sided_upper, self._incident()["charge"])

    def test_correction_step_is_reported_as_such(self) -> None:
        est = self.estimates["2026-12-01T00:00:00Z/15m"]
        correction_steps = [s for s in est.replay_steps if s.superseded_batches]
        self.assertEqual(len(correction_steps), 1)
        self.assertIn("correction", correction_steps[0].note)
        self.assertEqual(
            correction_steps[0].superseded_batches, ("p0-edge-a",)
        )

    def test_rate_change_mid_period_is_two_windows(self) -> None:
        est = self.estimates["2026-12-01T00:30:00Z/15m"]
        self.assertEqual(len(est.known_windows), 2)
        self.assertEqual(
            {w.sampling_rate for w in est.known_windows}, {0.25, 0.02}
        )
        # Two arrival events, each adding a window.
        self.assertEqual(len(est.replay_steps), 2)
        self.assertLess(
            est.replay_steps[0].one_sided_upper,
            est.replay_steps[1].one_sided_upper,
        )


if __name__ == "__main__":
    unittest.main()
