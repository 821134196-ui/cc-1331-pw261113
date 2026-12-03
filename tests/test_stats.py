"""Tests for exact error-count statistics."""

from __future__ import annotations

import math
import random
import unittest

from errbudget.stats import (
    StatsError,
    aggregate_count_intervals,
    beta_quantile,
    binom_cdf_le,
    binom_sf_ge,
    cp_count_interval,
    cp_count_upper,
    cp_rate_interval,
)


class BinomialHelpersTest(unittest.TestCase):
    def test_cdf_matches_direct_sum(self) -> None:
        n, s = 40, 0.3
        direct = sum(
            math.comb(n, i) * s**i * (1 - s) ** (n - i) for i in range(0, 11)
        )
        self.assertAlmostEqual(binom_cdf_le(10, n, s), direct, places=12)

    def test_survival_matches_cdf(self) -> None:
        n, s, k = 100, 0.05, 7
        self.assertAlmostEqual(
            binom_sf_ge(k, n, s), 1.0 - binom_cdf_le(k - 1, n, s), places=12
        )

    def test_boundary_values(self) -> None:
        self.assertEqual(binom_cdf_le(-1, 10, 0.5), 0.0)
        self.assertEqual(binom_cdf_le(10, 10, 0.5), 1.0)
        self.assertEqual(binom_sf_ge(0, 10, 0.5), 1.0)
        self.assertEqual(binom_sf_ge(11, 10, 0.5), 0.0)

    def test_beta_quantile_inverts_beta_cdf(self) -> None:
        from errbudget.stats import betai

        for q in (0.025, 0.5, 0.975):
            x = beta_quantile(q, 2.0, 5.0)
            self.assertAlmostEqual(betai(2.0, 5.0, x), q, places=10)


class CountIntervalTest(unittest.TestCase):
    def test_full_rate_is_exact(self) -> None:
        self.assertEqual(cp_count_interval(5, 1.0), (5, 5))
        self.assertEqual(cp_count_upper(5, 1.0), 5)

    def test_zero_errors_has_wide_finite_bound(self) -> None:
        # 1% sampling and no retained errors: the upper bound is the exact
        # binomial inverse, close to ln(alpha)/ln(1 - s).
        lower, upper = cp_count_interval(0, 0.01)
        self.assertEqual(lower, 0)
        expected_upper = math.log(0.025) / math.log(0.99)
        self.assertAlmostEqual(upper, expected_upper, delta=1.0)
        self.assertGreater(upper, 300)

    def test_zero_errors_zero_rate_upper_is_one_sided(self) -> None:
        self.assertEqual(cp_count_upper(0, 1.0), 0)
        one_sided = cp_count_upper(0, 0.01)
        two_sided = cp_count_interval(0, 0.01)[1]
        self.assertLess(one_sided, two_sided)

    def test_interval_contains_point_estimate(self) -> None:
        for k, rate in ((3, 0.02), (10, 0.5), (0, 0.1), (7, 0.001)):
            lower, upper = cp_count_interval(k, rate)
            # The true count can never be below what was observed.
            self.assertGreaterEqual(lower, k)
            self.assertGreaterEqual(upper, lower)
            # The naive estimate k/rate is plausible and lies in the interval.
            if k:
                self.assertLessEqual(lower, k / rate)
                self.assertGreaterEqual(upper, k / rate)

    def test_lowering_rate_widens_interval(self) -> None:
        widths = []
        for rate in (1.0, 0.5, 0.1, 0.01, 0.001):
            lower, upper = cp_count_interval(3, rate)
            widths.append(upper - lower)
        self.assertEqual(widths, sorted(widths))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(StatsError):
            cp_count_interval(-1, 0.5)
        with self.assertRaises(StatsError):
            cp_count_interval(1, 0.0)
        with self.assertRaises(StatsError):
            cp_count_interval(1, 1.5)
        with self.assertRaises(StatsError):
            cp_count_interval(1, 0.5, confidence=1.0)


class MonteCarloCoverageTest(unittest.TestCase):
    """The exact interval must cover the true count at (at least) nominal rate.

    Seeded and fixed-size: it validates the construction, not a random
    fixture, and is quick enough for CI.
    """

    def test_two_sided_coverage(self) -> None:
        rng = random.Random(1234)
        confidence = 0.95
        for true_count, rate in ((40, 0.5), (120, 0.1), (400, 0.02), (30, 0.001)):
            covered = 0
            trials = 500
            for _ in range(trials):
                k = sum(1 for _ in range(true_count) if rng.random() < rate)
                lower, upper = cp_count_interval(k, rate, confidence)
                covered += lower <= true_count <= upper
            # Exact intervals are mildly conservative; allow a small margin.
            self.assertGreaterEqual(
                covered / trials,
                confidence - 0.03,
                msg=f"undercovered at true_count={true_count} rate={rate}",
            )

    def test_one_sided_coverage(self) -> None:
        rng = random.Random(99)
        true_count, rate = 100, 0.05
        covered = 0
        for _ in range(500):
            k = sum(1 for _ in range(true_count) if rng.random() < rate)
            covered += true_count <= cp_count_upper(k, rate, 0.95)
        self.assertGreaterEqual(covered / 500, 0.93)

    def test_full_rate_always_exact(self) -> None:
        self.assertEqual(cp_count_interval(17, 1.0), (17, 17))


class AggregateTest(unittest.TestCase):
    def test_all_full_rate_sums_exactly(self) -> None:
        lower, upper, one_sided, adjusted = aggregate_count_intervals(
            [(5, 1.0), (3, 1.0), (0, 1.0)]
        )
        self.assertEqual((lower, upper, one_sided, adjusted), (8, 8, 8, 0))

    def test_bonferroni_widens_with_more_uncertain_windows(self) -> None:
        one = aggregate_count_intervals([(4, 0.1)])
        two = aggregate_count_intervals([(4, 0.1), (4, 0.1)])
        self.assertGreaterEqual(two[2], 2 * one[2])

    def test_joint_coverage(self) -> None:
        # Three sampled windows; check the summed interval covers the total.
        rng = random.Random(7)
        truths = (50, 80, 20)
        rates = (0.1, 0.02, 0.5)
        covered = 0
        trials = 400
        for _ in range(trials):
            ks = [
                sum(1 for _ in range(t) if rng.random() < r)
                for t, r in zip(truths, rates)
            ]
            lower, upper, _, _ = aggregate_count_intervals(
                list(zip(ks, rates)), 0.95
            )
            covered += lower <= sum(truths) <= upper
        self.assertGreaterEqual(covered / trials, 0.93)

    def test_empty_aggregate(self) -> None:
        self.assertEqual(aggregate_count_intervals([]), (0, 0, 0, 0))


class RateIntervalTest(unittest.TestCase):
    def test_rate_interval_independent_of_sampling(self) -> None:
        # k / n is the observed error rate; its uncertainty depends on n only.
        for k, n in ((2, 100), (40, 3500), (0, 90)):
            lower, upper = cp_rate_interval(k, n)
            self.assertGreaterEqual(lower, 0.0)
            self.assertLessEqual(upper, 1.0)
            if k:
                self.assertLess(lower, k / n)
                self.assertGreater(upper, k / n)

    def test_zero_rate_lower_bound(self) -> None:
        lower, upper = cp_rate_interval(0, 90)
        self.assertEqual(lower, 0.0)
        self.assertGreater(upper, 0.0)

    def test_invalid_rate_inputs(self) -> None:
        with self.assertRaises(StatsError):
            cp_rate_interval(5, 0)
        with self.assertRaises(StatsError):
            cp_rate_interval(6, 5)


if __name__ == "__main__":
    unittest.main()
