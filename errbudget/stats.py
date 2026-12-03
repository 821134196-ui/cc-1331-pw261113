"""Exact statistics for estimating error counts from request-level sampling.

Model
-----
A logging policy keeps every request of a *segment* with a known probability
``s`` (the sampling rate).  Sampling is independent of whether the request
failed, so the number of sampled errors ``k`` out of a true number of errors
``E`` is::

    k ~ Binomial(E, s)

The sampling rate may differ per node and per time window (it changes during
incidents).  Every window therefore contributes one binomial observation with
its own ``E``.

Why not ``E = k / s`` with a normal approximation?
--------------------------------------------------
At low sampling rates and few errors the normal approximation breaks down.
With ``s = 0.002`` and ``k = 0`` it reports a zero-width interval while the
true number of errors can plausibly be in the thousands.  The intervals below
are obtained by *inverting the binomial* (Clopper--Pearson style): they are
exact for the count model above and remain wide when the evidence is thin.

The same construction without sampling (``s = 1``) degenerates exactly to
``[k, k]``, which is what the low-traffic nodes that retain every request
should report.

Aggregation
-----------
Counts of errors add across windows, so a joint interval for a period is the
sum of the per-window intervals.  To obtain a joint level of at least
``confidence`` the per-window level is tightened with a Bonferroni split
(``alpha / m`` for the ``m`` windows whose sampling rate is below 1).  The
result is conservative but valid regardless of dependence between windows and
is robust to windows with a single or zero sampled error.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

# Upper bound used while expanding a bracketing interval.  Sampling rates are
# validated to be strictly positive, so the true bound is always finite; this
# only protects against pathological inputs (rates close to 0).
_MAX_EXPANDED_COUNT = 10**15


class StatsError(ValueError):
    """Raised when a statistical estimate is not defined for the given input."""


def _check_confidence(confidence: float) -> float:
    if not (0.0 < confidence < 1.0):
        raise StatsError(f"confidence must be in (0, 1), got {confidence!r}")
    return confidence


def _check_rate(rate: float) -> float:
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        raise StatsError(f"sampling rate must be a number, got {rate!r}")
    rate = float(rate)
    if not (0.0 < rate <= 1.0):
        raise StatsError(f"sampling rate must be in (0, 1], got {rate!r}")
    return rate


def _betacf(a: float, b: float, x: float, max_iter: int = 400, eps: float = 3e-14) -> float:
    """Continued fraction for the regularised incomplete beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(q: float, a: float, b: float, *, iterations: int = 100) -> float:
    """Quantile of ``Beta(a, b)`` by bisection (no SciPy dependency)."""
    if not (0.0 < q < 1.0):
        raise StatsError(f"quantile probability must be in (0, 1), got {q!r}")
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        if betai(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def binom_cdf_le(k: int, count: int, rate: float) -> float:
    """``P(X <= k)`` for ``X ~ Binomial(count, rate)``."""
    if k < 0:
        return 0.0
    if count < 0:
        raise StatsError("binomial count must be non-negative")
    if k >= count:
        return 1.0
    return betai(count - k, k + 1, 1.0 - rate)


def binom_sf_ge(k: int, count: int, rate: float) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(count, rate)``."""
    if k <= 0:
        return 1.0
    if count < 0:
        raise StatsError("binomial count must be non-negative")
    if k > count:
        return 0.0
    return betai(k, count - k + 1, rate)


def _first_true(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Smallest integer in ``[lo, hi]`` for a monotone false -> true predicate."""
    while lo < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _last_true(predicate: Callable[[int], bool], lo: int, hi: int) -> int:
    """Largest integer in ``[lo, hi]`` for a monotone true -> false predicate."""
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _expand_until(predicate: Callable[[int], bool], start: int) -> int:
    """Double a bracket until ``predicate`` becomes true at the upper end."""
    value = max(start, 1)
    while not predicate(value):
        value = value * 2 + 1
        if value > _MAX_EXPANDED_COUNT:
            raise StatsError("interval could not be bracketed below the safety cap")
    return value


def cp_count_interval(k: int, rate: float, confidence: float = 0.95) -> tuple[int, int]:
    """Exact two-sided confidence interval for the true error count ``E``.

    ``k`` errors were sampled out of ``E`` true errors with known rate ``rate``.
    The interval is the set of counts ``E >= k`` accepted by a two-sided exact
    binomial test at level ``1 - confidence``.
    """
    if not isinstance(k, int) or k < 0:
        raise StatsError(f"sampled error count must be a non-negative int, got {k!r}")
    rate = _check_rate(rate)
    _check_confidence(confidence)
    if rate >= 1.0:
        return k, k

    alpha = 1.0 - confidence
    tail = alpha / 2.0

    # Lower bound: smallest E >= k with P(X >= k | E) > alpha/2.
    if k == 0:
        lower = 0
    else:
        upper_probe = _expand_until(
            lambda e: binom_sf_ge(k, e, rate) > tail, k
        )
        lower = _first_true(lambda e: binom_sf_ge(k, e, rate) > tail, k, upper_probe)

    # Upper bound: largest E >= k with P(X <= k | E) > alpha/2.
    upper_probe = _expand_until(
        lambda e: binom_cdf_le(k, e, rate) <= tail, max(k + 1, 1)
    )
    upper = _last_true(lambda e: binom_cdf_le(k, e, rate) > tail, k, upper_probe - 1)
    return lower, upper


def cp_count_upper(k: int, rate: float, confidence: float = 0.95) -> int:
    """Exact one-sided upper confidence bound for the true error count.

    ``P(E <= bound) >= confidence``.  This is the prudent bound to charge
    against an error budget when only a handful of errors were sampled.

    The bound is the largest ``E`` with ``P(X <= k | E) > alpha``; the strict
    inequality is the standard Clopper--Pearson convention and keeps the bound
    from overshooting by one unit at the boundary.
    """
    if not isinstance(k, int) or k < 0:
        raise StatsError(f"sampled error count must be a non-negative int, got {k!r}")
    rate = _check_rate(rate)
    _check_confidence(confidence)
    if rate >= 1.0:
        return k
    alpha = 1.0 - confidence
    upper_probe = _expand_until(
        lambda e: binom_cdf_le(k, e, rate) <= alpha, max(k + 1, 1)
    )
    return _last_true(lambda e: binom_cdf_le(k, e, rate) > alpha, k, upper_probe - 1)


def cp_rate_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Clopper--Pearson interval for the error rate ``k / n``.

    The error rate does not depend on the sampling rate: sampling keeps failed
    and successful requests alike, so ``k / n`` is an unbiased sample of the
    true error probability.  Its uncertainty does depend on ``n`` and is wide
    when only a few errors were sampled.
    """
    if not isinstance(n, int) or n < 1:
        raise StatsError(f"sample size must be a positive int, got {n!r}")
    if not isinstance(k, int) or not (0 <= k <= n):
        raise StatsError(f"sample errors must be in [0, n], got {k!r} of {n}")
    _check_confidence(confidence)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else beta_quantile(alpha / 2.0, k, n - k + 1)
    upper = 1.0 if k == n else beta_quantile(1.0 - alpha / 2.0, k + 1, n - k)
    return lower, upper


def aggregate_count_intervals(
    windows: Sequence[tuple[int, float]],
    confidence: float = 0.95,
) -> tuple[int, int, int, int]:
    """Joint interval for the sum of true error counts over windows.

    ``windows`` is a sequence of ``(sampled_errors, sampling_rate)`` pairs for
    *known-rate* windows.  Returns
    ``(lower, upper, one_sided_upper, adjusted_window_count)`` where ``lower``
    and ``upper`` form a two-sided interval and ``one_sided_upper`` a one-sided
    upper bound, each with joint coverage of at least ``confidence``.

    Full-retention windows (``rate == 1``) are exact and do not consume any of
    the Bonferroni budget.
    """
    _check_confidence(confidence)
    for k, rate in windows:
        if not isinstance(k, int) or k < 0:
            raise StatsError(f"sampled error count must be a non-negative int, got {k!r}")
        _check_rate(rate)

    uncertain = [(k, rate) for k, rate in windows if rate < 1.0]
    m = len(uncertain)
    if m == 0:
        total = sum(k for k, _ in windows)
        return total, total, total, 0

    per_window_confidence = 1.0 - (1.0 - confidence) / m
    lower = 0
    upper = 0
    one_sided_upper = 0
    for k, rate in windows:
        if rate >= 1.0:
            lower += k
            upper += k
            one_sided_upper += k
        else:
            lo, hi = cp_count_interval(k, rate, per_window_confidence)
            lower += lo
            upper += hi
            one_sided_upper += cp_count_upper(k, rate, per_window_confidence)
    return lower, upper, one_sided_upper, m
