import math

import mpmath as mp
import numpy as np
import pytest
from scipy.stats import truncnorm

from winner_inference import conditional_pivot, selective_interval, naive_interval, select_winner
from winner_inference.core import log_survival_ratio


@pytest.mark.parametrize("a,gap", [(-20, 21), (-2, .3), (0, 1e-8),
                                   (10, .1), (40, .001), (1000, .01), (1e8, 1e-8)])
def test_log_tail_ratio_against_90_digit_erfc(a, gap):
    with mp.workdps(90):
        aa, dd = mp.mpf(a), mp.mpf(gap)
        reference = mp.log(mp.erfc((aa + dd) / mp.sqrt(2))) - mp.log(mp.erfc(aa / mp.sqrt(2)))
    assert log_survival_ratio(a, gap) == pytest.approx(float(reference), rel=2e-12, abs=2e-14)


@pytest.mark.parametrize("gap", [1e-8, 1e-5, .1, 1.0, 10.0])
def test_interval_endpoints_against_high_precision_pivot(gap):
    x, c, s = 1.5 + gap, 1.5, 1.0
    # 1.5 + 1e-8 is just below the declared cutoff after binary conversion.
    if (x - c) / s < 1e-8:
        x = np.nextafter(x, math.inf)
    interval = selective_interval(x, c, s)
    with mp.workdps(90):
        for theta, target in ((interval.lower, .975), (interval.upper, .025)):
            a = (mp.mpf(c) - mp.mpf(theta)) / mp.mpf(s)
            z = (mp.mpf(x) - mp.mpf(theta)) / mp.mpf(s)
            pivot = -mp.expm1(mp.log(mp.erfc(z / mp.sqrt(2))) - mp.log(mp.erfc(a / mp.sqrt(2))))
            assert float(pivot) == pytest.approx(target, abs=2e-9)


def test_scipy_truncated_normal_reference_and_monotonicity():
    x, c, s = 2.2, .7, 1.3
    pivots = []
    for theta in np.linspace(-4, 5, 21):
        reference = truncnorm.cdf(x, (c - theta) / s, np.inf, loc=theta, scale=s)
        actual = conditional_pivot(x, c, theta, s)
        assert actual == pytest.approx(reference, abs=5e-14)
        pivots.append(actual)
    assert np.all(np.diff(pivots) < 0)


def test_translation_scale_equivariance_and_weak_selection_limit():
    base = selective_interval(2, 1)
    transformed = selective_interval(13, 9, sigma=4)
    assert transformed.lower == pytest.approx(5 + 4 * base.lower, abs=1e-10)
    assert transformed.upper == pytest.approx(5 + 4 * base.upper, abs=1e-10)
    weak = selective_interval(1, -20)
    assert (weak.lower, weak.upper) == pytest.approx(naive_interval(1), abs=1e-10)


def test_interval_inversion_membership_and_gap_width():
    widths = []
    for gap in (1e-6, .001, .1, 1):
        interval = selective_interval(1 + gap, 1)
        widths.append(interval.width)
        for theta in np.linspace(interval.lower - 1, interval.upper + 1, 21):
            pivot = conditional_pivot(1 + gap, 1, theta)
            assert (interval.lower <= theta <= interval.upper) == (.025 <= pivot <= .975)
    assert all(a > b for a, b in zip(widths, widths[1:]))


def test_winner_is_selected_coordinate_not_largest_true_mean():
    assert select_winner([1, 3, 2]) == (1, 3, 2)
    with pytest.raises(ValueError, match="tied"):
        select_winner([3, 3, 2])
    for values in ([1], [1, float("nan")], [[1, 2]], [float("inf"), 0]):
        with pytest.raises(ValueError):
            select_winner(values)


@pytest.mark.parametrize("x,c,s,alpha", [(1, 1, 1, .05), (0, 1, 1, .05),
    (2, 1, 0, .05), (2, 1, -1, .05), (2, 1, 1, 0), (2, 1, 1, .9),
    (2, 1, 1, float('nan')), (float('inf'), 1, 1, .05), (1e5, 0, 1, .05)])
def test_invalid_inputs_fail_explicitly(x, c, s, alpha):
    with pytest.raises(ValueError):
        selective_interval(x, c, s, alpha)


def test_huge_origin_cannot_silently_destroy_endpoint_precision():
    with pytest.raises(ArithmeticError, match="pivot check"):
        selective_interval(1e15 + 1, 1e15)
