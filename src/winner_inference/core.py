"""Known-noise Gaussian inference after selecting the largest coordinate."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr, ndtri


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _observation(observed, cutoff, sigma):
    x, c, s = (_finite(observed, "observed"), _finite(cutoff, "cutoff"),
               _finite(sigma, "sigma"))
    if s <= 0:
        raise ValueError("sigma must be positive and known")
    d = (x - c) / s
    if not 1e-8 <= d <= 1e4:
        raise ValueError("standardized winner gap must be in [1e-8, 1e4]")
    return x, c, s, d


def _alpha(value):
    a = _finite(value, "alpha")
    if not 1e-6 <= a <= 0.5:
        raise ValueError("alpha must be in [1e-6, 0.5]")
    return a


def log_survival_ratio(a, gap):
    """log(SF(a + gap)/SF(a)), preserving the supplied gap in the far tail."""
    a, d = _finite(a, "a"), _finite(gap, "gap")
    if abs(a) > 1e14 or not 0 <= d <= 1e4:
        raise ValueError("require |a| <= 1e14 and 0 <= gap <= 1e4")
    if d == 0:
        return 0.0
    if a > 0:
        # Do not subtract (a+d)**2 - a**2 or two enormous log-SF values.
        answer = (-0.5 * d * (2 * a + d)
                  + math.log(float(erfcx((a + d) / math.sqrt(2))))
                  - math.log(float(erfcx(a / math.sqrt(2)))))
    else:
        answer = float(log_ndtr(-(a + d)) - log_ndtr(-a))
    if not math.isfinite(answer) or answer > 1e-12:
        raise ArithmeticError("invalid log survival ratio")
    return min(answer, 0.0)  # only suppress positive roundoff at zero


def conditional_pivot(observed, cutoff, theta, sigma=1.0):
    """CDF of N(theta,sigma**2) truncated below cutoff, at observed."""
    _, c, s, d = _observation(observed, cutoff, sigma)
    theta = _finite(theta, "theta")
    return -math.expm1(log_survival_ratio((c - theta) / s, d))


def _root_for_log_survival(gap, target):
    def objective(a):
        return log_survival_ratio(a, gap) - target
    left, right = -1.0, 1.0
    for _ in range(45):
        if objective(left) >= 0 and objective(right) <= 0:
            return float(brentq(objective, left, right, xtol=1e-12, rtol=1e-14))
        if objective(left) < 0:
            left *= 2
        if objective(right) > 0:
            right *= 2
    raise ArithmeticError("could not bracket selective interval endpoint")


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float
    alpha: float
    lower_pivot_residual: float
    upper_pivot_residual: float

    @property
    def width(self):
        return self.upper - self.lower


def selective_interval(observed, cutoff, sigma=1.0, alpha=0.05):
    """Invert the conditional pivot; validate endpoints in original units."""
    _, c, s, d = _observation(observed, cutoff, sigma)
    alpha = _alpha(alpha)
    lower = c - s * _root_for_log_survival(d, math.log(alpha / 2))
    upper = c - s * _root_for_log_survival(d, math.log1p(-alpha / 2))
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ArithmeticError("endpoints cannot be represented reliably")
    rlo = conditional_pivot(observed, c, lower, s) - (1 - alpha / 2)
    rhi = conditional_pivot(observed, c, upper, s) - alpha / 2
    if max(abs(rlo), abs(rhi)) > 1e-8:
        raise ArithmeticError("endpoint pivot check failed after rescaling")
    return Interval(lower, upper, alpha, rlo, rhi)


def naive_interval(observed, sigma=1.0, alpha=0.05):
    x, s, alpha = _finite(observed, "observed"), _finite(sigma, "sigma"), _alpha(alpha)
    if s <= 0:
        raise ValueError("sigma must be positive")
    half = s * float(ndtri(1 - alpha / 2))
    return x - half, x + half


def select_winner(observations):
    """Return index, largest value, and runner-up; exact maximum ties fail."""
    values = np.asarray(observations, dtype=float)
    if values.ndim != 1 or not 2 <= values.size <= 10000 or not np.isfinite(values).all():
        raise ValueError("need a finite vector of 2 to 10000 observations")
    index = int(np.argmax(values))
    observed = float(values[index])
    if np.count_nonzero(values == observed) != 1:
        raise ValueError("maximum is tied; rounded/discrete selection is outside this model")
    cutoff = float(np.max(np.delete(values, index)))
    return index, observed, cutoff


def null_naive_coverage(candidates, alpha=0.05):
    """Global-null coverage for the largest of m independent standard normals."""
    if type(candidates) is not int or not 1 <= candidates <= 10000:
        raise ValueError("candidates must be an integer in [1, 10000]")
    alpha = _alpha(alpha)
    return (1 - alpha / 2) ** candidates - (alpha / 2) ** candidates
