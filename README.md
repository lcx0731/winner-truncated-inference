# Winner-truncated inference

[![Validation](https://github.com/lcx0731/winner-truncated-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/lcx0731/winner-truncated-inference/actions/workflows/ci.yml)

Selecting the largest noisy measurement and then attaching an ordinary normal
interval can produce severe undercoverage. This small project implements
conditional Gaussian intervals for the **mean of the selected coordinate**,
with stable tail calculations, explicit numerical limits, and synthetic
coverage checks. It also shows how near ties and dependence affect the result.

![Coverage, interval widths, pivot diagnostics, and a near-tie sensitivity sweep](results/selection_audit.png)

This is an educational implementation for independent Gaussian measurements
with known noise, not a general-purpose model-selection package. All data are
seeded synthetic draws. No private data, model performance claims, or external
datasets are used.

## Reproduce

Python 3.11 or later; CI runs 3.11 and 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
python examples/reproduce.py
winner-inference-demo --replications 50 --output /tmp/winner-cli.json
```

The full example runs 2,000 replications in each of five scenarios and writes
`results/metrics.json` plus `results/selection_audit.png`. The CLI's 50-replication
command above is a smoke run; its coverage estimates are not the reported study.
To reproduce the full report in another directory:

```bash
python examples/reproduce.py --output /tmp/winner-inference-results
python examples/check_report.py results/metrics.json /tmp/winner-inference-results/metrics.json
```

The comparison requires matching schema, seeds, histogram counts, and coverage
counts. Floating-point fields use relative and absolute tolerances of `3e-8`.
The full-precision numerical report is committed; tables below are rounded.
PNG rendering can differ across platforms. Direct dependencies are pinned in
`requirements.txt`; transitive packages and build dependencies are not fully
locked. NumPy and SciPy are runtime dependencies; Matplotlib is for plots,
pytest for tests, and mpmath for independent high-precision checks.

## What is being estimated?

Let independent measurements satisfy `X[j] ~ Normal(theta[j], sigma²)`, with
known positive `sigma`. Select `J = argmax_j X[j]` and report an interval for
`theta[J]`. The target index is random, while the vector of means is fixed.
This is **not** an interval for `max_j theta[j]`, a claim that the observed winner
is truly best, a simultaneous interval for all means, or a prediction interval.

For a realized winner `j`, condition on both `J=j` and all other observations.
Then `c = max_{k != j} X[k]` is fixed, and `X[j]` has a normal distribution
with mean `theta[j]` and variance `sigma²`, truncated below `c`. Independence is
what removes the other unknown means from this conditional distribution.

For observed winner `x > c`, its conditional CDF at a proposed mean `theta` is

```text
F_theta(x | X > c) = 1 − SF((x − theta)/sigma) / SF((c − theta)/sigma).
```

Here `SF` denotes the standard normal survival function. Under the stated model,
the CDF evaluated at the true selected mean is conditionally uniform. Inverting
`alpha/2 ≤ F_theta ≤ 1 − alpha/2` produces the interval. Because the pivot
decreases with `theta`, the lower endpoint solves `F=1−alpha/2` and the upper
endpoint solves `F=alpha/2`.

This is a simple maximum-selection specialization of the conditional truncated
Gaussian approach described by
[Lee, Sun, Sun and Taylor (2016), Exact post-selection inference, with application to the lasso](https://www.stat.cmu.edu/~ryantibs/statml/lectures/Lee-Sun-Sun-Taylor.pdf),
especially Section 5. The code implements this scalar case from scratch; it
does not implement lasso selection or claim a new inference method. Mathematical
coverage is exact under the model; computation uses checked floating-point
approximations and Monte Carlo coverage estimates have sampling error.

## Synthetic study

Every scenario uses marginal `sigma=1`, nominal 95% intervals, and 2,000
independent replications. Seeds are 8170 through 8174 in the row order below.
The null cases set every mean to zero. The signal case sets the first mean to 2
and the other nine to zero. The correlated case uses
`error[j] = sqrt(0.8)*Z_common + sqrt(0.2)*Z[j]` with independent standard normal
components. It deliberately violates the inference method's independence
assumption, while retaining unit marginal variances.

| Scenario | Ordinary coverage after selection | Conditional coverage | Extra-confirmation coverage | Median conditional width |
|---|---:|---:|---:|---:|
| Independent null, 2 candidates | 95.70% | 95.20% | 94.70% | 5.94 |
| Independent null, 10 candidates | 76.85% | 95.30% | 95.25% | 10.67 |
| Independent null, 50 candidates | 28.40% | 95.20% | 95.40% | 14.27 |
| One signal, 10 candidates | 85.60% | 94.70% | 95.35% | 7.39 |
| Correlated null, 10 candidates | 90.20% | 88.90% | 94.40% | 20.87 |

The ordinary interval has constant width `2*Phi_inverse(0.975) ≈ 3.92`.
Conditional widths can be much larger; for the independent 50-candidate case,
the 90th percentile is 73.45. The report records median, 90th percentile, and
maximum width, rather than interpreting a potentially unstable mean width.

The confirmation comparator uses an **additional independent measurement** of
the selected coordinate with the same noise variance. Its ordinary interval is
valid conditional on selection. This consumes extra data; it is not a fair
equal-budget comparison, nor a claim that one can split a single measurement
without changing its variance.

Panel A's error bars are 95% Wilson intervals for the simulated coverage
proportions, not intervals for the selected means. All methods use the same
selection draws within each scenario, so their coverage estimates are paired;
the plot does not perform a paired comparison test. Panels B–D show the cost
of conditioning and a clear failure when the dependence assumption is ignored.

### Analytic benchmark and near ties

Under the independent global null, ordinary winner-interval coverage is exactly

```text
P(−z ≤ max_j X[j] ≤ z) = (1 − alpha/2)^m − (alpha/2)^m,
where z = Phi_inverse(1 − alpha/2), sigma = 1.
```

It equals 95% at `m=2`, about 77.633% at `m=10`, and about 28.199% at `m=50`.
Selecting a maximum therefore does not imply undercoverage for every candidate
count. The test suite independently integrates the maximum's density to check
this benchmark.

For a fixed runner-up `c=1.5`, `sigma=1`, and winner gap `1e-6`, the selective
interval is approximately `[-3688877.95, -25316.31]`, with width 3.66 million.
This is not a sign error: conditioning on a very rare win can make very negative
means compatible with an observation almost exactly at the truncation boundary.
The procedure makes no nonnegativity restriction on means and does not truncate
endpoints to a convenient display range. A wide interval honestly reports the
limited information remaining after conditioning.

## Stable numerical inversion

Write `a=(c−theta)/sigma` and `d=(x−c)/sigma`. Direct CDF subtraction can underflow
in the tail. For `a>0`, the implementation instead computes

```text
log R = −d*(2*a+d)/2
        + log(erfcx((a+d)/sqrt(2))) − log(erfcx(a/sqrt(2))),
F     = −expm1(log R).
```

The factored quadratic retains the supplied gap even when adding `d` to a large
`a` loses floating-point digits. When `a≤0`, differences of `log_ndtr` values
are used. Interval endpoints are found by expanding a bracket in `a` and then
using Brent's method. After transforming back to the original mean units, both
endpoints must reproduce their pivot targets to absolute error at most `1e-8`.
An arithmetic error is raised if this check fails, including when a huge common
origin destroys usable endpoint precision.

The supported standardized gap is `[1e-8, 1e4]`, and `alpha` is in `[1e-6, 0.5]`.
The tail primitive restricts `|a|≤1e14`. Exact maximum ties, nonfinite data,
nonpositive noise, and unsupported gaps fail explicitly. The method does not
silently jitter rounded ties or treat a plug-in estimated variance as known.
Nearly tied rounded data may need a different observation/selection model.

## API

```python
from winner_inference import select_winner, selective_interval, conditional_pivot

index, observed, cutoff = select_winner([1.2, 2.1, 0.4, 1.8])
interval = selective_interval(observed, cutoff, sigma=1.0, alpha=0.05)
assert index == 1
assert interval.lower < interval.upper
assert abs(conditional_pivot(observed, cutoff, interval.lower) - 0.975) < 1e-8
assert abs(conditional_pivot(observed, cutoff, interval.upper) - 0.025) < 1e-8
print(interval.lower, interval.upper)
```

`select_winner` selects the largest raw observation, not largest absolute value
or standardized score. The library does not infer or verify independence from
one observation vector. Its model assumptions are the caller's responsibility.

## Validation and limits

The 30 tests include 90-digit mpmath `erfc` references for tail ratios and interval
endpoints, including `a=1e8` with gap `1e-8`; SciPy truncated-normal checks;
independent quadrature and inverse-survival checks of the pivot; order-statistic
coverage integration; translation/scale equivariance; the weak-selection limit;
gap-width behavior; invalid/tied data; and an explicit precision-loss rejection.
A seeded simulation supplies a broad coverage diagnostic. The installed CLI is
also exercised outside the repository. CI runs all tests, regenerates the full
study and figure, and verifies the report against committed results.

This implementation covers one maximum selection step under a continuous,
independent, known-noise Gaussian model. Unknown variances, heavy tails,
dependence, absolute-value screening, repeated selection, multiple winners,
adaptive stopping, and additional unrecorded screening are outside its coverage
claim. The correlated stress is a demonstration of model misspecification, not
a correction for it. Extra confirmation must actually be independent of the
selection data. Results from these five scenarios do not establish general
performance on real experiments or machine-learning benchmarks.

Released under the [MIT License](LICENSE).
