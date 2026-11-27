import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from winner_inference import conditional_pivot, null_naive_coverage


def test_global_null_coverage_matches_order_statistic_integral():
    z = norm.ppf(.975)
    for m in (1, 2, 10, 50):
        reference, error = quad(lambda x: m * norm.pdf(x) * norm.cdf(x) ** (m - 1), -z, z,
                                epsabs=1e-12)
        assert error < 1e-10
        assert null_naive_coverage(m) == pytest.approx(reference, abs=1e-12)
    assert null_naive_coverage(50) < .3


def test_conditional_pivot_uniformity_by_probability_mass_integration():
    # Independent inversion in x using the distribution's inverse survival,
    # then integrate its conditional density, with theta and cutoff held fixed.
    from scipy.special import ndtri_exp, log_ndtr
    for theta, cutoff in ((0, 1), (-2, 2), (2, -1)):
        log_survival = log_ndtr(theta - cutoff)
        for u in (.025, .2, .5, .975):
            x = theta - ndtri_exp(log_survival + np.log1p(-u))
            assert conditional_pivot(x, cutoff, theta) == pytest.approx(u, abs=1e-12)
            area, error = quad(lambda t: np.exp(norm.logpdf(t - theta) - log_survival),
                               cutoff, x, epsabs=1e-11, epsrel=1e-12)
            assert error < 1e-9
            assert area == pytest.approx(u, abs=1e-10)


def test_seeded_independent_winner_pivots_have_expected_coverage():
    rng = np.random.default_rng(1987)
    draws = rng.normal(size=(5000, 10))
    ordered = np.sort(draws, axis=1)
    pivots = np.array([conditional_pivot(x, c, 0) for c, x in ordered[:, -2:]])
    rate = np.mean((pivots >= .025) & (pivots <= .975))
    assert abs(rate - .95) < .018  # broad deterministic Monte Carlo diagnostic
    assert abs(np.mean(pivots) - .5) < .025


def test_installed_cli_outside_repository(tmp_path):
    target = tmp_path / 'metrics.json'
    command = str(Path(sys.executable).with_name('winner-inference-demo'))
    subprocess.run([command, '--replications', '50', '--output', str(target)],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    data = json.loads(target.read_text())
    assert data['replications'] == 50
    assert len(data['scenarios']) == 5
    assert data['scenarios'][0]['selective']['max_endpoint_residual'] < 1e-8
