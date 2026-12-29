import numpy as np
import pytest
from numpy.testing import assert_allclose

from reliability.Nonparametric import KaplanMeier, NelsonAalen, RankAdjustment
from reliability.Probability_plotting import plotting_positions


@pytest.mark.parametrize('estimator', [KaplanMeier, NelsonAalen, RankAdjustment])
def test_failures_are_counted_before_censored_items_at_tied_times(estimator):
    rng = np.random.default_rng(0)
    failures = rng.integers(1, 8, 30).tolist()
    right_censored = rng.integers(1, 8, 30).tolist()
    # censoring just after a tied failure gives the same estimate
    shifted = [t + 0.001 for t in right_censored]

    tied = estimator(failures=failures, right_censored=right_censored, show_plot=False, print_results=False)
    ordered = estimator(failures=failures, right_censored=shifted, show_plot=False, print_results=False)

    assert_allclose(tied.SF, ordered.SF)


@pytest.mark.parametrize('sort', [True, False])
def test_plotting_positions_count_failures_first_at_tied_times(sort):
    rng = np.random.default_rng(0)
    failures = rng.integers(1, 8, 30).tolist()
    right_censored = rng.integers(1, 8, 30).tolist()
    shifted = [t + 0.001 for t in right_censored]

    x_tied, y_tied = plotting_positions(failures=failures, right_censored=right_censored, sort=sort)
    x_ordered, y_ordered = plotting_positions(failures=failures, right_censored=shifted, sort=sort)

    assert_allclose(x_tied, x_ordered)
    assert_allclose(y_tied, y_ordered)
