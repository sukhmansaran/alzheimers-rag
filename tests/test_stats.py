"""Bootstrap CIs and paired tests used to report retrieval metrics."""
import pytest

from app.stats import bootstrap_ci, paired_bootstrap


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    vals = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    a, b = bootstrap_ci(vals), bootstrap_ci(vals)
    assert a == b
    assert a.mean == pytest.approx(0.7)
    assert a.lo <= a.mean <= a.hi


def test_bootstrap_ci_constant_values_has_zero_width():
    e = bootstrap_ci([1.0] * 15)
    assert (e.mean, e.lo, e.hi) == (1.0, 1.0, 1.0)


def test_bootstrap_ci_rejects_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_identical_systems_report_no_difference():
    d = paired_bootstrap([1, 0.5, 0], [1, 0.5, 0])
    assert (d.diff, d.p, d.n_differ) == (0.0, 1.0, 0)


def test_paired_consistent_win_is_significant():
    a = [1.0] * 30
    b = [1.0] * 10 + [0.0] * 20
    d = paired_bootstrap(a, b)
    assert d.diff == pytest.approx(20 / 30)
    assert d.lo > 0 and d.p < 0.01 and d.n_differ == 20


def test_paired_one_question_difference_is_not_significant():
    a = [1.0] * 15
    b = [1.0] * 14 + [0.0]
    d = paired_bootstrap(a, b)
    assert d.lo == 0.0 and d.p > 0.05


def test_paired_requires_same_questions():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])
