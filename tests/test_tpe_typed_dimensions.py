import numpy as np
import pytest

from objectives.classical_ml import LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE
from parameter_space import ChoiceDimension, ContinuousDimension, IntegerDimension
from search_space import SearchSpace
from surrogates.tpe import TPESurrogate

# -- 1. ChoiceDimension: proposals always belong to the declared choices --


def test_choice_dimension_proposals_always_belong_to_declared_choices():
    choices = ["l1", "l2", "elasticnet", "none"]
    dim = ChoiceDimension("penalty", choices)
    X = np.array([[0.1], [0.1], [0.6], [0.9]])
    y = np.array([10.0, 9.0, 1.0, 2.0])

    surrogate = TPESurrogate(gamma=0.5, pool_size=500, dimensions=[dim])
    surrogate.fit(X, y)

    candidates = surrogate.propose(SearchSpace(bounds=[(0.0, 1.0)]), 30, np.random.default_rng(0))
    decoded = [dim.decode(v) for v in candidates[:, 0]]

    assert set(decoded) <= set(choices)


def test_choice_dimension_proposals_are_sampled_directly_not_decoded_from_jitter():
    # A ChoiceDimension column's raw output must always be an exact
    # bucket-midpoint value ((index + 0.5) / n_choices) -- i.e. sampled
    # directly from the discrete category, never a continuous coordinate
    # that happens to decode into a bucket.
    dim = ChoiceDimension("x", ["a", "b", "c"])
    X = np.array([[0.1], [0.5], [0.9]])
    y = np.array([3.0, 1.0, 2.0])

    surrogate = TPESurrogate(pool_size=200, dimensions=[dim])
    surrogate.fit(X, y)
    candidates = surrogate.propose(SearchSpace(bounds=[(0.0, 1.0)]), 50, np.random.default_rng(1))

    valid_raws = {dim.encode(choice) for choice in dim.choices}
    for v in candidates[:, 0]:
        assert any(abs(v - raw) < 1e-9 for raw in valid_raws)


# -- 2. IntegerDimension: proposals always belong to the legal integer range --


def test_integer_dimension_exact_domain_proposals_within_legal_range():
    dim = IntegerDimension("n_estimators", 50, 500)  # cardinality 451, exact path
    X = np.array([[0.0], [0.0], [0.9], [0.95]])
    y = np.array([10.0, 9.0, 1.0, 2.0])

    surrogate = TPESurrogate(gamma=0.5, pool_size=500, dimensions=[dim])
    surrogate.fit(X, y)
    candidates = surrogate.propose(SearchSpace(bounds=[(0.0, 1.0)]), 100, np.random.default_rng(2))
    decoded = [dim.decode(v) for v in candidates[:, 0]]

    assert all(isinstance(v, (int, np.integer)) for v in decoded)
    assert all(dim.low <= v <= dim.high for v in decoded)


def test_integer_dimension_large_domain_proposals_within_legal_range():
    # cardinality 2,000,001 -- well above the exact-pmf threshold, so this
    # exercises the bucketed hybrid path. Discrete semantics (always a
    # genuine in-range integer) must still hold.
    dim = IntegerDimension("big", 0, 2_000_000)
    X = np.array([[0.0], [0.0], [0.5], [0.9]])
    y = np.array([10.0, 9.0, 1.0, 2.0])

    surrogate = TPESurrogate(gamma=0.5, pool_size=500, dimensions=[dim])
    surrogate.fit(X, y)
    candidates = surrogate.propose(SearchSpace(bounds=[(0.0, 1.0)]), 200, np.random.default_rng(3))
    decoded = [dim.decode(v) for v in candidates[:, 0]]

    assert all(isinstance(v, (int, np.integer)) for v in decoded)
    assert all(dim.low <= v <= dim.high for v in decoded)
    # The hybrid bucketing must not collapse everything onto one integer --
    # the whole point of sampling a uniform offset within the drawn bucket.
    assert len(set(decoded)) > 1


# -- 3. ContinuousDimension: behavior compatible with the old implementation --


def _linear_training_data():
    X = np.array([[0.0], [2.0], [4.0], [6.0], [8.0], [10.0]])
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    return X, y


def test_continuous_dimension_matches_legacy_untyped_behavior_exactly():
    X, y = _linear_training_data()
    space = SearchSpace(bounds=[(0.0, 10.0)])

    legacy = TPESurrogate(pool_size=50)  # dimensions=None, the pre-existing default
    typed = TPESurrogate(pool_size=50, dimensions=[ContinuousDimension("x", 0.0, 10.0)])
    legacy.fit(X, y)
    typed.fit(X, y)

    out_legacy = legacy.propose(space, 10, np.random.default_rng(42))
    out_typed = typed.propose(space, 10, np.random.default_rng(42))

    np.testing.assert_array_equal(out_legacy, out_typed)


def test_mixed_continuous_and_choice_dimensions_keep_the_same_continuous_math():
    # When at least one column IS discrete, the continuous column's score
    # goes through the newly-added `_continuous_log_density_1d` helper
    # instead of the whole-array `_log_density` -- confirm the per-column
    # arithmetic is identical in that mixed case too, not just when every
    # column is continuous.
    X = np.array([[0.0, 0.1], [2.0, 0.1], [4.0, 0.6], [6.0, 0.6], [8.0, 0.9], [10.0, 0.9]])
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    dims = [ContinuousDimension("x", 0.0, 10.0), ChoiceDimension("c", ["a", "b", "c"])]

    surrogate = TPESurrogate(pool_size=30, dimensions=dims)
    surrogate.fit(X, y)

    space = SearchSpace(bounds=[(0.0, 10.0), (0.0, 1.0)])
    candidates = surrogate.propose(space, 10, np.random.default_rng(5))

    # Independently recompute the continuous column's contribution via the
    # unchanged whole-array `_log_density` and confirm it matches what the
    # mixed-path scoring must have used.
    expected_good = TPESurrogate._log_density(
        candidates[:, [0]], surrogate._good_X[:, [0]], surrogate._good_bandwidth[[0]]
    )
    expected_bad = TPESurrogate._log_density(
        candidates[:, [0]], surrogate._bad_X[:, [0]], surrogate._bad_bandwidth[[0]]
    )
    actual_good = surrogate._continuous_log_density_1d(
        candidates[:, 0], surrogate._good_X[:, 0], surrogate._good_bandwidth[0]
    )
    actual_bad = surrogate._continuous_log_density_1d(
        candidates[:, 0], surrogate._bad_X[:, 0], surrogate._bad_bandwidth[0]
    )
    np.testing.assert_allclose(actual_good, expected_good)
    np.testing.assert_allclose(actual_bad, expected_bad)


# -- 4. Discrete proposals do not suffer continuous -> decoded many-to-one collapse --


def test_discrete_proposals_cover_the_full_choice_set_even_after_good_group_converges():
    # Simulate the diagnosed failure mode directly: the "good" group has
    # fully converged onto a SINGLE raw point (zero variance) -- exactly
    # what collapsed continuous jitter bandwidth onto one decoded bucket.
    # A ChoiceDimension column has no bandwidth/jitter at all, so this
    # must not reproduce that collapse: smoothing keeps every choice
    # reachable, and a reasonably sized pool should actually cover all of
    # them, not just the converged one.
    choices = [0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1, 3, 5, 10, 30, 50]
    dim = ChoiceDimension("C", choices)
    X = np.array([[0.04]] * 6 + [[0.9]] * 6)  # 6 good (one bucket), 6 bad (another bucket)
    y = np.array([10.0] * 6 + [1.0] * 6)

    surrogate = TPESurrogate(pool_size=2000, dimensions=[dim])
    surrogate.fit(X, y)

    space = SearchSpace(bounds=[(0.0, 1.0)])
    pool = surrogate.propose(space, 2000, np.random.default_rng(7))  # full pool, no ranking cutoff
    decoded = {dim.decode(v) for v in pool[:, 0]}

    assert decoded == set(choices)


def test_discrete_proposals_cover_the_full_80_config_logreg_expanded_space_after_convergence():
    # Same scenario, but on the real 40 (C) x 2 (penalty) = 80 config
    # space from the diagnosed bug report, with an even more degenerate
    # "good" group collapsed onto a single configuration.
    space_params = LOGISTIC_REGRESSION_EXPANDED_PARAMETER_SPACE
    dim_C, dim_penalty = space_params.dimensions
    assert len(dim_C.choices) == 40 and len(dim_penalty.choices) == 2

    converged_raw = space_params.encode({"C": dim_C.choices[5], "penalty": "l1"})
    other_raws = np.array(
        [space_params.encode({"C": c, "penalty": "l2"}) for c in dim_C.choices[:10]]
    )
    X = np.vstack([np.tile(converged_raw, (6, 1)), other_raws])
    y = np.array([10.0] * 6 + list(range(1, 11)))

    surrogate = TPESurrogate(pool_size=3200, dimensions=list(space_params.dimensions))
    surrogate.fit(X, y)

    search_space = SearchSpace(bounds=space_params.bounds)
    pool = surrogate.propose(search_space, 3200, np.random.default_rng(3))
    decoded_configs = {tuple(sorted(space_params.decode(row).items())) for row in pool}

    assert len(decoded_configs) == 80  # every configuration reachable, none structurally excluded


# -- 6. Fixed seed gives deterministic proposal sequences (typed path) --


def test_typed_propose_is_deterministic_given_same_seed():
    dims = [ChoiceDimension("C", [0.01, 0.1, 1, 10]), ChoiceDimension("penalty", ["l1", "l2"])]
    X = np.array([[0.05, 0.1], [0.3, 0.9], [0.6, 0.1], [0.9, 0.9], [0.4, 0.6], [0.1, 0.4]])
    y = np.array([10.0, 9.0, 1.0, 2.0, 5.0, 4.0])
    space = SearchSpace(bounds=[(0.0, 1.0), (0.0, 1.0)])

    surrogate_a = TPESurrogate(pool_size=50, dimensions=dims)
    surrogate_b = TPESurrogate(pool_size=50, dimensions=dims)
    surrogate_a.fit(X, y)
    surrogate_b.fit(X, y)

    out_a = surrogate_a.propose(space, 10, np.random.default_rng(123))
    out_b = surrogate_b.propose(space, 10, np.random.default_rng(123))

    np.testing.assert_array_equal(out_a, out_b)


def test_typed_propose_differs_across_seeds():
    # Sanity check that determinism above isn't trivially true because
    # the output never varies at all.
    dims = [ChoiceDimension("C", [0.01, 0.1, 1, 10]), ChoiceDimension("penalty", ["l1", "l2"])]
    X = np.array([[0.05, 0.1], [0.3, 0.9], [0.6, 0.1], [0.9, 0.9], [0.4, 0.6], [0.1, 0.4]])
    y = np.array([10.0, 9.0, 1.0, 2.0, 5.0, 4.0])
    space = SearchSpace(bounds=[(0.0, 1.0), (0.0, 1.0)])

    surrogate = TPESurrogate(pool_size=50, dimensions=dims)
    surrogate.fit(X, y)

    out_1 = surrogate.propose(space, 10, np.random.default_rng(1))
    out_2 = surrogate.propose(space, 10, np.random.default_rng(2))

    assert not np.array_equal(out_1, out_2)


# -- 7. Candidate source remains "tpe" --


def test_typed_tpe_name_is_unchanged():
    dims = [ChoiceDimension("x", ["a", "b"])]
    assert TPESurrogate(dimensions=dims).name == "tpe"


# -- construction / validation guards --


def test_smoothing_must_be_positive():
    with pytest.raises(ValueError):
        TPESurrogate(smoothing=0.0)
    with pytest.raises(ValueError):
        TPESurrogate(smoothing=-1.0)


def test_dimensions_defaults_to_none_and_is_a_base_surrogate():
    from surrogates import BaseSurrogate

    surrogate = TPESurrogate()
    assert surrogate.dimensions is None
    assert isinstance(surrogate, BaseSurrogate)
