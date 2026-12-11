import numpy as np

from parameter_space import ChoiceDimension, IntegerDimension
from search_space import SearchSpace
from surrogates.base import BaseSurrogate

_LOG_EPS = 1e-12
_MIN_BANDWIDTH = 1e-6

# An IntegerDimension with a domain this large or smaller gets one
# probability-mass category per integer (exact). Beyond this, materializing
# one category per integer stops being practical (e.g. a [0, 10_000_000]
# range would mean a 10M-long count/pmf array refit every round for no real
# benefit -- almost every value would be unobserved regardless), so the
# domain is instead collapsed into this many equal-width contiguous
# buckets, and sampling picks a uniform-random integer within whichever
# bucket is drawn. This keeps discrete semantics (every proposal is still a
# genuine, in-range integer, never a continuous value needing a decode-time
# snap) while keeping the model's own state bounded regardless of domain
# size. No benchmark in this repo has an IntegerDimension large enough to
# exercise this branch today; it exists so the "exact" path isn't the only
# option if one is added later.
_MAX_EXACT_INTEGER_DOMAIN = 1000


def _bucket_index(raw_values: np.ndarray, n: int) -> np.ndarray:
    """Vectorized re-implementation of ChoiceDimension/IntegerDimension's
    own floor-bucket formula (see their `decode`), operating on an array
    of raw [0, 1) values at once instead of one scalar at a time. Kept as
    its own helper (rather than calling `dim.decode` in a loop) so this
    file never has to round-trip through a decoded value -- just the
    integer bucket index -- to look up counts/probabilities."""
    index = np.floor(raw_values * n).astype(int)
    return np.clip(index, 0, n - 1)


def _bucket_midpoint_raw(index: np.ndarray, n: int) -> np.ndarray:
    """Inverse-ish of `_bucket_index`: the same bucket-midpoint formula
    ChoiceDimension/IntegerDimension's own `encode` uses, given the
    bucket index directly instead of the decoded value."""
    return (index.astype(float) + 0.5) / n


def _smoothed_pmf(n_categories: int, observed_categories: np.ndarray, alpha: float) -> np.ndarray:
    """Laplace/additive-smoothed probability mass over `n_categories`
    categories, from an array of observed category indices. `alpha` > 0
    guarantees every category -- including ones with zero observations in
    this group -- keeps strictly positive probability, so neither this
    group's log-pmf nor a good/bad log-ratio against it can ever be -inf
    or +inf for a valid category."""
    counts = np.bincount(observed_categories, minlength=n_categories).astype(float)
    return (counts + alpha) / (counts.sum() + alpha * n_categories)


class _DiscreteDimensionModel:
    """Good/bad probability-mass model for one ChoiceDimension or
    IntegerDimension column.

    Represents the column's domain (`domain_size` raw bucket indices, 0 to
    domain_size-1) as a fixed number of mutually exclusive "categories",
    each covering a contiguous run of one or more raw indices
    (`category_start`/`category_width`). ChoiceDimension and a
    small-domain IntegerDimension give each category a width of exactly
    1 (one category per raw index -- a plain categorical pmf); a
    large-domain IntegerDimension collapses many adjacent integers into
    each category instead (see `_fit_integer_column`), with sampling
    picking a uniform-random index inside whichever category is drawn so
    every individual integer in range stays reachable.

    This is what replaces continuous Gaussian-KDE good/bad modeling for a
    discrete column: no raw-space jitter, no bandwidth, so there is no
    mechanism by which many distinct sampled points can decode down onto
    the same already-evaluated bucket the way continuous jitter could --
    sampling and scoring both operate directly on the discrete
    category/index domain.
    """

    def __init__(
        self,
        domain_size: int,
        category_of_index: np.ndarray,
        category_start: np.ndarray,
        category_width: np.ndarray,
        good_pmf: np.ndarray,
        bad_pmf: np.ndarray,
    ):
        self.domain_size = domain_size
        self.category_of_index = category_of_index
        self.category_start = category_start
        self.category_width = category_width
        self.good_pmf = good_pmf
        self.bad_pmf = bad_pmf

    def sample(self, rng: np.random.Generator, pool_size: int) -> np.ndarray:
        """Draw `pool_size` raw values directly from the GOOD group's pmf
        over categories (never a continuous coordinate decoded afterward):
        pick a category per the pmf, then a uniform-random index within
        that category's index range, then map that index to its raw
        bucket-midpoint value."""
        n_categories = self.good_pmf.shape[0]
        categories = rng.choice(n_categories, size=pool_size, p=self.good_pmf)
        offsets = rng.integers(0, self.category_width[categories])
        indices = self.category_start[categories] + offsets
        return _bucket_midpoint_raw(indices, self.domain_size)

    def log_pmf(self, raw_values: np.ndarray, group: str) -> np.ndarray:
        """Log probability mass of each of `raw_values` under this
        dimension's good or bad model: `log p_good(choice) -
        log p_bad(choice)` is exactly `log_pmf(x, "good") -
        log_pmf(x, "bad")`. For an exact (width-1) category this is just
        `log(pmf[category])`; for a collapsed multi-integer category the
        mass is spread uniformly across its `category_width` integers, so
        one specific integer's share is `pmf[category] / category_width`.
        """
        pmf = self.good_pmf if group == "good" else self.bad_pmf
        indices = _bucket_index(raw_values, self.domain_size)
        categories = self.category_of_index[indices]
        log_mass = np.log(pmf[categories] + _LOG_EPS)
        log_width = np.log(self.category_width[categories].astype(float))
        return log_mass - log_width


def _fit_choice_column(good_col: np.ndarray, bad_col: np.ndarray, n_choices: int, alpha: float) -> _DiscreteDimensionModel:
    """One category per choice -- the direct smoothed-frequency model:
    count occurrences of each choice in each group, smooth, normalize."""
    good_idx = _bucket_index(good_col, n_choices)
    bad_idx = _bucket_index(bad_col, n_choices)
    good_pmf = _smoothed_pmf(n_choices, good_idx, alpha)
    bad_pmf = _smoothed_pmf(n_choices, bad_idx, alpha)
    category_of_index = np.arange(n_choices)
    category_start = np.arange(n_choices)
    category_width = np.ones(n_choices, dtype=int)
    return _DiscreteDimensionModel(
        n_choices, category_of_index, category_start, category_width, good_pmf, bad_pmf
    )


def _fit_integer_column(
    good_col: np.ndarray,
    bad_col: np.ndarray,
    cardinality: int,
    alpha: float,
    max_exact: int = _MAX_EXACT_INTEGER_DOMAIN,
) -> _DiscreteDimensionModel:
    """Same smoothed-frequency model as `_fit_choice_column` when the
    integer domain is small enough to give every integer its own category
    (`cardinality <= max_exact`). For a larger domain, collapses the
    `cardinality` integers into `max_exact` contiguous, roughly-equal-width
    categories instead -- the simplest defensible hybrid that keeps
    discrete semantics (every sample is still a genuine in-range integer,
    chosen uniformly within whichever category is drawn) without an
    unbounded per-round count array."""
    if cardinality <= max_exact:
        return _fit_choice_column(good_col, bad_col, cardinality, alpha)

    n_buckets = max_exact
    bucket_of_index = (np.arange(cardinality) * n_buckets) // cardinality
    good_idx = _bucket_index(good_col, cardinality)
    bad_idx = _bucket_index(bad_col, cardinality)
    good_bucket = bucket_of_index[good_idx]
    bad_bucket = bucket_of_index[bad_idx]
    good_pmf = _smoothed_pmf(n_buckets, good_bucket, alpha)
    bad_pmf = _smoothed_pmf(n_buckets, bad_bucket, alpha)
    category_width = np.bincount(bucket_of_index, minlength=n_buckets)
    category_start = np.concatenate([[0], np.cumsum(category_width)[:-1]])
    return _DiscreteDimensionModel(
        cardinality, bucket_of_index, category_start, category_width, good_pmf, bad_pmf
    )


class TPESurrogate(BaseSurrogate):
    """Tree-structured Parzen Estimator surrogate.

    Proposal strategy (genuinely different from the sample-then-rank
    RF/GP baseline): split fit history into a "good" group (top `gamma`
    fraction by y) and a "bad" group (the rest), fit an independent 1-D
    good/bad model per dimension, then sample a candidate pool BY DRAWING
    FROM the good-group model (not a uniform pool) and rank those
    candidates by the good/bad log-density (or log-pmf) ratio. Only the
    top-N ranked candidates are returned, in the same
    `(n_candidates, dim)` best-first ndarray format RF/GP already use.
    This good/bad split, the gamma fraction, and the ranking concept are
    unchanged regardless of dimension types below.

    `dimensions`, if given, is a list of per-column type descriptors
    (ChoiceDimension / IntegerDimension from `parameter_space`, or
    anything else -- e.g. ContinuousDimension, or simply absent from this
    list's intent -- treated as continuous) the same length as the
    fitted X's columns, in the same order. A ChoiceDimension or
    IntegerDimension column is modeled with a smoothed-frequency
    probability mass over its actual discrete values/categories (see
    `_fit_choice_column`/`_fit_integer_column`) and sampled directly from
    that pmf -- never by sampling a continuous coordinate and decoding it
    afterward. Every other column (the default, `dimensions=None`) keeps
    the original per-dimension Gaussian-KDE good/bad model, byte-for-byte
    unchanged -- so every call site that never passes `dimensions`
    (every continuous synthetic benchmark, and every existing test) is
    completely unaffected by its existence.
    """

    def __init__(
        self,
        gamma: float = 0.25,
        pool_size: int = 200,
        dimensions: list | None = None,
        smoothing: float = 1.0,
    ):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        if smoothing <= 0.0:
            raise ValueError(f"smoothing must be > 0, got {smoothing}")
        self.gamma = gamma
        self.pool_size = pool_size
        self.dimensions = dimensions
        self.smoothing = smoothing
        self._good_X: np.ndarray | None = None
        self._bad_X: np.ndarray | None = None
        self._good_bandwidth: np.ndarray | None = None
        self._bad_bandwidth: np.ndarray | None = None
        self._discrete_models: list | None = None
        self._is_fitted = False

    @property
    def name(self) -> str:
        return "tpe"

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n < 2:
            raise ValueError(
                f"TPESurrogate.fit() needs at least 2 observations to form "
                f"both a 'good' and a 'bad' group, got {n}"
            )

        # Higher y = better; descending sort puts the best observations first.
        order = np.argsort(-y, kind="stable")
        n_good = int(round(self.gamma * n))
        n_good = min(max(n_good, 1), n - 1)  # keep both groups non-empty

        good_idx = order[:n_good]
        bad_idx = order[n_good:]
        self._good_X = X[good_idx]
        self._bad_X = X[bad_idx]
        # Computed unconditionally, exactly as before `dimensions` existed
        # -- cheap, and still exactly what a column with no discrete model
        # (dimensions=None, or that column isn't Choice/Integer) needs for
        # its unchanged continuous KDE path below.
        self._good_bandwidth = self._silverman_bandwidth(self._good_X, fallback=X)
        self._bad_bandwidth = self._silverman_bandwidth(self._bad_X, fallback=X)

        self._discrete_models = [None] * X.shape[1]
        if self.dimensions is not None:
            for d, dimension in enumerate(self.dimensions):
                if isinstance(dimension, ChoiceDimension):
                    self._discrete_models[d] = _fit_choice_column(
                        self._good_X[:, d], self._bad_X[:, d], len(dimension.choices), self.smoothing
                    )
                elif isinstance(dimension, IntegerDimension):
                    self._discrete_models[d] = _fit_integer_column(
                        self._good_X[:, d], self._bad_X[:, d], dimension.cardinality, self.smoothing
                    )
                # Any other type (e.g. ContinuousDimension) or None: leave
                # as None, so propose() falls back to the Gaussian-KDE
                # good/bad model already computed above for that column.
        self._is_fitted = True

    @staticmethod
    def _silverman_bandwidth(group: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        m = group.shape[0]
        std = group.std(axis=0, ddof=0)
        bandwidth = 1.06 * std * max(m, 1) ** (-1.0 / 5.0)

        # A group with zero spread (e.g. m == 1, or degenerate duplicate
        # values) would otherwise collapse the KDE to a delta function;
        # fall back to a fraction of the full history's spread instead.
        fallback_std = fallback.std(axis=0, ddof=0)
        bandwidth = np.where(bandwidth > _MIN_BANDWIDTH, bandwidth, fallback_std * 0.5)
        bandwidth = np.maximum(bandwidth, _MIN_BANDWIDTH)
        return bandwidth

    def propose(
        self,
        search_space: SearchSpace,
        n_candidates: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("propose() called before fit()")

        pool_size = max(self.pool_size, n_candidates)
        dim = search_space.dim
        low = search_space.low
        high = search_space.high

        n_good = self._good_X.shape[0]
        discrete_models = self._discrete_models
        any_discrete = discrete_models is not None and any(m is not None for m in discrete_models)

        candidates = np.empty((pool_size, dim), dtype=float)
        for d in range(dim):
            model = discrete_models[d] if any_discrete else None
            if model is not None:
                # Sample the actual discrete choice/integer directly from
                # the good group's pmf -- no continuous coordinate is ever
                # sampled or decoded for this column.
                candidates[:, d] = model.sample(rng, pool_size)
                continue
            center_idx = rng.integers(0, n_good, size=pool_size)
            centers = self._good_X[center_idx, d]
            noise = rng.normal(0.0, self._good_bandwidth[d], size=pool_size)
            candidates[:, d] = np.clip(centers + noise, low[d], high[d])

        if not any_discrete:
            # Every column is continuous (dimensions=None, or every entry
            # is e.g. ContinuousDimension): identical to the
            # pre-dimensions-aware implementation, calling the exact same
            # method the same way, so behavior here is byte-for-byte
            # unchanged for every call site that predates `dimensions`.
            log_good = self._log_density(candidates, self._good_X, self._good_bandwidth)
            log_bad = self._log_density(candidates, self._bad_X, self._bad_bandwidth)
        else:
            log_good = np.zeros(pool_size, dtype=float)
            log_bad = np.zeros(pool_size, dtype=float)
            for d in range(dim):
                model = discrete_models[d]
                if model is not None:
                    log_good += model.log_pmf(candidates[:, d], "good")
                    log_bad += model.log_pmf(candidates[:, d], "bad")
                else:
                    log_good += self._continuous_log_density_1d(
                        candidates[:, d], self._good_X[:, d], self._good_bandwidth[d]
                    )
                    log_bad += self._continuous_log_density_1d(
                        candidates[:, d], self._bad_X[:, d], self._bad_bandwidth[d]
                    )

        score = log_good - log_bad

        best_first = np.argsort(-score, kind="stable")[:n_candidates]
        return candidates[best_first]

    @staticmethod
    def _log_density(query: np.ndarray, group: np.ndarray, bandwidth: np.ndarray) -> np.ndarray:
        """Vectorized log-density of `query` under a product of 1-D
        Gaussian KDEs (one per dimension, independent bandwidths)."""
        m = group.shape[0]
        total_log_density = np.zeros(query.shape[0], dtype=float)
        for d in range(group.shape[1]):
            h = bandwidth[d]
            diffs = (query[:, d][:, None] - group[:, d][None, :]) / h
            density = np.exp(-0.5 * diffs**2).sum(axis=1) / (m * h * np.sqrt(2 * np.pi))
            total_log_density += np.log(density + _LOG_EPS)
        return total_log_density

    @staticmethod
    def _continuous_log_density_1d(query_col: np.ndarray, group_col: np.ndarray, h: float) -> np.ndarray:
        """Single-dimension counterpart of `_log_density`'s per-dimension
        computation, used only when at least one OTHER column in the same
        `propose()` call is discrete (so the whole-array `_log_density`
        can't be used for every column at once). Identical arithmetic to
        one iteration of `_log_density`'s loop body -- duplicated rather
        than refactored into a shared call so `_log_density` itself (and
        the existing tests that call it directly) stays untouched."""
        m = group_col.shape[0]
        diffs = (query_col[:, None] - group_col[None, :]) / h
        density = np.exp(-0.5 * diffs**2).sum(axis=1) / (m * h * np.sqrt(2 * np.pi))
        return np.log(density + _LOG_EPS)
