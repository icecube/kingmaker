"""
Characterization and regression tests for KingSpatialLikelihood in wrapper.py.

No existing fixture constructs KingSpatialLikelihood directly, so these tests
bypass KingPSFFitter entirely by writing a small .npz cache file matching the
schema __init__ reads when cache_parameters=True and the cache file already
exists. This gives full, deterministic control over the fitted alpha/beta
grid without waiting on a real fit.
"""

import numpy as np
import pytest

from kingmaker.pdf import KingPDF
from kingmaker.utils import angular_distance
from kingmaker.wrapper import KingSpatialLikelihood, _nearest_index

SPECTRAL_INDICES = np.array([1.0, 2.0, 3.0])
BIN_EDGES = np.array([0.0, 1.0, 2.0, 3.0])  # bin centers: 0.5, 1.5, 2.5
EXTENSION_GRID = np.array([0.0])  # single point-source extension
# shape (n_extension=1, n_gamma=3, n_bins=3)
ALPHA_VALUES = np.array(
    [
        [
            [np.radians(0.5), np.radians(1.0), np.radians(1.5)],
            [np.radians(0.6), np.radians(1.1), np.radians(1.6)],
            [np.radians(0.7), np.radians(1.2), np.radians(1.7)],
        ]
    ]
)
BETA_VALUES = np.array(
    [
        [
            [2.0, 2.5, 3.0],
            [2.1, 2.6, 3.1],
            [2.2, 2.7, 3.2],
        ]
    ]
)


def _make_likelihood(tmp_path, angular_cutoff=np.pi, **kwargs):
    cache_path = tmp_path / "king_cache.npz"
    np.savez(
        cache_path,
        parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
        alpha=ALPHA_VALUES,
        beta=BETA_VALUES,
        extension_grid=EXTENSION_GRID,
        spectral_indices=SPECTRAL_INDICES,
        requested_bin_counts=[3],
        bin_with_weights=False,
    )
    return KingSpatialLikelihood(
        signal_events=np.empty(0),
        parametrization_bins={"aux": 3},
        spectral_indices=SPECTRAL_INDICES,
        cache_parameters=True,
        cache_name=str(cache_path),
        angular_cutoff=angular_cutoff,
        **kwargs,
    )


# Three extensions; alpha grows with extension index so per-source
# differentiation is directly observable.
MULTI_EXTENSION_GRID = np.radians([0.0, 1.0, 3.0])
MULTI_EXT_ALPHA_VALUES = np.stack([ALPHA_VALUES[0] * scale for scale in (1.0, 2.0, 4.0)])
MULTI_EXT_BETA_VALUES = np.stack([BETA_VALUES[0] for _ in range(3)])


def _make_multi_ext_likelihood(tmp_path, angular_cutoff=np.pi, extension_grid=None):
    cache_path = tmp_path / "king_cache_multi_ext.npz"
    np.savez(
        cache_path,
        parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
        alpha=MULTI_EXT_ALPHA_VALUES,
        beta=MULTI_EXT_BETA_VALUES,
        extension_grid=MULTI_EXTENSION_GRID,
        spectral_indices=SPECTRAL_INDICES,
        requested_bin_counts=[3],
        bin_with_weights=False,
    )
    return KingSpatialLikelihood(
        signal_events=np.empty(0),
        parametrization_bins={"aux": 3},
        spectral_indices=SPECTRAL_INDICES,
        cache_parameters=True,
        cache_name=str(cache_path),
        angular_cutoff=angular_cutoff,
        extension_grid=extension_grid,
    )


OFFSET_SCALE = np.radians(2.0)


def _make_events(n_per_bin, rng, offset_scale=OFFSET_SCALE):
    """n_per_bin events at each of the 3 known bin centers (0.5, 1.5, 2.5),
    at small random offsets from a source at (ra=0, dec=0)."""
    aux_centers = [0.5, 1.5, 2.5]
    n = n_per_bin * len(aux_centers)
    dtype = [("ra", float), ("dec", float), ("aux", float)]
    events = np.zeros(n, dtype=dtype)
    events["ra"] = rng.uniform(-offset_scale, offset_scale, n)
    events["dec"] = rng.uniform(-offset_scale, offset_scale, n)
    events["aux"] = np.repeat(aux_centers, n_per_bin)
    return events


def _bin_index(aux_value):
    """Mirror the nearest-bin-center lookup for centers [0.5, 1.5, 2.5]."""
    if aux_value < 1.0:
        return 0
    if aux_value < 2.0:
        return 1
    return 2


@pytest.fixture
def likelihood(tmp_path):
    return _make_likelihood(tmp_path)


class TestEvaluatePdfExactGamma:
    def test_matches_direct_pdf_computation(self, likelihood):
        rng = np.random.default_rng(0)
        events = _make_events(20, rng)
        src_ra, src_dec = 0.0, 0.0
        likelihood.set_events(
            events, source_ras=np.array([src_ra]), source_decs=np.array([src_dec])
        )

        bin_idx = np.array([_bin_index(a) for a in events["aux"]])
        dist = angular_distance(src_ra, src_dec, events["ra"], events["dec"])
        king_pdf = KingPDF(angular_cutoff=likelihood.king_pdf.angular_cutoff)

        for gamma_idx, gamma in enumerate(SPECTRAL_INDICES):
            result = likelihood.evaluate_pdf(events, gamma=gamma).toarray().ravel()

            alpha = ALPHA_VALUES[0][gamma_idx][bin_idx]
            beta = BETA_VALUES[0][gamma_idx][bin_idx]
            expected = king_pdf.pdf(dist, alpha, beta)

            np.testing.assert_allclose(result, expected, rtol=1e-10)


class TestEvaluatePdfInterpolatedGamma:
    def test_matches_manual_interp1d(self, likelihood):
        rng = np.random.default_rng(1)
        events = _make_events(15, rng)
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))

        gamma = 1.5  # between spectral_indices[0]=1.0 and [1]=2.0
        result = likelihood.evaluate_pdf(events, gamma=gamma).toarray().ravel()
        low = likelihood.evaluate_pdf(events, gamma=1.0).toarray().ravel()
        high = likelihood.evaluate_pdf(events, gamma=2.0).toarray().ravel()

        expected = 0.5 * (low + high)
        np.testing.assert_allclose(result, expected, rtol=1e-10)


class TestMultipleSources:
    """set_events/evaluate_pdf with more than one source position.

    Regression coverage for the (event, source) broadcasting in
    _pre_mask_and_distance: passing multiple sources used to raise
    ValueError since events["ra"]/dec (n_events,) and source_ras/decs
    (n_sources,) couldn't broadcast against each other.
    """

    def test_matches_direct_pdf_computation_per_source(self, likelihood):
        rng = np.random.default_rng(6)
        src_ras = np.array([0.0, np.radians(90.0)])
        src_decs = np.array([0.0, np.radians(30.0)])

        # One event cluster near each source; angular_cutoff=pi on the shared
        # `likelihood` fixture means every event is in range of every source.
        events_a = _make_events(10, rng)
        events_b = _make_events(10, rng)
        events_b["ra"] += src_ras[1]
        events_b["dec"] += src_decs[1]
        events = np.concatenate([events_a, events_b])

        likelihood.set_events(events, source_ras=src_ras, source_decs=src_decs)
        result = likelihood.evaluate_pdf(events, gamma=2.0)
        assert result.shape == (len(events), len(src_ras))

        bin_idx = np.array([_bin_index(a) for a in events["aux"]])
        gamma_idx = int(np.searchsorted(SPECTRAL_INDICES, 2.0))
        alpha = ALPHA_VALUES[0][gamma_idx][bin_idx]
        beta = BETA_VALUES[0][gamma_idx][bin_idx]
        king_pdf = KingPDF(angular_cutoff=likelihood.king_pdf.angular_cutoff)

        dense = result.toarray()
        for j, (src_ra, src_dec) in enumerate(zip(src_ras, src_decs)):
            dist = angular_distance(src_ra, src_dec, events["ra"], events["dec"])
            expected = king_pdf.pdf(dist, alpha, beta)
            np.testing.assert_allclose(dense[:, j], expected, rtol=1e-10)

    def test_sparse_structure_with_partial_and_overlapping_coverage(self, tmp_path):
        """Events may fall within cutoff of zero, one, or both sources; each
        (event, source) pair must be masked and evaluated independently."""
        cutoff = np.radians(10.0)
        likelihood = _make_likelihood(tmp_path, angular_cutoff=cutoff)

        # Sources 8 deg apart; events at -8, +4, +16, +90 deg put one event
        # in range of only source 0, one of both (overlap), one of only
        # source 1, and one of neither.
        dtype = [("ra", float), ("dec", float), ("aux", float)]
        events = np.zeros(4, dtype=dtype)
        events["aux"] = 0.5
        events["dec"] = 0.0
        events["ra"] = np.radians([-8.0, 4.0, 16.0, 90.0])

        src_ras = np.array([0.0, np.radians(8.0)])
        src_decs = np.array([0.0, 0.0])
        likelihood.set_events(events, source_ras=src_ras, source_decs=src_decs)
        dense = likelihood.evaluate_pdf(events, gamma=2.0).toarray()
        assert dense.shape == (4, 2)

        bin_idx = np.array([_bin_index(a) for a in events["aux"]])
        gamma_idx = int(np.searchsorted(SPECTRAL_INDICES, 2.0))
        alpha = ALPHA_VALUES[0][gamma_idx][bin_idx]
        beta = BETA_VALUES[0][gamma_idx][bin_idx]
        king_pdf = KingPDF(angular_cutoff=cutoff)

        for j, (src_ra, src_dec) in enumerate(zip(src_ras, src_decs)):
            dist = angular_distance(src_ra, src_dec, events["ra"], events["dec"])
            expected = np.where(dist < cutoff, king_pdf.pdf(dist, alpha, beta), 0.0)
            np.testing.assert_allclose(dense[:, j], expected, rtol=1e-10)

        # Spelled out explicitly: source-0-only, both, source-1-only, neither.
        assert dense[0, 0] > 0.0 and dense[0, 1] == 0.0
        assert dense[1, 0] > 0.0 and dense[1, 1] > 0.0
        assert dense[2, 0] == 0.0 and dense[2, 1] > 0.0
        assert dense[3, 0] == 0.0 and dense[3, 1] == 0.0


class TestGetAlphaBeta:
    def test_returns_every_event(self, tmp_path):
        likelihood = _make_likelihood(tmp_path, angular_cutoff=np.radians(1.0))
        events = _make_events(4, np.random.default_rng(18))
        alpha, _ = likelihood.get_alpha_beta(events)
        assert alpha.shape == (len(SPECTRAL_INDICES), 12)
        likelihood.set_events(events, source_ras=np.array([np.pi]), source_decs=np.array([0.0]))
        alpha, _ = likelihood.get_alpha_beta(events)
        assert alpha.shape == (len(SPECTRAL_INDICES), 12)

    def test_gamma_lookup_needs_events_or_both_params(self, likelihood):
        with pytest.raises(ValueError, match="events"):
            likelihood.get_alpha_beta_gamma(2.0)
        with pytest.raises(ValueError, match="same length"):
            likelihood.get_alpha_beta_gamma(2.0, alpha=np.ones((len(SPECTRAL_INDICES), 2)))


class TestGetAlphaBetaGammaExact:
    def test_exact_gamma_matches_direct_lookup(self, likelihood):
        rng = np.random.default_rng(2)
        events = _make_events(10, rng)
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        all_alpha, all_beta = likelihood.get_alpha_beta(events)

        for gamma_idx, gamma in enumerate(SPECTRAL_INDICES):
            alpha, beta = likelihood.get_alpha_beta_gamma(gamma, alpha=all_alpha, beta=all_beta)
            np.testing.assert_array_equal(alpha, all_alpha[gamma_idx])
            np.testing.assert_array_equal(beta, all_beta[gamma_idx])


class TestGetAlphaBetaGammaInterpolation:
    def test_interpolated_gamma(self, likelihood):
        rng = np.random.default_rng(3)
        events = _make_events(10, rng)
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        all_alpha, all_beta = likelihood.get_alpha_beta(events)

        gamma = 1.5  # between index 0 (gamma=1.0) and index 1 (gamma=2.0)
        alpha, beta = likelihood.get_alpha_beta_gamma(gamma, alpha=all_alpha, beta=all_beta)

        np.testing.assert_allclose(alpha, 0.5 * (all_alpha[0] + all_alpha[1]), rtol=1e-10)
        np.testing.assert_allclose(beta, 0.5 * (all_beta[0] + all_beta[1]), rtol=1e-10)


class TestGammaRange:
    @pytest.mark.parametrize("gamma", [0.5, 3.5])
    def test_outside_spectral_indices_raises(self, likelihood, gamma):
        events = _make_events(5, np.random.default_rng(4))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        with pytest.raises(ValueError, match="outside"):
            likelihood.evaluate_pdf(events, gamma=gamma)
        with pytest.raises(ValueError, match="outside"):
            likelihood.get_alpha_beta_gamma(gamma, events)

    def test_single_spectral_index(self, tmp_path):
        cache_path = tmp_path / "single_gamma.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
            alpha=ALPHA_VALUES[:, :1],
            beta=BETA_VALUES[:, :1],
            extension_grid=EXTENSION_GRID,
            spectral_indices=[2.0],
            requested_bin_counts=[3],
            bin_with_weights=False,
        )
        likelihood = KingSpatialLikelihood(
            signal_events=np.empty(0),
            parametrization_bins={"aux": 3},
            spectral_indices=[2.0],
            cache_name=str(cache_path),
        )
        events = _make_events(5, np.random.default_rng(5))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        assert likelihood.evaluate_pdf(events, gamma=2.0).nnz > 0

    @pytest.mark.parametrize("indices", [[3.0, 2.0], [1.0, 3.0, 2.0], [2.0, 2.0]])
    def test_non_increasing_spectral_indices_raise(self, tmp_path, indices):
        with pytest.raises(ValueError, match="strictly increasing"):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                spectral_indices=indices,
                cache_name=str(tmp_path / "unused.npz"),
            )


class TestAngularCutoffValidation:
    def test_invalid_cutoff_raises_before_fitting(self, tmp_path):
        with pytest.raises(ValueError, match="angular_cutoff"):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                angular_cutoff=2 * np.pi,
                cache_name=str(tmp_path / "unused.npz"),
            )


class TestCacheValidation:
    def _load(self, tmp_path, **kwargs):
        params = {"parametrization_bins": {"aux": 3}, **kwargs}
        return KingSpatialLikelihood(
            signal_events=np.empty(0),
            spectral_indices=SPECTRAL_INDICES,
            cache_name=str(tmp_path / "king_cache.npz"),
            **params,
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"parametrization_bins": {"other": 3}},
            {"parametrization_bins": {"aux": 4}},
            {"parametrization_bins": {"aux": [0.0, 1.5, 3.0]}},
            {"bin_with_weights": True},
        ],
    )
    def test_mismatch_raises(self, likelihood, tmp_path, kwargs):
        with pytest.raises(ValueError, match="Delete it and refit"):
            self._load(tmp_path, **kwargs)

    def test_matching_explicit_edges_load(self, likelihood, tmp_path):
        self._load(tmp_path, parametrization_bins={"aux": BIN_EDGES})

    def test_numpy_integer_bins_load(self, likelihood, tmp_path):
        self._load(tmp_path, parametrization_bins={"aux": np.int64(3)})

    @pytest.mark.parametrize("key", ["requested_bin_counts", "bin_with_weights"])
    def test_missing_key_raises(self, likelihood, tmp_path, key):
        cache = tmp_path / "king_cache.npz"
        contents = dict(np.load(cache, allow_pickle=True))
        del contents[key]
        np.savez(cache, **contents)
        with pytest.raises(ValueError, match=f"has no {key}"):
            self._load(tmp_path)


class TestSetEventsNoOp:
    def test_repeated_call_is_noop(self, likelihood):
        rng = np.random.default_rng(4)
        events = _make_events(10, rng)
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        ids_before = [id(m) for m in likelihood._pdf_matrices]

        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        ids_after = [id(m) for m in likelihood._pdf_matrices]

        assert ids_before == ids_after


class TestEvaluatePdfMismatch:
    def test_raises_on_mismatched_events(self, likelihood):
        rng = np.random.default_rng(5)
        events = _make_events(10, rng)
        other_events = _make_events(5, np.random.default_rng(6))  # different length
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        with pytest.raises(RuntimeError):
            likelihood.evaluate_pdf(other_events, gamma=2.0)

    def test_raises_on_one_changed_event(self, likelihood):
        events = _make_events(10, np.random.default_rng(5))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        other_events = events.copy()
        other_events["ra"][1] += 0.1
        with pytest.raises(RuntimeError):
            likelihood.evaluate_pdf(other_events, gamma=2.0)

    def test_equal_copy_matches(self, likelihood):
        events = _make_events(10, np.random.default_rng(5))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        likelihood.evaluate_pdf(events.copy(), gamma=2.0)


class TestBufferReuseAcrossTrials:
    """Same-length, different-mask trials must not leak stale values between
    calls into positions that should now read as zero (outside the cutoff)."""

    def test_no_stale_values_with_differing_mask(self, tmp_path):
        likelihood = _make_likelihood(tmp_path, angular_cutoff=np.radians(5.0))

        dtype = [("ra", float), ("dec", float), ("aux", float)]
        events_a = np.zeros(2, dtype=dtype)
        events_a["ra"] = [0.0, np.radians(20.0)]
        events_a["dec"] = [0.0, 0.0]
        events_a["aux"] = [0.5, 0.5]

        events_b = events_a.copy()
        events_b["ra"] = events_a["ra"] + np.radians(0.01)  # force a full recompute

        src_a = (0.0, 0.0)  # event 0 within cutoff, event 1 far outside
        src_b = (np.radians(20.0), 0.0)  # event 1 now within cutoff of src_b

        likelihood.set_events(
            events_a, source_ras=np.array([src_a[0]]), source_decs=np.array([src_a[1]])
        )
        result_a = likelihood.evaluate_pdf(events_a, gamma=2.0).toarray().ravel()
        assert result_a[0] > 0.0
        assert result_a[1] == 0.0  # event 1 outside cutoff for source A

        likelihood.set_events(
            events_b, source_ras=np.array([src_b[0]]), source_decs=np.array([src_b[1]])
        )
        result_b = likelihood.evaluate_pdf(events_b, gamma=2.0).toarray().ravel()
        assert result_b[0] == 0.0  # event 0 now outside cutoff for source B
        assert result_b[1] > 0.0


class TestPdfFromNorm:
    """Isolated equivalence check, independent of the wrapper integration
    tests: pdf_from_norm must exactly match pdf() for in-cutoff x."""

    def test_matches_pdf_for_in_cutoff_x(self):
        king_pdf = KingPDF(angular_cutoff=np.radians(10.0))
        rng = np.random.default_rng(9)
        x = rng.uniform(0, np.radians(10.0), 100)
        alpha = rng.uniform(np.radians(0.1), np.radians(2.0), 100)
        beta = rng.uniform(1.5, 4.0, 100)

        expected = king_pdf.pdf(x, alpha, beta)
        norm = king_pdf.norm(alpha, beta)
        result = king_pdf.pdf_from_norm(x, alpha, beta, norm)

        np.testing.assert_allclose(result, expected, rtol=1e-10)


class TestPdfMatricesShape:
    def test_shape_matches_event_count(self, likelihood):
        rng = np.random.default_rng(8)
        events_5 = _make_events(5, rng)
        likelihood.set_events(events_5, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        assert all(m.shape == (len(events_5), 1) for m in likelihood._pdf_matrices)

        events_10 = _make_events(10, rng)
        likelihood.set_events(events_10, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        assert all(m.shape == (len(events_10), 1) for m in likelihood._pdf_matrices)

        result = likelihood.evaluate_pdf(events_10, gamma=2.0)
        assert result.shape == (len(events_10), 1)


class TestNearestIndex:
    def test_snaps_to_nearest(self):
        idx = _nearest_index(MULTI_EXTENSION_GRID, np.radians([0.4, 1.6, 2.9]))
        np.testing.assert_array_equal(idx, [0, 1, 2])

    def test_single_center(self):
        np.testing.assert_array_equal(_nearest_index(np.array([1.0]), [0.5, 1.5]), [0, 0])


class TestBinLookup:
    def test_lookup_uses_bin_edges(self, tmp_path):
        # Unequal widths: aux=0.5 lies in [0.2, 3.0) but is nearer the [0, 0.2) center.
        cache_path = tmp_path / "unequal_bins.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": np.array([0.0, 0.2, 3.0])}, dtype=object),
            alpha=np.array([[[np.radians(0.5), np.radians(2.0)]] * 3]),
            beta=np.full((1, 3, 2), 2.5),
            extension_grid=np.array([0.0]),
            spectral_indices=SPECTRAL_INDICES,
            requested_bin_counts=[2],
            bin_with_weights=False,
        )
        likelihood = KingSpatialLikelihood(
            signal_events=np.empty(0),
            parametrization_bins={"aux": 2},
            spectral_indices=SPECTRAL_INDICES,
            cache_parameters=True,
            cache_name=str(cache_path),
        )
        events = _make_events(5, np.random.default_rng(16))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        alpha, _ = likelihood.get_alpha_beta(events)
        np.testing.assert_allclose(alpha, np.radians(2.0))


class TestSourceExtensions:
    def test_default_is_zero(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        rng = np.random.default_rng(10)
        events = _make_events(5, rng)
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        np.testing.assert_array_equal(likelihood.source_extensions, [0.0])

    def test_narrower_extension_source_has_higher_nearby_pdf(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        src_ras = np.array([0.0, 0.0])
        src_decs = np.array([0.0, 0.0])
        src_exts = np.array([MULTI_EXTENSION_GRID[0], MULTI_EXTENSION_GRID[2]])

        dtype = [("ra", float), ("dec", float), ("aux", float)]
        events = np.zeros(1, dtype=dtype)
        events["ra"], events["dec"], events["aux"] = np.radians(0.1), 0.0, 0.5

        likelihood.set_events(
            events, source_ras=src_ras, source_decs=src_decs, source_extensions=src_exts
        )
        result = likelihood.evaluate_pdf(events, gamma=2.0).toarray()
        assert result[0, 0] > result[0, 1]

    def test_none_after_extended_resets_to_point_source(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        src_ras, src_decs = np.array([0.0]), np.array([0.0])
        events = _make_events(5, np.random.default_rng(11))

        likelihood.set_events(
            events,
            source_ras=src_ras,
            source_decs=src_decs,
            source_extensions=MULTI_EXTENSION_GRID[2:],
        )
        likelihood.set_events(events, source_ras=src_ras, source_decs=src_decs)
        result = likelihood.evaluate_pdf(events, gamma=2.0).toarray()

        fresh = _make_multi_ext_likelihood(tmp_path)
        fresh.set_events(events, source_ras=src_ras, source_decs=src_decs)
        expected = fresh.evaluate_pdf(events, gamma=2.0).toarray()

        np.testing.assert_array_equal(likelihood.source_extensions, [0.0])
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_mismatched_extension_grid_raises(self, tmp_path):
        with pytest.raises(ValueError):
            _make_multi_ext_likelihood(tmp_path, extension_grid=np.radians([0.0, 2.0]))

    def test_matching_extension_grid_loads(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path, extension_grid=MULTI_EXTENSION_GRID[::-1])
        np.testing.assert_allclose(likelihood.extension_grid, MULTI_EXTENSION_GRID)

    def test_extension_outside_grid_raises(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        events = _make_events(5, np.random.default_rng(13))
        with pytest.raises(ValueError):
            likelihood.set_events(
                events,
                source_ras=np.array([0.0]),
                source_decs=np.array([0.0]),
                source_extensions=np.radians([5.0]),
            )

    def test_failed_set_events_keeps_previous_state(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        rng = np.random.default_rng(15)
        events_a, events_b = _make_events(5, rng), _make_events(6, rng)
        src_ras, src_decs = np.array([0.0]), np.array([0.0])
        likelihood.set_events(events_a, source_ras=src_ras, source_decs=src_decs)
        with pytest.raises(ValueError):
            likelihood.set_events(
                events_b,
                source_ras=src_ras,
                source_decs=src_decs,
                source_extensions=np.radians([5.0]),
            )
        with pytest.raises(RuntimeError):
            likelihood.evaluate_pdf(events_b, gamma=2.0)

    def test_get_alpha_beta_gamma_extension_index(self, tmp_path):
        likelihood = _make_multi_ext_likelihood(tmp_path)
        events = _make_events(5, np.random.default_rng(14))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.0]))
        alpha, _ = likelihood.get_alpha_beta_gamma(2.0, events, extension_index=2)
        bin_idx = [_bin_index(a) for a in events["aux"][likelihood.event_mask]]
        np.testing.assert_allclose(alpha, MULTI_EXT_ALPHA_VALUES[2, 1, bin_idx])

    def test_missing_extension_grid_key_raises(self, tmp_path):
        cache_path = tmp_path / "stale_no_key.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
            alpha=ALPHA_VALUES[0],
            beta=BETA_VALUES[0],
        )
        with pytest.raises(ValueError):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                spectral_indices=SPECTRAL_INDICES,
                cache_parameters=True,
                cache_name=str(cache_path),
            )

    def test_wrong_ndim_raises(self, tmp_path):
        cache_path = tmp_path / "stale_wrong_ndim.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
            alpha=ALPHA_VALUES[:, :, 0],
            beta=BETA_VALUES[:, :, 0],
            extension_grid=np.array([0.0]),
        )
        with pytest.raises(ValueError, match="dimensions"):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                spectral_indices=SPECTRAL_INDICES,
                cache_parameters=True,
                cache_name=str(cache_path),
            )

    def test_unsorted_extension_grid_raises(self, tmp_path):
        cache_path = tmp_path / "unsorted_ext.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
            alpha=MULTI_EXT_ALPHA_VALUES,
            beta=MULTI_EXT_BETA_VALUES,
            extension_grid=MULTI_EXTENSION_GRID[::-1],
        )
        with pytest.raises(ValueError):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                spectral_indices=SPECTRAL_INDICES,
                cache_parameters=True,
                cache_name=str(cache_path),
            )

    def test_empty_extension_grid_raises(self, tmp_path):
        cache_path = tmp_path / "empty_ext.npz"
        np.savez(
            cache_path,
            parametrization_bins=np.array({"aux": BIN_EDGES}, dtype=object),
            alpha=MULTI_EXT_ALPHA_VALUES[:0],
            beta=MULTI_EXT_BETA_VALUES[:0],
            extension_grid=np.array([]),
        )
        with pytest.raises(ValueError, match="non-empty"):
            KingSpatialLikelihood(
                signal_events=np.empty(0),
                parametrization_bins={"aux": 3},
                spectral_indices=SPECTRAL_INDICES,
                cache_parameters=True,
                cache_name=str(cache_path),
            )


MARG_KWARGS = {
    "enable_marginalization": True,
    "marginalization_points_alpha": np.radians([0.5, 2.0]),
    "marginalization_points_beta": np.array([1.5, 3.5]),
    "marginalization_n_signed_delta_dec": 10,
    "marginalization_n_ra_bins": 10,
}


class TestMarginalizationSourceDecs:
    def test_mismatched_decs_raise(self, tmp_path):
        likelihood = _make_likelihood(
            tmp_path, marginalization_source_decs=np.array([0.2]), **MARG_KWARGS
        )
        events = _make_events(5, np.random.default_rng(12))
        with pytest.raises(ValueError):
            likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.3]))

    def test_matching_decs_ok(self, tmp_path):
        likelihood = _make_likelihood(
            tmp_path, marginalization_source_decs=np.array([0.2]), **MARG_KWARGS
        )
        events = _make_events(5, np.random.default_rng(12))
        likelihood.set_events(events, source_ras=np.array([0.0]), source_decs=np.array([0.2]))
        assert likelihood.evaluate_marginalized_pdf(events, gamma=2.0).shape == (len(events), 1)
