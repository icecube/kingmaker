"""
Unit tests for KingPSFFitter in fitting.py.

Tests cover:
- Correct bin structure (shape, names)
- Uncorrelated auxiliary parameter → similar fit values across bins
- Correlated auxiliary parameter (log10_energy) → monotonic trend in alpha/beta
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.lib.recfunctions import append_fields
from numpy.testing import assert_allclose

import kingmaker.fitting as fitting_module
from kingmaker.fitting import KingPSFFitter
from kingmaker.pdf import KingPDF
from kingmaker.utils import angular_distance
from kingmaker.wrapper import KingSpatialLikelihood

RNG_SEED = 42

_KING_PDF = KingPDF()


def _make_events(n, alpha, beta, aux_field, aux_vals, rng):
    """
    Sample n King-distributed events and return a structured array.

    True positions are fixed at (ra=0, dec=0).  Reconstructed positions are
    displaced by dpsi sampled from the King distribution in a random direction
    phi, using exact spherical geometry so that
    angular_distance(reco_ra, reco_dec, 0, 0) == dpsi exactly.
    """
    dpsi = _KING_PDF.sample(n, alpha, beta, rng=rng)
    phi = rng.uniform(0, 2 * np.pi, n)

    # Exact spherical offset from (ra=0, dec=0) in direction phi.
    reco_dec = np.arcsin(np.clip(np.sin(dpsi) * np.cos(phi), -1.0, 1.0))
    reco_ra = np.arctan2(np.sin(dpsi) * np.sin(phi), np.cos(dpsi))

    dtype = [
        ("ra", np.float64),
        ("dec", np.float64),
        ("trueRa", np.float64),
        ("trueDec", np.float64),
        (aux_field, np.float64),
    ]
    events = np.zeros(n, dtype=dtype)
    events["ra"] = reco_ra
    events["dec"] = reco_dec
    events["trueRa"] = 0.0
    events["trueDec"] = 0.0
    events[aux_field] = aux_vals
    return events


# ---------------------------------------------------------------------------
# Bin structure tests
# ---------------------------------------------------------------------------


class TestKingPSFFitterStructure:
    """KingPSFFitter should report the correct bin structure after construction."""

    @pytest.fixture(scope="class")
    @classmethod
    def fitter(cls):
        rng = np.random.default_rng(RNG_SEED)
        aux_vals = rng.uniform(0, 1, 3000)
        events = _make_events(3000, np.radians(1.0), 2.5, "aux", aux_vals, rng)
        return KingPSFFitter(
            events,
            parametrization_bins={"aux": 3},
            dpsi_nbins=30,
            minimum_counts=100,
            weight_field=None,
        )

    def test_parametrization_shape(self, fitter):
        assert fitter.parametrization_shape == [3]

    def test_bin_names(self, fitter):
        assert fitter.bin_names == ["aux"]

    def test_fit_alpha_shape_before_fitting(self, fitter):
        # Shape should be (n_extension=1, n_spectral_indices=1, n_bins=3).
        assert fitter.fit_alpha.shape == (1, 1, 3)

    def test_fit_beta_shape_before_fitting(self, fitter):
        assert fitter.fit_beta.shape == (1, 1, 3)

    def test_explicit_bin_edges_count(self):
        """Passing k explicit edges should produce k-1 bins."""
        rng = np.random.default_rng(RNG_SEED)
        aux_vals = rng.uniform(0, 4, 3000)
        events = _make_events(3000, np.radians(1.0), 2.5, "aux", aux_vals, rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [0.0, 1.0, 2.0, 3.0, 4.0]},
            dpsi_nbins=30,
            minimum_counts=100,
            weight_field=None,
        )
        assert fitter.parametrization_shape == [4]

    def test_numpy_integer_bin_count(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(3000, np.radians(1.0), 2.5, "aux", rng.uniform(0, 1, 3000), rng)
        fitter = KingPSFFitter(events, parametrization_bins={"aux": np.int64(4)}, weight_field=None)
        assert fitter.parametrization_shape == [4]

    def test_percentile_bins_with_repeated_values_are_strictly_increasing(self):
        rng = np.random.default_rng(RNG_SEED)
        aux_vals = np.where(rng.uniform(size=3000) < 0.5, 0.0, rng.uniform(0, 1, 3000))
        events = _make_events(3000, np.radians(1.0), 2.5, "aux", aux_vals, rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": 10},
            dpsi_nbins=30,
            minimum_counts=100,
            weight_field=None,
        )
        assert np.all(np.diff(fitter.parametrization_bins["aux"]) > 0)
        fitter.get_interpolator()

    def test_bin_with_weights_uses_weighted_percentiles(self):
        rng = np.random.default_rng(RNG_SEED)
        aux_vals = rng.uniform(0, 1, 20000)
        events = _make_events(20000, np.radians(1.0), 2.5, "aux", aux_vals, rng)
        ow = np.where(aux_vals < 0.5, 1.0, 3.0)
        events = append_fields(events, ["ow", "trueE"], [ow, np.ones(20000)], usemask=False)
        edges = {
            flag: KingPSFFitter(
                events,
                parametrization_bins={"aux": 2},
                spectral_indices=[2.0, 3.0],
                bin_with_weights=flag,
            ).parametrization_bins["aux"][1]
            for flag in (False, True)
        }
        assert_allclose(edges[False], 0.5, atol=0.02)
        assert_allclose(edges[True], 2 / 3, atol=0.02)

    def test_results_record_bin_with_weights(self, tmp_path):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 1.0]},
            weight_field=None,
            bin_with_weights=True,
        )
        np.savez(tmp_path / "cache.npz", **fitter.fit_all_bins(verbose=False))
        assert np.load(tmp_path / "cache.npz")["bin_with_weights"]

    def test_cache_round_trip_through_likelihood(self, tmp_path):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        kwargs = {
            "parametrization_bins": {"aux": [-1.0, 1.0]},
            "spectral_indices": [2.0],
            "weight_field": None,
            "cache_name": str(tmp_path / "cache.npz"),
        }
        fitted = KingSpatialLikelihood(events, **kwargs)
        loaded = KingSpatialLikelihood(events, **kwargs)
        assert_allclose(loaded.alpha_values, fitted.alpha_values)
        with pytest.raises(ValueError, match="spectral_indices"):
            KingSpatialLikelihood(events, **{**kwargs, "spectral_indices": [3.0]})

    def test_cache_checks_requested_bin_count(self, tmp_path):
        rng = np.random.default_rng(RNG_SEED)
        aux_vals = rng.integers(0, 2, 500).astype(float)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", aux_vals, rng)
        kwargs = {
            "parametrization_bins": {"aux": 4},
            "spectral_indices": [2.0],
            "weight_field": None,
            "cache_name": str(tmp_path / "cache.npz"),
            "verbose": False,
        }
        fitted = KingSpatialLikelihood(events, **kwargs)
        assert len(fitted.parametrization_bins["aux"]) < 5  # duplicate edges dropped
        KingSpatialLikelihood(events, **kwargs)
        with pytest.raises(ValueError, match="Delete it and refit"):
            KingSpatialLikelihood(events, **{**kwargs, "parametrization_bins": {"aux": 3}})

    def test_missing_energy_field_raises(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "ow", np.ones(500), rng)
        with pytest.raises(ValueError, match="trueE"):
            KingPSFFitter(events, parametrization_bins={"ow": [0.0, 2.0]}, weight_field="ow")

    def test_empty_bins_counted_as_skipped(self, capsys):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(2000, np.radians(1.0), 2.5, "aux", rng.uniform(-1, 1, 2000), rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 0.0, 1.0, 2.0]},
            minimum_counts=100,
            weight_field=None,
            extension_grid=[0.0, np.radians(1.0)],
        )
        fitter.fit_all_bins(verbose=True)
        assert "Fitted 4 bins, skipped 2 bins" in capsys.readouterr().out

    def test_quiet_fit_prints_nothing(self, capsys):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(events, parametrization_bins={"aux": [-1.0, 1.0]}, weight_field=None)
        fitter.fit_all_bins(verbose=False)
        assert capsys.readouterr() == ("", "")


# ---------------------------------------------------------------------------
# Uncorrelated auxiliary parameter
# ---------------------------------------------------------------------------


class TestKingPSFFitterUncorrelated:
    """
    When the auxiliary parameter is independent of the angular error, every bin
    should yield similar fitted alpha and beta values.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        rng = np.random.default_rng(RNG_SEED)
        alpha_true = np.radians(1.0)
        beta_true = 2.5
        n = 3000

        aux_vals = rng.uniform(0, 1, n)
        events = _make_events(n, alpha_true, beta_true, "aux", aux_vals, rng)

        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": 3},
            dpsi_nbins=30,
            minimum_counts=100,
            weight_field=None,
        )
        fitter.fit_all_bins(verbose=False)
        return fitter, alpha_true, beta_true

    def test_all_bins_have_enough_events(self, result):
        fitter, _, _ = result
        assert np.all(fitter.event_counts[0, 0] >= 100)

    def test_alpha_consistent_across_bins(self, result):
        """Coefficient of variation of fitted alpha should be small (<20%)."""
        fitter, _, _ = result
        alphas = fitter.fit_alpha[0, 0]
        assert alphas.std() / alphas.mean() < 0.20

    def test_beta_consistent_across_bins(self, result):
        """Coefficient of variation of fitted beta should be small (<20%)."""
        fitter, _, _ = result
        betas = fitter.fit_beta[0, 0]
        assert betas.std() / betas.mean() < 0.20

    def test_mean_alpha_roughly_accurate(self, result):
        """Mean fitted alpha should be within 12% of the true value."""
        fitter, alpha_true, _ = result
        assert_allclose(fitter.fit_alpha[0, 0].mean(), alpha_true, rtol=0.12)

    def test_mean_beta_roughly_accurate(self, result):
        """Mean fitted beta should be within 15% of the true value."""
        fitter, _, beta_true = result
        assert_allclose(fitter.fit_beta[0, 0].mean(), beta_true, rtol=0.15)


# ---------------------------------------------------------------------------
# Correlated auxiliary parameter (log10_energy)
# ---------------------------------------------------------------------------


class TestKingPSFFitterCorrelated:
    """
    Higher log10_energy events are drawn with smaller alpha and larger beta,
    mimicking an energy-dependent PSF.  The fitter should recover the trend.
    """

    # (alpha_true, beta_true, (log10_E_lo, log10_E_hi))
    _GROUP_PARAMS = (
        (np.radians(2.0), 2.0, (3.0, 4.0)),  # low energy:  broad PSF
        (np.radians(1.0), 3.0, (4.0, 5.0)),  # mid energy
        (np.radians(0.5), 4.0, (5.0, 6.0)),  # high energy: narrow PSF
    )

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        rng = np.random.default_rng(RNG_SEED)
        n_per_group = 2000

        groups = []
        for alpha, beta, (e_lo, e_hi) in cls._GROUP_PARAMS:
            log10_e = rng.uniform(e_lo, e_hi, n_per_group)
            groups.append(_make_events(n_per_group, alpha, beta, "log10_energy", log10_e, rng))
        events = np.concatenate(groups)

        fitter = KingPSFFitter(
            events,
            parametrization_bins={"log10_energy": [3.0, 4.0, 5.0, 6.0]},
            dpsi_nbins=30,
            minimum_counts=100,
            weight_field=None,
        )
        fitter.fit_all_bins(verbose=False)
        return fitter

    def test_parametrization_shape(self, result):
        assert result.parametrization_shape == [3]

    def test_alpha_decreases_with_energy(self, result):
        """Higher-energy bins should produce a smaller fitted alpha."""
        alphas = result.fit_alpha[0, 0]
        assert alphas[0] > alphas[1] > alphas[2]

    def test_beta_increases_with_energy(self, result):
        """Higher-energy bins should produce a larger fitted beta."""
        betas = result.fit_beta[0, 0]
        assert betas[0] < betas[1] < betas[2]

    def test_alpha_values_per_bin(self, result):
        """Fitted alpha per bin should be within 15% of the true value."""
        alphas = result.fit_alpha[0, 0]
        for i, (alpha_true, _, _) in enumerate(self._GROUP_PARAMS):
            assert_allclose(alphas[i], alpha_true, rtol=0.15, err_msg=f"bin {i}: alpha mismatch")

    def test_beta_values_per_bin(self, result):
        """Fitted beta per bin should be within 35% of the true value."""
        betas = result.fit_beta[0, 0]
        for i, (_, beta_true, _) in enumerate(self._GROUP_PARAMS):
            assert_allclose(betas[i], beta_true, rtol=0.35, err_msg=f"bin {i}: beta mismatch")


# ---------------------------------------------------------------------------
# Anderson-Darling objective
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ad_setup():
    rng = np.random.default_rng(RNG_SEED)
    events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
    fitter = KingPSFFitter(
        events, parametrization_bins={"aux": [-1.0, 1.0]}, minimum_counts=100, weight_field=None
    )
    dpsi = _KING_PDF.sample(2000, np.radians(1.5), 2.0, rng=rng)
    bins = np.quantile(dpsi, np.linspace(0, 1, 31))
    cdf_hist = np.cumsum(np.histogram(dpsi, bins)[0]) / len(dpsi)
    return fitter, cdf_hist, bins


class TestAndersonDarlingObjective:
    @pytest.mark.parametrize(("alpha_deg", "beta"), [(1.0, 3.0), (1.5, 2.0), (3.0, 1.2)])
    def test_gradient_matches_finite_difference(self, ad_setup, alpha_deg, beta):
        fitter, cdf_hist, bins = ad_setup
        params = np.array([np.radians(alpha_deg), beta])
        _, grad = fitter._cdf_anderson_darling(cdf_hist, 2000.0, bins, *params)
        for k in range(2):
            step = np.zeros(2)
            step[k] = params[k] * 1e-6
            up = fitter._cdf_anderson_darling(cdf_hist, 2000.0, bins, *(params + step))[0]
            down = fitter._cdf_anderson_darling(cdf_hist, 2000.0, bins, *(params - step))[0]
            assert_allclose(grad[k], (up - down) / (2 * step[k]), rtol=1e-4)

    def test_minimum_near_true_parameters(self, ad_setup):
        fitter, cdf_hist, bins = ad_setup
        at_truth = fitter._cdf_anderson_darling(cdf_hist, 2000.0, bins, np.radians(1.5), 2.0)[0]
        too_wide = fitter._cdf_anderson_darling(cdf_hist, 2000.0, bins, np.radians(3.0), 2.0)[0]
        assert at_truth < too_wide


# ---------------------------------------------------------------------------
# extension_grid
# ---------------------------------------------------------------------------


class TestKingPSFFitterExtensionGrid:
    def test_default_is_point_source(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(
            events, parametrization_bins={"aux": [-1.0, 1.0]}, minimum_counts=100, weight_field=None
        )
        assert_allclose(fitter.extension_grid, [0.0])

    def test_negative_extension_raises(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        with pytest.raises(ValueError):
            KingPSFFitter(
                events,
                parametrization_bins={"aux": [-1.0, 1.0]},
                minimum_counts=100,
                weight_field=None,
                extension_grid=[-0.1, 0.0],
            )

    def test_extension_grid_is_sorted(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 1.0]},
            minimum_counts=100,
            weight_field=None,
            extension_grid=[np.radians(2.0), 0.0, np.radians(1.0)],
        )
        assert_allclose(fitter.extension_grid, [0.0, np.radians(1.0), np.radians(2.0)])

    def test_get_interpolator_clamps_to_edge_bins(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", rng.uniform(-1, 1, 500), rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 0.0, 1.0]},
            minimum_counts=100,
            weight_field=None,
            spectral_indices=[2.0, 3.0],
            extension_grid=[0.0, np.radians(1.0)],
        )
        fitter.fit_beta = np.arange(8.0).reshape(2, 2, 2)
        points = [[-5.0], [-0.2], [0.2], [5.0]]
        _, nearest = fitter.get_interpolator(gamma_index=1, extension_index=1)
        _, linear = fitter.get_interpolator(gamma_index=1, extension_index=1, method="linear")
        assert_allclose(nearest(points), [6.0, 6.0, 7.0, 7.0])
        assert_allclose(linear(points), [6.0, 6.3, 6.7, 7.0])

    def test_fallback_alpha_grows_with_extension(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 1.0]},
            minimum_counts=100,
            weight_field=None,
            extension_grid=[0.0, np.radians(2.0)],
        )
        assert_allclose(fitter.fit_alpha[0], fitter._alpha_guess)
        assert np.all(fitter.fit_alpha[1] > fitter.fit_alpha[0])

    def test_all_fits_failing_keeps_fallback(self, monkeypatch):
        failed = SimpleNamespace(success=False, x=np.array([1.0, 2.0]), fun=1.0)
        monkeypatch.setattr(fitting_module, "minimize", lambda *a, **k: failed)
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(500, np.radians(1.0), 2.5, "aux", np.zeros(500), rng)
        fitter = KingPSFFitter(
            events, parametrization_bins={"aux": [-1.0, 1.0]}, minimum_counts=100, weight_field=None
        )
        result = fitter.fit_all_bins(verbose=False)
        assert_allclose(result["alpha"], fitter._alpha_guess)
        assert np.all(result["histograms"].sum(axis=-1) > 0)

    def test_unfit_bin_filled_from_median_dpsi(self):
        rng = np.random.default_rng(RNG_SEED)
        aux = np.r_[np.zeros(3000), np.ones(50)]
        events = _make_events(3050, np.radians(1.0), 2.5, "aux", aux, rng)
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-0.5, 0.5, 1.5]},
            minimum_counts=100,
            weight_field=None,
        )
        fitter.fit_all_bins(verbose=False)
        dpsi = angular_distance(events["ra"][3000:], events["dec"][3000:], 0.0, 0.0)
        alpha, beta = fitter.fit_alpha[0, 0, 1], fitter.fit_beta[0, 0, 1]
        assert fitter.fit_quality[0, 0, 1] == 0
        assert beta == fitter.fit_beta[0, 0, 0]
        assert_allclose(fitter.king_pdf.cdf(np.sort(dpsi)[24], alpha, beta), 0.5)

    def test_zero_weight_unfit_bin_keeps_fallback(self):
        rng = np.random.default_rng(RNG_SEED)
        aux = np.r_[np.zeros(3000), np.ones(50)]
        events = _make_events(3050, np.radians(1.0), 2.5, "aux", aux, rng)
        events = append_fields(events, ["ow", "trueE"], [1.0 - aux, np.ones(3050)], usemask=False)
        fitter = KingPSFFitter(
            events, parametrization_bins={"aux": [-0.5, 0.5, 1.5]}, minimum_counts=100
        )
        fitter.fit_all_bins(verbose=False)
        assert fitter.fit_quality[0, 0, 0] > 0
        assert fitter.fit_alpha[0, 0, 1] == fitter._alpha_guess
        assert fitter.fit_beta[0, 0, 1] == 2.25

    def test_extension_fit_independent_of_grid(self):
        rng = np.random.default_rng(RNG_SEED)
        events = _make_events(5000, np.radians(1.0), 2.5, "aux", np.zeros(5000), rng)
        results = []
        for grid in ([0.0, np.radians(2.0)], [0.0, np.radians(1.0), np.radians(2.0)]):
            fitter = KingPSFFitter(
                events,
                parametrization_bins={"aux": [-1.0, 1.0]},
                minimum_counts=100,
                weight_field=None,
                extension_grid=grid,
            )
            results.append(fitter.fit_all_bins(verbose=False))
        np.testing.assert_array_equal(results[0]["alpha"][-1], results[1]["alpha"][-1])
        np.testing.assert_array_equal(results[0]["beta"][-1], results[1]["beta"][-1])

    @pytest.fixture(scope="class")
    @classmethod
    def multi_ext_result(cls):
        rng = np.random.default_rng(RNG_SEED)
        alpha_true, beta_true = np.radians(1.0), 2.5
        n = 100_000
        events = _make_events(n, alpha_true, beta_true, "aux", np.zeros(n), rng)
        extension_grid = np.radians([0.0, 1.0, 2.0])
        fitter = KingPSFFitter(
            events,
            parametrization_bins={"aux": [-1.0, 1.0]},
            dpsi_nbins=100,
            minimum_counts=100,
            weight_field=None,
            extension_grid=extension_grid,
        )
        result = fitter.fit_all_bins(verbose=False)
        return result, alpha_true, beta_true, extension_grid

    def test_shape_matches_extension_grid(self, multi_ext_result):
        result, _, _, extension_grid = multi_ext_result
        assert result["alpha"].shape == (len(extension_grid), 1, 1)
        assert result["beta"].shape == (len(extension_grid), 1, 1)
        assert_allclose(result["extension_grid"], extension_grid)

    def test_fitted_values_finite_and_valid(self, multi_ext_result):
        result, _, _, _ = multi_ext_result
        assert np.all(np.isfinite(result["alpha"]))
        assert np.all(np.isfinite(result["beta"]))
        assert np.all(result["alpha"] > 0)
        assert np.all(result["beta"] > 1)

    def test_zero_extension_recovers_point_source_fit(self, multi_ext_result):
        """extension=0 should reproduce the un-smeared point-source fit."""
        result, alpha_true, beta_true, _ = multi_ext_result
        assert_allclose(result["alpha"][0, 0, 0], alpha_true, rtol=0.02)
        assert_allclose(result["beta"][0, 0, 0], beta_true, rtol=0.03)

    def test_alpha_increases_with_extension(self, multi_ext_result):
        """A wider source extension should widen the fitted PSF."""
        result, _, _, _ = multi_ext_result
        alphas = result["alpha"][:, 0, 0]
        assert alphas[0] < alphas[1] < alphas[2]
