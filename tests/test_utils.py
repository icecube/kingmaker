"""
Unit tests for kingmaker.utils.

Covers angular_distance, _pre_mask_and_distance, _trilinear, offset_position,
sample_with_extension, and _bin_index.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.interpolate import interpn

from kingmaker.utils import (
    _bin_index,
    _pre_mask_and_distance,
    _trilinear,
    angular_distance,
    offset_position,
    sample_with_extension,
)

# ---------------------------------------------------------------------------
# angular_distance
# ---------------------------------------------------------------------------


class TestAngularDistance:
    def test_self_distance_is_zero(self):
        """Distance from a point to itself is 0."""
        ra, dec = 1.2, 0.5
        assert_allclose(angular_distance(ra, dec, ra, dec), 0.0, atol=1e-12)

    def test_antipodal_distance_is_pi(self):
        """Distance between antipodal points is π."""
        ra, dec = 0.0, np.pi / 2
        assert_allclose(angular_distance(ra, dec, ra + np.pi, -dec), np.pi, rtol=1e-12)

    def test_equatorial_90deg(self):
        """Two points separated by 90° of RA on the equator."""
        assert_allclose(
            angular_distance(0.0, 0.0, np.pi / 2, 0.0),
            np.pi / 2,
            rtol=1e-12,
        )

    def test_symmetry(self):
        """d(A, B) == d(B, A)."""
        ra1, dec1 = 0.3, 0.7
        ra2, dec2 = 1.1, -0.4
        d1 = angular_distance(ra1, dec1, ra2, dec2)
        d2 = angular_distance(ra2, dec2, ra1, dec1)
        assert_allclose(d1, d2, rtol=1e-12)

    def test_pole_to_pole(self):
        """North pole to south pole is π."""
        assert_allclose(
            angular_distance(0.0, np.pi / 2, 0.0, -np.pi / 2),
            np.pi,
            rtol=1e-12,
        )

    def test_nonnegative(self):
        """All angular distances are non-negative."""
        rng = np.random.default_rng(0)
        ras = rng.uniform(0, 2 * np.pi, 50)
        decs = rng.uniform(-np.pi / 2, np.pi / 2, 50)
        dists = angular_distance(ras[0], decs[0], ras, decs)
        assert np.all(dists >= 0)

    def test_output_in_range(self):
        """Angular distance is always in [0, π]."""
        rng = np.random.default_rng(1)
        ras = rng.uniform(0, 2 * np.pi, 100)
        decs = rng.uniform(-np.pi / 2, np.pi / 2, 100)
        dists = angular_distance(ras[0], decs[0], ras, decs)
        assert np.all(dists <= np.pi + 1e-12)


# ---------------------------------------------------------------------------
# _pre_mask_and_distance
# ---------------------------------------------------------------------------


class TestPreMaskAndDistance:
    @pytest.mark.parametrize(
        "src_dec_deg, cutoff_deg", [(0, 100), (30, 60), (60, 30), (85, 10), (89, 5)]
    )
    def test_matches_brute_force(self, src_dec_deg, cutoff_deg):
        rng = np.random.default_rng(0)
        ra = rng.uniform(0, 2 * np.pi, 20_000)
        dec = np.arcsin(rng.uniform(-1, 1, 20_000))
        src_ra, src_dec = np.array([1.0]), np.radians([float(src_dec_deg)])
        cutoff = np.radians(cutoff_deg)
        rows, _, _ = _pre_mask_and_distance(ra, dec, src_ra, src_dec, cutoff)
        expected = np.flatnonzero(angular_distance(src_ra[0], src_dec[0], ra, dec) < cutoff)
        np.testing.assert_array_equal(rows, expected)


class TestTrilinear:
    def test_matches_interpn(self):
        rng = np.random.default_rng(1)
        axes = [np.sort(rng.uniform(0, 1, n)) for n in (4, 5, 6)]
        grid = rng.random((3, 4, 5, 6))
        rows = rng.integers(0, 3, 1000)
        x = [rng.uniform(a[0] - 0.1, a[-1] + 0.1, 1000) for a in axes]
        for a, xi in zip(axes, x):
            xi[:3] = a[[0, -1, 2]]  # edges and a node
        result = _trilinear(grid, rows, *x, *axes)
        expected = np.empty(1000)
        for r in range(3):
            sel = rows == r
            expected[sel] = interpn(
                axes, grid[r], np.column_stack(x)[sel], bounds_error=False, fill_value=0.0
            )
        assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# sample_with_extension
# ---------------------------------------------------------------------------


class TestSampleWithExtension:
    def test_zero_extension_is_noop(self):
        rng = np.random.default_rng(0)
        ra, dec = sample_with_extension(1.0, 0.5, 0.0, rng)
        assert_allclose(ra, 1.0)
        assert_allclose(dec, 0.5)

    def test_output_shape_matches_input(self):
        rng = np.random.default_rng(1)
        true_ra = np.linspace(0, 2 * np.pi, 50)
        true_dec = np.linspace(-1.0, 1.0, 50)
        ra, dec = sample_with_extension(true_ra, true_dec, np.radians(2.0), rng)
        assert ra.shape == (50,)
        assert dec.shape == (50,)

    def test_finite_and_in_range(self):
        rng = np.random.default_rng(2)
        n = 5000
        true_ra = rng.uniform(0, 2 * np.pi, n)
        true_dec = np.arcsin(rng.uniform(-1, 1, n))
        ra, dec = sample_with_extension(true_ra, true_dec, np.radians(3.0), rng)
        assert np.all(np.isfinite(ra))
        assert np.all(np.isfinite(dec))
        assert np.all(dec >= -np.pi / 2 - 1e-9)
        assert np.all(dec <= np.pi / 2 + 1e-9)
        assert np.all(ra >= 0.0)
        assert np.all(ra < 2 * np.pi)

    def test_rayleigh_scale_recovered(self):
        """Offset magnitude follows Rayleigh(extension): mean ~ scale*sqrt(pi/2)."""
        rng = np.random.default_rng(3)
        n = 200_000
        extension = np.radians(2.0)
        true_ra = np.full(n, 1.0)
        true_dec = np.full(n, 0.3)
        ra, dec = sample_with_extension(true_ra, true_dec, extension, rng)
        offset = angular_distance(true_ra, true_dec, ra, dec)
        expected_mean = extension * np.sqrt(np.pi / 2)
        assert_allclose(offset.mean(), expected_mean, rtol=0.02)

    def test_no_pole_crash(self):
        rng = np.random.default_rng(4)
        for dec0 in [np.pi / 2, -np.pi / 2, np.radians(89.9), np.radians(-89.9)]:
            ra, dec = sample_with_extension(0.0, dec0, np.radians(3.0), rng)
            assert np.isfinite(ra)
            assert np.isfinite(dec)
            assert -np.pi / 2 - 1e-9 <= dec <= np.pi / 2 + 1e-9

    def test_seeded_rng_is_reproducible(self):
        true_ra, true_dec, extension = 0.5, 0.2, np.radians(1.5)
        ra1, dec1 = sample_with_extension(true_ra, true_dec, extension, np.random.default_rng(7))
        ra2, dec2 = sample_with_extension(true_ra, true_dec, extension, np.random.default_rng(7))
        assert_allclose(ra1, ra2)
        assert_allclose(dec1, dec2)

    def test_default_rng_when_none(self):
        ra, dec = sample_with_extension(0.0, 0.0, np.radians(1.0))
        assert np.isfinite(ra)
        assert np.isfinite(dec)


# ---------------------------------------------------------------------------
# offset_position
# ---------------------------------------------------------------------------


class TestOffsetPosition:
    def test_distance_recovered(self):
        rng = np.random.default_rng(5)
        n = 1000
        ra0 = rng.uniform(0, 2 * np.pi, n)
        dec0 = np.arcsin(rng.uniform(-0.99, 0.99, n))
        distance = rng.uniform(0, np.radians(10.0), n)
        ra, dec = offset_position(ra0, dec0, distance, rng.uniform(0, 2 * np.pi, n))
        assert_allclose(angular_distance(ra0, dec0, ra, dec), distance, atol=1e-7)

    def test_north_bearing_increases_dec(self):
        ra, dec = offset_position(1.0, 0.2, 0.1, 0.0)
        assert_allclose(ra, 1.0)
        assert_allclose(dec, 0.3)

    def test_east_bearing_on_equator_increases_ra(self):
        ra, dec = offset_position(1.0, 0.0, 0.1, np.pi / 2)
        assert_allclose(ra, 1.1)
        assert_allclose(dec, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# _bin_index
# ---------------------------------------------------------------------------


class TestBinIndex:
    def test_interior_and_clamped(self):
        edges = np.array([0.0, 1.0, 3.0])
        values = [-5.0, 0.0, 0.99, 1.0, 2.9, 3.0, 10.0]
        np.testing.assert_array_equal(_bin_index(edges, values), [0, 0, 0, 1, 1, 1, 1])

    def test_nan_raises(self):
        with pytest.raises(ValueError, match="NaN"):
            _bin_index(np.array([0.0, 1.0, 3.0]), [0.5, np.nan])
