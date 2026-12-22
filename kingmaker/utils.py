"""Angular distances, extension sampling, event pre-filtering and grid interpolation."""

from typing import overload

import numpy as np
import numpy.typing as npt
from numba import njit

from .distribution import _unnormalized_pdf


@overload
def angular_distance(src_ra: float, src_dec: float, ra: float, dec: float) -> float: ...


@overload
def angular_distance(
    src_ra: float | npt.NDArray[np.floating],
    src_dec: float | npt.NDArray[np.floating],
    ra: npt.NDArray[np.floating],
    dec: float | npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]: ...


@njit(cache=True)
def angular_distance(
    src_ra: float | npt.NDArray[np.floating],
    src_dec: float | npt.NDArray[np.floating],
    ra: float | npt.NDArray[np.floating],
    dec: float | npt.NDArray[np.floating],
) -> float | npt.NDArray[np.floating]:
    """
    Calculate angular distance on the sphere using the spherical law of cosines.

    Computes the great-circle distance between celestial coordinates using
    spherical trigonometry.

    Parameters
    ----------
    src_ra : float or ndarray
        Source right ascension in radians.
    src_dec : float or ndarray
        Source declination in radians.
    ra : float or ndarray
        Target right ascension(s) in radians.
    dec : float or ndarray
        Target declination(s) in radians.

    Returns
    -------
    float or ndarray
        Angular separation(s) in radians.
    """
    cosDist = np.cos(src_ra - ra) * np.cos(src_dec) * np.cos(dec) + np.sin(src_dec) * np.sin(dec)
    return np.arccos(np.minimum(np.maximum(cosDist, -1.0), 1.0))  # type: ignore[no-any-return]


def _bin_index(edges: npt.ArrayLike, values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Index of the bin containing each value, clamped to the edge bins; ValueError on NaN."""
    if np.isnan(values).any():
        raise ValueError("Cannot assign NaN values to parametrization bins.")
    return np.clip(np.digitize(values, edges), 1, len(edges) - 1) - 1  # type: ignore[arg-type]


def offset_position(
    ra: float | npt.NDArray[np.floating],
    dec: float | npt.NDArray[np.floating],
    distance: float | npt.NDArray[np.floating],
    bearing: float | npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Move (ra, dec) by an angular distance along a bearing on the sphere.

    Parameters
    ----------
    ra, dec : float or ndarray
        Starting position(s) in radians.
    distance : float or ndarray
        Angular distance(s) to move, in radians.
    bearing : float or ndarray
        Bearing(s) in radians, measured from north towards increasing ra.

    Returns
    -------
    ra, dec : ndarray
        Offset positions in radians.
    """
    sin_dec = np.sin(dec)
    cos_dec = np.cos(dec)
    sin_d = np.sin(distance)
    cos_d = np.cos(distance)

    sin_dec2 = np.clip(sin_dec * cos_d + cos_dec * sin_d * np.cos(bearing), -1.0, 1.0)
    new_dec = np.arcsin(sin_dec2)
    new_ra = np.mod(
        ra + np.arctan2(np.sin(bearing) * sin_d * cos_dec, cos_d - sin_dec * sin_dec2),
        2 * np.pi,
    )
    return new_ra, new_dec


def sample_with_extension(
    true_ra: float | npt.NDArray[np.floating],
    true_dec: float | npt.NDArray[np.floating],
    extension: float | npt.NDArray[np.floating],
    rng: np.random.Generator | None = None,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Sample a position offset from (true_ra, true_dec) by a Rayleigh(extension)
    magnitude at a uniformly random bearing, simulating a source's angular extent.

    Parameters
    ----------
    true_ra, true_dec : float or ndarray
        True source position(s) in radians.
    extension : float or ndarray
        Rayleigh scale of the angular offset, in radians.
    rng : np.random.Generator, optional
        Random number generator. If None, uses np.random.default_rng().

    Returns
    -------
    ra, dec : ndarray
        Sampled positions in radians.
    """
    if rng is None:
        rng = np.random.default_rng()

    true_ra, true_dec, extension = np.broadcast_arrays(true_ra, true_dec, extension)
    d = rng.rayleigh(extension)
    theta = rng.uniform(0, 2 * np.pi, size=np.shape(d))
    return offset_position(true_ra, true_dec, d, theta)


@njit(cache=True)
def _ra_half_width(dec: float, cutoff: float) -> float:
    """Largest RA offset of any point within ``cutoff`` of a source at ``dec``."""
    if cutoff >= np.pi / 2 - abs(dec):
        return np.pi
    return float(np.arcsin(np.sin(cutoff) / np.cos(dec)))


@njit(cache=True)
def _premask_events(
    ra_i: float,
    dec_i: float,
    src_ra: float,
    src_dec: float,
    cutoff: float,
    ra_span: float,
) -> bool:
    """Cheap dec/RA bounding-box test for one event against one source.

    A necessary but not sufficient condition for the event to be within
    `cutoff` of the source: it only rejects events outside a rectangular
    (dec, RA) box, so callers still need the exact angular distance for
    events that pass. `ra_span` is the source's `_ra_half_width` at `cutoff`.
    """
    if abs(dec_i - src_dec) >= cutoff:
        return False
    ra_diff = abs(ra_i - src_ra)
    if ra_diff > np.pi:
        ra_diff = 2 * np.pi - ra_diff
    return ra_diff <= ra_span


@njit(cache=True)
def _pre_mask_and_distance(
    ra: npt.NDArray[np.floating],
    dec: npt.NDArray[np.floating],
    src_ra: npt.NDArray[np.floating],
    src_dec: npt.NDArray[np.floating],
    cutoff: float,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Rectangular pre-filter and angular distances for one or more sources, returned ready
    for input into a sparse array.

    For every source, `_premask_events` rejects events outside a dec/RA
    bounding box using cheap comparisons before the full angular
    distance is evaluated, reading each event's ra/dec once and testing it
    against every source. Only (event, source) pairs within `cutoff` are returned (~0.6% at
    10°, ~0.15% at 5°, per source). This uses two passes over all (event,
    source) pairs: the first counts pairs surviving `_premask_events` so the
    output arrays can be allocated at their exact size, and the second
    evaluates the distance only for those candidates, writing directly into
    the preallocated arrays. This keeps both the output size and the number
    of distance evaluations proportional to the number of surviving pairs
    rather than to n_events * n_sources.

    Parameters
    ----------
    ra : ndarray, shape (n_events,)
        Event right ascension in radians.
    dec : ndarray, shape (n_events,)
        Event declination in radians.
    src_ra : ndarray, shape (n_sources,)
        Source right ascension in radians.
    src_dec : ndarray, shape (n_sources,)
        Source declination in radians.
    cutoff : float
        Maximum angular separation in radians.

    Returns
    -------
    event_rows : ndarray of intp
        Event index for each (event, source) pair within `cutoff`.
    event_cols : ndarray of intp
        Source index for each (event, source) pair within `cutoff`.
    distances : ndarray of float64
        Angular distance for each pair, aligned with event_rows/event_cols.
    """
    n_events = len(ra)
    n_src = len(src_ra)

    cos_src_dec = np.cos(src_dec)
    sin_src_dec = np.sin(src_dec)
    ra_span = np.empty(n_src)
    for j in range(n_src):
        ra_span[j] = _ra_half_width(src_dec[j], cutoff)

    # First pass: count event-source pairs surviving the cheap box filter, so the
    # output arrays below can be allocated at exactly that size. This count is an
    # exact upper bound on the final number of pairs, not an approximation -- the
    # box filter is a superset of the exact cutoff, so the second pass below still
    # discards any pairs whose exact distance lands outside the cutoff.
    n_candidates = 0
    for i in range(n_events):
        ra_i = ra[i]
        dec_i = dec[i]
        for j in range(n_src):
            if _premask_events(ra_i, dec_i, src_ra[j], src_dec[j], cutoff, ra_span[j]):
                n_candidates += 1

    event_rows = np.empty(n_candidates, dtype=np.intp)
    event_cols = np.empty(n_candidates, dtype=np.intp)
    distances = np.empty(n_candidates, dtype=np.float64)
    count = 0

    # A second pass. This time, we have the correct sized output arrays, so we can
    # filter events for each source, compute the angular distances, and write them
    # to the output arrays.
    for i in range(n_events):
        ra_i = ra[i]
        dec_i = dec[i]
        for j in range(n_src):
            if not _premask_events(ra_i, dec_i, src_ra[j], src_dec[j], cutoff, ra_span[j]):
                continue
            cos_dist = np.cos(ra_i - src_ra[j]) * cos_src_dec[j] * np.cos(dec_i) + sin_src_dec[
                j
            ] * np.sin(dec_i)
            d = np.arccos(min(max(cos_dist, -1.0), 1.0))
            if d < cutoff:
                event_rows[count] = i
                event_cols[count] = j
                distances[count] = d
                count += 1

    return event_rows[:count], event_cols[:count], distances[:count]


@njit(cache=True)
def _marginalize_ra(
    dec_true: float,
    alpha: float,
    beta: float,
    norm: float,
    angular_cutoff: float,
    signed_delta_dec_grid: npt.NDArray[np.float64],
    ra_grid: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Average the King PDF over RA for each signed declination offset.

    For each entry in signed_delta_dec_grid, computes:

        M(delta_dec) = (1 / pi) * integral_0^pi King(psi(dRA, dec_true + delta_dec, dec_true),
                                                     alpha, beta) d(dRA)

    which equals the average over [0, 2 pi] by the RA symmetry of the King
    distribution. Trapezoid quadrature is applied over the ra_grid nodes.
    Entries where dec_true + delta_dec falls outside [-pi/2, pi/2] return 0.

    Parameters
    ----------
    dec_true : float
        True source declination in radians.
    alpha : float
        King distribution alpha parameter (scale) in radians.
    beta : float
        King distribution beta parameter (tail weight, > 1).
    norm : float
        Precomputed normalization constant for this (alpha, beta, angular_cutoff).
    angular_cutoff : float
        Maximum angular separation in radians; King PDF is zero beyond this.
    signed_delta_dec_grid : ndarray
        Grid of dec_reco - dec_true offsets in radians.
    ra_grid : ndarray
        Right ascension integration nodes in radians, from 0 to at least the
        RA half-width of the angular cutoff.

    Returns
    -------
    ndarray
        RA-averaged PDF values in sr⁻¹, one per signed_delta_dec_grid entry.
    """
    n_delta_dec = len(signed_delta_dec_grid)
    result = np.zeros(n_delta_dec)

    for i in range(n_delta_dec):
        dec_reco = dec_true + signed_delta_dec_grid[i]
        if dec_reco > np.pi / 2.0 or dec_reco < -np.pi / 2.0:
            continue

        # Compute angular distances for all RA grid points at once; source at RA=0.
        psi = angular_distance(0.0, dec_true, ra_grid, dec_reco)
        pdf = np.zeros_like(psi)
        for j in range(len(ra_grid)):
            if psi[j] <= angular_cutoff:
                pdf[j] = norm * _unnormalized_pdf(psi[j], alpha, beta)

        # Average over [0, pi]; the PDF is zero past ra_grid[-1].
        result[i] = np.trapezoid(pdf, ra_grid) / np.pi

    return result


@njit(parallel=False, cache=True)
def _build_marginalized_grid(
    dec_true_grid: npt.NDArray[np.float64],
    alpha_grid: npt.NDArray[np.float64],
    beta_grid: npt.NDArray[np.float64],
    norm_grid: npt.NDArray[np.float64],
    angular_cutoff: float,
    signed_delta_dec_grid: npt.NDArray[np.float64],
    n_ra_bins: int,
) -> npt.NDArray[np.float64]:
    """
    Build the full 4D RA-averaged King PDF grid.

    Iterates over (dec_true, alpha, beta), calling _marginalize_ra for each
    triple and storing results in the output array. The dec_true axis could
    be parallelized with prange, but this needs to wait until after numba provides
    better support for limiting CPU usage.

    Parameters
    ----------
    dec_true_grid : ndarray, shape (n_dec,)
        Source declination grid points in radians.
    alpha_grid : ndarray, shape (n_alpha,)
        King alpha grid points in radians, ascending.
    beta_grid : ndarray, shape (n_beta,)
        King beta grid points.
    norm_grid : ndarray, shape (n_alpha, n_beta)
        Precomputed normalization constants for each (alpha, beta) pair.
    angular_cutoff : float
        Maximum angular separation in radians.
    signed_delta_dec_grid : ndarray, shape (n_delta_dec,)
        Grid of dec_reco - dec_true offsets in radians.
    n_ra_bins : int
        Number of asinh-spaced RA integration intervals per source, spanning
        the RA half-width of the angular cutoff.

    Returns
    -------
    ndarray, shape (n_dec, n_alpha, n_beta, n_delta_dec)
        RA-averaged PDF values on the full parameter grid.
    """
    n_dec = len(dec_true_grid)
    n_alpha = len(alpha_grid)
    n_beta = len(beta_grid)
    n_delta_dec = len(signed_delta_dec_grid)

    grid = np.zeros((n_dec, n_alpha, n_beta, n_delta_dec))
    for i in range(n_dec):
        ra_max = _ra_half_width(dec_true_grid[i], angular_cutoff)
        ra_scale = alpha_grid[0] / 2 / np.cos(dec_true_grid[i])
        ra_grid = ra_scale * np.sinh(np.linspace(0.0, np.arcsinh(ra_max / ra_scale), n_ra_bins + 1))
        for j in range(n_alpha):
            for k in range(n_beta):
                grid[i, j, k, :] = _marginalize_ra(
                    dec_true_grid[i],
                    alpha_grid[j],
                    beta_grid[k],
                    norm_grid[j, k],
                    angular_cutoff,
                    signed_delta_dec_grid,
                    ra_grid,
                )
    return grid


@njit(cache=True)
def _locate(axis: npt.NDArray[np.float64], x: float) -> tuple[int, float]:
    """Lower node index and weight of ``x`` on ``axis``; index -1 if outside."""
    if not axis[0] <= x <= axis[-1]:
        return -1, 0.0
    i = min(int(np.searchsorted(axis, x, side="right")) - 1, len(axis) - 2)
    return i, (x - axis[i]) / (axis[i + 1] - axis[i])


@njit(cache=True)
def _trilinear(
    grid: npt.NDArray[np.float64],
    rows: npt.NDArray[np.intp],
    x0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.floating],
    x2: npt.NDArray[np.floating],
    axis0: npt.NDArray[np.float64],
    axis1: npt.NDArray[np.float64],
    axis2: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Trilinear interpolation of ``grid[rows[n]]`` at ``(x0[n], x1[n], x2[n])``.

    Parameters
    ----------
    grid : ndarray, shape (n_rows, len(axis0), len(axis1), len(axis2))
        Values on the grid nodes.
    rows : ndarray of int, shape (n,)
        Row of ``grid`` for each query.
    x0, x1, x2 : ndarray, shape (n,)
        Query coordinates on ``axis0``, ``axis1`` and ``axis2``.
    axis0, axis1, axis2 : ndarray
        Ascending node coordinates, at least 2 each.

    Returns
    -------
    ndarray, shape (n,)
        Interpolated values; zero outside the axes.
    """
    result = np.zeros(len(rows))
    for n in range(len(rows)):
        i, wi = _locate(axis0, x0[n])
        j, wj = _locate(axis1, x1[n])
        k, wk = _locate(axis2, x2[n])
        if i < 0 or j < 0 or k < 0:
            continue
        g = grid[rows[n]]
        for di in range(2):
            for dj in range(2):
                for dk in range(2):
                    weight = (
                        (wi if di else 1 - wi) * (wj if dj else 1 - wj) * (wk if dk else 1 - wk)
                    )
                    result[n] += weight * g[i + di, j + dj, k + dk]
    return result
