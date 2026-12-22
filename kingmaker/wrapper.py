"""King spatial likelihood built on fitted or cached King parameters."""

from collections.abc import Sequence
from os.path import exists
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from .fitting import KingPSFFitter
from .pdf import KingPDF, MarginalizedKingPDF
from .utils import _bin_index, _pre_mask_and_distance


def _nearest_index(centers, values):
    """Index of the nearest center for each value."""
    if len(centers) == 1:
        return np.zeros(np.shape(values), dtype=np.intp)
    i = np.searchsorted(centers, values).clip(1, len(centers) - 1)
    return np.where(values - centers[i - 1] < centers[i] - values, i - 1, i)


class KingSpatialLikelihood:
    """
    King spatial PDF for likelihood analyses, with parameters fit once from signal MC.

    At construction, King alpha and beta are fit per parametrization bin,
    spectral index and source extension, or loaded from ``cache_name``. Per
    trial, :meth:`set_events` assigns each event its bin's parameters and
    precomputes sparse PDF matrices; :meth:`evaluate_pdf` and
    :meth:`evaluate_marginalized_pdf` interpolate them in spectral index.

    Parameters
    ----------
    signal_events : structured array or mapping of arrays
        Signal MC events with the fields listed in
        :class:`~kingmaker.fitting.KingPSFFitter`. Only used when fitting, not
        when parameters are loaded from ``cache_name``.
    parametrization_bins : dict
        Observable names mapped to a number of equal-probability bins (int) or
        explicit bin edges. Events passed to :meth:`set_events` need these fields.
    dpsi_nbins : int, optional
        Number of angular error bins in each fit. Default is 101.
    minimum_counts : int, optional
        Minimum number of events required to fit a bin. See
        :class:`~kingmaker.fitting.KingPSFFitter` for how other bins are
        filled. Default is 100.
    spectral_indices : sequence of float, optional
        Spectral indices to fit at, strictly increasing. Evaluation at other
        spectral indices within this range interpolates linearly. Default is
        (1.0, 2.0, 3.0, 4.0).
    angular_cutoff : float, optional
        Maximum event-source separation in radians for :meth:`evaluate_pdf`;
        the PDF is normalized within it. Fits always use pi. Default is pi.
    cache_parameters : bool, optional
        If True, load the fitted parameters from ``cache_name`` when it exists,
        otherwise fit and save them there. Default is True.
    cache_name : str, optional
        Path of the ``.npz`` parameter cache. Default is
        ``"./king_parameters_cache.npz"``.
    remove_weight_outliers : bool, optional
        If True, drop events with weights outside ``weight_outlier_percentiles``
        in each bin before fitting. Default is True.
    weight_outlier_percentiles : tuple of float, optional
        Range of weight percentiles (0-100) kept in each bin, by sorted index
        rather than cumulative weight. Default is (0, 95).
    weight_field : str or None, optional
        Field name for oneweight. If None, events are weighted equally.
        Default is ``"ow"``.
    true_ra_name : str, optional
        Field name of the true right ascension in radians. Default is ``"trueRa"``.
    true_dec_name : str, optional
        Field name of the true declination in radians. Default is ``"trueDec"``.
    true_energy_name : str, optional
        Field name of the true energy. Default is ``"trueE"``.
    enable_marginalization : bool, optional
        If True, build a :class:`~kingmaker.pdf.MarginalizedKingPDF` for
        :meth:`evaluate_marginalized_pdf`. Default is False.
    marginalization_source_decs : ndarray, optional
        Source declinations in radians. Required if ``enable_marginalization``
        is True, and must match the ``source_decs`` passed to :meth:`set_events`.
    marginalization_angular_cutoff : float, optional
        Angular cutoff in radians for the marginalized PDF. Defaults to
        ``angular_cutoff``.
    marginalization_points_alpha : ndarray, optional
        Alpha grid points in radians for the marginalized PDF. Default is that
        of :class:`~kingmaker.pdf.MarginalizedKingPDF`.
    marginalization_points_beta : ndarray, optional
        Beta grid points for the marginalized PDF. Default is that of
        :class:`~kingmaker.pdf.MarginalizedKingPDF`.
    marginalization_n_signed_delta_dec : int, optional
        Number of declination-offset grid points for the marginalized PDF.
        Default is 200.
    marginalization_n_ra_bins : int, optional
        Number of RA integration intervals for the marginalized PDF. Default
        is 100.
    extension_grid : ndarray, optional
        Source extensions (Gaussian sigma) in radians to fit at. Sources in
        :meth:`set_events` use the nearest value. Default is [0.0], a point
        source, or the cached grid.
    bin_with_weights : bool, optional
        If True, integer bin specifications use signal-weighted percentiles.
        Default is False.
    verbose : bool, optional
        Print fit progress. Default is True.

    Raises
    ------
    ValueError
        If ``angular_cutoff`` or ``marginalization_angular_cutoff`` is not in
        (0, pi], ``spectral_indices`` is not strictly increasing, the cache at
        ``cache_name`` does not match the requested ``parametrization_bins``,
        ``spectral_indices``, ``extension_grid`` or ``bin_with_weights``
        (delete it and refit), or ``enable_marginalization`` is True without
        ``marginalization_source_decs``.
    """

    # Configuration parameters
    parametrization_bins: dict[str, npt.NDArray[np.floating]]
    spectral_indices: npt.NDArray[np.floating]

    king_pdf: KingPDF

    # Marginalized PDF (optional — enabled by passing marg_source_decs to __init__)
    mkpdf: MarginalizedKingPDF | None
    _marg_source_decs: npt.NDArray[np.floating]
    _marg_matrices: list[csr_array]

    # Source-level information
    source_ras: npt.NDArray[Any] | None = None
    source_decs: npt.NDArray[Any] | None = None
    source_extensions: npt.NDArray[Any] | None = None

    # Have some place to cache the per-event information so we don't need to
    # recalculate it every time we evaluate the PDF.
    events: Any | None = None
    event_distances: npt.NDArray[np.floating] | list[float]
    _pdf_matrices: list[csr_array]

    def __init__(
        self,
        signal_events: npt.NDArray[Any],
        parametrization_bins: dict[str, int | list | tuple | npt.NDArray],
        dpsi_nbins: int = 101,
        minimum_counts: int = 100,
        spectral_indices: Sequence[float] | npt.NDArray[np.floating] = (1.0, 2.0, 3.0, 4.0),
        angular_cutoff: float = np.pi,
        cache_parameters: bool = True,
        cache_name: str = "./king_parameters_cache.npz",
        remove_weight_outliers=True,
        weight_outlier_percentiles=(0, 95),
        weight_field: str | None = "ow",
        true_ra_name: str = "trueRa",
        true_dec_name: str = "trueDec",
        true_energy_name: str = "trueE",
        enable_marginalization: bool = False,
        marginalization_source_decs: npt.NDArray[np.floating] | None = None,
        marginalization_angular_cutoff: float | None = None,
        marginalization_points_alpha: npt.NDArray[np.floating] | None = None,
        marginalization_points_beta: npt.NDArray[np.floating] | None = None,
        marginalization_n_signed_delta_dec: int = 200,
        marginalization_n_ra_bins: int = 100,
        extension_grid: npt.NDArray[np.floating] | None = None,
        bin_with_weights: bool = False,
        verbose: bool = True,
    ):
        # Store some of the configuration parameters for this instance.
        # Note that we don't need to store the signal events, dpsi_nbins,
        # or minimum counts since they're only necessary for fitting during
        # initialization and not for later evaluation. We'll also be storing
        # the parametrization bins later, since the user may have simply
        # passed in a number of bins instead of actual bin edges.
        self.spectral_indices = np.atleast_1d(spectral_indices)
        if np.any(np.diff(self.spectral_indices) <= 0):
            raise ValueError(
                f"spectral_indices {self.spectral_indices} must be strictly increasing."
            )

        # Instantiate the PDF object.
        self.king_pdf = KingPDF(angular_cutoff=angular_cutoff)

        # Set some default values for the event-level parameters.
        self.event_distances = []
        self._pdf_matrices: list[csr_array] = []

        # Obtain the King distribution parameters for all bins. If we're caching parameters
        # and a cache file exists, load from the cache instead of fitting. Otherwise,
        # run the fitter and potentially cache the results. When running the fitter,
        # angular_cutoff is set to pi so every bin's full angular error distribution is fit.
        fitted_parameters: dict[str, npt.NDArray[np.floating]] = {}
        if cache_parameters and (cache_name is not None) and exists(cache_name):
            fitted_parameters_npz = np.load(cache_name, allow_pickle=True)
            for key in fitted_parameters_npz.files:
                fitted_parameters[key] = fitted_parameters_npz[key]
        else:
            fitter = KingPSFFitter(
                signal_events=signal_events,
                parametrization_bins=parametrization_bins,
                dpsi_nbins=dpsi_nbins,
                minimum_counts=minimum_counts,
                spectral_indices=spectral_indices,
                angular_cutoff=np.pi,
                remove_weight_outliers=remove_weight_outliers,
                weight_outlier_percentiles=weight_outlier_percentiles,
                weight_field=weight_field,
                true_ra_name=true_ra_name,
                true_dec_name=true_dec_name,
                true_energy_name=true_energy_name,
                extension_grid=extension_grid,
                bin_with_weights=bin_with_weights,
            )
            fitted_parameters = fitter.fit_all_bins(verbose=verbose)
            if cache_parameters and (cache_name is not None):
                np.savez(cache_name, **fitted_parameters)  # type: ignore[arg-type]

        # Store the fitted parameters and bins for later interpolation during PDF evaluation.
        # A dict, or a 0-d object array from a cache.
        self.parametrization_bins = np.asarray(fitted_parameters["parametrization_bins"]).item()

        self.keys = list(self.parametrization_bins.keys())

        # Extension grid (bin-center-style values, nearest-snapped per source).
        if "extension_grid" not in fitted_parameters:
            raise ValueError(f"Cache {cache_name!r} has no extension_grid. Delete it and refit.")
        self.extension_grid = np.atleast_1d(fitted_parameters["extension_grid"]).astype(np.float64)
        if (
            self.extension_grid.ndim != 1
            or self.extension_grid.size == 0
            or not np.all(np.isfinite(self.extension_grid))
            or np.any(self.extension_grid < 0)
        ):
            raise ValueError(
                "extension_grid must be a 1-D, finite, non-empty, non-negative array of radians."
            )
        if np.any(np.diff(self.extension_grid) < 0):
            raise ValueError(f"Cache {cache_name!r} extension_grid is not sorted.")
        if extension_grid is not None:
            requested = np.sort(np.atleast_1d(np.asarray(extension_grid, dtype=np.float64)))
            if requested.shape != self.extension_grid.shape or not np.allclose(
                requested, self.extension_grid
            ):
                raise ValueError(
                    f"Cache {cache_name!r} has extension_grid {self.extension_grid}, "
                    f"not {requested}. Delete it and refit."
                )

        # And grab the fitted alpha/beta arrays, shape (n_extension, n_gamma, *bins).
        self.alpha_values = fitted_parameters["alpha"]
        self.beta_values = fitted_parameters["beta"]
        n_ext = len(self.extension_grid)
        if self.alpha_values.shape[0] != n_ext or self.beta_values.shape[0] != n_ext:
            raise ValueError(
                "Cached alpha/beta first axis must match extension_grid length. Delete the cache and refit."
            )
        expected_ndim = 2 + len(self.parametrization_bins)
        if self.alpha_values.ndim != expected_ndim or self.beta_values.ndim != expected_ndim:
            raise ValueError(
                f"Cached alpha/beta have {self.alpha_values.ndim} dimensions, expected "
                f"{expected_ndim} (extension, gamma, *bins). Delete {cache_name!r} and refit."
            )
        cached_gammas = fitted_parameters.get("spectral_indices")
        if cached_gammas is None or not np.array_equal(cached_gammas, self.spectral_indices):
            raise ValueError(
                f"Cache {cache_name!r} has spectral_indices {cached_gammas}, "
                f"not {self.spectral_indices}. Delete it and refit."
            )
        if self.keys != list(parametrization_bins):
            raise ValueError(
                f"Cache {cache_name!r} has parametrization_bins keys {self.keys}, "
                f"not {list(parametrization_bins)}. Delete it and refit."
            )
        if "requested_bin_counts" not in fitted_parameters:
            raise ValueError(
                f"Cache {cache_name!r} has no requested_bin_counts. Delete it and refit."
            )
        cached_counts = fitted_parameters["requested_bin_counts"]
        for i, (key, spec) in enumerate(parametrization_bins.items()):
            cached_edges = self.parametrization_bins[key]
            if isinstance(spec, (int, np.integer)):
                mismatch = cached_counts[i] != spec
            else:
                mismatch = np.shape(spec) != cached_edges.shape or not np.allclose(
                    spec, cached_edges
                )
            if mismatch:
                raise ValueError(
                    f"Cache {cache_name!r} has {key} edges {cached_edges}, not {spec}. "
                    "Delete it and refit."
                )
        if "bin_with_weights" not in fitted_parameters:
            raise ValueError(f"Cache {cache_name!r} has no bin_with_weights. Delete it and refit.")
        if bool(fitted_parameters["bin_with_weights"]) != bin_with_weights:
            raise ValueError(
                f"Cache {cache_name!r} has bin_with_weights={not bin_with_weights}. "
                "Delete it and refit."
            )

        # Precompute the normalization constant for every (gamma, bin) combination
        # on the fitted grid once at init. set_events looks up per-event norms from
        # this array using the same bin indices as alpha/beta.
        self.norm_values = self.king_pdf.norm(self.alpha_values, self.beta_values)

        # Optionally build the RA-marginalized PDF for signal-subtraction likelihoods.
        self.mkpdf = None
        self._marg_source_decs = np.empty(0)
        self._marg_matrices = []
        if enable_marginalization:
            if marginalization_source_decs is None:
                raise ValueError(
                    "enable_marginalization=True requires marginalization_source_decs."
                )
            self._marg_source_decs = np.asarray(marginalization_source_decs, dtype=np.float64)
            cutoff = (
                marginalization_angular_cutoff
                if marginalization_angular_cutoff is not None
                else angular_cutoff
            )
            kwargs: dict[str, Any] = {}
            if marginalization_points_alpha is not None:
                kwargs["points_alpha"] = marginalization_points_alpha
            if marginalization_points_beta is not None:
                kwargs["points_beta"] = marginalization_points_beta
            self.mkpdf = MarginalizedKingPDF(
                source_declination=self._marg_source_decs,
                angular_cutoff=cutoff,
                n_signed_delta_dec=marginalization_n_signed_delta_dec,
                n_ra_bins=marginalization_n_ra_bins,
                **kwargs,
            )

    def _events_match(self, events: npt.NDArray[Any]) -> bool:
        """True if ``events`` has the positions last passed to :meth:`set_events`."""
        if self.events is None:
            return False
        if events is None or events is self.events:
            return True
        return bool(
            len(self.events) == len(events)
            and np.array_equal(self.events["ra"], events["ra"])
            and np.array_equal(self.events["dec"], events["dec"])
        )

    def _sources_match(
        self,
        source_ras: npt.NDArray[Any] | None,
        source_decs: npt.NDArray[Any] | None,
        source_extensions: npt.NDArray[Any] | None = None,
    ) -> bool:
        if self.source_ras is None:
            return False
        if self.source_decs is None:
            return False
        if source_ras is None:
            return True
        if source_decs is None:
            return True
        if len(self.source_ras) != len(source_ras):
            return False
        if len(self.source_decs) != len(source_decs):
            return False
        expected_ext = (
            np.zeros(len(source_ras), dtype=np.float64)
            if source_extensions is None
            else np.asarray(source_extensions, dtype=np.float64)
        )
        if self.source_extensions is None or not np.array_equal(
            self.source_extensions, expected_ext
        ):
            return False
        return np.array_equal(self.source_ras, source_ras) and np.array_equal(
            self.source_decs, source_decs
        )

    def set_events(
        self,
        events: npt.NDArray[Any],
        source_ras: npt.NDArray[np.floating] | None,
        source_decs: npt.NDArray[np.floating] | None,
        source_extensions: npt.NDArray[np.floating] | None = None,
    ) -> None:
        """
        Cache per-event King PDF values for each spectral index ahead of a call
        to :meth:`evaluate_pdf`.

        For each event, the parametrization bin containing it is looked up to obtain
        per-event alpha/beta parameters, the angular distance to the source is
        computed, and the King PDF is evaluated and cached for every spectral
        index in ``spectral_indices``. This must be called before
        :meth:`evaluate_pdf`. Calling it again with the same ``events``,
        ``source_ras``, ``source_decs``, and ``source_extensions`` as the
        previous call is a cheap no-op, so it is safe to call once per trial
        without checking first.

        Parameters
        ----------
        events : structured array
            Data events to evaluate. Must contain ``ra`` and ``dec`` fields
            (reconstructed equatorial coordinates, in radians) plus any fields
            referenced by ``parametrization_bins``.
        source_ras : ndarray
            Source right ascension(s) in radians.
        source_decs : ndarray
            Source declination(s) in radians. Must have the same length as
            ``source_ras``.
        source_extensions : ndarray, optional
            Source extension widths (Gaussian sigma) in radians, nearest-snapped
            to the fitted ``extension_grid`` and within its range. Defaults to
            zero (point source) for every source.

        Raises
        ------
        ValueError
            If ``source_ras``/``source_decs`` are missing or differ in length,
            ``source_extensions`` has the wrong length or lies outside
            ``extension_grid``, or ``source_decs`` differ from
            ``marginalization_source_decs``.
        """
        if self._events_match(events) and self._sources_match(
            source_ras, source_decs, source_extensions
        ):
            return

        if (source_ras is None) and (source_decs is None):
            raise ValueError(
                "No source_ras and source_decs were provided to the set_events function."
            )
        if (source_ras is None or source_decs is None) or (len(source_ras) != len(source_decs)):
            raise ValueError(
                "The number of source_ras and source_decs must match. Please ensure "
                "that these arrays have the same length when passing into set_events."
            )

        source_extensions = (
            np.zeros(len(source_ras))
            if source_extensions is None
            else np.asarray(source_extensions, dtype=np.float64)
        )
        if len(source_extensions) != len(source_ras):
            raise ValueError(
                "source_extensions must have the same length as source_ras and source_decs."
            )
        lo, hi = self.extension_grid[[0, -1]]
        if np.any(~np.isfinite(source_extensions)) or np.any(
            (source_extensions < lo - 1e-9) | (source_extensions > hi + 1e-9)
        ):
            raise ValueError(
                f"source_extensions must be finite and lie within extension_grid [{lo}, {hi}]."
            )
        if self.mkpdf is not None and (
            self._marg_source_decs.shape != np.shape(source_decs)
            or not np.allclose(self._marg_source_decs, source_decs)
        ):
            raise ValueError(
                "marginalization_source_decs must match the source_decs passed to set_events."
            )

        self.events = None
        self.source_ras = source_ras
        self.source_decs = source_decs
        self.source_extensions = source_extensions
        ext_idx_per_source = _nearest_index(self.extension_grid, source_extensions)

        # Calculate the (event, source) angular distances via a single compiled
        # pass that pre-filters on a dec/RA bounding box before the exact distance,
        # returning only the (event, source) pairs within the cutoff.
        cutoff = self.king_pdf.angular_cutoff
        n_sources = len(source_ras)
        event_rows, event_cols, self.event_distances = _pre_mask_and_distance(
            events["ra"], events["dec"], source_ras, source_decs, cutoff
        )
        ext_idx_pairs = ext_idx_per_source[event_cols]

        # alpha/beta/norm are looked up once per event (they don't depend on
        # source), so event_mask is the per-event OR across sources, and each
        # (event, source) pair is mapped back to its position in those arrays.
        self.event_mask = np.zeros(len(events), dtype=bool)
        self.event_mask[event_rows] = True
        masked_position = np.empty(len(events), dtype=np.intp)
        masked_position[self.event_mask] = np.arange(self.event_mask.sum())
        pair_position = masked_position[event_rows]

        # event_rows/event_cols come out of _pre_mask_and_distance already in
        # canonical CSR order (rows non-decreasing, columns increasing within a
        # row), so we can set up the right structure for the pdf matrices'
        # sparse array below now.
        indptr = np.zeros(len(events) + 1, dtype=np.intp)
        np.cumsum(np.bincount(event_rows, minlength=len(events)), out=indptr[1:])

        all_alpha, all_beta, all_norm = self._lookup_event_grid(events, self.event_mask)
        self._pdf_matrices = []
        for i in range(len(self.spectral_indices)):
            # Evaluate the King PDF directly using the precomputed per-bin norm.
            # alpha/beta come from the fitted grid (validated at fit time) and
            # event_distances are already within angular_cutoff by construction.
            values = self.king_pdf.pdf_from_norm(
                self.event_distances,
                all_alpha[ext_idx_pairs, i, pair_position],
                all_beta[ext_idx_pairs, i, pair_position],
                all_norm[ext_idx_pairs, i, pair_position],
            )
            self._pdf_matrices.append(
                csr_array(
                    (values, event_cols, indptr),
                    shape=(len(events), n_sources),
                    dtype=np.float64,
                )
            )

        if self.mkpdf is not None:
            all_alpha_full, all_beta_full, _ = self._lookup_event_grid(events)

            unique_ext = np.unique(ext_idx_per_source)
            group_source_idx = [np.flatnonzero(ext_idx_per_source == e) for e in unique_ext]
            # Same sparsity for every gamma.
            group_masks: list[csr_array | None] = [None] * len(unique_ext)

            self._marg_matrices = []
            for i in range(len(self.spectral_indices)):
                data_parts, row_parts, col_parts = [], [], []
                for g, (ext_idx, source_idx) in enumerate(zip(unique_ext, group_source_idx)):
                    mat = self.mkpdf.evaluate(
                        self._marg_source_decs[source_idx],
                        events["dec"],
                        all_alpha_full[ext_idx, i],
                        all_beta_full[ext_idx, i],
                        mask=group_masks[g],
                    )
                    if group_masks[g] is None:
                        group_masks[g] = mat
                    coo = mat.tocoo()
                    data_parts.append(coo.data)
                    row_parts.append(coo.row)
                    col_parts.append(source_idx[coo.col])
                self._marg_matrices.append(
                    csr_array(
                        (
                            np.concatenate(data_parts),
                            (np.concatenate(row_parts), np.concatenate(col_parts)),
                        ),
                        shape=(len(events), len(self._marg_source_decs)),
                        dtype=np.float64,
                    )
                )
        self.events = events
        return

    def _lookup_event_grid(self, events, mask=slice(None)):
        """
        Fitted alpha, beta and norm for the events selected by ``mask``,
        each of shape (n_extension, n_gamma, n_selected).
        """
        event_indices = tuple(
            _bin_index(self.parametrization_bins[key], events[key][mask]) for key in self.keys
        )
        idx = (slice(None), slice(None), *event_indices)
        return self.alpha_values[idx], self.beta_values[idx], self.norm_values[idx]

    def get_alpha_beta(self, events, extension_index: int = 0):
        """
        Look up fitted alpha/beta parameters from the bin containing each event.

        Parameters
        ----------
        events : structured array
            Events to look up. Must contain the fields referenced by
            ``parametrization_bins``.
        extension_index : int, optional
            Index into ``extension_grid``. Default is 0.

        Returns
        -------
        alpha : ndarray, shape (n_gamma, n_events)
            Fitted alpha values for each spectral index and event.
        beta : ndarray, shape (n_gamma, n_events)
            Fitted beta values for each spectral index and event.
        """
        alpha, beta, _ = self._lookup_event_grid(events)
        return alpha[extension_index], beta[extension_index]

    def _gamma_bracket(self, gamma: float) -> tuple[int, int, float]:
        """Indices of the spectral indices bracketing ``gamma`` and its interpolation weight."""
        indices = self.spectral_indices
        if not indices[0] <= gamma <= indices[-1]:
            raise ValueError(
                f"gamma={gamma} is outside the fitted spectral_indices "
                f"[{indices[0]}, {indices[-1]}]."
            )
        hi = int(np.searchsorted(indices, gamma))
        if indices[hi] == gamma:
            return hi, hi, 0.0
        lo = hi - 1
        return lo, hi, float((gamma - indices[lo]) / (indices[hi] - indices[lo]))

    def get_alpha_beta_gamma(self, gamma, events=None, alpha=None, beta=None, extension_index=0):
        """
        Get alpha/beta at a given spectral index, interpolating if necessary.

        If ``gamma`` matches one of the spectral indices the parameters were
        fit at, the stored values are returned directly. Otherwise, alpha and
        beta are linearly interpolated between the two bracketing spectral
        indices.

        Parameters
        ----------
        gamma : float
            Spectral index at which to evaluate alpha/beta. Must lie within
            the range of ``spectral_indices``.
        events : structured array, optional
            Events to look up alpha/beta for via :meth:`get_alpha_beta`. Only
            used if ``alpha``/``beta`` are not already provided.
        alpha : ndarray, optional
            Pre-computed alpha values for all spectral indices, e.g. from
            :meth:`get_alpha_beta`. If provided, ``events`` is ignored.
        beta : ndarray, optional
            Pre-computed beta values for all spectral indices, matching
            ``alpha``.
        extension_index : int, optional
            Index into ``extension_grid`` used with ``events``. Default is 0.

        Returns
        -------
        alpha_gamma : ndarray or float
            Alpha value(s) at the requested spectral index.
        beta_gamma : ndarray or float
            Beta value(s) at the requested spectral index.

        Raises
        ------
        ValueError
            If ``gamma`` is outside the range of ``spectral_indices``, neither
            ``events`` nor ``alpha`` is given, or ``alpha`` and ``beta`` differ
            in length.
        """
        if alpha is None:
            if events is None:
                raise ValueError("Pass either events or alpha and beta.")
            alpha, beta = self.get_alpha_beta(events, extension_index)
        if beta is None or len(alpha) != len(beta):
            raise ValueError("alpha and beta must be given together with the same length.")

        i, j, t = self._gamma_bracket(gamma)
        return (1 - t) * alpha[i] + t * alpha[j], (1 - t) * beta[i] + t * beta[j]

    def evaluate_pdf(self, events: npt.NDArray[Any], gamma: float = 2) -> csr_array:
        """
        Evaluate the King PDF at each event's position for a given spectral index.

        Uses the sparse PDF matrices cached by the most recent call to
        :meth:`set_events`, interpolating over spectral index as needed via a
        scalar lerp on the underlying ``.data`` arrays — O(nnz) and cache-warm.

        Parameters
        ----------
        events : structured array
            Data events to evaluate. Must be the same events most recently
            passed to :meth:`set_events`.
        gamma : float, optional
            Spectral index at which to evaluate the PDF. Default is 2.0.
            Interpolated between the bracketing values in ``spectral_indices``
            if not an exact match.

        Returns
        -------
        csr_array, shape (n_events, n_sources)
            Sparse PDF matrix. Nonzero entries hold the King PDF value
            (probability/steradian) for each (event, source) pair within the
            angular cutoff; pairs outside the cutoff are implicitly zero.

        Raises
        ------
        RuntimeError
            If ``events`` does not match the events passed to the most recent
            call to :meth:`set_events`.
        ValueError
            If ``gamma`` is outside the range of ``spectral_indices``.
        """
        if not self._events_match(events):
            raise RuntimeError(
                "The events provided to evaluate_pdf do not match the events that were used to calculate the per-event parameters."
                " Please ensure that you call set_events with the same events that you later pass into evaluate_pdf."
            )

        i, j, t = self._gamma_bracket(gamma)
        lo = self._pdf_matrices[i]
        hi = self._pdf_matrices[j]
        # lo and hi share sparsity.
        data = (1.0 - t) * lo.data + t * hi.data
        return csr_array((data, lo.indices, lo.indptr), shape=lo.shape, copy=False)

    def evaluate_marginalized_pdf(self, events: npt.NDArray[Any], gamma: float = 2) -> csr_array:
        """
        Evaluate the RA-averaged King PDF (sr⁻¹) for all (event, source) pairs.

        Returns a sparse ``(n_events, n_sources)`` matrix whose nonzero entries
        are the signal-subtraction PDF values at the requested spectral index.
        The result is obtained by linearly interpolating the precomputed sparse
        matrices from :meth:`set_events` directly on their underlying ``.data``
        arrays — both bracketing matrices share the same sparsity structure, so
        element-wise interpolation is valid and O(nnz).

        Must be called after :meth:`set_events` with the same ``events`` array.
        Requires ``enable_marginalization=True`` at construction.

        Parameters
        ----------
        events : structured array
            Data events. Must match the events passed to the most recent
            :meth:`set_events` call.
        gamma : float, optional
            Spectral index at which to evaluate. Interpolated between the two
            nearest values in ``spectral_indices``. Default is 2.0.

        Returns
        -------
        csr_array, shape (n_events, n_sources)
            Sparse marginalized PDF matrix. Pairs beyond the marginalization
            angular cutoff are not stored.

        Raises
        ------
        RuntimeError
            If marginalization was not enabled at construction, if
            :meth:`set_events` has not been called, or if ``events`` does not
            match the cached event set.
        ValueError
            If ``gamma`` is outside the range of ``spectral_indices``.
        """
        if self.mkpdf is None:
            raise RuntimeError(
                "Marginalized PDF evaluation requires enable_marginalization=True "
                "and marginalization_source_decs to be set at construction."
            )
        if not self._events_match(events):
            raise RuntimeError(
                "The events provided to evaluate_marginalized_pdf do not match "
                "the events passed to the most recent set_events call."
            )
        if not self._marg_matrices:
            raise RuntimeError("No marginalized PDF matrices are cached. Call set_events first.")

        i, j, t = self._gamma_bracket(gamma)
        lo = self._marg_matrices[i]
        hi = self._marg_matrices[j]
        # lo and hi share sparsity.
        data = (1.0 - t) * lo.data + t * hi.data
        return csr_array((data, lo.indices, lo.indptr), shape=lo.shape, copy=False)
