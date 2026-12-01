from ast import literal_eval
from datetime import datetime
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import warnings
from scipy.stats import chi2
from tqdm import tqdm

from typing import Any, Optional, Union
from typing_extensions import Self

from ..core.app import Core
from ..core.utils.dates import add_delta, ts_from_delta, ts_to_delta
from ..core.utils.helpers import format_number
from ..core.utils.stat import LocalKernelEstimator, Kernel
from ..core.utils.dataviz import (
    build_color_seq_map, create_figure, get_color, get_df_styler, get_params, get_text_color,
    plot_figure, plot_series, print_styler, set_note, set_num_locator,
    set_title, table_styles
)

from .mtypes import DROP_MTYPES, MTYPE_WEIGHTS
from .utils import normal_update, party_roots
from .data import (
    get_event_dates, get_event_params, get_event_series, get_poll_series, get_parties, get_pollsters,
    get_house_effects, get_scopes
)
from .utils import (
    build_blocks, group_results, norm_range, party_entries
)

def published_seats(
    scope: str,
    event_date: str,
    names: list[str],
    drange: Optional[tuple[int, int] | int] = None,
    drop_mtypes: Optional[list[str]] = None
) -> dict:
    """
    Seat projections published with the polls of an election cycle: the pollsters' own figures, read by the
    loader from the polling tables (`seats_min` and `seats_max` metrics of `get_poll_series`).

    Parameters
    ----------
    scope : str
        Scope of the election event.
    event_date : str
        Date of the election event (`YYYY-MM-DD`); the cycle is the one that ends in it.
    names : list of str
        Party names to keep.
    drange : tuple of int or int, optional
        Days range of the polls, as in `Forecaster`; `None` keeps every poll of the cycle.
    drop_mtypes : list of str, optional
        Methodology types to drop, as in `Forecaster`; `None` keeps every poll.

    Returns
    -------
    dict
        ``{(date, pollster_id, sponsor_id): {party: [min, max]}}`` with the date as ``YYYY-MM-DD`` and the seats
        as integers, only for the polls and the parties of `names` with a projection (a party with a minimum but
        no maximum repeats the minimum); empty when no poll has one.
    """
    frames = {}
    for metric in ('seats_min', 'seats_max'):
        frames[metric] = get_poll_series(
            scope=scope,
            event_dates=[event_date],
            drange=drange,
            drop_mtypes=drop_mtypes,
            metric=metric
        ).set_index(['date', 'pollster_id', 'sponsor_id'])

    lo, hi = frames['seats_min'], frames['seats_max']
    names = [n for n in names if n in lo.columns]
    out = {}
    for key, row in lo.iterrows():
        upper = hi.loc[key] if key in hi.index else None
        seats = {}
        for name in names:
            if pd.notnull(row.get(name)):
                top = upper.get(name) if upper is not None else None
                seats[name] = [int(row[name]), int(top) if pd.notnull(top) else int(row[name])]
        if seats:
            date, pollster_id, sponsor_id = key
            out[(pd.Timestamp(date).strftime('%Y-%m-%d'), int(pollster_id), int(sponsor_id))] = seats

    return out


def check_rating_exponent(value: Any) -> float:
    """
    Validate the exponent of the rating weight of the polls (`Forecaster`, `Simulator`).

    Parameters
    ----------
    value : Any
        Exponent applied to `weight_rating` (1 keeps it, 0 makes every poll weigh the same): a number or a value
        `float()` accepts; booleans are rejected.

    Returns
    -------
    float
        The exponent as a float.

    Raises
    ------
    ValueError
        If it is not a finite number greater than or equal to 0.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('rating_exponent: expected a finite number >= 0')
    try:
        exponent = float(value)
    except (TypeError, ValueError):
        exponent = float('nan')
    if not np.isfinite(exponent) or exponent < 0:
        raise ValueError('rating_exponent: expected a finite number >= 0')
    return exponent


def check_mtype_weights(value: Any) -> dict[str, float]:
    """
    Validate the weight factors of the methodology types of the polls (`Forecaster`, `Simulator`).

    Parameters
    ----------
    value : Any
        ``{mtype: factor}``: the factor that multiplies the weight of the polls of each type in the average.
        `None` takes those of the model (`MTYPE_WEIGHTS`); an empty dict discounts no type.

    Returns
    -------
    dict
        A new dict with the factors as floats.

    Raises
    ------
    ValueError
        If it is not a dict whose values are finite numbers greater than or equal to 0 (booleans are rejected).
    """
    if value is None:
        return dict(MTYPE_WEIGHTS)
    message = 'mtype_weights: expected a dict of finite numbers >= 0'
    if not isinstance(value, dict):
        raise ValueError(message)
    out = {}
    for mtype, factor in value.items():
        if isinstance(factor, (bool, np.bool_)):
            raise ValueError(message)
        try:
            factor = float(factor)
        except (TypeError, ValueError):
            raise ValueError(message) from None
        if not np.isfinite(factor) or factor < 0:
            raise ValueError(message)
        out[mtype] = factor
    return out


class NoPollsError(ValueError):
    """The event has no polls, so there is nothing to forecast (a `ValueError`, so existing callers keep working)."""


class Forecaster(Core):

    def __init__(
        self,
        scope: str,
        event_date: str,
        drop_mtypes: Optional[list[str]] = list(DROP_MTYPES),
        drop_ctypes: Optional[list[str]] = ['wban', 'exit'],
        drange: Optional[tuple[int, int] | int] = None,
        alpha: float = 0.05,
        bmap: Optional[dict[str, Any] | str] = None,
        reg_params: Optional[dict[str, Any]] = None,
        house_effects: bool = False,
        he_params: Optional[dict[str, Any]] = None,
        dispersion: bool = True,
        disp_params: Optional[dict[str, Any]] = None,
        weight_ratings: Optional[Union[pd.Series, str]] = None,
        weight_overrides: Optional[pd.DataFrame] = None,
        rating_exponent: float = 1.0,
        mtype_weights: Optional[dict[str, float]] = None,
        verbose: int = 0,
        path: Optional[str] = None,
        event_params: Optional[dict] = None
    ) -> None:
        """
        Polls corresponding to a single election event.

        Parameters
        ----------
        scope : str
            Scope of the election event.
        event_date : str
            Date of the election event.
        drop_mtypes : list of str, optional
            Drop the polls published by pollsters whose methodology type is in the list.
        drop_ctypes : list of str, optional
            Poll contexts left out: `wban` (published abroad during the electoral ban) and `exit` polls. The default
            makes explicit what the horizon and the freeze guaranteed; `None` or empty keeps every context.
        drange : tuple of int or int, optional
            Only the polls published within the specified days range before the event will be included.
            If an integer is provided, it will be converted to (`drange`, None), meaning that only polls published
            more than `drange` days before the event will be included.
            If `None`, all the polls will be included.
        alpha : float, optional
            Confidence interval.
        bmap : dict or str, optional
            A dictionary mapping the parties and blocks to be included in the analysis.
            Instead of analizing the results of each party individually, we might want to group them into blocks.
            If a string is provided, it will select the corresponding map from the event params.
            If `None`, all the parties will be independently analized.

            Examples:
            {
                'PSOE': 'PSOE',
                'PP': 'PP'
            } -> Only the most relevant parties.
            {
                'Derecha': ['PP', 'VOX', 'Cs'],
                'Izquierda': ['PSOE', 'UP', 'SUMAR', 'MP'],
                'Separatistas': ['ERC', 'JxCat', 'EHB', 'CUP'],
                'Regionalistas': ['PNV', 'CC', 'BNG', 'PRC', 'TE', 'EV', 'UPN']
            } -> Main blocks of parties.
            {
                'PP': 'PP',
                'PSOE': 'PSOE',
                'VOX': 'VOX',
                'SUMAR': ['SUMAR', 'UP', 'MP']
            } -> Includes a coalition block that aggregates the results of several parties.
        reg_params : dict of str, optional
            Parameters for the regression estimator, plus `field_days` (the closeness of each poll measured over
            the days of its fieldwork, on by default; read by the Forecaster, see `set_reg_params`).
            If `None`, the default parameters will be used.
        house_effects : bool, optional
            Estimate the house effect of each pollster on each series (backfitting against the average, with a
            prior from its past elections) and subtract it from its polls before averaging. See `fit_house_effects`.
        he_params : dict, optional
            Parameters of the house effects estimation, see `set_he_params`.
        dispersion : bool, optional
            Weigh the polls of each pollster by its effective sample: the sample size its polls would have if
            their dispersion around the average were pure sampling error. A pollster whose published figures
            swing more than its samples allow counts less, never more (M12); one whose figures swing less than its
            samples allow (herding) also counts less (M13, `disp_params['herding']`). See `fit_dispersion`.
        disp_params : dict, optional
            Parameters of the dispersion measure, see `set_disp_params`.
        weight_ratings : pd.Series or 'flat', optional
            For the backtest. `'flat'` gives every poll `weight_rating = 1` (no rating at all: the reference
            of the rating validation); the official results are not touched.
            Otherwise, the `weight_rating` of each pollster in each election, indexed by
            (`event_date`, `pollster_id`), recomputed in memory (`backtest.rating_overrides`). It replaces the
            `weight_rating` stored with the polls: the rating of each poll is the one of its own `event_date`,
            computed with previous elections only (it does not look into the future). Polls of a pollster
            missing from the index keep no rating and fall back to the quality prior, as usual.
        weight_overrides : pd.DataFrame, optional
            Weights of the polls recomputed in memory (e.g. `Computer.reweight` with other parameters), indexed by
            (`date`, `pollster_id`, `sponsor_id`), with any of the `weight_over`, `weight_sample` and
            `weight_rating` columns. They replace those columns in the matching polls before the weight of each
            poll is computed (see `apply_weight_overrides`); the other polls, and the official results, keep their
            stored weights. `None` (default) uses the stored ones.
        rating_exponent : float, optional
            Exponent of the rating weight of each poll (finite, >= 0, see `check_rating_exponent`): it is applied
            to `weight_rating` after the quality fallback and the `weight_overrides`, only on the polls (the
            official results keep theirs). 1 (default) leaves the weights as they are, > 1 widens the band
            between the worst and the best pollster, < 1 narrows it, 0 gives every poll the same rating weight.
        mtype_weights : dict, optional
            Factor that multiplies the weight of the polls of each methodology type (``{mtype: factor}``, see
            `check_mtype_weights`): it goes to the `weight_mtype` column of the series, 1 for the polls of any
            other type and for those without one. `None` (default) takes those of the model (`MTYPE_WEIGHTS`:
            none since 2026-12-01); an empty dict discounts none. A type listed in `drop_mtypes` never gets here.
        verbose : int, optional
            Level of verbosity.
        path : str, optional
            Path where the model outputs (forecasts, figures) are stored, relative to the app file system root
            (`files/`). Input data (`params.json`, maps) is always read from the versioned `data/` directory.
        event_params : dict, optional
            The params of the election as `get_event_params(scope, event_date, path=path)` returns them, read
            once by the caller and shared by several Forecasters of the same election (the tuning of the average
            builds one per cut and configuration). Used as given, not copied. `None` (default) derives them here.
        """
        super().__init__()

        self.scope = scope
        self.event_date = event_date
        self.drop_mtypes = drop_mtypes
        self.drop_ctypes = list(drop_ctypes) if drop_ctypes else []

        self.drange = norm_range(drange)
        self.alpha = alpha
        self.bmap = bmap
        self.reg_params = self.set_reg_params(reg_params)
        self.he_enabled = bool(house_effects)  # Estimate and subtract the house effects before averaging (M6)
        self.he_params = self.set_he_params(he_params)
        self.disp_enabled = bool(dispersion)  # Weigh each pollster by its effective sample (M12)
        self.disp_params = self.set_disp_params(disp_params)

        self.weight_ratings = weight_ratings
        self.weight_overrides = weight_overrides
        self.rating_exponent = check_rating_exponent(rating_exponent)
        self.mtype_weights = check_mtype_weights(mtype_weights)
        self.verbose = verbose
        self.path = path or '.'  # Path to the model files, relative to the app file system root (files/)

        # Event params: derived from the data (parties with results, blocks, new parties) and overridden by
        # the entries of `data/params.json` when the event is listed there
        if event_params is None:
            event_params = get_event_params(self.scope, self.event_date, path=self.path)
        self.event_params = event_params

        if isinstance(self.bmap, str):
            self.bmap = self.event_params['bmaps'][self.bmap]
        elif not isinstance(self.bmap, dict):
            self.bmap = self.event_params['parties']['polls']

        self.blocks = None  # Map of blocks and their corresponding party members
        self.names = None  # List of block names included
        self.parties = None  # List of parties included in the polls published for this election event
        self.pollsters = None  # List of pollsters with polls published for this election event
        self.colors = None  # Colors of the parties included in the polls published for this election event

        self.series = None  # DataFrame to build containing the series of polls, weights and results
        self.series_raw = None  # The same series before subtracting the house effects (see `fit_house_effects`)
        self.party_first_polls = None  # First poll of each party (raw party columns, before grouping into blocks)
        self.series_labels = None  # Raw party labels and weight of each poll, before grouping (see `build_series`)
        self.house_effects = None  # House effect of each pollster on each series, once fitted
        self.dispersion = None  # Dispersion of each pollster around the average and its weight factor, once fitted
        self.forecast = None  # Fitted estimation of the percentage of votes for each party in the election event
        self.fc_stat = None  # Standard error and confidence interval of the forecast for each estimation

        self.date_start = None  # Date of the last election event
        self.date_first = None  # Date of the first poll published for the current election event
        self.date_last = None  # Date of the last poll published for the current election event
        self.date_end = None  # Date of the current election event
        self.date_fit_last = None  # Last day with a fitted value (before any forward fill), see `fit_forecast`
        self.max_fc = 0  # Days forecast after the last poll by the last `fit_forecast` (the grid of `fit`)

    @property
    def bmaps(self) -> dict[str, Any]:
        return self.event_params['bmaps']

    @property
    def nfc_series(self) -> pd.DataFrame:
        return self.series.loc[self.series.pollster.isnull()].reset_index(self.series.index.names[1:])

    @property
    def fc_series(self) -> pd.DataFrame:
        return self.series.loc[self.series.pollster.notnull()].reset_index(self.series.index.names[1:])

    @property
    def fc_series_raw(self) -> pd.DataFrame:
        """
        Polls as they were published, before subtracting the house effects: the ones to show (with their `url`, the source). The average is
        fitted on `fc_series`, where each poll is net of the effect of its pollster (see `fit_house_effects`).
        """
        return self.series_raw.loc[self.series_raw.pollster.notnull()].reset_index(self.series_raw.index.names[1:])

    @property
    def fc_index(self) -> pd.DatetimeIndex:
        return pd.date_range(start=self.date_start, end=self.date_end, freq='D')

    def set_reg_params(
        self,
        reg_params: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """
        Normalize the parameters of the regression of the average.

        Parameters
        ----------
        reg_params : dict, optional
            Parameters for the LocalKernelEstimator, plus `field_days`, which the Forecaster reads itself and
            never hands to the estimator (see `_estimator`).

        Returns
        -------
        dict
            The parameters, each with its default when not given.

        Raises
        ------
        ValueError
            `field_days` is not a boolean.
        """
        reg_params = reg_params if reg_params is not None else dict()
        field_days = reg_params.get('field_days', True)
        if not isinstance(field_days, bool):
            raise ValueError('reg_params: `field_days` must be a boolean (got {!r}).'.format(field_days))

        reg_params = {
            'kernel': reg_params.get('kernel', 'gaussian'),  # Kernel used to ponderate the observations
            'bw_type': reg_params.get('bw_type', 'adaptive'),  # Fixed or adaptive kernel bandwidth
            'bw': reg_params.get('bw', 'isj'),  # Default kernel bandwidth or name of bandwidth selection method
            'bw_kwargs': reg_params.get('bw_kwargs', {  # Adaptive kernel bandwidth selection parameters
                'n_iter': 3,  # Number of iterations
                'min_delta': None  # Minimum change in bandwidth estimate to be achieved in order to stop iterations
            }),
            # Cap of the adaptive bandwidth of each day, in pilot bandwidths: limits the widening at the edges of the
            # series, where the polls thin out (`None`: no cap)
            'bw_cap': reg_params.get('bw_cap', None),
            # Closeness of each poll: the mean of the bell of the day over the days of its fieldwork instead of its
            # height on the last one (method 20), so interviews count by the day they were made. The position of the
            # poll in the local line and the bandwidths do not change. Read by the Forecaster, not by the estimator.
            # On by default since 2026-12-01, once validated with the backtest (195 cases: none of the four metrics
            # moves more than 0.6% in the general elections nor more than 0.1% in the regional ones); `False` gives
            # the closeness of before
            'field_days': field_days,
            'poly_deg': reg_params.get('poly_deg', 1),  # Degree of the polynomial used to fit the local data
            # Robust covariance of the local fit: 'cluster' by pollster (the residuals of a house are correlated;
            # M10), 'hc1' or 'hac' (Newey-West over the row order, the former default)
            'cov_type': reg_params.get('cov_type', 'cluster'),
            'cov_kwargs': reg_params.get('cov_kwargs', {  # Robust covariance estimator parameters
                'hac_lags': 1,  # Number of lags used to compute the HAC estimator
                'kernel': 'bartlett'  # Kernel used to compute the HAC estimator
            })
        }
        if reg_params['cov_type'] != 'hac':
            # The HAC parameters mean nothing to the other estimators (stored parameter sets may carry them)
            reg_params['cov_kwargs'] = {k: v for k, v in reg_params['cov_kwargs'].items() if k not in ('hac_lags', 'kernel')}

        return reg_params

    @staticmethod
    def field_days(polls: pd.DataFrame) -> np.ndarray:
        """
        Days of the fieldwork of each poll, both ends included.

        Parameters
        ----------
        polls : pd.DataFrame
            Polls, with `start_date` and `end_date` when the series carries them.

        Returns
        -------
        np.ndarray
            One integer per row: `end_date - start_date` in days plus one; 1 when a date is missing or is not a
            date, when the start is after the end, or when the frame lacks one of the columns.
        """
        if 'start_date' not in polls.columns or 'end_date' not in polls.columns:
            return np.ones(polls.shape[0], dtype=int)

        start = pd.to_datetime(polls['start_date'], errors='coerce')
        end = pd.to_datetime(polls['end_date'], errors='coerce')
        days = (end - start).dt.days + 1

        return days.where(days >= 1, 1).fillna(1).to_numpy(dtype=int)

    def _estimator(self, values: pd.Series, polls: pd.DataFrame) -> LocalKernelEstimator:
        """
        Estimator of the average for the polls of one fit: the only place where it is built.

        Parameters
        ----------
        values : pd.Series
            One value per poll (a party, or the sum of a group), indexed by date.
        polls : pd.DataFrame
            The polls of the fit, rows of `fc_series` with the same index: `weight`, `pollster_id` and, when
            the series carries them, `start_date` and `end_date`.

        Returns
        -------
        LocalKernelEstimator
            With the parameters of `reg_params`, the polls clustered by pollster when the covariance is
            `'cluster'` (M10) and, with `reg_params['field_days']`, each poll spread over the days of its
            fieldwork (`field_days`; method 20).
        """
        params = {key: value for key, value in self.reg_params.items() if key != 'field_days'}
        # Cluster-robust standard error by pollster (M10): the polls of a house share its remaining deviation
        groups = polls['pollster_id'].to_numpy() if params.get('cov_type') == 'cluster' else None
        spans = self.field_days(polls) if self.reg_params.get('field_days') else None

        return LocalKernelEstimator(values, weights=polls.weight.values, groups=groups, spans=spans, **params)

    def set_he_params(
        self,
        he_params: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """
        Normalize the parameters of the house effects estimation (see `fit_house_effects`).

        Parameters
        ----------
        he_params : dict, optional
            - n_iter : backfitting iterations (3).
            - min_polls : polls a pollster needs in the cycle to inform its effect (5).
            - tau : prior standard deviation of an effect, relative to the level of the series (0.08).
            - prior_events : shrinkage of the historical prior toward 0, in elections of `n_cap` polls (1).
            - n_cap : cap of the polls of a past election counted in the prior weight (10).
            - year_decay : yearly decay of the weight of a past election, and of a poll within the cycle (0.9).
            - n_days : window before a past election used to measure the deviation from its result (90).
            - level_floor : floor of the level in the relative deviations, percentage points (2).
            - rel_cap : cap of the absolute relative deviation of a past election (0.5).
            - err_floor : floor of the standard error of a measured deviation, as a fraction of the prior sd (0.25).
            - count_overlapped : measure the deviation of a pollster with all its polls, also the deliveries of a
              tracking the overlap rule leaves without weight in the average (True), see `fit_house_effects`.
            - prior : `'auto'` (history from the database) or `None` (prior 0), see `fit_house_effects`.
        """
        he_params = he_params if he_params is not None else dict()

        return {
            'n_iter': int(he_params.get('n_iter', 3)),
            'min_polls': int(he_params.get('min_polls', 5)),
            'tau': float(he_params.get('tau', 0.08)),
            'prior_events': float(he_params.get('prior_events', 1.)),
            'n_cap': int(he_params.get('n_cap', 10)),
            'year_decay': float(he_params.get('year_decay', 0.9)),
            'n_days': int(he_params.get('n_days', 90)),
            'level_floor': float(he_params.get('level_floor', 2.)),
            'rel_cap': float(he_params.get('rel_cap', 0.5)),
            'err_floor': float(he_params.get('err_floor', 0.25)),
            'count_overlapped': bool(he_params.get('count_overlapped', True)),
            'prior': he_params.get('prior', 'auto')
        }

    def set_disp_params(
        self,
        disp_params: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """
        Normalize the parameters of the effective sample measure (see `fit_dispersion`).

        Parameters
        ----------
        disp_params : dict, optional
            - min_polls : polls a pollster needs in the cycle to measure its dispersion (5).
            - n_prior : shrinkage of the dispersion ratio toward 1, in polls (5): a few noisy polls do not
              condemn a pollster.
            - max_ratio : cap of the ratio, hence of the weight reduction (10).
            - herding : also reduce the weight of the pollsters less dispersed than their samples allow, by
              their herding ratio (True, M13). See `measure_herding` and `dispersion_factor`.
            - herd_series : main series (by mean level) on which the herding is measured (4).
            - herd_prior : shrinkage of the herding ratio toward 1, in polls (`n_prior` by default), apart from the
              one of the dispersion ratio. See `shrink_ratio`.
        """
        disp_params = disp_params if disp_params is not None else dict()
        n_prior = float(disp_params.get('n_prior', 5.))

        return {
            'min_polls': int(disp_params.get('min_polls', 5)),
            'n_prior': n_prior,
            'max_ratio': float(disp_params.get('max_ratio', 10.)),
            'herding': bool(disp_params.get('herding', True)),
            'herd_series': int(disp_params.get('herd_series', 4)),
            'herd_prior': float(disp_params.get('herd_prior', n_prior))
        }

    def load_events(self) -> pd.DataFrame:
        event_dates = get_event_dates(scope=self.scope, date_to=self.event_date)

        if len(event_dates) >= 2:
            self.date_end = pd.Timestamp(event_dates[-1])
            self.date_start = pd.Timestamp(event_dates[-2])
        elif len(event_dates) == 1:
            self.date_end = pd.Timestamp(event_dates[0])
            self.date_start = self.date_end - pd.DateOffset(days=6) - pd.DateOffset(months=12)
        else:
            raise ValueError('No event dates found')

        events = get_event_series(
            scope=self.scope,
            event_dates=[
                self.date_start.strftime('%Y-%m-%d'),
                self.date_end.strftime('%Y-%m-%d')
            ]
        )
        events['sample_size'] = events['votes']
        events['computed'] = True

        return events.set_index('date').sort_index()

    def load_polls(self) -> pd.DataFrame:
        polls = get_poll_series(
            scope=self.scope,
            event_dates=[
                self.date_end.strftime('%Y-%m-%d')
            ],
            drange=self.drange,
            drop_mtypes=self.drop_mtypes,
            drop_contexts=self.drop_ctypes
        )

        self.date_first, self.date_last = polls.date.agg(['min', 'max']).tolist()

        return polls.set_index(['date', 'pollster_id', 'sponsor_id']).sort_index()

    def load_poll_seats(self) -> dict:
        """
        Seat projections published with the polls of the cycle (the pollsters' own figures, read by the loader
        from the polling tables), with the `drange` and `drop_mtypes` of `load_polls` but not its `drop_ctypes`:
        the publication reads them by the polls of the series, so those of a poll left out are never read. Not
        part of `build_series`: the publication calls it, the model never uses them. See `published_seats`.

        Returns
        -------
        dict
            ``{(date, pollster_id, sponsor_id): {party: [min, max]}}`` with the date as ``YYYY-MM-DD`` and the
            seats as integers, only for the polls and the parties of `self.parties` with a projection; empty
            when no poll has one. With `self.blocks` (`build_series`), the parties are the series and each one
            sums the labels it gathers, as `group_results` does with the shares (FA = FA + SUMAR + FV).
        """
        seats = published_seats(self.scope, self.date_end.strftime('%Y-%m-%d'), self.parties.name.tolist(),
                                drange=self.drange, drop_mtypes=self.drop_mtypes)
        blocks = getattr(self, 'blocks', None)
        if blocks is None:
            return seats
        out = {}
        for key, found in seats.items():
            grouped = {}
            for name, members in blocks['parties'].items():
                pairs = [found[n] for n in members if n in found]
                if pairs:
                    grouped[name] = [sum(p[0] for p in pairs), sum(p[1] for p in pairs)]
            if grouped:
                out[key] = grouped
        return out

    def override_weight_rating(self, series: pd.DataFrame) -> np.ndarray:
        """
        Look up in `self.weight_ratings` the rating of each poll of `series`.

        Parameters
        ----------
        series : pd.DataFrame
            Polls and results with the columns `event_date`, `pollster_id` and `pollster`.

        Returns
        -------
        np.ndarray
            `weight_rating` of each poll row (those with a `pollster`), NaN when its pollster has no rating
            in its election.
        """
        ratings = self.weight_ratings.rename('weight_rating').reset_index()
        ratings['event_date'] = pd.to_datetime(ratings['event_date'])
        polls = series.loc[series.pollster.notnull(), ['event_date', 'pollster_id']].copy()
        polls['event_date'] = pd.to_datetime(polls['event_date'])

        return polls.merge(ratings, on=['event_date', 'pollster_id'], how='left')['weight_rating'].to_numpy()

    @staticmethod
    def apply_weight_overrides(
        series: pd.DataFrame,
        overrides: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Replace the weights of the polls of `series` with the ones of `overrides` (see `weight_overrides`).

        Parameters
        ----------
        series : pd.DataFrame
            Polls and results indexed by (`date`, `pollster_id`, `sponsor_id`), with a `pollster` column (null in
            the results) and the weight columns.
        overrides : pd.DataFrame
            Indexed like `series`, with any of the `weight_over`, `weight_sample` and `weight_rating` columns.

        Returns
        -------
        pd.DataFrame
            A copy of `series` where the polls found in `overrides` take its values in the columns it carries;
            the other polls, the results, the other columns and the missing values of `overrides` keep the ones
            of `series`.
        """
        out = series.copy()
        columns = [col for col in ('weight_over', 'weight_sample', 'weight_rating') if col in overrides.columns]
        rows = np.flatnonzero(out['pollster'].notnull().to_numpy())
        if len(columns) == 0 or len(rows) == 0:
            return out

        new = overrides[columns].reindex(out.index[rows])
        for col in columns:
            pos = out.columns.get_loc(col)
            values = new[col].to_numpy(dtype=float)
            current = out.iloc[rows, pos].to_numpy(dtype=float)
            out.iloc[rows, pos] = np.where(np.isnan(values), current, values)

        return out

    def build_series(self) -> Self:
        """
        Build the series of polls, weights and results for the election event.
        """
        if self.verbose > 0:
            print('Load events...')

        events = self.load_events()

        if self.verbose > 0:
            print('Load polls...')

        polls = self.require_polls(self.load_polls(), self.scope, self.event_date)

        if self.verbose > 0:
            print('Load parties...')

        parties = get_parties()
        self.parties = parties[parties.name.isin(polls.columns)]
        party_names = self.parties.name.tolist()
        self.colors = self.parties.set_index('name')['color'].to_dict()

        if self.verbose > 0:
            print('Load pollsters...')

        pollsters = get_pollsters()
        self.pollsters = pollsters[pollsters.name.isin(polls.pollster.unique())]

        if self.verbose > 0:
            print('Build series...')

        data_cols = [
            'tfs', 'tte', 'start_date', 'end_date', 'pollster', 'sponsor', 'url', 'computed',
            'sample_size', 'parties', 'days', 'mtype', 'proc_sample', 'rating',
            'error_avg', 'error_blocks', 'error_within', 'bias_avg', 'bias_blocks', 'bias_within', 'bias', 'bias_dev_adj', 'bias_dev_err',
            'weight_over', 'weight_sample', 'weight_rating', 'weight_mtype', 'weight'
        ]

        # Initialize series by concatenating events and polls. The copy consolidates the blocks of the frame:
        # the party columns of `polls` arrive one block each, and the columns added below would otherwise raise
        # pandas' PerformanceWarning (fragmented frame) in events with many parties (2019, 2023)
        series = pd.concat([
            polls.reset_index(),
            events.reset_index()
        ], ignore_index=True, sort=False).copy()

        # Set days between start and end dates for each poll
        series['tfs'] = [(dt - self.date_start).days for dt in series.date]  # tfs: time from start
        series['tte'] = [(self.date_end - dt).days for dt in series.date]  # tte: time to end

        # Set poll weights as the product of the all computed weights
        # Pollsters without a computed rating fall back to their prior `quality` (0-100), mapped onto the
        # same scale as `weight_rating` (see `Computer.pollster_ratings`)
        quality = self.pollsters.set_index('id').quality.astype(float).div(100)
        weight_quality = np.log1p(quality) / np.log1p(quality.mean())
        if isinstance(self.weight_ratings, str):
            if self.weight_ratings != 'flat':
                raise ValueError("weight_ratings: expected a Series, None or 'flat'")
            series.loc[series.pollster.notnull(), 'weight_rating'] = 1.0
        elif self.weight_ratings is not None:
            series.loc[series.pollster.notnull(), 'weight_rating'] = self.override_weight_rating(series)
        series['weight_rating'] = series.weight_rating.fillna(series.pollster_id.map(weight_quality))
        if self.weight_overrides is not None:
            index_cols = ['date', 'pollster_id', 'sponsor_id']
            series = self.apply_weight_overrides(series.set_index(index_cols), self.weight_overrides).reset_index()
        # The exponent widens (> 1) or narrows (< 1) the band between the worst and the best pollster; it acts on
        # the final rating weight of the polls (after the quality fallback and the overrides), not on the results
        if self.rating_exponent != 1.0:
            is_poll = series.pollster.notnull()
            series.loc[is_poll, 'weight_rating'] = series.loc[is_poll, 'weight_rating'] ** self.rating_exponent
        # Factor of the methodology type of each poll (`mtype_weights`; no type has one since 2026-12-01); 1 for
        # the other polls and for the official results
        series['weight_mtype'] = series['mtype'].map(self.mtype_weights).astype(float).fillna(1.0)
        series['weight'] = self.total_weight(series)

        # Callers whose polls carry no source (tests, tuning) still get the column
        if 'url' not in series.columns:
            series['url'] = None

        # Sort index and columns
        series = series.set_index([
            'date', 'pollster_id', 'sponsor_id'
        ]).sort_index()[
            data_cols + party_names
        ]

        # First poll listing each party in this cycle (raw party columns, before grouping into blocks): the
        # birth of a party born in the cycle is the date pollsters started listing it, not the first poll of
        # the predecessors its block inherits
        polls_only = series.loc[series.pollster.notnull() & series.computed.fillna(False).astype(bool)]
        first = {}
        for name in party_names:
            mask = polls_only[name].notnull().to_numpy()
            if mask.any():
                first[name] = polls_only.index.get_level_values('date')[mask].min()
        self.party_first_polls = pd.Series(first, dtype='datetime64[ns]', name='first_poll')
        # Raw party labels of each poll with its weight, before grouping: the `geo` rules of the Simulator read
        # the breakdown of a block that only some polls give (FV within FA)
        self.series_labels = polls_only[['weight'] + party_names].copy()

        # Build blocks using the defined mapping and aggregate the results of each group of parties
        if self.bmap is None:
            self.bmap = party_names
        blocks = build_blocks(self.bmap, self.colors)
        block_results = group_results(series, blocks=blocks)
        self.blocks = blocks.loc[blocks.index.isin(block_results.columns)]
        self.names = self.blocks.index.tolist()

        # Replace the parties results with the blocks results, then sort index and columns
        series = pd.concat([
            series[data_cols],
            block_results
        ], axis=1)[
            data_cols + self.names
        ].sort_index()

        self.series_raw = None
        self.house_effects = None
        self.dispersion = None
        self._set_series(series)

        return self

    def _set_series(self, series: pd.DataFrame) -> Self:
        """
        Set the working series (blocks): drop the polls with incomplete results, recompute the residual
        `'-'` and reset the forecast frames. The first series set is kept as `series_raw` (uncorrected).
        """
        series = series.loc[series.pollster.isnull() | series.computed.fillna(False).astype(bool)].copy()
        # Assign the remaining percentage to a new 'others' block
        series['-'] = 100. - series[self.names].sum(axis=1, min_count=1)
        self.series = series
        if self.series_raw is None:
            self.series_raw = series.copy()

        # Initialize the forecast and statistics frames
        self.forecast = pd.DataFrame(
            columns=self.names + ['-'],
            index=pd.date_range(start=self.date_start, end=self.date_end, freq='D', name='date'),
            dtype=float
        )
        self.fc_stat = pd.DataFrame(
            columns=self.names,
            index=self.forecast.index
        )

        return self

    def fit(
        self,
        name: str,
        max_fc: Optional[int] = 0,
        ret_stat: bool = False
    ) -> pd.Series | tuple[pd.Series, pd.Series]:
        """
        Fit the local kernel estimator for a single party or block.

        Parameters
        ----------
        name : str
            Name of the party or block to be fitted.
        max_fc : int, optional
            Maximum number of days to forecast after last poll date.
        ret_stat : bool, optional
            Return the standard error and confidence interval of the forecast for each estimation.

        Returns
        -------
        pd.Series or tuple
            Fitted estimation of the percentage of votes for the party or block in the election event.
            If `ret_stat` is `True`, returns a tuple with the standard error and confidence interval of the forecast.
        """
        return self._fit_column(name, self.fc_series[name], max_fc=max_fc, ret_stat=ret_stat)

    def _fit_column(
        self,
        name: str,
        values: pd.Series,
        max_fc: Optional[int] = 0,
        ret_stat: bool = False
    ) -> Optional[pd.Series | pd.DataFrame | tuple[pd.Series, pd.Series]]:
        """
        Fit the local kernel estimator on one value per poll of `fc_series` (a party, or the sum of a group).

        Parameters
        ----------
        name : str
            Name of what is fitted, for the warning when there are too few polls.
        values : pd.Series
            One value per row of `fc_series` (same index); null where the poll has none.
        max_fc : int, optional
            Maximum number of days to forecast after last poll date.
        ret_stat : bool, optional
            Return the standard error and confidence interval of the forecast for each estimation.

        Returns
        -------
        pd.Series, pd.DataFrame, tuple or None
            As `fit`; `None` (with a warning) with fewer than three usable polls.
        """
        # Polls with a value and a positive weight (zero-weight polls do not enter the fit and would only break
        # the bandwidth selection); a local linear fit needs at least three of them
        polls = self.fc_series
        mask = values.notnull().to_numpy() & (polls['weight'] > 0).to_numpy()
        df = polls[mask]
        y = values[mask]

        if df.shape[0] < 3:
            warnings.warn('Fewer than three usable polls for `{}`: not fitted'.format(name))
            return

        ix = self.fc_index
        px = ix[(ix >= df.index.min()) & (ix <= add_delta(df.index.max(), f'P{max_fc}D'))]

        alpha = self.alpha if ret_stat else None

        reg = self._estimator(y, df).fit(px, alpha=alpha).reindex(ix)

        if ret_stat:
            dreg = reg['mean']
            dstat = pd.Series(reg.to_dict(orient='index')).where(reg['mean'].notnull(), None)

            return dreg, dstat

        return reg

    def fit_forecast(
        self,
        names: Optional[list[str]] = None,
        max_fc: Optional[int] = 0,
        fillna: bool = False
    ) -> pd.DataFrame:
        """
        Fit the local kernel estimator for each party or block.

        Parameters
        ----------
        names : list of str, optional
            List of parties or blocks to be fitted.
            If `None`, all the parties and blocks will be fitted.
            If a party or block is not included in the analysis, it will be ignored.
        max_fc : int, optional
            Maximum number of days to forecast after last poll date.
        fillna : bool, optional
            Fill the missing values with the last available estimation.

        Returns
        -------
        pd.DataFrame
            Fitted estimation of the percentage of votes for each party or block in the election event.

        Notes
        -----
        `date_fit_last` records the last day with a fitted value for any party (`last poll + max_fc`) before the
        forward fill, so that a forecast read at a later date can be traced back to the day it was actually
        estimated. Parties fitted on fewer polls may end earlier and keep their last value from that day on.
        """
        names = names or self.names

        # Effective sample (M12): the weight of each pollster is set once, before anything else is fitted
        if self.disp_enabled and self.dispersion is None:
            self.fit_dispersion()

        # House effects (M6): estimated once on every series and subtracted from the polls before averaging
        if self.he_enabled and self.house_effects is None:
            self.fit_house_effects()

        self.max_fc = max_fc
        names_ = tqdm(names) if self.verbose > 0 else names  # Show progress bar if verbose
        for name in names_:
            res = self.fit(name, max_fc=max_fc, ret_stat=True)
            if res is None:
                warnings.warn('No polls available for `{}`: skipped'.format(name))
                continue

            dreg, dstat = res
            self.forecast.loc[dreg.index, name] = dreg
            self.fc_stat.loc[dstat.index, name] = dstat

        # Last day actually estimated for any party: the anchor of a nowcast read after the forward fill
        fitted = self.forecast[self.names].notnull().any(axis=1)
        self.date_fit_last = fitted[fitted].index.max() if fitted.any() else None

        # Assign the remaining percentage to the 'others' block
        self.forecast['-'] = 100. - self.forecast[self.names].sum(axis=1, min_count=1)

        # Populate the forecast and statistics frames, filling the missing values with the last available estimation
        if fillna:
            self.forecast = self.forecast.ffill()
            # `fc_stat` holds a dict per cell (object dtype): forward-fill column by column, skipping the
            # columns that were not fitted, to avoid pandas' object downcasting on all-NaN columns
            self.fc_stat = self.fc_stat.apply(lambda col: col.ffill() if col.notnull().any() else col)

        return self.forecast

    def fit_groups(
        self,
        groups: dict[str, list[str]],
        max_fc: int = 0
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fit each group of names on what its members add up to in every poll, not on the sum of their averages.

        A poll enters a group with the sum of the members it lists (none listed: it does not enter), net of the
        house effects and with the weight of the average, and the group is fitted with the same estimator, band and
        grid as a party (`fit`). When pollsters start listing a new party halfway through the cycle the sum of the
        party averages jumps (the new party starts at its smoothed level while the others still lean on polls that
        do not list it); the sum per poll does not. From the first poll listing a member on, a poll that still does
        not list it adds the average of that member that day (`self.forecast`, so `fit_forecast` must have fitted
        it): otherwise a house that keeps leaving out a small party (25 of 84 polls without SALF in the six months
        to 2026-11-09) would sink the group, 0.8 points below the sum of the parties on the day of the headline.

        Parameters
        ----------
        groups : dict
            `{group: [names]}`, names of `self.names` (the columns of the series, after grouping the polls).
        max_fc : int, optional
            Maximum number of days to forecast after last poll date (as `fit_forecast`).

        Returns
        -------
        tuple of pd.DataFrame
            `(forecast, fc_stat)` over `fc_index`, one column per fitted group: the daily mean and a dict of
            statistics per day (as `fc_stat`, `None` where there is none). Groups with fewer than three usable
            polls are left out, with a warning. `self.forecast` and `self.fc_stat` are not touched.
        """
        # The polls must be net of the house effects and weighted by the effective sample, as for the parties
        if self.disp_enabled and self.dispersion is None:
            self.fit_dispersion()
        if self.he_enabled and self.house_effects is None:
            self.fit_house_effects()

        polls = self.fc_series
        days = pd.DatetimeIndex(polls.index)
        forecast, stat = {}, {}
        for group, members in groups.items():
            present = [n for n in members if n in polls.columns]
            values = polls[present].sum(axis=1, min_count=1) if present else pd.Series(np.nan, index=polls.index)
            # A poll that does not list a member once pollsters list it (its voters go to the rest) would sink the
            # group: it takes the average of that member that day, as the sum of the party averages does
            for name in present:
                listed = polls[name].notnull().to_numpy()
                if not listed.any() or self.forecast is None or name not in self.forecast.columns:
                    continue
                level = self.forecast[name].astype(float).reindex(days).to_numpy()
                fill = ~listed & (days >= days[listed].min()) & values.notnull().to_numpy() & ~np.isnan(level)
                values = values.where(~fill, values + np.where(fill, level, 0.))
            res = self._fit_column(group, values, max_fc=max_fc, ret_stat=True)
            if res is None:
                continue
            forecast[group], stat[group] = res

        index = self.fc_index

        return (pd.DataFrame(forecast, index=index, columns=list(forecast), dtype=float),
                pd.DataFrame(stat, index=index, columns=list(stat)))

    def cycle_births(
        self,
        groups: dict[str, list[str]],
        min_days: int = 90
    ) -> dict[str, str]:
        """
        Members of the groups that pollsters start listing halfway through the cycle (`party_entries`).

        The first poll of each name is the earliest of the poll labels its series gathers (`self.blocks`: FA with
        the polls of SUMAR), over the polls that enter the average (`party_first_polls`). A name with a result in
        the previous election (the result rows of `self.series`, before the first poll) is not new.

        Parameters
        ----------
        groups : dict
            `{group: [names]}`, names of `self.names`.
        min_days : int, optional
            Days after the first poll of the cycle from which a name counts as new.

        Returns
        -------
        dict
            `{name: 'YYYY-MM-DD'}`, ascending by date.
        """
        first = self.party_first_polls if self.party_first_polls is not None else pd.Series(dtype='datetime64[ns]')
        members = list(dict.fromkeys(n for names in groups.values() for n in names))
        labels = {n: list(self.blocks.loc[n, 'parties']) for n in members if n in self.blocks.index}
        known = set()
        series = getattr(self, 'series', None)
        if series is not None and first.shape[0] > 0:
            results = series.loc[series['pollster'].isnull().to_numpy()]
            results = results.loc[results.index.get_level_values('date') < first.min()]
            known = {n for n in members if n in results.columns and results[n].notnull().any()}

        return party_entries(first, members, labels, min_days=min_days, known=known)

    def get_forecast(
        self,
        sort: bool = False,
        date: Optional[str] = None,
        prefix: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Get the fitted estimation of the percentage of votes for each party or block at a specific date.

        Parameters
        ----------
        sort : bool
            Sort the results by descending percentage.
        date : str or datetime, optional
            Date of the forecast.
            If `None`, the last available date will be used.
        prefix : str, optional
            If specified, the forecast will be loaded from the specified prefix file.

        Returns
        -------
        pd.DataFrame
            Fitted estimation at the specified date.
        """
        if prefix is not None:
            if self.verbose > 1:
                print('Load forecast...')

            self.load_forecast(prefix)
        elif self.forecast.isnull().all().all():
            if self.verbose > 1:
                print('Fit forecast...')

            self.fit_forecast()

        # Get the last available date if no date is specified
        if date is None:
            date = self.forecast.dropna(how='all', axis=0).index[-1]

        forecast = self.forecast.loc[date].dropna().rename('pct').round(2)

        if sort:
            forecast = forecast.sort_values(ascending=False)

        return forecast

    def save_forecast(self, prefix: str) -> Self:
        self.app.fs.write_csv(
            self.forecast.reset_index(),
            self.get_path('fc/{}.csv'.format(prefix))
        )
        self.app.fs.write_csv(
            self.fc_stat.reset_index(),
            self.get_path('fc/{}-stat.csv'.format(prefix))
        )
        # Last day actually fitted: the saved forecast may be forward filled, so it cannot be read back from it
        self.app.fs.write_csv(
            pd.DataFrame({'date_fit_last': [self.date_fit_last]}),
            self.get_path('fc/{}-meta.csv'.format(prefix))
        )

        return self

    def load_forecast(self, prefix: Optional[str] = None) -> pd.DataFrame:
        if prefix is not None:
            self.forecast = self.app.fs.read_csv(
                self.get_path('fc/{}.csv'.format(prefix))
            ).set_index('date').astype(float)
            self.forecast.index = pd.DatetimeIndex(self.forecast.index)

            self.fc_stat = self.app.fs.read_csv(
                self.get_path('fc/{}-stat.csv'.format(prefix))
            ).set_index('date').map(lambda x: literal_eval(x) if isinstance(x, str) else x)
            self.fc_stat.index = pd.DatetimeIndex(self.fc_stat.index)

            # Last day actually fitted, saved apart; without it (older files) the anchor falls back to `date_last`
            self.date_fit_last = None
            meta = self.get_path('fc/{}-meta.csv'.format(prefix))
            if self.app.fs.exists(meta):
                value = self.app.fs.read_csv(meta)['date_fit_last'].iloc[0]
                self.date_fit_last = pd.Timestamp(value) if pd.notnull(value) else None
        else:
            self.fit_forecast()

        return self.forecast

    # --- Effective sample (M12) --------------------------------------------------------------------------

    def weights_at(
        self,
        name: str,
        date: Optional[str | pd.Timestamp] = None
    ) -> Optional[dict[str, Any]]:
        """
        Polls that weigh on the average of a party or block on one day, with the local line of that day.

        The estimator, its grid and its band are those of `fit`: the same kernel bandwidths (the adaptive
        bandwidth depends on the whole grid) and the cluster-robust error by pollster, so the line read on `date`
        is the published average of that day.

        Parameters
        ----------
        name : str
            Name of the party or block.
        date : str or Timestamp, optional
            Day on which the average is read. By default `date_fit_last` when the average is fitted, otherwise
            the earliest of today and the last poll. A day after the end of the grid of the party (last usable
            poll + `max_fc`) is read at that end.

        Returns
        -------
        dict or None
            `polls` (DataFrame indexed by date, ascending: the polls of the local regression of that day with
            `pollster_id`, `pollster`, `sponsor`, `sample_size`, `pct` (as published), `pct_adj` (net of the
            house effect), `weight` (kernel times poll weight), `weight_kernel`, `weight_over`, `weight_sample`,
            `weight_rating` and `weight_mtype` (the factor of the methodology type of the poll, 1 when its type
            has none or the series does not carry it)), `line` (daily DataFrame over the window: `mean`, `cmin`,
            `cmax`, `err`),
            `kernel` (daily Series over the window, the Gaussian bell centred on the day, max 1) and `stats`
            (`date`, `mean`, `cmin`, `cmax`, `err`, `nobs`, `neff`, `bandwidth` in days). `None` with fewer
            than three usable polls or a `date` before the first one. With `reg_params['field_days']` (the default) the
            `weight_kernel` of a poll is the mean of that bell over the days of its fieldwork (method 20), not
            its height on the date of the poll; `kernel` and `bandwidth` are those of the day either way.
        """
        usable = self.fc_series[name].notnull() & (self.fc_series['weight'] > 0)
        df = self.fc_series[usable]

        if df.shape[0] < 3:
            warnings.warn('Fewer than three usable polls for `{}`: no weights'.format(name))
            return None

        if date is not None:
            date = pd.Timestamp(date)
        elif self.date_fit_last is not None:
            date = self.date_fit_last
        else:
            date = min(pd.to_datetime('now').floor('d', ambiguous=False), df.index.max())

        if date < df.index.min():
            return None

        # The grid of `fit`: from the first usable poll to the last one plus `max_fc`
        ix = self.fc_index
        px = ix[(ix >= df.index.min()) & (ix <= add_delta(df.index.max(), f'P{self.max_fc}D'))]
        date = min(date, px.max())

        est = self._estimator(df[name], df)
        kws = est.build_pred(px).get_kernel().get_weights(est.pred)
        pos = (date - px.min()).days

        mask = est.local_mask(kws, pos)
        loc_est = est.get_local_estimator(kws, pos)

        if loc_est is None:
            return None

        # The polls of the regression of that day, as published and as fitted
        polls = pd.DataFrame({
            'pollster_id': df['pollster_id'],
            'pollster': df['pollster'],
            'sponsor': df['sponsor'] if 'sponsor' in df.columns else None,
            'sample_size': df['sample_size'] if 'sample_size' in df.columns else None,
            'pct': self.fc_series_raw.loc[usable, name].values,
            'pct_adj': df[name],
            'weight': kws[pos] * df.weight.values,
            'weight_kernel': kws[pos],
            'weight_over': df['weight_over'],
            'weight_sample': df['weight_sample'],
            'weight_rating': df['weight_rating'],
            'weight_mtype': df['weight_mtype'].astype(float) if 'weight_mtype' in df.columns else 1.0
        }, index=df.index)[mask].sort_index()

        # The window: every poll with an appreciable kernel weight, every poll of the regression (a heavy poll enters
        # it with a smaller kernel) and `date`
        near = df.index[kws[pos] >= 1e-2]
        days = pd.date_range(min(near.min(), polls.index.min()), max(near.max(), polls.index.max(), date), freq='D')
        deltas = np.asarray(ts_to_delta(days, dt_from=est.ranges[0][0], freq=est.ts_freq), dtype=float)

        line = loc_est.fit(deltas, alpha=self.alpha)
        line.index = days
        line = line[['mean', 'cmin', 'cmax', 'err']]

        kernel = est.get_kernel()
        if kernel.bw_type == 'fixed':
            bandwidth = float(kernel.bw[0])
        else:
            bandwidth = float(kernel.get_bw_adaptive(kernel.data[:, 0], kernel.weights, kernel.bw[0], p=est.pred[:, 0])[pos])

        bell = pd.Series(Kernel.kernel_gaussian(deltas, est.pred[pos, 0], bandwidth).squeeze(), index=days)

        stats = {
            'date': date,
            'mean': float(line.loc[date, 'mean']),
            'cmin': float(line.loc[date, 'cmin']),
            'cmax': float(line.loc[date, 'cmax']),
            'err': float(line.loc[date, 'err']),
            'nobs': int(loc_est.nobs),
            'neff': float(loc_est.neff),
            'bandwidth': bandwidth
        }

        return {'polls': polls, 'line': line, 'kernel': bell, 'stats': stats}

    def house_effect_of(self, pollster_id: int, name: str) -> float:
        """
        House effect fitted for a pollster on a party or block.

        Parameters
        ----------
        pollster_id : int
            Id of the pollster.
        name : str
            Name of the party or block.

        Returns
        -------
        float
            The `effect` of `house_effects` for that pair, 0 when no house effects are fitted (none yet, or
            switched off) or the pair is absent.
        """
        if self.house_effects is None:
            return 0.0

        try:
            return float(self.house_effects.loc[(pollster_id, name), 'effect'])
        except KeyError:
            return 0.0

    def fit_dispersion(self) -> pd.DataFrame:
        """
        Measure the dispersion of the polls of each pollster around the average, relative to the sampling
        error of their samples, and rescale its sample weight accordingly.

        The average of each series is fitted with the current weights; the residuals of the polls of a
        pollster, net of its mean (its house effect), are compared with the sampling variance of their
        samples at the level of the series (`house_dispersion`). A pollster whose figures swing more than
        its samples allow gets the weight of the sample that would produce that dispersion (its effective
        sample): `weight_sample` is proportional to the square root of the sample, so it is divided by the
        ratio (`apply_dispersion`). A pollster less dispersed than its samples allow (herding) is never
        given more weight; with `disp_params['herding']` (M13, the default) its weight is reduced by its
        herding ratio, measured against the average fitted without its own polls (`measure_herding`,
        `dispersion_factor`).
        The weights change in `series` and `series_raw`, so that every later fit, the house effects
        included, uses them.

        Returns
        -------
        pd.DataFrame
            Indexed by `pollster_id`: `pollster`, `n`, `ss_obs`, `ss_exp`, `ratio_raw`, `ratio`, `factor`; with
            `herding`, also `herd_ratio` (shrunk toward 1, NaN when not measured).
        """
        p = self.disp_params
        raw = self.series_raw
        polls = raw.loc[raw['pollster'].notnull()].reset_index(raw.index.names[1:])
        pollster_names = polls.groupby('pollster_id', observed=True)['pollster'].first()

        fitted = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for name in self.names:
                reg = self.fit(name, max_fc=0, ret_stat=False)
                if reg is not None:
                    fitted[name] = reg

        if len(fitted) == 0:
            disp = pd.DataFrame(columns=['n', 'ss_obs', 'ss_exp', 'ratio_raw', 'ratio', 'factor'], index=pd.Index([], name='pollster_id'))
        else:
            disp = self.house_dispersion(
                polls, pd.DataFrame(fitted), list(fitted.keys()),
                min_polls=p['min_polls'], n_prior=p['n_prior'], max_ratio=p['max_ratio']
            )
            if p['herding']:
                herd = self.measure_herding(n_series=p['herd_series'], min_polls=p['min_polls'])
                herd_ratio = self.shrink_ratio(herd['ratio'], herd['n'], n_prior=p['herd_prior'])
                disp['herd_ratio'] = herd_ratio.reindex(disp.index)
                disp['factor'] = self.dispersion_factor(disp['ratio'], disp['herd_ratio'], max_ratio=p['max_ratio'])
            self.series_raw = self.apply_dispersion(self.series_raw, disp)
            self.series = self.apply_dispersion(self.series, disp)

        disp.insert(0, 'pollster', disp.index.map(pollster_names))
        self.dispersion = disp

        return disp

    @staticmethod
    def house_dispersion(
        polls: pd.DataFrame,
        fitted: pd.DataFrame,
        names: list[str],
        min_polls: int = 5,
        n_prior: float = 5.,
        max_ratio: float = 10.
    ) -> pd.DataFrame:
        """
        Dispersion of the polls of each pollster around the fitted average, relative to their sampling error,
        pooled over the series: the ratio between the sum of squares of its residuals net of their mean and
        the sum expected from the sampling variance of its samples, `p (1 - p) / n` at the level `p` of the
        average (times `1 - 1 / k` for the mean removed).

        Parameters
        ----------
        polls : pd.DataFrame
            Polls indexed by date (duplicates allowed), with `pollster_id`, `proc_sample` and the `names`.
        fitted : pd.DataFrame
            Fitted average with a daily index and the `names` columns.
        names : list of str
            Series to pool.
        min_polls : int, optional
            Polls a pollster needs for a measure; below it the ratio is 1.
        n_prior : float, optional
            Shrinkage of the ratio toward 1, in polls: `1 + (ratio - 1) · n / (n + n_prior)`.
        max_ratio : float, optional
            Cap of the ratio.

        Returns
        -------
        pd.DataFrame
            Indexed by `pollster_id`: `n` (polls), `ss_obs`, `ss_exp`, `ratio_raw`, `ratio` (shrunk, clipped to
            `[1, max_ratio]`) and `factor` (`1 / ratio`, the multiplier of the sample weight).
        """
        rows = []
        for name in names:
            if name not in polls.columns or name not in fitted.columns:
                continue

            avg = fitted[name].reindex(polls.index).to_numpy(dtype=float)
            resid = polls[name].to_numpy(dtype=float) - avg
            level = np.clip(avg / 100., 0.005, 0.995)
            var = 1e4 * level * (1. - level) / polls['proc_sample'].to_numpy(dtype=float)
            frame = pd.DataFrame({'pollster_id': polls['pollster_id'].to_numpy(), 'r': resid, 'var': var})
            frame = frame.loc[np.isfinite(frame['r']) & np.isfinite(frame['var']) & (frame['var'] > 0)]

            for pid, g in frame.groupby('pollster_id'):
                k = len(g)
                if k < 2:
                    continue
                r = g['r'].to_numpy()
                rows.append({
                    'pollster_id': pid, 'name': name, 'k': k,
                    'ss_obs': float(np.square(r - r.mean()).sum()), 'ss_exp': float((1. - 1. / k) * g['var'].sum())
                })

        if len(rows) == 0:
            return pd.DataFrame(columns=['n', 'ss_obs', 'ss_exp', 'ratio_raw', 'ratio', 'factor'], index=pd.Index([], name='pollster_id'))

        out = pd.DataFrame(rows).groupby('pollster_id').agg(n=('k', 'max'), ss_obs=('ss_obs', 'sum'), ss_exp=('ss_exp', 'sum'))
        out['ratio_raw'] = np.sqrt(out['ss_obs'] / out['ss_exp'])
        shrink = out['n'] / (out['n'] + float(n_prior))
        ratio = 1. + (out['ratio_raw'] - 1.) * shrink
        ratio = ratio.where(out['n'] >= int(min_polls), 1.)
        out['ratio'] = ratio.clip(lower=1., upper=float(max_ratio))
        out['factor'] = 1. / out['ratio']

        return out

    def measure_herding(
        self,
        names: Optional[list[str]] = None,
        n_series: int = 4,
        min_polls: int = 5
    ) -> pd.DataFrame:
        """
        Herding of each pollster (M13): the dispersion of its published figures around the average fitted
        WITHOUT its own polls (leave-one-out: its polls would otherwise pull the average toward them), relative
        to the sampling error of its published samples, pooled over the main series. A ratio below 1 means
        that its figures move less than its samples allow: it follows the consensus, re-interviews a panel,
        weighs by recalled vote or smooths its own waves; in every case its polls carry less independent
        information than their samples suggest.

        Only polls with a published sample enter (imputed or winsorized samples would bias the ratio), and
        the residuals are net of the mean of the pollster (its house effect).

        Parameters
        ----------
        names : list of str, optional
            Series to pool; the `n_series` with the highest mean level of the polls by default.
        n_series : int, optional
            Number of main series when `names` is not given.
        min_polls : int, optional
            Polls with a published sample a pollster needs to be measured.

        Returns
        -------
        pd.DataFrame
            Indexed by `pollster_id`: `pollster`, `n` (polls), `n_series`, `ss_obs`, `ss_exp`, `dof`, `ratio`
            (`sqrt(ss_obs / ss_exp)`) and `p_value` (lower tail of the chi-square, see `pool_herding`).
        """
        raw = self.series_raw if self.series_raw is not None else self.series
        polls = raw.loc[raw['pollster'].notnull()].reset_index(raw.index.names[1:])
        polls = polls.loc[polls['sample_size'].notnull() & (polls['sample_size'] > 0) & (polls['weight'] > 0)]

        if names is None:
            level = polls[[n for n in self.names if n in polls.columns]].mean().sort_values(ascending=False)
            names = level.index[:int(n_series)].tolist()

        counts = polls.groupby('pollster_id', observed=True).size()
        pollster_names = polls.groupby('pollster_id', observed=True)['pollster'].first()
        weights = self.series['weight'].copy()
        is_pollster = self.series.index.get_level_values('pollster_id')

        rows = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for pid in counts.index[counts >= int(min_polls)]:
                own = polls.loc[polls['pollster_id'] == pid]
                self.series['weight'] = np.where(is_pollster == pid, 0., weights.to_numpy(dtype=float))
                try:
                    for name in names:
                        reg = self.fit(name, max_fc=0, ret_stat=False)
                        if reg is None:
                            continue
                        avg = (reg['mean'] if isinstance(reg, pd.DataFrame) else reg).reindex(own.index).to_numpy(dtype=float)
                        resid = own[name].to_numpy(dtype=float) - avg
                        level = np.clip(avg / 100., 0.005, 0.995)
                        var = 1e4 * level * (1. - level) / own['sample_size'].to_numpy(dtype=float)
                        ok = np.isfinite(resid) & np.isfinite(var)
                        if ok.sum() < 2:
                            continue
                        r, k = resid[ok], int(ok.sum())
                        rows.append({
                            'pollster_id': pid, 'name': name, 'k': k,
                            'ss_obs': float(np.square(r - r.mean()).sum()), 'ss_exp': float((1. - 1. / k) * var[ok].sum())
                        })
                finally:
                    self.series['weight'] = weights

        out = self.pool_herding(pd.DataFrame(rows, columns=['pollster_id', 'name', 'k', 'ss_obs', 'ss_exp']))
        out.insert(0, 'pollster', out.index.map(pollster_names))

        return out

    @staticmethod
    def pool_herding(rows: pd.DataFrame) -> pd.DataFrame:
        """
        Pool the sums of squares of each pollster over the series (M13). `ratio = sqrt(ss_obs / ss_exp)`; under
        pure sampling error `ss_obs / ss_exp · dof` is a chi-square with `dof` degrees of freedom. The series of a
        poll are not independent (they share the respondents), so `dof` takes the conservative count `n - 1`, as
        if they were one series: `p_value` is the probability of a ratio this low or lower without herding.

        Parameters
        ----------
        rows : pd.DataFrame
            One row per pollster and series: `pollster_id`, `name`, `k` (polls), `ss_obs`, `ss_exp`.

        Returns
        -------
        pd.DataFrame
            Indexed by `pollster_id`: `n`, `n_series`, `ss_obs`, `ss_exp`, `dof`, `ratio`, `p_value`.
        """
        columns = ['n', 'n_series', 'ss_obs', 'ss_exp', 'dof', 'ratio', 'p_value']
        if rows.shape[0] == 0:
            return pd.DataFrame(columns=columns, index=pd.Index([], name='pollster_id'), dtype=float)

        out = rows.groupby('pollster_id').agg(n=('k', 'max'), n_series=('name', 'nunique'), ss_obs=('ss_obs', 'sum'), ss_exp=('ss_exp', 'sum'))
        out['dof'] = out['n'] - 1
        x = out['ss_obs'] / out['ss_exp']
        out['ratio'] = np.sqrt(x)
        out['p_value'] = chi2.cdf(x * out['dof'], out['dof'])

        return out[columns]

    @staticmethod
    def shrink_ratio(
        ratio: pd.Series,
        n: pd.Series,
        n_prior: float = 5.
    ) -> pd.Series:
        """
        Shrink a dispersion ratio toward 1 by the polls it rests on: `1 + (ratio - 1) · n / (n + n_prior)`.
        """
        n = n.astype(float)

        return 1. + (ratio.astype(float) - 1.) * n / (n + float(n_prior))

    @staticmethod
    def dispersion_factor(
        ratio: pd.Series,
        herd_ratio: pd.Series,
        max_ratio: float = 10.
    ) -> pd.Series:
        """
        Multiplier of the sample weight of each pollster, symmetric in the dispersion (M12 + M13): `1 / ratio`
        for a pollster more dispersed than its samples allow (`ratio > 1`), its `herd_ratio` for one less
        dispersed (`herd_ratio < 1`, floored at `1 / max_ratio`), 1 otherwise. With `weight_sample ∝ sqrt(n)`,
        both amount to an effective sample `n · factor²`.
        """
        herd = herd_ratio.astype(float).clip(lower=1. / float(max_ratio))
        factor = pd.Series(1., index=ratio.index)
        factor = factor.where(~(herd < 1.), herd)

        return factor.where(~(ratio > 1.), 1. / ratio)

    @staticmethod
    def total_weight(series: pd.DataFrame) -> np.ndarray:
        """
        Weight of each row of a series in the average: the product of its factors, `weight_over · weight_sample
        · weight_rating · weight_mtype`.

        Parameters
        ----------
        series : pd.DataFrame
            Series with the `weight_over`, `weight_sample` and `weight_rating` columns and, optionally,
            `weight_mtype` (a frame without it, as those built before the factor existed, counts it as 1).

        Returns
        -------
        np.ndarray
            The weight of each row, NaN where any of its factors is.
        """
        weight = (
            series['weight_over'].to_numpy(dtype=float) * series['weight_sample'].to_numpy(dtype=float)
            * series['weight_rating'].to_numpy(dtype=float)
        )
        if 'weight_mtype' in series.columns:
            weight = weight * series['weight_mtype'].to_numpy(dtype=float)

        return weight

    @staticmethod
    def apply_dispersion(
        series: pd.DataFrame,
        dispersion: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Multiply the sample weight of the polls of each pollster by its `factor` and recompute the total
        weight (`total_weight`). Rows of official results are never touched.
        Returns a copy.

        Parameters
        ----------
        series : pd.DataFrame
            Forecaster series with `pollster`, `pollster_id` (column or index level) and the weight columns.
        dispersion : pd.DataFrame
            Indexed by `pollster_id` with a `factor` column (see `house_dispersion`).
        """
        out = series.copy()
        is_poll = out['pollster'].notnull().to_numpy()
        if 'pollster_id' in out.index.names:
            pids = out.index.get_level_values('pollster_id').to_numpy()
        else:
            pids = out['pollster_id'].to_numpy()

        factor = pd.Series(pids).map(dispersion['factor']).fillna(1.).to_numpy(dtype=float)
        factor = np.where(is_poll, factor, 1.)
        out['weight_sample'] = out['weight_sample'].to_numpy(dtype=float) * factor
        out['weight'] = Forecaster.total_weight(out)

        return out

    # --- House effects (M6) ------------------------------------------------------------------------------

    def load_house_history(self) -> pd.DataFrame:
        """
        History of house effects usable as a prior for this event (M11b: global): the rows of
        `pollsters_parties` of **every** scope for the elections held strictly before the event, with the
        weight of their scope (`w_scope`: the `rating_weight` of the catalogue, 1 national and 0.5 regional) and
        the root of their party (`root`, by `parent_id`: what the CIS does with the PSOE in the general elections
        informs the PSC in Catalonia, and the other way round).
        """
        history = self.usable_history(get_house_effects(scope=None, date_to=self.event_date))
        if history.shape[0] == 0:
            return history

        weights = get_scopes()['rating_weight']
        roots = party_roots(get_parties())
        history = history.copy()
        history['w_scope'] = history['event_scope'].astype(str).map(weights).fillna(1.).astype(float)
        history['root'] = history['party'].astype(str).map(roots).fillna(history['party'].astype(str))

        return history

    @staticmethod
    def require_polls(
        polls: pd.DataFrame,
        scope: str,
        event_date: str
    ) -> pd.DataFrame:
        """
        Polls of the event, or a `NoPollsError` (a `ValueError`) naming it when there is none (e.g. the next election of a
        community that has just voted): nothing can be forecast without polls.
        """
        if polls.shape[0] == 0:
            raise NoPollsError('No polls for {} {}: nothing to forecast'.format(scope, event_date))

        return polls

    @staticmethod
    def usable_history(
        history: pd.DataFrame,
        min_events: int = 3
    ) -> pd.DataFrame:
        """
        History of house effects usable as a prior: with fewer than `min_events` past elections (pairs of
        scope and date) it is discarded, so that the prior is 0 and only the deviation of the cycle acts.

        Parameters
        ----------
        history : pd.DataFrame
            Rows of `pollsters_parties` of the past elections.
        min_events : int, optional
            Elections needed.

        Returns
        -------
        pd.DataFrame
            `history`, or an empty frame with its columns.
        """
        if history.shape[0] == 0:
            return history
        keys = ['event_scope', 'event_date'] if 'event_scope' in history.columns else ['event_date']
        if history[keys].drop_duplicates().shape[0] < min_events:
            return history.iloc[:0]

        return history

    def fit_house_effects(
        self,
        n_iter: Optional[int] = None,
        min_polls: Optional[int] = None,
        prior: Optional[str | pd.DataFrame] = 'default'
    ) -> pd.DataFrame:
        """
        Estimate the house effect of each pollster on each series and subtract it from its polls.

        Backfitting: the average of each series is fitted on the corrected polls of the previous iteration
        (the raw polls the first time); the deviation of each pollster is the weighted mean of the residuals
        of its raw polls against that average (`house_deviations`, with the weights of the polls in the
        average, `weight`, decayed with the age of the poll); it is combined with the prior of the pollster on
        that series (`house_prior`: its centred deviations from the results of past elections, or 0) by a
        normal-normal update (`normal_update`); the effects are re-centred so that their mean, weighted by
        the weight of each pollster in the average, is 0 (`center_effects`: the level of the average over the
        cycle does not depend on the correction, only on which pollsters publish around each date) and
        subtracted from the raw polls (`apply_house_effects`). Rows of official results are never touched;
        `series_raw` keeps the uncorrected series and `house_effects` the table of effects.

        The overlap rule leaves only the last delivery of a tracking with weight in the average, so a pollster
        that publishes nothing else would have a single weighted poll, never reach `min_polls` and keep its prior
        however many deliveries it has. That is why the deviation is measured with all the polls of the pollster,
        each with its sample and rating weight (its weight without the overlap factor, nor the factor of its
        methodology type, `weight_mtype`): `he_params['count_overlapped']`, on by default. The effects are still
        centred with the real weight of each pollster and the average still counts only the polls the overlap
        rule keeps. With the option off the deviation is measured with the weights of the average, as before
        2026-11-30.

        Parameters
        ----------
        n_iter : int, optional
            Backfitting iterations (`he_params['n_iter']` by default).
        min_polls : int, optional
            Polls a pollster needs in the cycle to inform its effect (`he_params['min_polls']` by default).
        prior : {'auto'}, pd.DataFrame or None, optional
            `'auto'` loads the history from the database (`load_house_history`); a frame with the columns of
            `pollsters_parties` uses it directly; `None` uses a prior of 0 for every pollster (the effect is
            the deviation of the cycle alone). By default, `he_params['prior']`.

        Returns
        -------
        pd.DataFrame
            Indexed by `(pollster_id, name)`: `pollster`, `n`, `w`, `level`, `dev`, `dev_err`, `prior`,
            `prior_err`, `effect`, `effect_err`, `center`.
        """
        p = self.he_params
        n_iter = p['n_iter'] if n_iter is None else int(n_iter)
        min_polls = p['min_polls'] if min_polls is None else int(min_polls)
        if isinstance(prior, str) and prior == 'default':
            prior = p['prior']

        if isinstance(prior, str) and prior == 'auto':
            history = self.load_house_history()
        elif isinstance(prior, pd.DataFrame):
            history = prior
        else:
            history = None
        roots = {}
        if history is not None and history.shape[0] > 0:
            history = history.loc[history['dev_result_c'].notnull()]
            # The history of a party is that of its root lineage (`load_house_history`); a frame given by the
            # caller without `root` is grouped by party
            key = 'root' if 'root' in history.columns else 'party'
            history_groups = {k: g for k, g in history.groupby(['pollster_id', key], observed=True)}
            if key == 'root':
                roots = party_roots(get_parties()).to_dict()
        else:
            history_groups = {}

        raw = self.series_raw
        is_poll = raw['pollster'].notnull()
        polls = raw.loc[is_poll].reset_index(raw.index.names[1:])
        pollster_names = polls.groupby('pollster_id', observed=True)['pollster'].first()

        # Weights of the polls in the average (overlap, sample and rating of their pollster), decayed with their
        # age (the current methodology of a pollster matters more than the one of the beginning of the cycle).
        # The rating has to be in: the effects are centred with these weights, and a pollster the average barely
        # listens to would otherwise drag the consensus every other pollster is measured against
        age = (pd.Timestamp(self.date_last) - polls.index).days / 365.25
        decay = np.power(p['year_decay'], np.clip(age, 0, None))
        weights = (polls['weight'].astype(float) * decay).fillna(0.)
        # Weights of the measure of each deviation: the same ones or, with `count_overlapped`, those the polls
        # would have without the overlap rule, so that the deliveries of a tracking count
        measure = weights
        if p['count_overlapped']:
            measure = (polls['weight_sample'].astype(float) * polls['weight_rating'].astype(float) * decay).fillna(0.)

        ref_date = pd.Timestamp(self.date_end)
        names = list(self.names)
        effects = None
        current = raw

        for _ in range(max(n_iter, 1)):
            self._set_series(current)

            fitted = {}
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for name in names:
                    reg = self.fit(name, max_fc=0, ret_stat=False)
                    if reg is not None:
                        fitted[name] = reg
            if len(fitted) == 0:
                break
            fitted = pd.DataFrame(fitted)

            dev = self.house_deviations(polls, fitted, list(fitted.columns), measure, min_polls=min_polls,
                                        center_weights=weights)
            if dev.shape[0] == 0:
                break

            # Level of each series: mean of the fitted average over its last 30 days
            level = {n: float(np.nanmean(fitted[n].dropna().iloc[-30:])) if fitted[n].notnull().any() else 0. for n in fitted.columns}

            priors = np.array([
                self.house_prior(
                    history_groups.get((pid, roots.get(name, name))), level[name], ref_date,
                    year_decay=p['year_decay'], he_tau=p['tau'], he_prior_events=p['prior_events'],
                    n_cap=p['n_cap'], level_floor=p['level_floor'], rel_cap=p['rel_cap']
                ) for pid, name in dev.index
            ])
            dev['level'] = [level[name] for _, name in dev.index]
            dev['prior'], dev['prior_err'] = priors[:, 0], priors[:, 1]
            # A handful of near-identical polls must not produce an overconfident deviation
            dev_err = np.maximum(dev['dev_err'].to_numpy(dtype=float), p['err_floor'] * dev['prior_err'].to_numpy(dtype=float))
            dev['effect'], dev['effect_err'] = normal_update(
                dev['dev'].to_numpy(dtype=float), dev_err, dev['prior'].to_numpy(dtype=float), dev['prior_err'].to_numpy(dtype=float)
            )

            effects = self.center_effects(dev)  # weighted by the weight of each pollster on each series
            current = self.apply_house_effects(raw, effects, names)

        self._set_series(current)

        if effects is None:
            effects = pd.DataFrame(
                columns=['n', 'w', 'dev', 'dev_err', 'level', 'prior', 'prior_err', 'effect', 'effect_err', 'center'],
                index=pd.MultiIndex.from_tuples([], names=['pollster_id', 'name'])
            )
        effects.insert(0, 'pollster', effects.index.get_level_values('pollster_id').map(pollster_names))
        self.house_effects = effects

        return effects

    # --- House effects (M6): pure helpers -----------------------------------------------------------------

    @staticmethod
    def industry_bias(
        history: pd.DataFrame,
        levels: pd.Series,
        ref_date: pd.Timestamp,
        year_decay: float = 0.9,
        prior_events: float = 1.,
        level_floor: float = 2.,
        rel_cap: float = 0.5
    ) -> pd.DataFrame:
        """
        Industry-wide bias of the polls on each series, from the past elections: the decayed mean over the
        elections of the relative industry deviation (`industry / level`, the mean error of every pollster
        against the result), shrunk toward 0, scaled to the current level; its uncertainty is the dispersion
        between elections (the bias itself when there is only one: no evidence of stability).

        Parameters
        ----------
        history : pd.DataFrame
            Rows of `pollsters_parties` (`event_date`, `party`, `industry`, `level`); optional `event_scope`
            and `w_scope` (weight of the scope of each election, 1 when missing) and `root` (lineage of the
            party, used instead of `party` when present).
        levels : pd.Series
            Current level of each series (percentage points), indexed by name.
        ref_date : pd.Timestamp
            Date the ages are counted from.
        year_decay, prior_events, level_floor, rel_cap : see `house_prior`.

        Returns
        -------
        pd.DataFrame
            Indexed by name: `n_events`, `rel`, `rel_err`, `bias`, `bias_err` (percentage points).
        """
        rows = []
        roots = {}
        if history is None or history.shape[0] == 0:
            hist = None
        else:
            h = history.dropna(subset=['industry', 'level']).copy()
            party = 'root' if 'root' in h.columns else 'party'
            if 'w_scope' not in h.columns:
                h['w_scope'] = 1.
            keys = ['event_scope', 'event_date', party] if 'event_scope' in h.columns else ['event_date', party]
            hist = h.groupby(keys, observed=True)[['industry', 'level', 'w_scope']].first().reset_index().rename(columns={party: 'party'})
            if party == 'root':
                roots = party_roots(get_parties()).to_dict()

        for name, level in levels.items():
            lvl = max(float(level) if np.isfinite(level) else 0., level_floor)
            h = hist.loc[hist['party'] == roots.get(name, name)] if hist is not None else None
            if h is None or h.shape[0] == 0:
                rows.append({'name': name, 'n_events': 0, 'rel': 0., 'rel_err': 0., 'bias': 0., 'bias_err': 0.})
                continue

            years = (pd.Timestamp(ref_date) - pd.to_datetime(h['event_date'])).dt.days / 365.25
            w = (np.power(year_decay, years.clip(lower=0)) * h['w_scope'].astype(float)).to_numpy()
            r = np.clip(h['industry'].astype(float) / np.maximum(h['level'].astype(float), level_floor), -rel_cap, rel_cap).to_numpy()
            rel = float((w * r).sum() / (w.sum() + prior_events))
            if len(r) > 1:
                rel_err = float(np.sqrt((w * np.square(r - rel)).sum() / w.sum()))
            else:
                rel_err = abs(rel)
            rows.append({'name': name, 'n_events': int(len(r)), 'rel': rel, 'rel_err': rel_err, 'bias': rel * lvl, 'bias_err': rel_err * lvl})

        return pd.DataFrame(rows, columns=['name', 'n_events', 'rel', 'rel_err', 'bias', 'bias_err']).set_index('name')

    @staticmethod
    def house_deviations(
        polls: pd.DataFrame,
        fitted: pd.DataFrame,
        names: list[str],
        weights: pd.Series | np.ndarray,
        min_polls: int = 5,
        center_weights: Optional[pd.Series | np.ndarray] = None
    ) -> pd.DataFrame:
        """
        Deviation of each pollster from the fitted average, per series name: the weighted mean of the
        residuals `poll - average(date)` of its polls and the standard error of that mean.

        Parameters
        ----------
        polls : pd.DataFrame
            Polls indexed by date (duplicates allowed), with a `pollster_id` column and the `names` columns.
        fitted : pd.DataFrame
            Fitted average with a daily index and the `names` columns (NaN where not fitted).
        names : list of str
            Series to evaluate.
        weights : pd.Series or np.ndarray
            Weight of each poll (aligned with `polls` rows).
        min_polls : int, optional
            Pollsters with fewer residuals get an infinite standard error (no information).
        center_weights : pd.Series or np.ndarray, optional
            Weight of each poll in the average (aligned with `polls` rows), when it differs from the one of the
            measure: the deviation, `n` and the standard error come from `weights` and `w` adds these ones over the
            same polls. By default, `weights`.

        Returns
        -------
        pd.DataFrame
            Indexed by `(pollster_id, name)`, columns `n`, `w` (total weight of the pollster in the average: the
            one `center_effects` centres with), `dev`, `dev_err`.
        """
        w_all = np.asarray(weights, dtype=float)
        c_all = w_all if center_weights is None else np.asarray(center_weights, dtype=float)
        rows = []
        for name in names:
            if name not in polls.columns or name not in fitted.columns:
                continue

            resid = polls[name].to_numpy(dtype=float) - fitted[name].reindex(polls.index).to_numpy(dtype=float)
            frame = pd.DataFrame({'pollster_id': polls['pollster_id'].to_numpy(), 'r': resid, 'w': w_all, 'c': c_all})
            frame = frame.loc[np.isfinite(frame['r']) & np.isfinite(frame['w']) & (frame['w'] > 0)]

            for pid, g in frame.groupby('pollster_id'):
                w, r = g['w'].to_numpy(), g['r'].to_numpy()
                n = len(r)
                sw = w.sum()
                dev = float((w * r).sum() / sw)
                if n >= min_polls and n > 1:
                    neff = sw ** 2 / np.square(w).sum()
                    denom = sw - np.square(w).sum() / sw  # unbiased weighted variance (reliability weights)
                    var = float((w * np.square(r - dev)).sum() / denom) if denom > 0 else 0.
                    dev_err = float(np.sqrt(max(var, 0.) / neff))
                else:
                    dev_err = np.inf
                rows.append({'pollster_id': pid, 'name': name, 'n': n, 'w': float(np.nansum(g['c'].to_numpy())),
                             'dev': dev, 'dev_err': dev_err})

        out = pd.DataFrame(rows, columns=['pollster_id', 'name', 'n', 'w', 'dev', 'dev_err'])

        return out.set_index(['pollster_id', 'name']).sort_index()

    @staticmethod
    def apply_house_effects(
        series: pd.DataFrame,
        effects: pd.DataFrame,
        names: list[str]
    ) -> pd.DataFrame:
        """
        Subtract the house effect of each pollster from its polls (rows with a pollster), series by series.
        Rows of official results are never touched. Returns a copy.

        Parameters
        ----------
        series : pd.DataFrame
            Forecaster series with `pollster`, `pollster_id` and the `names` columns.
        effects : pd.DataFrame
            Indexed by `(pollster_id, name)` with an `effect` column (percentage points).
        names : list of str
            Series to correct.
        """
        out = series.copy()
        is_poll = out['pollster'].notnull().to_numpy()
        if 'pollster_id' in out.index.names:
            pids = out.index.get_level_values('pollster_id').to_numpy()
        else:
            pids = out['pollster_id'].to_numpy()

        for name in names:
            if name not in out.columns:
                continue
            eff = effects.xs(name, level='name')['effect'] if name in effects.index.get_level_values('name') else None
            if eff is None or eff.empty:
                continue
            shift = pd.Series(pids).map(eff).fillna(0.).to_numpy(dtype=float)
            out[name] = out[name].to_numpy(dtype=float) - np.where(is_poll, shift, 0.)

        return out

    @staticmethod
    def house_prior(
        history: pd.DataFrame,
        level: float,
        ref_date: pd.Timestamp,
        year_decay: float = 0.9,
        he_tau: float = 0.08,
        he_prior_events: float = 1.,
        n_cap: int = 10,
        level_floor: float = 2.,
        rel_cap: float = 0.5
    ) -> tuple[float, float]:
        """
        Prior of the house effect of one pollster on one series for the current cycle, from its history in
        past elections: the decayed mean of its relative deviation (`dev_result_c / level`, centred across
        pollsters) shrunk toward 0 and scaled to the current level, with a fixed relative uncertainty.

        Parameters
        ----------
        history : pd.DataFrame
            Rows `event_date`, `dev_result_c`, `level`, `n_result` of the pollster and party in past elections;
            an optional `w_scope` weighs each election by its scope (1 when missing).
        level : float
            Current level of the series (percentage points).
        ref_date : pd.Timestamp
            Date the ages are counted from (the current event).
        year_decay : float, optional
            Yearly decay of the weight of a past election.
        he_tau : float, optional
            Prior standard deviation, relative to the level.
        he_prior_events : float, optional
            Shrinkage toward 0, in "elections of `n_cap` polls" worth of weight.
        n_cap : int, optional
            Cap of the number of polls of an election counted in its weight.
        level_floor : float, optional
            Floor of the level used in the relative deviations (percentage points).
        rel_cap : float, optional
            Cap of the absolute relative deviation of an election.

        Returns
        -------
        tuple of float
            Prior mean and standard deviation, in percentage points.
        """
        lvl = max(float(level) if np.isfinite(level) else 0., level_floor)
        prior_err = float(he_tau * lvl)

        if history is None or history.shape[0] == 0:
            return 0., prior_err

        h = history.dropna(subset=['dev_result_c', 'level', 'n_result'])
        h = h.loc[h['n_result'] > 0]
        if h.shape[0] == 0:
            return 0., prior_err

        years = (pd.Timestamp(ref_date) - pd.to_datetime(h['event_date'])).dt.days / 365.25
        w_scope = h['w_scope'].astype(float) if 'w_scope' in h.columns else 1.
        w = np.power(year_decay, years.clip(lower=0)) * np.minimum(h['n_result'].astype(float), n_cap) * w_scope
        rel = np.clip(h['dev_result_c'].astype(float) / np.maximum(h['level'].astype(float), level_floor), -rel_cap, rel_cap)
        rel_mean = float((w * rel).sum() / (w.sum() + n_cap * he_prior_events))

        return float(rel_mean * lvl), prior_err

    @staticmethod
    def center_effects(
        effects: pd.DataFrame,
        totals: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Re-centre the effects of each series so that their mean, weighted by the weight of each pollster on
        that series (`w` column, or `totals` per pollster if given), is 0: subtracting them then leaves the
        level of the average unchanged. Adds the `center` column (the shift applied) and returns a copy.

        Parameters
        ----------
        effects : pd.DataFrame
            Indexed by `(pollster_id, name)` with `effect` and `w` columns.
        totals : pd.Series, optional
            Total weight of each pollster (indexed by `pollster_id`), instead of the per-series `w`.
        """
        out = effects.copy()
        pids = out.index.get_level_values('pollster_id')
        if totals is not None:
            w = pd.Series(pids).map(totals).fillna(0.).to_numpy(dtype=float)
        else:
            w = out['w'].fillna(0.).to_numpy(dtype=float)
        frame = pd.DataFrame({'name': out.index.get_level_values('name'), 'e': out['effect'].to_numpy(dtype=float), 'w': w})
        frame['we'] = frame['e'] * frame['w']
        sums = frame.groupby('name')[['we', 'w']].sum()
        center = (sums['we'] / sums['w'].where(sums['w'] > 0)).fillna(0.)
        out['center'] = pd.Series(frame['name']).map(center).to_numpy(dtype=float)
        out['effect'] = out['effect'] - out['center']

        return out

    def print_weights(
        self,
        name: str,
        date: Optional[str] = None,
        show: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Print a table with the weights for each poll that affects the estimation at a specific date.

        Parameters
        ----------
        name : str
            Name of the party or block to be fitted.
        date : str or datetime, optional
            Date to choose as the center of the kernel window (see `weights_at` for the default).
        show : bool, optional
            Print the table.

        Returns
        -------
        pd.DataFrame or None
            With `show=False`, the table (`date`, `pollster`, `weight`, `tfs`, `tte`, `sample_size`,
            `weight_kernel`, `weight_over`, `weight_sample`, `weight_rating`, `weight_mtype`); `tfs` counts the
            days since the first poll of the table and `tte` the days until the last one. `None` when
            `weights_at` has nothing.
        """
        out = self.weights_at(name, date)

        if out is None:
            return None

        df = out['polls'].reset_index()
        df['tfs'] = (df.date - df.date.min()).dt.days
        df['tte'] = (df.date.max() - df.date).dt.days
        df['date'] = df.date.dt.strftime('%d-%b')

        df = df[[
            'date', 'pollster', 'weight', 'tfs', 'tte', 'sample_size',
            'weight_kernel', 'weight_over', 'weight_sample', 'weight_rating', 'weight_mtype'
        ]]

        if not show:
            return df
        else:
            # Get the DataFrame styler and print result
            bars = [
                {
                    'color': 'blue-light',
                    'subset': ['weight'],
                    'vmin': 0,
                    'vmax': 3
                },
                {
                    'color': 'purple-light',
                    'subset': ['weight_kernel'],
                    'vmin': 0,
                    'vmax': 1
                },
                {
                    'color': 'yellow-light',
                    'subset': ['weight_over'],
                    'vmin': 0,
                    'vmax': 1
                },
                {
                    'color': 'green-light',
                    'subset': ['weight_sample'],
                    'vmin': 0,
                    'vmax': 2
                },
                {
                    'color': 'red-light',
                    'subset': ['weight_rating'],
                    'vmin': 0,
                    'vmax': 2
                },
                {
                    'color': 'orange-light',
                    'subset': ['weight_mtype'],
                    'vmin': 0,
                    'vmax': 1
                }
            ]

            dfs = get_df_styler(
                df,
                bars=bars,
                styles=table_styles
            )

            print_styler(dfs=dfs)

    def plot_weights(
        self,
        name: str,
        date: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        path: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Plot the weights for each poll that affects the estimation at a specific date: the polls sized and
        shaded by their weight, the local line of that day with its band and the kernel bell on a twin axis
        (see `weights_at`).
        """
        _plt_params = dict(
            freq='D', margin=0.05, legend=True, title=None, note=None
        )
        _fig_params = dict(
            figsize=(20, 10)
        )

        out = self.weights_at(name, date)

        if out is None:
            return

        plt_params = get_params(_plt_params, None, 'plt_params', **kwargs)
        fig_params = get_params(_fig_params, None, 'fig_params', **kwargs)

        df, dr, bell, stats = out['polls'], out['line'].copy(), out['kernel'], out['stats']
        date = stats['date']
        dr['cint'] = dr['cmax'] - dr['mean']
        dt_from, dt_to = dr.index[0], dr.index[-1]

        cmap = build_color_seq_map('blue', beta=0.1)
        sw_scaled = df.weight / df.weight.max(axis=0)
        color = [cmap(i) for i in sw_scaled]
        s = (200 * (1 + sw_scaled)).values.round().astype(int)

        lbl_reg = 'Forecast: {} | CI 95%: {}'.format(
            format_number(stats['mean']),
            format_number(stats['cmax'] - stats['mean'])
        )
        lbl_score = 'Error: {}'.format(format_number(stats['err']))

        fig, ax = create_figure(ax=ax, **fig_params)
        fig = fig if fig is not None else ax.figure  # `create_figure` gives no figure for a given axis

        col_params = {
            'mean': dict(cm=get_color('blue'), label=lbl_reg),
            'cmin': dict(cm=get_color('yellow'), lw=2, ls='--', label=lbl_score),
            'cmax': dict(cm=get_color('yellow'), lw=2, ls='--', label=None)
        }

        ax.axvline(date, color=get_color('grey-light'), ls='--', lw=2, alpha=0.5)
        ax.axhline(stats['mean'], color=get_color('grey-light'), ls='--', lw=2, alpha=0.5)

        ax.scatter(
            df.index.values,
            df['pct_adj'].values,
            s=s,
            marker='.',
            color=color,
            label=None
        )

        plot_series(
            dr[['mean', 'cmin', 'cmax']],
            dt_from=dt_from,
            dt_to=dt_to,
            freq=plt_params['freq'],
            fmt='{}%',
            legend=False,
            col_params=col_params,
            ax=ax
        )

        ax2 = ax.twinx()
        ax2.plot(
            bell.index.values,
            bell.values,
            color=get_color('purple-light'),
            lw=2,
            label='Kernel'
        )
        ax2.set_ylim([0, 1])
        ax2.set_yticks([])

        lh = {
            label: handle for ax in fig.axes for handle, label in zip(*ax.get_legend_handles_labels())
        }
        ax.legend(
            handles=lh.values(),
            labels=lh.keys(),
            loc='upper left'
        )

        set_title(plt_params['title'], ax=ax)
        set_note(plt_params['note'], ax=ax)

        plot_figure(show=show, path=self.get_path(path), fig=fig)

    def plot_bws(
        self,
        name: str,
        bw: Optional[float] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        path: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Plot kernel adaptive bandwidth selection for each day in the index.
        """
        _plt_params = dict(
            n_iter=None, min_delta=None,
            dt_min=None, dt_max=None, ymax=None, yticks=None, freq='M', grid=True,
            margin=0.05, title=None, note=None
        )
        _fig_params = dict(
            figsize=(20, 10)
        )

        plt_params = get_params(_plt_params, None, 'plt_params', **kwargs)
        fig_params = get_params(_fig_params, None, 'fig_params', **kwargs)

        df = self.fc_series[self.fc_series[name].notnull()]
        ix = self.fc_index[(self.fc_index >= df.index.min()) & (self.fc_index <= df.index.max())]
        weights = df.weight.values

        x = df.tfs.values
        z = np.arange(np.min(x), np.max(x) + 1)

        kernel = Kernel(
            x, weights=weights,
            bw=bw or self.reg_params['bw'],
            n_iter=plt_params['n_iter'] or self.reg_params['bw_kwargs']['n_iter'],
            min_delta=plt_params['min_delta'] or self.reg_params['bw_kwargs']['min_delta'],
            bw_cap=self.reg_params.get('bw_cap')
        )
        bw = kernel.get_bw_fixed()
        kbw = kernel.get_bw_adaptive(p=z)
        d = pd.Series(kbw, index=ix, name='BW')

        dt_min = plt_params['dt_min']
        if dt_min is None:
            dt_min = self.date_start
        elif not isinstance(dt_min, datetime):
            dt_min = pd.to_datetime(dt_min)

        dt_max = plt_params['dt_max']
        if dt_max is None:
            dt_max = np.min([
                pd.to_datetime('now').floor('d', ambiguous=False),
                self.date_end
            ])
        elif not isinstance(dt_max, datetime):
            dt_max = pd.to_datetime(dt_max)

        fig, ax = create_figure(ax=ax, **fig_params)

        plot_series(
            d,
            dt_min=dt_min,
            dt_max=dt_max,
            freq=plt_params['freq'],
            ymin=0,
            ymax=plt_params['ymax'],
            yticks=plt_params['yticks'],
            cm=get_color('blue'),
            ax=ax
        )

        ax.axhline(
            bw,
            color=get_color('grey-light'), ls='--', lw=2, alpha=0.5,
            label='Init: {}'.format(format_number(bw))
        )

        ax.legend(
            loc='upper right'
        )

        set_title(plt_params['title'], ax=ax)
        set_note(plt_params['note'], ax=ax)

        plot_figure(show=show, path=self.get_path(path), fig=fig)

    def plot_forecast_output(
        self,
        data: Optional[pd.DataFrame] = None,
        names: Optional[list[str] | dict[str, Any] | str] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        path: Optional[str] = None,
        **kwargs
    ) -> None:
        _plt_params = dict(
            dt_max=None, polar=False, show_previous=False, size=0.8, vmax=None, ticks=None,
            fmt=None, cm=None, grid=True, legend=True, title=None, note=None
        )
        _fig_params = dict(
            figsize=None
        )

        if isinstance(names, str):
            names = self.bmaps[names]

        if isinstance(names, dict):
            blocks = build_blocks(names, self.colors)
            names = self.names
            block_map = True
        elif isinstance(names, list):
            blocks = self.blocks.loc[names]
            block_map = False
        else:
            blocks = self.blocks
            names = self.names
            block_map = False

        plt_params = get_params(_plt_params, None, 'plt_params', **kwargs)
        fig_params = get_params(_fig_params, None, 'fig_params', **kwargs)

        d = {}
        if plt_params['show_previous']:
            d['Anterior'] = self.series.iloc[0]
        if data is not None:
            d['Resultados'] = data.copy()
        else:
            d['Resultados'] = self.get_forecast(date=plt_params['dt_max'])

        for k, v in d.items():
            for n in names:
                if n not in v.index:
                    v.loc[n] = 0

            d[k] = v[names]

        names = d['Resultados'].sort_values(ascending=False).index.tolist()

        df = pd.DataFrame.from_dict(d, orient='index')[names]
        if block_map:
            df = group_results(df, blocks=blocks)
        if plt_params['vmax'] and plt_params['vmax'] > df.sum(axis=1).min():
            df['Otros'] = plt_params['vmax'] - df.sum(axis=1)

        idx = df.index.values
        labels = list(df.columns)

        cm = blocks.color.to_dict() | {'Otros': get_color('grey-alpha')}
        cm = df.columns.map(cm).tolist()

        is_polar = plt_params['polar']

        if is_polar:
            fig_params['projection'] = 'polar'

        if fig_params['figsize'] is None:
            if is_polar:
                fig_params['figsize'] = (20, 14)
            else:
                fig_params['figsize'] = (20, len(idx) * 2)

        fig, ax = create_figure(ax=ax, **fig_params)

        g = None
        for i, k in enumerate(idx):
            x = df.loc[k].values.astype(float)
            b = df.loc[k].cumsum().shift().fillna(0).values.astype(float)
            h = plt_params['size']

            if is_polar:
                x = 2 * np.pi * x / 200
                b = 2 * np.pi * b / 200

            g = ax.barh(
                k, width=x, left=b, height=h, color=cm, edgecolor='w', linewidth=1
            )

            annot = np.array([format_number(v, 1) for v in df.loc[k].values.astype(float)])
            if plt_params['fmt'] is not None:
                annot = np.array([plt_params['fmt'].format(v) for v in annot])

            for j in np.arange(len(labels)):
                values = x[j] / 2. + b[j]
                y = list(idx).index(k)

                ax.text(
                    values, y, annot[j],
                    ha='center', va='center', color=get_text_color(cm[j]), weight=600
                )

        if is_polar:
            ax.set_thetalim((0, np.pi))
            ax.set_theta_zero_location('W')
            ax.set_theta_direction(-1)

            ax.set_xticks([])
            ax.set_xticklabels([])
            rorigin = np.abs(ax.get_rmin() * 2)
            if df.shape[0] < 2:
                rorigin *= 2
                ax.set_yticks([])
                ax.set_yticklabels([])

            ax.set_rorigin(-rorigin)
            ax.spines[:].set_color('none')
        else:
            ax.set_xlim([0, df.loc['Resultados'].sum()])
            if isinstance(plt_params['ticks'], (list, tuple)):
                ax.set_xticks(plt_params['ticks'])
            elif plt_params['ticks'] is not None:
                set_num_locator(n=plt_params['ticks'], axis='x', ax=ax)

            xticklabels = [format_number(t) for t in ax.get_xticks()]
            if plt_params['fmt'] is not None:
                xticklabels = [plt_params['fmt'].format(t) for t in xticklabels]
            ax.set_xticklabels(xticklabels)

            if df.shape[0] < 2:
                ax.set_yticks([])
                ax.set_yticklabels([])

            ax.spines[['top', 'right', 'left']].set_color('none')

        ax.grid(False)
        if plt_params['legend'] and g is not None:
            ax.legend(
                handles=g.get_children(),
                labels=labels,
                loc='lower right',
                ncol=len(labels),
                bbox_to_anchor=(1, 1.05)
            )

        set_title(plt_params['title'], y=1.05, ax=ax, loc='left')
        set_note(plt_params['note'], ax=ax)

        plot_figure(show=show, path=self.get_path(path), fig=fig)

    def plot_forecast_series(
        self,
        names: Optional[list[str] | dict[str, Any] | str] = None,
        pollster: Optional[str | int] = None,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        path: Optional[str] = None,
        projection: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> None:
        """
        Plot the poll average of each party or block over time, with the polls and the election results.

        `projection` (see `Simulator.projection`) adds the band of the forecast up to the simulated election:
        a frame indexed by date with columns `(stat, series)` for `stat` in `mean`, `lo`, `hi`, already
        grouped by block. A single date (a nowcast) is drawn as an error bar.
        """
        _col_params = dict(
            ylim=None, ymin=None, ymax=None, yticks=5,
            fmt=None, s=50, lw=3, ls='-'
        )
        _plt_params = dict(
            show_forecast=True, show_ci=False, show_events=True, show_polls=True, show_start=False, show_end=False,
            dt_min=None, dt_max=None, freq='M', grid=True, hlines=None,
            margin=0.05, legend=True, leg_cols=7, title=None, note=None
        )
        _fig_params = dict(
            figsize=(20, 10)
        )

        if isinstance(names, str):
            names = self.bmaps[names]

        if isinstance(names, dict):
            blocks = build_blocks(names, self.colors)
            names = self.names
            series = blocks.index.tolist()
            block_map = True
        elif isinstance(names, list):
            blocks = self.blocks.loc[names]
            series = names
            block_map = False
        else:
            blocks = self.blocks
            names = self.names
            series = self.names
            block_map = False

        col_params = get_params(_col_params, series, 'col_params', **kwargs)
        plt_params = get_params(_plt_params, None, 'plt_params', **kwargs)
        fig_params = get_params(_fig_params, None, 'fig_params', **kwargs)

        dt_min = plt_params['dt_min']
        if dt_min is None:
            dt_min = self.date_start
        elif not isinstance(dt_min, datetime):
            dt_min = pd.Timestamp(dt_min)

        if plt_params['show_start']:
            plt_params['dt_min'] = self.date_start
        else:
            plt_params['dt_min'] = dt_min

        dt_max = plt_params['dt_max']
        if dt_max is None:
            dt_max = np.min([
                pd.Timestamp('now').floor('d', ambiguous=False),
                self.date_end
            ])
        elif not isinstance(dt_max, datetime):
            dt_max = pd.Timestamp(dt_max)

        if plt_params['show_end']:
            plt_params['dt_max'] = self.date_end
        else:
            plt_params['dt_max'] = dt_max

        ymin = 100
        ymax = 0
        cmin = None
        cmax = None
        vlines = []

        if plt_params['show_forecast']:
            if self.forecast[names].isnull().all().all():
                if self.verbose > 0:
                    print('Fit forecast...')

                self.fit_forecast(names)

            forecast = self.forecast.loc[dt_min:dt_max][names]
            if plt_params['show_ci']:
                fc_stat = self.fc_stat.loc[dt_min:dt_max][names]
                cmin = fc_stat.applymap(lambda x: x['cmin'] if isinstance(x, dict) else x)
                cmax = fc_stat.applymap(lambda x: x['cmax'] if isinstance(x, dict) else x)

            if block_map is not None:
                forecast = group_results(forecast, blocks=blocks)
                if plt_params['show_ci']:
                    cmin = group_results(cmin, blocks=blocks)
                    cmax = group_results(cmax, blocks=blocks)

            ymin_ = forecast.min().min()
            if ymin_ < ymin:
                ymin = ymin_
            ymax_ = forecast.max().max()
            if ymax_ > ymax:
                ymax = ymax_

            if plt_params['show_ci']:
                ymin_ = pd.concat([cmin, cmax], axis=1).min().min()
                if ymin_ < ymin:
                    ymin = ymin_
                ymax_ = pd.concat([cmin, cmax], axis=1).max().max()
                if ymax_ > ymax:
                    ymax = ymax_
        else:
            forecast = None

        if plt_params['show_events']:
            events = self.nfc_series[names]
            if not plt_params['show_start']:
                events = events.loc[dt_min:]
            if not plt_params['show_end']:
                events = events.loc[:dt_max]
            if block_map is not None:
                events = group_results(events, blocks=blocks)

            if events.shape[0] > 0:
                vlines += events.index.tolist()

            ymin_ = events.min().min()
            if ymin_ < ymin:
                ymin = ymin_
            ymax_ = events.max().max()
            if ymax_ > ymax:
                ymax = ymax_
        else:
            events = None

        # The polls are shown as they were published: the house effects only enter the average
        fc_series = self.fc_series_raw

        if plt_params['show_polls']:
            polls = fc_series[
                (
                    fc_series.pollster.notnull()
                ) & (
                    fc_series.pollster != pollster
                ) & (
                    fc_series.pollster_id != pollster
                )
            ].loc[dt_min:dt_max][names]
            if block_map is not None:
                polls = group_results(polls, blocks=blocks)

            ymin_ = polls.min().min()
            if ymin_ < ymin:
                ymin = ymin_
            ymax_ = polls.max().max()
            if ymax_ > ymax:
                ymax = ymax_
        else:
            polls = None

        if pollster is not None:
            if isinstance(pollster, str):
                pollster = fc_series[
                    fc_series.pollster == pollster
                ]
            elif isinstance(pollster, int):
                pollster = fc_series[
                    fc_series.pollster_id == pollster
                ]
            pollster = pollster.loc[dt_min:dt_max][names]
            if block_map is not None:
                pollster = group_results(pollster, blocks=blocks)

            ymin_ = pollster.min().min()
            if ymin_ < ymin:
                ymin = ymin_
            ymax_ = pollster.max().max()
            if ymax_ > ymax:
                ymax = ymax_

        if projection is not None:
            projection = projection.loc[:, projection.columns.get_level_values(1).isin(series)]
            if projection.shape[1] > 0:
                ymin = min(ymin, projection.min().min())
                ymax = max(ymax, projection.max().max())
            else:
                projection = None

        if projection is not None and projection.shape[0] > 1 and forecast is not None:
            # The average is drawn up to the anchor; the projection (flat mean, widening band) takes over from it
            forecast = forecast.loc[:projection.index.min()]
            if plt_params['show_ci']:
                cmin, cmax = cmin.loc[forecast.index], cmax.loc[forecast.index]

        cm = blocks.color.to_dict()

        fig, ax = create_figure(ax=ax, **fig_params)

        for n in series:
            if plt_params['show_events']:
                ax.scatter(
                    events[n].index, events[n].values,
                    marker='*', s=(col_params[n]['s'] * 4), c=cm[n], alpha=1, label=None
                )
            if pollster is not None:
                ax.scatter(
                    pollster[n].index, pollster[n].values,
                    marker='o', s=col_params[n]['s'], c=cm[n], alpha=1, label=None
                )
            if plt_params['show_polls']:
                ax.scatter(
                    polls[n].index, polls[n].values,
                    marker='.', s=col_params[n]['s'], c=cm[n], alpha=0.5, label=None
                )

        if pollster is not None:
            for n in series:
                ax.plot(
                    pollster[n].index, pollster[n].values,
                    color=cm[n], lw=col_params[n]['lw'], ls='--', alpha=0.5, label=None
                )

        if plt_params['show_forecast']:
            item_col_params = dict(col_params)
            item_plt_params = dict(plt_params) | dict(vlines=vlines, title=None, note=None)
            item_fig_params = dict(fig_params) | dict(figsize=None)

            for n in series:
                if item_col_params[n]['ymin'] is None and item_col_params[n]['ylim'] is None:
                    item_col_params[n]['ymin'] = ymin * (1. - plt_params['margin'])
                if item_col_params[n]['ymax'] is None and item_col_params[n]['ylim'] is None:
                    item_col_params[n]['ymax'] = ymax * (1. + plt_params['margin'])

            plot_series(
                forecast[series],
                cm=cm,
                ax=ax,
                col_params=item_col_params,
                plt_params=item_plt_params,
                fig_params=item_fig_params
            )

            if plt_params['show_ci']:
                for n in series:
                    ax.fill_between(
                        forecast.index,
                        cmin[n].values,
                        cmax[n].values,
                        color=cm[n],
                        alpha=0.2
                    )

        if projection is not None:
            for n in series:
                if ('mean', n) not in projection.columns:
                    continue

                d = projection.xs(n, axis=1, level=1).dropna()
                if d.empty:
                    continue

                if d.shape[0] == 1:
                    ax.errorbar(
                        d.index, d['mean'].values,
                        yerr=[(d['mean'] - d['lo']).values, (d['hi'] - d['mean']).values],
                        fmt='o', color=cm[n], ms=6, capsize=4, lw=2, label=None
                    )
                else:
                    ax.plot(d.index, d['mean'].values, color=cm[n], lw=col_params[n]['lw'], ls='--', label=None)
                    ax.fill_between(d.index, d['lo'].values, d['hi'].values, color=cm[n], alpha=0.1)

        set_title(plt_params['title'], ax=ax)
        set_note(plt_params['note'], ax=ax)

        plot_figure(show=show, path=self.get_path(path), fig=fig)

    def get_path(self, name: Optional[str] = None) -> str | None:
        if name:
            return '{}/{}'.format(self.path, name)
