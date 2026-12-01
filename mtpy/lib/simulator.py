import json
import numpy as np
import warnings
import pandas as pd
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.stats import norm, t as student_t
from tqdm import tqdm

from typing import Any, Callable, Literal, Optional
from typing_extensions import Self

from ..core.app import Core
from ..core.utils.stat import Stat
from ..core.utils.helpers import unset_categorical
from ..core.utils.dataviz import plot_kde_1d

from .forecaster import Forecaster, check_rating_exponent
from .computer import Computer, check_drift_scale
from .data import (
    get_event_dates, get_event_params, get_event_results, get_event_data, get_parties, get_thresholds,
    get_census, get_districts, get_scope_parent
)
from .mtypes import DROP_MTYPES
from .utils import (
    build_blocks, census_factors, census_shares, census_totals, group_results, logistic_swing, norm_range,
    partial_parties, REGIONAL_LIST_ID
)


def _zero_nan(values: np.ndarray) -> np.ndarray:
    """The array with its NaN as 0 (the `fillna(0)` of the sums)."""
    return np.where(np.isnan(values), 0., values)


def _row_sums(values: np.ndarray) -> np.ndarray:
    """
    Sum of each row of a matrix, NaN as 0, adding the columns one by one in their order: the order of the
    sum is written down so that the last bit of the result does not depend on how the table is stored.
    """
    filled = _zero_nan(np.asarray(values, dtype=float))
    total = np.zeros(filled.shape[0])
    for j in range(filled.shape[1]):
        total = filled[:, j].copy() if j == 0 else total + filled[:, j]

    return total


def _col_sums(values: np.ndarray) -> np.ndarray:
    """Sum of each column of a matrix, each one added as numpy adds a vector (NaN propagates)."""
    return np.ascontiguousarray(np.asarray(values, dtype=float).T).sum(axis=1)


def _aligned(series: pd.Series, index: pd.Index) -> np.ndarray:
    """Values of a series in the order of `index` (NaN where it has no label)."""
    if series.index is index or series.index.equals(index):
        return series.to_numpy()

    return series.reindex(index).to_numpy()


class Simulator(Core):

    OTHERS = '-'  # Residual category: other candidatures and blank votes (same label as the Forecaster)
    TERMINAL_WEEKS = 1  # The polling error is always the terminal one (last week); the drift is added apart
    # Window of the past polls that fit the polling-error estimator: the last poll of each pollster published
    # six or more days before its election (`weeks >= TERMINAL_WEEKS`, the horizon at which the error is read).
    # Fixed on purpose: the `drange` of the run only cuts the polls of the current cycle (a backfill or a
    # backtest raises it to freeze them) and must not shrink the training set to the far-out polls
    ERROR_DRANGE = (7 * TERMINAL_WEEKS - 1, None)
    # Horizon (days) of the past errors of the poll average that fit its estimator with `error_model='average'`
    # (`Computer.get_average_error_estimator`): the terminal one, as the polling error; the drift is added apart
    AVERAGE_ERROR_HORIZON = 6
    ERROR_MODELS = ('polls', 'average')  # Terminal error of the simulation, see `fit_error_estimator`
    DEFAULT_FAN = (0, 7, 14, 30, 60, 90, 180)  # Default horizons (days) of the fan of intervals, see `fan`
    MODES = {'nowcast': None, 'forecast': 'deadline'}  # Default `horizon` param of each mode, see `run`
    SWINGS = ('logistic', 'proportional')  # Rules that project the national shares to the provinces, see `swing_shares`
    # Pseudo-polls at the share implied by the previous election towards which the `geo` share of the polls is
    # shrunk (see `geo_share_estimate`): with one or two polls the previous geography still weighs
    GEO_PRIOR_POLLS = 3

    def __init__(
        self,
        scope: str,
        event_date: str,
        drop_mtypes: Optional[list[str]] = list(DROP_MTYPES),
        drop_ctypes: Optional[list[str]] = ['wban', 'exit'],
        drange: Optional[tuple[int, int] | int] = None,
        alpha: float = 0.05,
        limit_date: Optional[str] = None,
        as_of: Optional[str] = None,
        today: Optional[str] = None,
        mode: Literal['nowcast', 'forecast'] = 'nowcast',
        n_last: int = 1,
        add_errors: bool = True,
        error_model: Literal['polls', 'average'] = 'polls',
        drift_scale: Optional[str | float] = None,
        tail_dof: Optional[int] = None,
        reg_params: Optional[dict[str, Any]] = None,
        smap: Optional[dict[str, str]] = None,
        threshold: Optional[float] = None,
        house_effects: bool = True,
        industry_bias: bool = False,
        he_params: Optional[dict[str, Any]] = None,
        dispersion: bool = True,
        disp_params: Optional[dict[str, Any]] = None,
        composition: Optional[float | str] = None,
        regional_noise: bool = True,
        swing: Literal['logistic', 'proportional'] = 'logistic',
        census: bool = True,
        min_events: Optional[int] = None,
        weight_ratings: Optional[pd.Series | str] = None,
        weight_overrides: Optional[pd.DataFrame] = None,
        rating_exponent: float = 1.0,
        mtype_weights: Optional[dict[str, float]] = None,
        seed: Optional[int] = None,
        verbose: int = 0,
        path: str = None
    ) -> None:
        """
        Initialize the simulator.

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
            If `None`, all the polls will be included. It cuts the polls of the current cycle only: the past polls
            that fit the polling-error estimator keep their own window (`ERROR_DRANGE`, see `fit_error_estimator`).
        alpha : float, optional
            Confidence interval.
        limit_date: str, optional
            The latest day `as_of` may take (see `as_of`): it anchors the reading of the forecast and does not
            filter the polls, whose window is `drange` (to freeze the polls known on a day, raise the lower
            bound of `drange` to the days from that day to `event_date`, as the backtest does).
            If not provided, the date will be set to the last day of the campaign period (defined by `drange`).
        as_of: str, optional
            The day on which the forecast is read: the anchor of the nowcast. By default the earliest of the last
            day actually fitted (`last poll + max_fc`), `limit_date` and `today`: the average is never read in
            the future (2026-10-26; the backtest and the backfills already read on their own day). The horizons
            of the simulation (see `run`) are counted from this day up to `event_date`, treated as the deadline
            of the legislature.
        today: str, optional
            The day taken as today for the default `as_of`; the current date in Europe/Madrid by default.
        mode : {'nowcast', 'forecast'}, optional
            Default horizon of the simulated election (see `run`, `horizon`, `vote_forecast`): `'nowcast'`
            (default) holds it at `as_of`, with the polling error only; `'forecast'` holds it at `event_date`
            (`horizon='deadline'`), adding the drift of the opinion over the `horizon_max` days left. The point
            estimate is the same in both modes (the drift has zero mean): only the intervals widen.
        n_last: int, optional
            The number of last polls to include by each pollster.
            If not provided, only each pollster's last poll will be included.
        add_errors: bool, optional
            Whether to include error margins and confidence intervals in the simulation.
        error_model : {'polls', 'average'}, optional
            Terminal error `e` added to the standard error of the average (see `fit_error_estimator`): `'polls'`
            (default) the error of a single poll (`Computer.get_error_estimator`); `'average'` the error of the
            poll average itself in the past elections, net of its standard error
            (`Computer.get_average_error_estimator` at `AVERAGE_ERROR_HORIZON` days), which falls back to
            `'polls'` with a warning when the `average_errors` table has too few rows. The model actually used
            is `error_model_used`.
        drift_scale : {'auto'} or float, optional
            Multiplier of the drift variance (`Computer.get_drift_estimator`, see `DriftEstimator.fit_scale`):
            `'auto'` fits it on the errors of the poll average of the past elections (table `average_errors`,
            1 with a warning without rows), a positive number fixes it, `None` (default) leaves 1. The value used
            is `v2drift.scale`.
        tail_dof : int, optional
            Degrees of freedom of the Student t of the draw (`build_frame`) and of the fan (`fan`), the same for
            every party: an integer of at least 2. `None` (default) takes `nobs - 2` of each party, at least 3.
        reg_params : dict of str, optional
            Parameters for the regression estimator.
            If `None`, the default parameters will be used.
        smap: dict[str, str], optional
            The party source map.
        threshold : float, optional
            Legal threshold, as a percentage of the valid votes of each district, below which a candidature
            is excluded from the seat allocation. Applied when `split=True`. `None` (default) takes the
            thresholds of the scope (`data/es-scopes.csv`: 3 % in `es`, art. 163.1.a LOREG; some communities
            have an alternative one over the whole scope, `threshold_scope`), with the override of the event
            in `data/params.json`. A number fixes the district threshold and drops the alternative; 0
            disables it.
        house_effects : bool, optional
            Subtract the house effect of each pollster (its systematic deviation on each series, estimated in
            the cycle with a prior from its past elections) from its polls before averaging. See
            `Forecaster.fit_house_effects`.
        industry_bias : bool, optional
            Shift the poll average of each party by the industry-wide bias measured in the past elections
            (see `Forecaster.industry_bias`), adding its uncertainty to the error. Off by default: the bias is
            inconsistent between elections for most parties.
        he_params : dict, optional
            Parameters of the house effects estimation, see `Forecaster.set_he_params`.
        dispersion : bool, optional
            Weigh the polls of each pollster by its effective sample, the one that would produce the
            dispersion of its figures around the average (M12). See `Forecaster.fit_dispersion`.
        disp_params : dict, optional
            Parameters of the effective sample, see `Forecaster.set_disp_params`. By default the weight of the
            pollsters less dispersed than their samples allow is also reduced (M13); `{'herding': False}` keeps
            only the penalty of the over-dispersed ones (M12).
        composition : float or 'auto', optional
            Joint noise of the national parties: the ratio between the variance of the sum of their errors and
            the sum of their variances (`Computer.composition_ratio`). `'auto'` estimates it from the past
            elections (about 0.2); a number fixes it; `None` (default) or 1 draws every party independently.
            The marginal intervals are the same in every case (see `build_frame`); the backtest is neutral
            between the two, slightly better independent at short horizons and joint at long ones (M7).
        regional_noise : bool, optional
            Add to the provincial projection the deviations from the swing observed between elections: a
            multiplicative shock per party and autonomous community and a smaller one per province, keeping
            the national share of each party (M9, `apply_swing_noise`). The national draw is identical with
            or without them (own random generator, `seed + 1`).
        swing : {'logistic', 'proportional'}, optional
            Rule that projects the national share of each party to the provinces from its previous results
            (`swing_shares`). `'logistic'` (default) multiplies its odds `p / (100 - p)` by the same factor in
            every province (`utils.logistic_swing`): where the party was already strong it grows less than
            its national ratio, and a share never passes 100. `'proportional'` multiplies the share itself by
            the national ratio, the rule used up to 2026-11-10; it is kept to compare both in the backtest.
            The deviations of `regional_noise` are measured against the same rule.
        census : bool, optional
            Weigh each district by the valid votes of the previous election times the change of its resident
            electoral census since then (`data/census/{scope}.csv`), instead of by those votes alone: the
            districts whose census grew more count more in the national share, and the national ratio of each
            party is measured against the previous result recomputed with those weights (`apply_census`).
            On by default since 2026-11-21 (method 19); a scope without the census of both elections is left untouched
            (`census_applied`).
        min_events : int, optional
            Featured elections of the scope held before the event needed to fit the estimators (polling
            error, drift, seats, composition) on the scope itself; with fewer, they are fitted on its parent
            scope (`es`). `None` (default) always uses the parent: the own estimators of the regional scopes
            did not improve the backtest (M11 validation). A scope without parent always uses its own
            elections. See `estimator_scope`.
        weight_ratings : pd.Series or str, optional
            For the backtest: ratings recomputed in memory, indexed by (`event_date`, `pollster_id`), that
            replace the stored `weight_rating` of the polls (see `Forecaster`); the string `'flat'` weighs every poll with
            rating 1. `None` (default) uses the stored ones.
        weight_overrides : pd.DataFrame, optional
            Weights of the polls recomputed in memory, indexed by (`date`, `pollster_id`, `sponsor_id`), that
            replace the stored `weight_over`, `weight_sample` or `weight_rating` of the matching polls (see
            `Forecaster`). `None` (default) uses the stored ones.
        rating_exponent : float, optional
            Exponent of the rating weight of each poll, passed to the `Forecaster` (finite, >= 0). 1 (default)
            keeps the weights; 0 makes every poll weigh the same rating.
        mtype_weights : dict, optional
            Factor that multiplies the weight of the polls of each methodology type in the average
            (``{mtype: factor}``), passed to the `Forecaster`. `None` (default) takes those of the model
            (`mtypes.MTYPE_WEIGHTS`); an empty dict discounts none.
        seed : int, optional
            Base random seed.
        verbose : int, optional
            Level of verbosity.
        path : str, optional
            Path where the model outputs (forecasts, figures) are stored, relative to the app file system root
            (`files/`). Input data (`params.json`, maps) is always read from the versioned `data/` directory.
        """
        if mode not in self.MODES:
            raise ValueError('`mode` must be one of {}'.format(list(self.MODES)))
        if error_model not in self.ERROR_MODELS:
            raise ValueError('`error_model` must be one of {}'.format(list(self.ERROR_MODELS)))
        if swing not in self.SWINGS:
            raise ValueError('`swing` must be one of {}'.format(list(self.SWINGS)))
        drift_scale = check_drift_scale(drift_scale)
        tail_dof = self._check_tail_dof(tail_dof)
        rating_exponent = check_rating_exponent(rating_exponent)

        super().__init__()

        self.scope = scope
        self.event_date = event_date
        self.mode = mode
        self.parent = get_scope_parent(scope)  # Parent scope (`es` for the autonomous communities), if any
        self.house_effects = bool(house_effects)
        self.industry_bias = bool(industry_bias)
        self.he_params = he_params
        self.dispersion = bool(dispersion)
        self.disp_params = disp_params
        self.composition = composition
        self.regional_noise = bool(regional_noise)
        self.swing = swing
        self.census = bool(census)
        self.census_applied = False  # Set by `apply_census`
        self.census_pcts = None  # Previous shares with the national row reweighted, see `apply_census`
        self.min_events = None if min_events is None else int(min_events)
        self.weight_ratings = weight_ratings
        self.weight_overrides = weight_overrides
        self.rating_exponent = rating_exponent
        self.mtype_weights = mtype_weights
        self.industry_bias_table = None  # Bias applied to each party when `industry_bias` is on, see `build_forecast`
        self.drop_mtypes = drop_mtypes
        self.drop_ctypes = list(drop_ctypes) if drop_ctypes else []

        self.drange = norm_range(drange)
        self.alpha = alpha
        self.n_last = n_last
        self.add_errors = add_errors
        self.error_model = error_model
        self.error_model_used = None  # Set by `fit_error_estimator`
        self.drift_scale = drift_scale
        self.tail_dof = tail_dof
        self.reg_params = reg_params
        self.smap = smap
        if threshold is None:
            self.threshold, self.threshold_scope = get_thresholds(self.scope, self.event_date)
        else:
            self.threshold, self.threshold_scope = float(threshold), None

        self.seed = seed  # Base random seed
        self.verbose = verbose  # Print progress
        self.path = path or '.'  # Path to the model files, relative to the app file system root (files/)

        # Event params: derived from the data and overridden by `data/params.json` when the event is listed
        self.event_params = get_event_params(self.scope, self.event_date, path=self.path)

        self.names = self.event_params['parties']['event']

        if limit_date is not None:
            self.limit_date = limit_date
        else:
            self.limit_date = (
                pd.to_datetime(self.event_date) - pd.DateOffset(days=self.drange[0])
            ).strftime('%Y-%m-%d')

        # `event_date` is the deadline of the legislature, not necessarily the election day: the forecast is
        # anchored at `as_of` (set by `build_forecast`) and `horizon_max` days remain up to the deadline
        self.deadline = pd.Timestamp(self.event_date)
        self._as_of = pd.Timestamp(as_of) if as_of is not None else None
        self.today = today
        self.as_of = None
        self.horizon_max = None
        self.ages = None  # Age of each party at `as_of` (years since its first poll), see `party_ages`

        if self.smap is None:
            self.smap = self.event_params.get('smap', {})

        for key, rules in self.smap.items():
            if isinstance(rules, dict):
                self.smap[key] = [rules]

        # The poll average of each party also counts the polls of the parties it inherits (smap `agg` rules):
        # e.g. the polls of UP and MP before SUMAR existed, or of Cs for PP in 2023
        self.model = Forecaster(
            scope=self.scope,
            event_date=self.event_date,
            drange=self.drange,
            bmap=self.poll_blocks(self.names, self.smap),
            drop_mtypes=self.drop_mtypes,
            drop_ctypes=self.drop_ctypes,
            reg_params=self.reg_params,
            alpha=self.alpha,
            house_effects=self.house_effects,
            he_params=self.he_params,
            dispersion=self.dispersion,
            disp_params=self.disp_params,
            weight_ratings=self.weight_ratings,
            weight_overrides=self.weight_overrides,
            rating_exponent=self.rating_exponent,
            mtype_weights=self.mtype_weights,
            verbose=self.verbose,
            path=self.path
        ).build_series()

        # Previous election (base of the provincial projection): first non-poll row of the Forecaster series
        self.prev_date = self.model.nfc_series.index[0].strftime('%Y-%m-%d')

        # Durations (days) of the past legislatures: the empirical prior of the election date (see `horizon_candidates`)
        all_dates = pd.to_datetime(get_event_dates(scope=self.scope, date_to=self.event_date, skip=1))
        self.durations = [int(d) for d in np.diff(all_dates.values).astype('timedelta64[D]').astype(int)]

        # The estimators (seats, polling error, drift, composition) are fitted on the past elections of the
        # parent scope, or on those of the scope itself with `min_events` (see `estimator_scope`)
        self.n_featured = len([d for d in get_event_dates(scope=self.scope, featured=True) if d < self.event_date])
        self.est_scope = self.estimator_scope(self.scope, self.parent, self.n_featured, min_events=self.min_events)
        self.computer = self._past_computer(self.est_scope)

        # Past polls of the scope itself: the age of its parties is counted from them (see `party_ages`)
        if self.est_scope == self.scope:
            self.computer_own = self.computer
        else:
            self.computer_own = self._past_computer(self.scope, min_polls=1)

        self.parties = get_parties()
        self.cols_forecast = ['mean', 'regional', 'err', 'nobs', 'error']
        self.cols_frame = self.cols_forecast + ['pct', 'pct_err', 'drift', 'std_err', 'rand', 'vpred', 'dof']
        self.cols_unit = ['prev_pct', 'vpred_pct']

        if self.verbose > 0:
            print('Load seats estimator...')

        if self.computer is not None:
            self.v2seats = self.computer.get_seats_estimator()
        else:
            self.v2seats = None

        if self.verbose > 0:
            print('Load errors estimator...')

        self.v2err = self.fit_error_estimator()

        if self.verbose > 0:
            print('Load drift estimator...')

        # Drift of the opinion with the horizon (random walk fitted on the past cycles), see `fit_drift_estimator`
        self.v2drift = self.fit_drift_estimator()

        if self.verbose > 0:
            print('Load swing noise estimator...')

        # Regional and provincial deviations from the swing rule (M9), see `Computer.get_swing_noise`.
        # They are always estimated on the national elections: within an autonomous community only the
        # deviation per district applies (see `_add_swing_noise`), with the provincial curve of `es`
        if not self.regional_noise:
            swing_computer = None
        elif self.parent is None or self.est_scope == self.parent:
            swing_computer = self.computer
        else:
            swing_computer = self._past_computer(self.parent)
        self.v2swing = swing_computer.get_swing_noise(swing=self.swing) if swing_computer is not None else None

        # Districts of the scope: autonomous community of each one (the groups of the regional shocks)
        self.districts = get_districts(self.scope).set_index('region_id')
        self.region_groups = self.districts['reg_code'].to_dict()

        # Composition of the national errors: a common negative correlation between the national parties,
        # set by the ratio between the variance of their sum and the sum of their variances (M7)
        if composition is None or (not isinstance(composition, str) and float(composition) >= 1):
            self.composition_ratio = 1.0
        elif isinstance(composition, str):
            if composition != 'auto':
                raise ValueError("`composition` must be 'auto', a number in (0, 1] or None")
            if self.computer is None:
                warnings.warn('No past elections to estimate the composition ratio: independent draws')
                self.composition_ratio = 1.0
            else:
                self.composition_ratio = self.computer.get_composition_ratio()
        else:
            if float(composition) <= 0:
                raise ValueError('`composition` must be positive (1: independent draws)')
            self.composition_ratio = float(np.clip(float(composition), 0.05, 1.0))
        self.composition_rho = 0.  # Correlation imposed in the last draw (see `build_frame`)

        if self.verbose > 0:
            print('Load region totals...')

        self.default_region = 0  # `region_id` of the national total (see `get_reg_totals`)
        self.reg_totals = self.get_reg_totals()

        self.regions = self.reg_totals.index.tolist()
        self.default_params = {
            'n_sim': 1,
            'split': False,
            'random': False,
            'names': None,
            'regions': None,
            'horizon': self.MODES[self.mode],
            'date_prior': 'historical'
        }

        if self.verbose > 0:
            print('Load previous results...')

        self.prev_results = self.get_prev_results()
        self.prev_totals = self.get_prev_totals()
        if self.census:
            self.apply_census()

        self.params = None
        self.rng = None
        self.rng_swing = None
        self.horizons = None  # Horizon (days from `as_of`) of each simulation, see `build_horizons`
        self.frames = None
        self.units = None
        self.results = None
        self.central_table = None  # Cache of `central_result`
        self.rng_geo = None  # Generator of the shares of the `geo` rules, see `apply_geo_rules`
        self.geo_cache = {}  # Poll shares of each `geo` rule, see `geo_polls`
        self.geo_summary = {}  # Central estimate of each `geo` rule, see `apply_geo_rules`
        self.forecast = None  # Set by `fit_forecast` or `load_forecast`

        if self.verbose > 0:
            print('Set params...')

        self.set_params()

    def set_params(self, reset: bool = False, **kwargs) -> Self:
        if reset or self.params is None:
            self.params = self.default_params.copy()
        elif len(kwargs) == 0:
            return self

        self.central_table = None

        for k, v in self.params.items():
            self.params[k] = kwargs.get(k, v)

        self.params['n_sim'] = int(self.params['n_sim'])
        self.params['split'] = bool(self.params['split'])
        self.params['random'] = bool(self.params['random'])

        if self.params['names'] is not None:
            self.params['names'] = list(self.params['names'])
        else:
            self.params['names'] = self.names

        if not self.params['split']:
            self.params['regions'] = [self.default_region]
        elif self.params['regions'] is not None:
            self.params['regions'] = list(self.params['regions'])
        else:
            self.params['regions'] = self.regions

        horizon = self.params['horizon']
        if horizon is not None and horizon not in ('deadline', 'random'):
            if isinstance(horizon, (str, bool)) or int(horizon) < 0:
                raise ValueError("`horizon` must be None, a non-negative number of days, 'deadline' or 'random'")
            self.params['horizon'] = int(horizon)

        prior = self.params['date_prior']
        if isinstance(prior, str):
            if prior not in ('historical', 'uniform'):
                raise ValueError("`date_prior` must be 'historical', 'uniform' or an array of days")
        else:
            self.params['date_prior'] = np.asarray(prior, dtype=int)

        if self.params['random']:
            self.rng = np.random.default_rng(self.seed)
            # Own generator for the provincial shocks: the national draws do not depend on them
            self.rng_swing = np.random.default_rng(self.seed + 1 if self.seed is not None else None)
            # And another for the shares of the `geo` rules: the other draws do not depend on them either
            self.rng_geo = np.random.default_rng(self.seed + 2 if self.seed is not None else None)
        else:
            self.rng = None
            self.rng_swing = None
            self.rng_geo = None

        return self

    @staticmethod
    def estimator_scope(
        scope: str,
        parent: Optional[str],
        n_featured: int,
        min_events: Optional[int] = None
    ) -> str:
        """
        Scope whose past elections fit the estimators of the simulator: the scope itself when it has no parent
        or when `min_events` is given and it has at least that many featured elections before the event; its
        parent scope otherwise (always, with `min_events=None`).
        """
        if parent is None or (min_events is not None and n_featured >= min_events):
            return scope

        return parent

    def fit_error_estimator(self):
        """
        Fit the estimator of the terminal error of the run on the past elections of the estimator scope and set
        `error_model_used` to the model it follows.

        With `error_model='polls'`, the polling-error estimator (`Computer.get_error_estimator`): the last poll of
        each pollster (`n_last`) published within `ERROR_DRANGE`, the terminal window at which the error is read
        (`TERMINAL_WEEKS`), whatever the `drange` of the run. With `'average'`, the estimator of the error of the
        poll average itself (`Computer.get_average_error_estimator` at `AVERAGE_ERROR_HORIZON` days); when the
        `average_errors` table has too few rows it falls back to the polling error, with a warning.

        Returns
        -------
        LeastSquaresEstimator, AverageErrorEstimator or None
            The fitted estimator; `None` without `add_errors` or without past elections (`computer` is `None`),
            with `error_model_used` `'polls'` (the simulation keeps only the standard error of the average).
        """
        self.error_model_used = 'polls'
        if not self.add_errors or self.computer is None:
            return None

        if self.error_model == 'average':
            estimator = self.computer.get_average_error_estimator(horizon=self.AVERAGE_ERROR_HORIZON)
            if estimator is not None:
                self.error_model_used = 'average'
                return estimator
            warnings.warn("No average errors to fit `error_model='average'` for {} {}: using the polling error".format(
                self.scope, self.event_date))

        return self.computer.get_error_estimator(drange=self.ERROR_DRANGE, n_last=self.n_last)

    def fit_drift_estimator(self):
        """
        Fit the drift estimator of the run on the past cycles of the estimator scope
        (`Computer.get_drift_estimator`), with the multiplier `drift_scale` of its variance.

        Returns
        -------
        DriftEstimator or None
            The fitted estimator; `None` without `add_errors` or without past elections (`computer` is `None`).
        """
        if not self.add_errors or self.computer is None:
            return None

        return self.computer.get_drift_estimator(scale=self.drift_scale)

    def error_events(self) -> list[str]:
        """
        Elections that fit the terminal-error estimator (`fit_error_estimator`): with the polling error, the
        distinct event dates of the past polls of the estimator scope within `ERROR_DRANGE` (the last `n_last` of
        each pollster); with the error of the average (`error_model_used == 'average'`), the elections of its rows.

        Returns
        -------
        list of str
            ISO dates, ascending; empty without an estimator (`v2err` is `None`).
        """
        if self.v2err is None:
            return []

        if self.error_model_used == 'average':
            return list(self.v2err.events)

        polls = self.computer.filter_polls(featured=True, drange=self.ERROR_DRANGE, n_last=self.n_last)
        if 'event_date' in polls.index.names:
            events = polls.index.get_level_values('event_date')
        else:
            events = polls['event_date']

        return sorted(pd.to_datetime(pd.Series(events)).dt.strftime('%Y-%m-%d').unique().tolist())

    def _past_computer(
        self,
        scope: str,
        min_polls: int = 0
    ) -> Optional[Computer]:
        """
        Computer of the elections of `scope` held strictly before the event (from 1980), or `None` when there
        is none. With `min_polls`, only the elections with at least that many polls.
        """
        dates = [
            d for d in get_event_dates(scope=scope, date_from='1980-01-01', min_polls=min_polls)
            if d < self.event_date
        ]
        if len(dates) == 0:
            return None

        return Computer(
            scope=scope,
            event_dates=dates,
            drop_mtypes=self.drop_mtypes,
            verbose=self.verbose,
            path=self.path
        ).build_series()

    def get_reg_totals(self) -> pd.DataFrame:
        """
        Get each region's total votes and seats available for the event.

        Returns
        -------
        pd.DataFrame
            A DataFrame with total votes and seats available for each region.
        """
        df = get_event_data(self.scope, self.event_date)
        # Regions are indexed by `region_id` (the official province code; 0 = national total), which is
        # what the `smap` rules refer to. The names are kept aside for display purposes.
        df['region_id'] = df['region_id'].astype(int)
        # Names of the catalogue of districts; those stored with the event, or the scope for the total, otherwise
        stored = dict(zip(df['region_id'], unset_categorical(df['region']).fillna(self.scope)))
        names = self.districts['name'].to_dict()
        self.region_names = {r: names.get(r, stored[r]) if r != self.default_region else stored[r] for r in stored}

        return df.set_index('region_id')[['votes', 'seats']]
    
    def get_prev_results(self) -> pd.DataFrame:
        """
        Get the results obtained by each party in the last election.

        Returns
        -------
        pd.DataFrame
            A DataFrame with previous results for each party at each region.
        """
        df = get_event_results(self.scope, self.prev_date)
        df = df.loc[df['party_id'] > 0]
        df['region_id'] = df['region_id'].astype(int)

        names = []
        for n in df['party'].unique():
            if n in self.names and n not in names:
                names.append(n)

        for key, rules in self.smap.items():
            if key not in names:
                names.append(key)

            for rule in rules:
                for name in rule['names']:
                    if name not in names:
                        names.append(name)

        # Simulated parties without previous results nor a rule (the rules of `params.json` replace the derived
        # ones, which list every new party): kept as empty columns, they get no seats (see `build_umat`)
        for n in self.names:
            if n not in names:
                names.append(n)

        df = df.sort_values(['region_id', 'party_id']).groupby(['region_id', 'party'], sort=False, observed=True, dropna=False)[[
            'votes', 'pct', 'seats'
        ]].sum()
        df = df.reset_index().pivot_table(columns='party', index='region_id', sort=False, observed=True, dropna=False)

        ix = pd.Index(self.regions, name='region_id')
        cols = pd.MultiIndex.from_product([['votes', 'pct', 'seats'], names], names=[None, 'party'])

        for c in cols:
            if c not in df.columns:
                df.loc[:, c] = .0

        # A district that did not exist in the previous election (Murcia became a single district in 2019; the
        # Canarian regional list dates from 2019) takes the results of the whole scope as its base
        missing = [r for r in ix if r not in df.index]
        if len(missing) > 0:
            df = df.reindex(df.index.tolist() + missing)
            for region in missing:
                df.loc[region] = df.loc[self.default_region].to_numpy()

        df = df.where(df > 0, np.nan).loc[ix, cols]

        return df

    def get_prev_totals(self) -> pd.DataFrame:
        """
        Valid votes (candidatures + blank) and blank share of the previous election, per `region_id`.

        `votes` is the base of `events_results.pct` and of the legal threshold; `blank_pct` is assumed
        to stay unchanged in the simulated election.

        Returns
        -------
        pd.DataFrame
            Indexed by `region_id`, with columns `votes` and `blank_pct`.
        """
        df = get_event_data(self.scope, self.prev_date)
        df['region_id'] = df['region_id'].astype(int)
        df = df.set_index('region_id')
        # Districts that did not exist then take the totals of the whole scope (see `get_prev_results`)
        missing = [r for r in self.regions if r not in df.index]
        df = df.reindex(self.regions)
        for region in missing:
            df.loc[region] = df.loc[self.default_region].to_numpy()

        # Stored as int32 in the database: cast before any arithmetic to prevent overflows
        votes = df['votes'].astype('float64')
        blank = df['blank'].astype('float64').fillna(0.)

        if votes.isnull().any():
            warnings.warn('Valid votes missing for {} in some regions: using the sum of party votes'.format(self.prev_date))
            votes = votes.fillna(self.prev_results['votes'].fillna(0).sum(axis=1).astype('float64'))

        totals = pd.DataFrame({'votes': votes, 'blank_pct': (100. * blank / votes).round(2)})
        totals.index.name = 'region_id'

        return totals

    def apply_census(self) -> bool:
        """
        Reweigh the districts by the change of their resident census since the previous election (`census`).

        `prev_totals['votes']` becomes the valid votes of the previous election scaled by that change
        (`utils.census_totals`) and `census_pcts` the previous shares with the total of the scope recomputed
        from the districts with those weights (`utils.census_shares`), the base of the swing of `build_umat`.
        `prev_results` keeps the official result. Nothing changes in a scope without the census of both
        elections.

        Returns
        -------
        bool
            Whether the census was applied (`census_applied`).
        """
        factors = census_factors(get_census(self.scope), self.event_date, self.prev_date)
        if factors is None:
            return False

        districts = [r for r in self.regions if r not in (self.default_region, REGIONAL_LIST_ID)]
        self.prev_totals = census_totals(self.prev_totals, factors, districts, self.default_region)
        self.census_pcts = census_shares(
            self.prev_results['pct'].fillna(0), self.prev_totals['votes'], districts, self.default_region
        )
        self.census_applied = True

        return True

    def categories(self) -> list[str]:
        """
        Parties being simulated plus the residual category `'-'` (other candidatures and blank votes).
        """
        return self.params['names'] + [self.OTHERS]

    @property
    def n_seats(self) -> int:
        """
        Seats of the chamber (national total of `reg_totals`).
        """
        return int(self.reg_totals.loc[self.default_region, 'seats'])

    def fit_forecast(self, **kwargs) -> pd.DataFrame:
        self.model.fit_forecast(**kwargs)
        self.forecast = self.require_forecast(self.build_forecast(), self.scope, self.event_date)

        return self.forecast

    @staticmethod
    def require_forecast(
        forecast: pd.DataFrame,
        scope: str,
        event_date: str
    ) -> pd.DataFrame:
        """
        Forecast of the event, or a `ValueError` when the average of no party could be fitted (a handful of
        polls scattered over the legislature): the simulation would otherwise give every party zero seats.
        """
        if forecast.drop(index=Simulator.OTHERS, errors='ignore')['mean'].notnull().sum() == 0:
            raise ValueError('Not enough polls to fit the average of {} {}'.format(scope, event_date))

        return forecast
    
    def save_forecast(self, prefix: str) -> Self:
        self.model.save_forecast(prefix)

        return self
    
    def load_forecast(self, prefix: Optional[str] = None) -> pd.DataFrame:
        self.model.load_forecast(prefix)
        self.forecast = self.build_forecast()

        return self.forecast

    def _set_anchor(self) -> None:
        """
        Set `as_of`, the day the forecast is read, and `horizon_max`, the days from `as_of` to the deadline.
        By default `as_of` is the earliest of the last day actually fitted (`Forecaster.date_fit_last`, or the
        last poll when the forecast was loaded from a file), `limit_date` and today (`today`, or the date in
        Europe/Madrid): the average is never read in the future.
        """
        forecast = self.model.forecast
        if self.model.date_fit_last is not None:
            fit_last = pd.Timestamp(self.model.date_fit_last)
        else:
            fit_last = pd.Timestamp(self.model.date_last)

        today = getattr(self, 'today', None)
        today = pd.Timestamp(today) if today is not None else pd.Timestamp(datetime.now(ZoneInfo('Europe/Madrid')).date())
        as_of = self._as_of if self._as_of is not None else min(pd.Timestamp(self.limit_date), fit_last, today)

        if as_of not in forecast.index:
            raise ValueError('`as_of` {} is outside the forecast range ({} to {})'.format(
                as_of.date(), forecast.index.min().date(), forecast.index.max().date()
            ))
        if as_of > self.deadline:
            raise ValueError('`as_of` {} is after the deadline {}'.format(as_of.date(), self.deadline.date()))
        # also on the default path: a `today` before the last poll (a rehearsal with a past date, a poll dated
        # after the run) reads a two-sided kernel that uses later polls
        if as_of < pd.Timestamp(self.model.date_last):
            warnings.warn(
                '`as_of` {} precedes the last poll: the kernel average is two-sided, so the value read there '
                'uses later polls and is not a freeze (cut the polls with `drange` for that)'.format(as_of.date())
            )

        self.as_of = as_of
        self.horizon_max = int((self.deadline - as_of).days)

    def party_ages(self) -> pd.Series:
        """
        Age of each simulated party at `as_of`, in years since the first poll listing it: the earliest of
        its first poll in the past cycles (`Computer.party_first_polls`) and in the current cycle
        (`Forecaster.party_first_polls`, raw party columns before grouping: a party born in the cycle must not
        inherit the polls of the predecessors its block absorbs). A block of `bmap` takes the age of its
        head party.
        """
        past = self.computer_own.party_first_polls() if self.computer_own is not None else pd.Series(dtype='datetime64[ns]')

        current = self.model.party_first_polls
        if current is None:
            current = pd.Series(dtype='datetime64[ns]')
        current = current.reindex([n for n in self.names if n in current.index])

        first = pd.concat([past, current]).groupby(level=0).min() if (past.shape[0] + current.shape[0]) > 0 else current
        as_of = pd.Timestamp(self.as_of)

        return pd.Series(
            {n: (as_of - first[n]).days / 365.25 if n in first.index else np.nan for n in self.names}, name='age', dtype=float
        )

    def build_forecast(self) -> pd.DataFrame:
        """
        Read the forecast of each party at `as_of` (see `_set_anchor`) and add the residual `'-'`, the
        regional flag and the terminal polling error (`error`, the historical error of the polls of the
        last week, from the `Computer` estimator).
        """
        self._set_anchor()
        self.ages = self.party_ages()
        weeks = self.TERMINAL_WEEKS

        names = self.params['names']

        def stat(name, key):
            # Parties that could not be fitted (too few polls) have no statistics: NaN
            value = self.model.fc_stat[name].loc[self.as_of]

            return value.get(key, np.nan) if isinstance(value, dict) else np.nan

        fc = pd.DataFrame({
            n: (
                self.model.forecast[n].loc[self.as_of],
                stat(n, 'err'),
                stat(n, 'nobs')
            ) for n in names
        }, index=['mean', 'err', 'nobs']).T

        if fc['mean'].isnull().all():
            warnings.warn('No fitted value at `as_of` {}: the forecast is empty'.format(self.as_of.date()))

        # Industry-wide bias (optional): shift the average by the bias of the polls of the past elections
        if self.industry_bias:
            p = self.model.he_params
            table = self.model.industry_bias(
                self.model.load_house_history(), fc.loc[names, 'mean'], pd.Timestamp(self.event_date),
                year_decay=p['year_decay'], prior_events=p['prior_events'], level_floor=p['level_floor'], rel_cap=p['rel_cap']
            )
            fc.loc[names, 'mean'] = fc.loc[names, 'mean'] - table['bias'].reindex(names).fillna(0.)
            fc.loc[names, 'err'] = np.sqrt(np.square(fc.loc[names, 'err']) + np.square(table['bias_err'].reindex(names).fillna(0.)))
            self.industry_bias_table = table

        # Residual of the poll average (other candidatures and blank votes): never fitted, no statistics
        fc.loc[self.OTHERS] = (max(0., 100. - fc['mean'].sum()), np.nan, np.nan)

        regional = self.parties.set_index('name').loc[names].regional.astype(int).to_dict()
        if self.parent is not None:
            # Within an autonomous community the curated flag does not apply: a party is "regional" when it ran
            # only in part of the districts in the previous election (see `partial_parties`)
            prev = self.prev_results['pct'].drop(index=[self.default_region, REGIONAL_LIST_ID], errors='ignore')
            partial = partial_parties(prev, self.prev_totals['votes'])
            regional = {n: int(n in partial) for n in names}
        regional[self.OTHERS] = 0
        fc['regional'] = fc.index.map(regional).astype(int)

        fc['error'] = np.nan
        if self.v2err is not None:
            p = np.column_stack([
                fc.loc[names, ['mean', 'regional']].values,
                np.repeat(weeks, len(names))
            ])
            fc.loc[names, 'error'] = np.asarray(self.v2err.predict(p))
        else:
            fc.loc[names, 'error'] = fc.loc[names, 'err']

        fc = fc[self.cols_forecast]

        return fc

    def frame(self, loc: int = 0) -> pd.DataFrame:
        """
        Get the feature frame of one simulation: forecast, error and simulated national share (`vpred`)
        of each party, plus the residual `'-'` (other candidatures and blank votes, `100 - sum`).

        Parameters
        ----------
        loc : int, optional
            The simulation index.

        Returns
        -------
        pd.DataFrame
            One row per category (`categories()`), columns `cols_frame`.
        """

        return pd.DataFrame(
            self.frames[loc],
            columns=self.cols_frame,
            index=self.categories(),
            dtype=float
        )

    def region_id(self, region: int | str) -> int:
        """
        Resolve a region given either its `region_id` (province code, 0 = national) or its name.
        """
        if isinstance(region, str) and not region.isdigit():
            ids = [i for i, n in self.region_names.items() if n == region]
            if len(ids) == 0:
                raise KeyError(region)

            return ids[0]

        return int(region)

    def unit(self, loc: int = 0, region: Optional[int | str] = None) -> pd.DataFrame:
        """
        Get the provincial shares of one simulation for a region: previous election (`prev_pct`) and
        simulated (`vpred_pct`), both over valid votes and summing 100 with the residual `'-'`.
        `vpred_pct` are exactly the shares fed to the seat allocation.

        Parameters
        ----------
        loc : int, optional
            The simulation index.
        region : int or str, optional
            `region_id` or region name; the national total (0) by default.
        """
        rloc = self.params['regions'].index(self.region_id(region)) if region is not None else 0

        return pd.DataFrame(
            self.units[loc, rloc],
            columns=self.cols_unit,
            index=self.categories(),
            dtype=float
        )

    def result(self, loc: int = 0) -> pd.DataFrame:
        if self.results is None:
            return

        return pd.DataFrame(
            self.results[loc],
            columns=self.params['names'],
            index=pd.Index([self.region_names.get(r, r) for r in self.params['regions']], name='region'),
            dtype=int
        )

    def dist(self) -> pd.DataFrame:
        if self.results is None:
            return

        if self.params['split']:
            rloc = [i for i in range(len(self.params['regions'])) if self.params['regions'][i] != self.default_region]
            results = self.results[:, rloc]
        else:
            results = self.results

        return pd.DataFrame(
            results.sum(axis=1).round(),
            columns=self.params['names'],
            dtype=int
        )

    def shares(self) -> pd.DataFrame:
        """
        Simulated national vote shares (`vpred`) of each party, one row per simulation. The residual `'-'`
        (other candidatures and blank votes) is available through `frame(loc)`.
        """
        if self.frames is None:
            return

        return pd.DataFrame(
            self.frames[:, :, self.cols_frame.index('vpred')],
            columns=self.categories(),
            dtype=float
        )[self.params['names']]

    def central_result(self) -> Optional[pd.DataFrame]:
        """
        Central allocation: D'Hondt in each province over the central vote (the mean of the forecast
        projected to the provinces with the swing rule, see `swing_shares`, without noise or drift). It is the
        published headline and it is the same in a nowcast and in a forecast.

        One deterministic pass `build_frame` -> `build_umat` -> `simulate` with `random` off; the random
        generators are not touched, so the simulations of `run` do not change. Same layout as `result()`
        (one row per region, the total of the scope included, one column per party, integers). Cached in
        `central_table` until the next `run` or `set_params` with arguments; a copy is returned. A refit
        via `fit_forecast`/`load_forecast` does not clear it: call `run` after refitting.

        `None` in the regression modes (`split=False`, there are no provinces to allocate) or without a
        forecast.
        """
        if not self.params['split'] or self.forecast is None:
            return

        if self.central_table is None:
            frame, umat = self._central_pass()
            result = self.simulate(frame, umat)

            self.central_table = pd.DataFrame(
                np.asarray(result, dtype=float).round(),
                columns=self.params['names'],
                index=pd.Index([self.region_names.get(r, r) for r in self.params['regions']], name='region')
            ).astype(int)

        return self.central_table.copy()

    def _central_pass(self) -> tuple:
        """
        Deterministic pass behind the central allocation: `build_frame` -> `build_umat` with `random` off
        (restored afterwards). The random generators are not touched.

        Returns
        -------
        tuple
            ``(frame, umat)`` as returned by `build_frame` and `build_umat`.
        """
        random = self.params['random']
        self.params['random'] = False
        try:
            frame = self.build_frame()
            umat = self.build_umat(frame)
        finally:
            self.params['random'] = random

        return frame, umat

    def central_shares(self) -> Optional[pd.DataFrame]:
        """
        Vote shares behind the central allocation (see `central_result`): the `vpred_pct` of its deterministic
        pass, over valid votes and summing 100 with the residual `'-'`. They are not cached: the pass runs
        on each call.

        Returns
        -------
        pd.DataFrame or None
            One row per region of `params['regions']` (the total of the scope included), one column per
            category (`categories()`: the parties and `'-'`), floats. `None` where `central_result` is `None`.
        """
        if not self.params['split'] or self.forecast is None:
            return

        _, umat = self._central_pass()

        return umat['vpred_pct'].loc[self.params['regions'], self.categories()].astype(float)

    def totals(
        self,
        sort: bool = False,
        method: Literal['central', 'median', 'mean'] = 'central'
    ) -> pd.Series:
        """
        Headline seats of each party. By default (`central`) the central allocation of the total of the
        scope (see `central_result`): a D'Hondt allocation of the central vote, not a statistic of the
        simulations. With `median` or `mean`, the central statistic of the simulated distribution expanded
        proportionally to the size of the chamber and rounded by largest remainders (see
        `round_proportional`); parties without seats in any simulation stay at 0.

        With `split=True` every simulation sums the chamber size, so `method='mean'` is an exact rounding
        and the medians only need a small expansion. In the regression modes (`split=False`) there is no
        central allocation, `central` falls back to `median`, and the seats estimator is not constrained:
        the expansion is large and those headlines are only indicative.

        Parameters
        ----------
        sort : bool, optional
            Sort by descending seats (stable: ties keep the order of `names`).
        method : {'central', 'median', 'mean'}, optional
            Central allocation or central statistic of the simulations.
        """
        if method not in ('central', 'median', 'mean'):
            raise ValueError('Method `{}` does not exist (use `central`, `median` or `mean`).'.format(method))

        if self.results is None:
            return

        table = self.central_result() if method == 'central' else None
        if table is not None:
            ds = table.iloc[self.params['regions'].index(self.default_region)].astype(int)
        else:
            stat = 'median' if method == 'central' else method
            ds = self.round_proportional(self.central(self.dist(), stat), self.n_seats)

        if sort:
            return ds.sort_values(ascending=False, kind='stable')

        return ds.loc[self.params['names']]

    def scenario(self, method: Literal['median', 'mean'] = 'median') -> int:
        """
        Index of the simulation closest to the central statistic of the seats (L1 distance; ties by L2 and
        then the lowest index). `result(sim.scenario())` is a coherent province-by-party table: a real
        simulation whose rows are D'Hondt allocations summing the chamber size. It is no longer published
        (see `central_result`).
        """
        dist = self._require_dist()

        return self.closest_simulation(dist, self.central(dist, method))

    def blocks(self, names: str | dict[str, Any] | list | tuple) -> pd.DataFrame:
        """
        Blocks of parties: a `bmap` name of the event params (`blocks`, `vs`, `main`, ...), a dict or a
        list, with the party colors (same resolution as `plot_forecast_output`).
        """
        if isinstance(names, str):
            names = self.model.bmaps[names]

        return build_blocks(names, self.model.colors)

    def summary(
        self,
        names: Optional[str | dict[str, Any] | list | tuple] = None,
        alpha: Optional[float] = None,
        method: Literal['central', 'median', 'mean'] = 'central'
    ) -> pd.DataFrame:
        """
        Summary table of the simulation, by party or by block of parties.

        Columns: `pct` (forecast point estimate), `pct_mean`, `pct_lo`, `pct_hi` (simulated national
        shares), `seats` (headline, see `totals`), `seats_mean`, `seats_median`, `seats_lo`, `seats_hi`,
        `seats_min`, `seats_max`, `p_seats`, `p_majority`, `p_first` (see `summarize_seats`). Intervals
        are empirical quantiles at `alpha / 2` and `1 - alpha / 2`.

        Parameters
        ----------
        names : str, dict or list, optional
            Blocks of parties (a `bmap` name, a dict or a list, as in `plot_forecast_output`); one row per
            party if `None`.
        alpha : float, optional
            Confidence level of the intervals; the one given to the constructor by default.
        method : {'central', 'median', 'mean'}, optional
            Headline seats: the central allocation or a central statistic of the simulations (see `totals`).
        """
        alpha = self.alpha if alpha is None else alpha
        parties = self.params['names']

        dist = self._require_dist()
        shares = self.shares()
        seats = self.totals(method=method)
        pct = self.forecast.loc[parties, 'mean']

        if names is not None:
            blocks = self.blocks(names)
            dist = group_results(dist, blocks=blocks)
            shares = group_results(shares, blocks=blocks)
            seats = group_results(seats.to_frame().T, blocks=blocks).iloc[0]
            pct = group_results(pct.to_frame().T, blocks=blocks).iloc[0]

        table = self.summarize_seats(dist, self.n_seats, alpha=alpha,
                                     method='median' if method == 'central' else method, headline=seats)
        desc = self.describe_dist(shares, alpha=alpha)

        return pd.concat([
            pd.DataFrame({'pct': pct, 'pct_mean': desc['mean'], 'pct_lo': desc['lo'], 'pct_hi': desc['hi']}),
            table
        ], axis=1)

    def probabilities(
        self,
        groups: str | dict[str, Any] | list | tuple,
        majority: Optional[int] = None
    ) -> pd.Series:
        """
        Probability that each block or coalition of parties reaches `majority` seats (the absolute
        majority, `n_seats // 2 + 1`, by default).

        Parameters
        ----------
        groups : str, dict or list
            A `bmap` name (`vs`, `blocks`, ...) or a dict `{name: [parties]}`; coalitions may overlap.
        majority : int, optional
            Seats needed.
        """
        majority = self.n_seats // 2 + 1 if majority is None else int(majority)
        groups = self.model.bmaps[groups] if isinstance(groups, str) else groups

        return self.majority_probs(self._require_dist(), majority, groups=groups)

    def fan(
        self,
        horizons: Optional[list[int] | tuple[int, ...]] = None,
        alpha: Optional[float] = None,
        wide: bool = False
    ) -> pd.DataFrame:
        """
        Fan of intervals of the national vote share of each party by horizon: the analytic counterpart of
        the draw of `build_frame`, `mean ± t(1 - alpha / 2, nobs - 2) · sqrt(err² + pct_err² + drift(h)²)`,
        before the seat allocation. Horizon 0 is the nowcast; the drift grows with the horizon and with
        the level of the party (`mean · sqrt(k · h)`).

        Parameters
        ----------
        horizons : list of int, optional
            Horizons in days (`DEFAULT_FAN` plus `horizon_max` by default), clipped to `horizon_max`.
        alpha : float, optional
            Confidence level of the intervals; the one given to the constructor by default.
        wide : bool, optional
            One row per party with the `lo` and `hi` bounds by horizon as columns.

        Returns
        -------
        pd.DataFrame
            Long: `party`, `horizon`, `mean`, `err` (standard error of the average, `s`), `pct_err` (terminal
            polling error, `e`), `drift` (drift at that horizon, `d`, 0 at horizon 0), `sd`
            (`sqrt(err² + pct_err² + drift²)`), `lo`, `hi` and `dof` (degrees of freedom of the t); or the wide
            table of `lo` and `hi` by horizon.
        """
        self._require_forecast()

        if horizons is None:
            horizons = sorted(set(self.DEFAULT_FAN) | {self.horizon_max})

        df = self._fan(horizons, alpha=alpha)

        if wide:
            order = [n for n in self.params['names'] if n in set(df['party'])]

            return df.pivot(index='party', columns='horizon', values=['lo', 'hi']).loc[order]

        return df

    def _fan(
        self,
        horizons: list[int] | tuple[int, ...] | range,
        alpha: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Long fan of `fan` for the given horizons (clipped to `[0, horizon_max]`), with the three pieces of the
        margin of each party (`err`, `pct_err`, `drift`, percentage points) and the degrees of freedom of its
        Student t (`dof`, the same as in `build_frame`, see `degrees_of_freedom`).
        """
        alpha = self.alpha if alpha is None else alpha
        horizons = [int(h) for h in horizons if 0 <= int(h) <= self.horizon_max]

        names = self.params['names']
        fc = self.forecast.loc[names]

        rows = []
        for n in fc.index[fc['mean'] > 0]:
            mean, err, nobs, regional = [float(fc.loc[n, c]) for c in ['mean', 'err', 'nobs', 'regional']]
            if self.v2err is not None:
                p = np.array([[mean, regional, self.TERMINAL_WEEKS]])
                pct_err = float(np.asarray(self.v2err.predict(p)).ravel()[0])
            else:
                pct_err = 0.

            dof = float(self.degrees_of_freedom([nobs])[0])  # same degrees of freedom as `build_frame`
            q = float(student_t.ppf(1 - alpha / 2, dof))
            base = np.nan_to_num(err) ** 2 + pct_err ** 2

            for h in horizons:
                age = float(self.ages.get(n, np.nan)) if self.ages is not None else np.nan
                drift_var = float(self.v2drift.var(h, mean, age=age)) if self.v2drift is not None else 0.
                sd = float(np.sqrt(base + drift_var))
                rows.append({
                    'party': n, 'horizon': h, 'mean': mean, 'err': float(np.nan_to_num(err)), 'pct_err': pct_err,
                    'drift': float(np.sqrt(drift_var)), 'sd': sd,
                    'lo': max(mean - q * sd, 0.), 'hi': mean + q * sd, 'dof': dof
                })

        return pd.DataFrame(rows, columns=['party', 'horizon', 'mean', 'err', 'pct_err', 'drift', 'sd', 'lo', 'hi', 'dof'])

    @staticmethod
    def _check_tail_dof(tail_dof: Optional[int]) -> Optional[int]:
        """
        Validate `tail_dof`: `None` or an integer of at least 2 (a boolean is not an integer here).

        Returns
        -------
        int or None
            `None` or the number as an `int`.

        Raises
        ------
        ValueError
            Anything else (zero, a negative or non-integer number, a string).
        """
        if tail_dof is None:
            return None
        if isinstance(tail_dof, (bool, np.bool_)) or not isinstance(tail_dof, (int, np.integer)) or tail_dof < 2:
            raise ValueError('`tail_dof` must be None or an integer of at least 2 (got {!r})'.format(tail_dof))

        return int(tail_dof)

    def degrees_of_freedom(self, nobs) -> np.ndarray:
        """
        Degrees of freedom of the Student t of each party in the draw (`build_frame`) and the fan (`fan`):
        `tail_dof` for every party when set, else `nobs - 2` (the polls of the party), at least 3 (3 without
        `nobs`).

        Parameters
        ----------
        nobs : array-like of float
            Polls of each party (`forecast['nobs']`), NaN when unknown.

        Returns
        -------
        np.ndarray
            One float per party.
        """
        nobs = np.asarray(nobs, dtype=float)
        if self.tail_dof is not None:
            return np.full(nobs.shape, float(self.tail_dof))

        return np.clip(np.where(np.isfinite(nobs), nobs, 3.) - 2, 3, None)

    def _require_forecast(self) -> None:
        if self.forecast is None or self.horizon_max is None:
            raise ValueError('No forecast available: call `fit_forecast()` first.')

    @property
    def horizon(self) -> int:
        """
        Days from `as_of` to the election simulated by default (see `mode`): 0 in a nowcast, `horizon_max`
        (the days left to `event_date`) in a forecast.
        """
        self._require_forecast()

        return 0 if self.MODES[self.mode] is None else int(self.horizon_max)

    @property
    def when(self) -> pd.Timestamp:
        """
        Day of the election simulated by default (see `mode`): `as_of` in a nowcast, `event_date` in a forecast.
        """
        horizon = self.horizon

        return self.as_of + pd.Timedelta(days=horizon)

    def vote_forecast(self, alpha: Optional[float] = None) -> pd.DataFrame:
        """
        Forecast of the national vote share of each party for the election of the `mode`: the point estimate
        (`pct`, the house-corrected poll average read at `as_of`) and its interval at `horizon` days, with the
        polling error and, in a forecast, the drift of the opinion (the analytic counterpart of the draws of
        `run`, see `fan`).

        Parameters
        ----------
        alpha : float, optional
            Confidence level of the interval; the one given to the constructor by default.

        Returns
        -------
        pd.DataFrame
            One row per party with a positive average (in the order of `names`): `pct`, `sd`, `lo`, `hi`,
            `horizon`.
        """
        self._require_forecast()

        df = self._fan([self.horizon], alpha=alpha).drop(columns='dof')

        return df.rename(columns={'mean': 'pct'}).set_index('party')[['pct', 'sd', 'lo', 'hi', 'horizon']]

    def projection(
        self,
        names: Optional[str | dict[str, Any] | list | tuple] = None,
        alpha: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Daily band of the vote share of each party from `as_of` to the election of the `mode` (a single row,
        `as_of`, in a nowcast): the point estimate is flat (the drift has zero mean) and the interval widens
        with the days, as in `fan`.

        Parameters
        ----------
        names : str, dict or list, optional
            Parties (a list) or blocks of parties (a `bmap` name or a dict); every simulated party if `None`.
            A block takes the sum of the means and the standard deviation of the sum of the errors of its
            parties (see `block_variance`: independent draws, or the common correlation of the national parties
            with `composition`), with the Student t of its member with the fewest degrees of freedom.
        alpha : float, optional
            Confidence level of the band; the one given to the constructor by default.

        Returns
        -------
        pd.DataFrame
            Indexed by date, with columns `(stat, series)` for `stat` in `mean`, `lo`, `hi`.
        """
        self._require_forecast()

        alpha = self.alpha if alpha is None else alpha
        df = self._fan(range(self.horizon + 1), alpha=alpha)

        if isinstance(names, str):
            names = self.model.bmaps[names]

        if isinstance(names, dict):
            groups = {k: [v] if isinstance(v, str) else list(v) for k, v in names.items()}
            national = df['party'].map(lambda n: int(self.forecast.loc[n, 'regional']) == 0)
            # Common correlation of the national parties at each horizon, as in the draws of `build_frame` (M7)
            rho = df[national].groupby('horizon')['sd'].apply(
                lambda x: self.equicorrelation(x.to_numpy(dtype=float), self.composition_ratio)[0]
            )
            parts = []
            for block, members in groups.items():
                # A block without simulated members is left out: assigning `national` to an empty frame would
                # reindex it to rows of NaN that group to nothing
                mask = df['party'].isin(members)
                if not mask.any():
                    continue
                d = df[mask].assign(national=national[mask])
                g = d.groupby('horizon').apply(lambda x: pd.Series({
                    'mean': float(x['mean'].sum()),
                    'var': self.block_variance(
                        x['sd'].to_numpy(dtype=float), x['national'].to_numpy(dtype=bool), float(rho.get(x.name, 0.))
                    ),
                    'dof': float(x['dof'].min())
                }), include_groups=False)
                q = student_t.ppf(1 - alpha / 2, g['dof'].to_numpy(dtype=float))
                sd = np.sqrt(g['var'].to_numpy(dtype=float))
                parts.append(pd.DataFrame({
                    'party': block, 'horizon': g.index, 'mean': g['mean'].to_numpy(),
                    'lo': np.clip(g['mean'].to_numpy() - q * sd, 0., None), 'hi': g['mean'].to_numpy() + q * sd
                }))
            df = pd.concat(parts, ignore_index=True) if len(parts) > 0 else df.iloc[0:0]
            order = [b for b in groups if b in set(df['party'])]
        else:
            names = self.params['names'] if names is None else list(names)
            df = df[df['party'].isin(names)]
            order = [n for n in names if n in set(df['party'])]

        df = df.assign(date=self.as_of + pd.to_timedelta(df['horizon'], unit='D'))
        out = df.pivot(index='date', columns='party', values=['mean', 'lo', 'hi'])

        return out.reindex(columns=pd.MultiIndex.from_product([['mean', 'lo', 'hi'], order]))

    def _require_dist(self) -> pd.DataFrame:
        if self.results is None:
            raise ValueError('No simulations available: call `run()` first.')

        return self.dist()

    def plot_forecast_output(
        self,
        data: Optional[pd.DataFrame] = None,
        names: Optional[list[str] | dict[str, Any] | str] = None,
        **kwargs
    ) -> None:
        if data is None:
            data = self.totals(sort=True)

        if names is None:
            names = self.params['names']

        self.model.plot_forecast_output(
            data=data,
            names=names,
            **kwargs
        )

    @staticmethod
    def block_variance(
        sd: np.ndarray,
        national: np.ndarray,
        rho: float = 0.
    ) -> float:
        """
        Variance of the sum of the errors of the parties of a block: the sum of their variances plus the
        covariance `rho · sd_i · sd_j` of every pair of national parties (the common correlation of the joint
        draws, M7; 0 with independent draws). The regional parties are drawn independently.
        """
        sd = np.asarray(sd, dtype=float)
        nat = sd[np.asarray(national, dtype=bool)]

        return float(np.square(sd).sum() + rho * (np.square(nat.sum()) - np.square(nat).sum()))

    def plot_forecast_series(
        self,
        names: Optional[list[str] | dict[str, Any] | str] = None,
        projection: bool = True,
        **kwargs
    ) -> None:
        """
        Plot the poll average (see `Forecaster.plot_forecast_series`) with the band of `projection` up to the
        election of the `mode`, for the same parties or blocks.
        """
        if projection:
            kwargs['projection'] = self.projection(names)

        self.model.plot_forecast_series(names=names, **kwargs)

    def plot_dist_kde(
        self,
        regional: bool = False,
        **kwargs
    ) -> None:
        # Ridges ordered by headline seats, then by mean (deterministic for the small parties)
        key = pd.DataFrame({'seats': self.totals(), 'mean': self.dist().mean()})
        names = [
            n for n in key.sort_values(['seats', 'mean'], ascending=False, kind='stable').index
            if self.forecast.loc[n].regional == int(regional)
        ]
        if len(names) == 0:
            return  # No party of that kind in this scope: nothing to plot

        # The interval drawn is the empirical one, the same as in `summary()`
        kwargs.setdefault('ci_method', 'quantile')
        kwargs['cm'] = np.vectorize(self.parties.set_index('name').color.get)(names).tolist()
        if kwargs.get('path') is not None:
            kwargs['path'] = self.get_path(kwargs['path'])

        plot_kde_1d(
            self.dist()[names],
            **kwargs
        )

    @staticmethod
    def alloc_dhondt(
        d_votes: dict[str, float],
        n_seats: int
    ) -> dict[str, int]:
        seats = {n: 0 for n in d_votes.keys()}
        votes_rem = d_votes.copy()

        while sum(seats.values()) < n_seats:
            next_seat = max(votes_rem, key=votes_rem.get)
            seats[next_seat] += 1
            votes_rem[next_seat] = d_votes[next_seat] / (seats[next_seat] + 1)

        return seats

    @staticmethod
    def alloc_seats(
        d_votes: dict[str, float],
        n_seats: int,
        valid_votes: Optional[float] = None,
        threshold: Optional[float] = None,
        scope_shares: Optional[dict[str, float]] = None,
        threshold_scope: Optional[float] = None
    ) -> dict[str, int]:
        """
        D'Hondt allocation with the legal threshold (art. 163.1.a LOREG): candidatures with less than
        `threshold` percent of the valid votes of the district are excluded from the allocation.

        Some regional laws add or substitute a threshold over the whole scope (Canary Islands: 15 % in the
        island or 4 % in the archipelago; Valencian Community: only 5 % in the community). A candidature
        takes part when it passes the threshold of the district **or** that of the scope; a threshold that is
        `None` cannot be passed, and with both `None` there is no threshold.

        Parameters
        ----------
        d_votes : dict
            Votes of each candidature.
        n_seats : int
            Seats of the district.
        valid_votes : float, optional
            Base of the threshold (votes to candidatures plus blank votes). The sum of `d_votes` if `None`.
        threshold : float, optional
            Percentage of the valid votes of the district needed to take part in the allocation.
        scope_shares : dict, optional
            Share of each candidature in the whole scope (percentage), for `threshold_scope`.
        threshold_scope : float, optional
            Alternative threshold: percentage of the valid votes of the whole scope.

        Returns
        -------
        dict
            Seats of each candidature (0 for the excluded ones). If no candidature qualifies, no seat is
            allocated.
        """
        base = valid_votes if valid_votes else sum(d_votes.values())
        scope_shares = scope_shares if scope_shares is not None else {}

        def qualifies(name, votes):
            if (threshold is None and threshold_scope is None) or base <= 0:
                return True
            if threshold is not None and 100. * votes / base >= threshold:
                return True

            return threshold_scope is not None and scope_shares.get(name, 0.) >= threshold_scope

        eligible = {n: v for n, v in d_votes.items() if v > 0 and qualifies(n, v)}

        seats = {n: 0 for n in d_votes.keys()}
        if n_seats > 0 and len(eligible) > 0:
            seats.update(Simulator.alloc_dhondt(eligible, n_seats))

        return seats

    @staticmethod
    def poll_blocks(
        names: list[str],
        smap: dict[str, Any]
    ) -> dict[str, list[str]]:
        """
        Blocks used to build the poll average of the simulated parties: each party plus the poll labels of
        the parties it inherits according to the nationwide `agg` rules of the source map (`smap`): without
        `regions`, or with `regions.exclude` (everywhere but a few provinces, FA without Valencia in 2026). The
        polls of a predecessor (UP and MP before SUMAR, Cs for PP in 2023, PDeCAT for JxCat in 2019, SUMAR before
        FA) then count for the successor instead of falling into the residual `'-'`.

        Parameters
        ----------
        names : list of str
            Parties being simulated.
        smap : dict
            Source map of the event: `{party: [{'type': 'agg' | 'sub' | 'split', 'names': [...], 'regions': ...}]}`.

        Returns
        -------
        dict
            `{party: [party, predecessor, ...]}`, in the order of `names`.
        """
        blocks = {n: [n] for n in names}

        for key, rules in smap.items():
            if key not in blocks:
                continue

            for rule in (rules if isinstance(rules, list) else [rules]):
                regions = rule.get('regions')
                if rule.get('type') != 'agg' or (regions is not None and not (isinstance(regions, dict) and 'exclude' in regions)):
                    continue

                for source in rule.get('names', []):
                    # A source that is itself simulated keeps its own polls
                    if source not in blocks and source not in blocks[key]:
                        blocks[key].append(source)

        return blocks

    @staticmethod
    def apply_source_rules(
        prev_pcts: pd.DataFrame,
        smap: dict[str, Any],
        frame: pd.DataFrame,
        default_region: int,
        reg_votes: pd.Series
    ) -> pd.DataFrame:
        """
        Previous shares of every region after the rules of the source map (`smap`): the base of the swing
        of `build_umat`.

        Rules, applied in the order of `smap` (a party may carry several): `agg` adds the previous vote of
        `names` to the party (a successor inherits its predecessors: FA from Sumar); `sub` carves the base of
        the party out of the previous vote of `names` in proportion to their current forecasts (Podemos out
        of FA), when all of them have a forecast; `split` shares the previous vote of the party equally among
        `names`. With `regions` (province codes, a list to keep or `{'exclude': [...]}`) the party keeps its
        base only in those provinces, a `sub` rule inherits only there (the sources keep their whole base
        elsewhere) and the national row of the party and of its sources is recomputed from the provinces,
        weighted by their valid votes, so that the national swing reproduces the forecast within the
        provinces kept. A `sub` rule with `keep` true adds what it inherits to the own base of the party and
        leaves its base elsewhere untouched: for a party that did not run in some provinces last time (Vox in
        Santa Cruz de Tenerife in 2023), whose voters went to `names` there. Its share is not the forecast
        proportion but the one that makes the party and its sources grow, when each one moves by its national
        ratio, like their national bloc (the forecast proportion, when the party has no base of its own
        anywhere). The ratio is exact under the proportional swing and a close approximation under the
        logistic one, which moves a province a little less or more than the ratio according to its level.

        Parameters
        ----------
        prev_pcts : pd.DataFrame
            Previous shares by `region_id` (the scope total included) and party, 0 where none.
        smap : dict
            `{party: [{'type': 'agg' | 'sub' | 'split', 'names': [...], 'regions': ..., 'keep': bool}, ...]}`
            (`keep` only for `sub`, false by default).
        frame : pd.DataFrame
            Current national forecasts, indexed by party, with the column `vpred`.
        default_region : int
            `region_id` of the scope total.
        reg_votes : pd.Series
            Valid votes of the previous election by `region_id`.

        Returns
        -------
        pd.DataFrame
            A copy of `prev_pcts` with the rules applied.
        """
        # The table is worked as one array per party (and rebuilt at the end): the rules run in every simulation
        index, columns = prev_pcts.index, prev_pcts.columns
        labels = index.tolist()
        cols = dict(zip(columns, np.array(prev_pcts.to_numpy(dtype=float).T, order='C')))
        added = []
        # The regional list of the Canary Islands (100) gathers the same voters as its provinces: not a province
        provinces = np.array([r not in (default_region, REGIONAL_LIST_ID) for r in labels], dtype=bool)
        votes = _aligned(reg_votes, index)
        vpred = dict(zip(frame.index, frame['vpred'].to_numpy(dtype=float)))

        def total(names: list[str], loc=None) -> np.ndarray:
            """Sum of the columns `names`, NaN as 0 (of one row with `loc`)."""
            parts = [_zero_nan(cols[n] if loc is None else cols[n][loc]) for n in names]
            out = parts[0].copy() if len(parts) > 0 else np.zeros(len(labels) if loc is None else ())
            for part in parts[1:]:
                out = out + part

            return out

        def assign(col: str, values: np.ndarray) -> None:
            if col not in cols:
                added.append(col)
            cols[col] = values

        def national(col: str) -> float:
            return np.round((cols[col][provinces] * votes[provinces]).sum() / votes[index.get_loc(default_region)], 2)

        for key, rules in smap.items():
            for rule in (rules if isinstance(rules, list) else [rules]):
                type = rule.get('type')
                if type == 'geo':
                    # Moves no base between parties: applied after the swing (`apply_geo_share`)
                    continue
                names = rule.get('names')
                regions = rule.get('regions')
                keep = type == 'sub' and bool(rule.get('keep', False))

                kept = None
                if regions is not None:
                    # Regions are province codes (`region_id`), given as strings or ints in params.json
                    if 'exclude' in regions:
                        excluded = [int(r) for r in regions['exclude']]
                        kept = np.array([r == default_region or r not in excluded for r in labels], dtype=bool)
                    else:
                        included = [int(r) for r in regions]
                        kept = np.array([r == default_region or r in included for r in labels], dtype=bool)

                if names is not None:
                    if type == 'agg':
                        assign(key, total([key] + names))
                    elif type == 'sub':
                        if key not in vpred or any(n not in vpred for n in names):
                            # The rule needs forecasts for every party involved: skip it otherwise
                            continue

                        fc_k = vpred[key]
                        fc_v = _zero_nan(np.array([vpred[n] for n in names], dtype=float)).sum()
                        prev_v = total(names)

                        # Share of the previous vote of the source parties inherited by the new party,
                        # in proportion to the current forecasts: prev_v * fc_k / (fc_k + fc_v)
                        share = fc_k / (fc_k + fc_v) if fc_k + fc_v > 0 else 0.
                        default = index.get_loc(default_region)
                        nat_k = cols[key][default]
                        nat_v = total(names, default)
                        if keep and nat_k > 0 and nat_v > 0 and fc_v > 0:
                            # The party has its own base (and its own swing) elsewhere: inherit the share that,
                            # when each party moves by its national ratio, makes key + sources grow like the
                            # national bloc. With the ratios r = forecast / previous national share,
                            # share * r_k + (1 - share) * r_v = r_bloc. The forecast proportion would apply the
                            # (larger) swing of the party to a base taken from a shrinking source and inflate
                            # the bloc, squeezing every other party of the province through the renormalization
                            r_k, r_v = fc_k / nat_k, fc_v / nat_v
                            r_b = (fc_k + fc_v) / (nat_k + nat_v)
                            if r_k != r_v:
                                share = float(np.clip((r_b - r_v) / (r_k - r_v), 0., 1.))
                        inherited = np.round(prev_v * share, 2)
                        if kept is not None:
                            # Only where the new party runs: the sources keep their whole base elsewhere
                            inherited = np.where(kept, inherited, 0.)

                        if keep:
                            # The party keeps its own base and adds the inherited share where listed
                            assign(key, cols[key] + inherited)
                        else:
                            assign(key, inherited.copy())
                        for name in names:
                            assign(name, cols[name] - inherited / len(names))

                        if kept is not None:
                            for col in [key] + names:
                                cols[col][default] = national(col)
                    elif type == 'split':
                        prev_k = cols[key]
                        for name in names:
                            assign(name, cols[name] + prev_k / len(names))

                if kept is not None and not keep:
                    assign(key, np.where(kept, cols[key], .0))

                    # Keep the national share consistent with the provinces kept by the rule, so that the
                    # swing reproduces the national forecast within those provinces
                    cols[key][index.get_loc(default_region)] = national(key)

        for col in added:
            columns = columns.insert(len(columns), col)

        return pd.DataFrame(np.array([cols[c] for c in columns]).T, index=index, columns=columns)

    # --- Rule `geo`: share of the vote of a party cast in some provinces, from the polls (pure functions) ------

    @staticmethod
    def geo_poll_shares(labels: pd.DataFrame, block: list[str], names: list[str]) -> pd.DataFrame:
        """
        Share of the vote of a party cast in the provinces of a `geo` rule, in each poll that breaks it down:
        the labels `names` (FV, the list of FA in the Valencian provinces) over all the labels of its poll block
        (FA + SUMAR + FV).

        Parameters
        ----------
        labels : pd.DataFrame
            One row per poll, the raw party labels (before grouping into blocks) and `weight`.
        block : list of str
            Labels of the poll block of the party (`poll_blocks`).
        names : list of str
            Labels of the part (the `names` of the rule).

        Returns
        -------
        pd.DataFrame
            `share` and `weight` of the polls that list every label of `names`, with a positive weight and a
            positive block total.
        """
        if labels is None or any(n not in labels.columns for n in names):
            return pd.DataFrame({'share': pd.Series(dtype=float), 'weight': pd.Series(dtype=float)})

        listed = labels[names].notnull().all(axis=1) & (labels['weight'] > 0)
        polls = labels.loc[listed]
        total = polls[[c for c in block if c in polls.columns]].sum(axis=1, min_count=1)
        part = polls[names].sum(axis=1)
        ok = total > 0

        return pd.DataFrame({'share': (part / total)[ok].astype(float), 'weight': polls['weight'][ok].astype(float)})

    @staticmethod
    def geo_share_estimate(
        shares: pd.Series,
        weights: pd.Series,
        prior: float,
        k: float = GEO_PRIOR_POLLS
    ) -> tuple[float, float, float]:
        """
        Share of a `geo` rule: the weighted mean of the shares of the polls, shrunk towards `prior` (the share
        implied by the previous election) with `k` pseudo-polls against the effective number of polls.

        Parameters
        ----------
        shares, weights : pd.Series
            Share and weight of each poll (`geo_poll_shares`).
        prior : float
            Share of the previous geography: the one the swing gives before the `geo` rule.
        k : float, default `GEO_PRIOR_POLLS`
            Pseudo-polls at `prior`.

        Returns
        -------
        tuple
            ``(share, sd, n_eff)``: the shrunk share, its standard error (the one of the weighted mean, shrunk
            likewise; the prior adds none) and the effective number of polls. ``(prior, 0, 0)`` without polls.
        """
        w = np.asarray(weights, dtype=float)
        s = np.asarray(shares, dtype=float)
        if len(s) == 0 or w.sum() <= 0:
            return float(prior), 0., 0.

        mean = float((w * s).sum() / w.sum())
        n_eff = float(w.sum() ** 2 / (w ** 2).sum())
        var = float((w * (s - mean) ** 2).sum() / w.sum())
        lam = n_eff / (n_eff + k)

        return lam * mean + (1. - lam) * float(prior), float(lam * np.sqrt(var / n_eff)), n_eff

    @staticmethod
    def apply_geo_share(
        vpred_pcts: pd.DataFrame,
        key: str,
        regions: list[int],
        share: float,
        valid: pd.Series,
        default_region: int
    ) -> tuple[pd.DataFrame, float]:
        """
        Rescale the provincial shares of `key` so that the provinces `regions` hold `share` of its vote and the
        rest of the provinces `1 - share`: the shares of the swing are rescaled with one factor inside and
        another outside. The national row, the regional list and the other parties are left as they are.

        Parameters
        ----------
        vpred_pcts : pd.DataFrame
            Provincial shares after the swing, indexed by `region_id`.
        key : str
            Party of the rule.
        regions : list of int
            Province codes of the rule.
        share : float
            Share of the vote of `key` to be cast in `regions`.
        valid : pd.Series
            Valid votes by `region_id`, the weights of the provinces.
        default_region : int
            `region_id` of the scope total.

        Returns
        -------
        tuple
            ``(frame, base)``: a rescaled copy of `vpred_pcts` and the share of `regions` before the rescaling
            (the one implied by the previous election).
        """
        index, columns = vpred_pcts.index, vpred_pcts.columns
        out = vpred_pcts.to_numpy(dtype=float, copy=True)
        col = columns.get_loc(key)
        wanted = set(regions)
        provinces = [i for i, r in enumerate(index.tolist()) if r not in (default_region, REGIONAL_LIST_ID)]
        inside = np.array([i for i in provinces if index[i] in wanted], dtype=int)
        outside = np.array([i for i in provinces if index[i] not in wanted], dtype=int)

        weights = _aligned(valid, index)
        v_in = float((_zero_nan(out[inside, col]) * weights[inside]).sum())
        v_out = float((_zero_nan(out[outside, col]) * weights[outside]).sum())
        total = v_in + v_out
        if total <= 0:
            return pd.DataFrame(out, index=index, columns=columns), 0.

        base = v_in / total
        if v_in > 0:
            out[inside, col] = out[inside, col] * (share * total / v_in)
        if v_out > 0:
            out[outside, col] = out[outside, col] * ((1. - share) * total / v_out)

        return pd.DataFrame(out, index=index, columns=columns), base

    # --- Summaries of the simulated distributions (pure functions) ---------------------------------

    @staticmethod
    def round_proportional(
        values: pd.Series,
        total: int
    ) -> pd.Series:
        """
        Scale a vector of non-negative values so that it sums `total` and round it to integers by largest
        remainders (Hamilton): the "proportional expansion" of a central statistic to the size of the
        chamber.

        Zeros stay zero (a party without seats in any simulation never receives one), the sum is exact for
        any base (e.g. 326 for the linear seats estimator, 347 for medians, 350 for means) and ties are
        broken by descending remainder, descending scaled value and original position.

        Parameters
        ----------
        values : pd.Series
            Non-negative values (NaN counts as 0).
        total : int
            Target sum.

        Returns
        -------
        pd.Series
            Integers with the same index, summing `total`.
        """
        v = pd.Series(values, dtype=float).fillna(0.).clip(lower=0.)
        total = int(total)

        if total <= 0 or v.sum() <= 0:
            return pd.Series(0, index=v.index, dtype=int)

        scaled = v * total / v.sum()
        floors = np.floor(scaled).astype(int)
        remainders = np.round(scaled - floors, 9)
        missing = total - int(floors.sum())

        order = np.lexsort((np.arange(len(v)), -scaled.values, -remainders.values))
        out = floors.copy()
        out.iloc[order[:missing]] += 1

        return out

    @staticmethod
    def central(
        dist: pd.DataFrame,
        method: Literal['median', 'mean'] = 'median'
    ) -> pd.Series:
        """
        Central statistic of each column of `dist`: the median (weighted inverted CDF of `Stat`, the same
        estimator used by the plots) or the mean. Columns without finite values give NaN.
        """
        if method == 'median':
            return dist.apply(
                lambda x: Stat(x, dropna=True).median() if np.isfinite(x.to_numpy(dtype=float)).any() else np.nan,
                axis=0
            )
        if method == 'mean':
            return dist.mean()

        raise ValueError('Method `{}` does not exist (use `median` or `mean`).'.format(method))

    @staticmethod
    def describe_dist(
        df: pd.DataFrame,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Mean, median, empirical quantiles (`alpha / 2` and `1 - alpha / 2`), minimum and maximum of each
        column of `df`. Columns without finite values get a row of NaN.
        """
        columns = ['mean', 'median', 'lo', 'hi', 'min', 'max']
        rows = {}

        for col in df.columns:
            x = df[col].to_numpy(dtype=float)
            if not np.isfinite(x).any():
                rows[col] = dict.fromkeys(columns, np.nan)
                continue

            samp = Stat(x, dropna=True)
            rows[col] = {
                'mean': samp.mean(), 'median': samp.median(),
                'lo': samp.quantile(alpha / 2), 'hi': samp.quantile(1 - alpha / 2),
                'min': samp.min(), 'max': samp.max()
            }

        return pd.DataFrame.from_dict(rows, orient='index', columns=columns).astype(float)

    @staticmethod
    def summarize_seats(
        dist: pd.DataFrame,
        n_seats: int,
        alpha: float = 0.05,
        method: Literal['median', 'mean'] = 'median',
        headline: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Summary of the simulated seats of each column of `dist` (parties or blocks).

        Columns: `seats` (headline: the `headline` given or, without it, the central statistic expanded
        proportionally to `n_seats`), `seats_mean`, `seats_median`, `seats_lo`, `seats_hi`, `seats_min`, `seats_max`,
        `p_seats` (probability of at least one seat), `p_majority` (probability of an absolute majority,
        `n_seats // 2 + 1`) and `p_first` (probability of being the largest; ties go to the first column).
        """
        desc = Simulator.describe_dist(dist, alpha=alpha)
        valid = dist.notnull().any(axis=0)
        majority = int(n_seats) // 2 + 1

        if headline is None:
            headline = Simulator.round_proportional(Simulator.central(dist, method), n_seats)
        headline = pd.Series(headline).reindex(dist.columns)

        out = pd.DataFrame(index=dist.columns)
        out['seats'] = headline
        out['seats_mean'] = desc['mean']
        out['seats_median'] = desc['median']
        out['seats_lo'] = desc['lo']
        out['seats_hi'] = desc['hi']
        out['seats_min'] = desc['min']
        out['seats_max'] = desc['max']
        out['p_seats'] = (dist > 0).mean().where(valid)
        out['p_majority'] = (dist >= majority).mean().where(valid)

        present = dist.loc[:, valid]
        if present.shape[1] > 0:
            p_first = present.idxmax(axis=1).value_counts(normalize=True)
        else:
            p_first = pd.Series(dtype=float)
        out['p_first'] = p_first.reindex(dist.columns).fillna(0.).where(valid)

        return out

    @staticmethod
    def majority_probs(
        dist: pd.DataFrame,
        majority: int,
        groups: Optional[pd.DataFrame | dict[str, Any] | list | tuple] = None
    ) -> pd.Series:
        """
        Probability that the seats of each group (blocks or coalitions of parties, or the columns of `dist`
        if `groups` is `None`) reach `majority`. Groups may overlap (each one is summed independently);
        groups without any party present give NaN.
        """
        if groups is not None:
            if isinstance(groups, pd.DataFrame):
                members = groups['parties'].to_dict()
            elif isinstance(groups, dict):
                members = {k: ([v] if isinstance(v, str) else list(v)) for k, v in groups.items()}
            else:
                members = {n: [n] for n in groups}

            dist = pd.DataFrame({
                name: dist[[p for p in parties if p in dist.columns]].sum(axis=1, min_count=1)
                if any(p in dist.columns for p in parties) else np.nan
                for name, parties in members.items()
            }, index=dist.index)

        valid = dist.notnull().any(axis=0)

        return (dist >= majority).mean().where(valid).rename('p_majority')

    @staticmethod
    def closest_simulation(
        dist: pd.DataFrame,
        target: pd.Series
    ) -> int:
        """
        Index of the simulation (row of `dist`) closest to `target`: L1 distance, ties broken by L2 and then
        by the lowest index.
        """
        diff = np.nan_to_num(dist[target.index].to_numpy(dtype=float) - target.to_numpy(dtype=float))
        l1 = np.abs(diff).sum(axis=1)
        l2 = np.square(diff).sum(axis=1)

        return int(np.lexsort((np.arange(len(l1)), l2, l1))[0])

    @staticmethod
    def lognormal_shocks(
        rng: np.random.Generator,
        sigma: np.ndarray
    ) -> np.ndarray:
        """
        Normal shocks with the given standard deviations, centred so that their multiplier `exp(shock)` has
        mean 1 (`-σ²/2`): otherwise the province renormalisation would systematically squeeze the parties that
        absorb the others' positive shocks.
        """
        sigma = np.asarray(sigma, dtype=float)

        return rng.standard_normal(sigma.shape) * sigma - np.square(sigma) / 2.

    @staticmethod
    def apply_swing_noise(
        shares: pd.DataFrame,
        weights: pd.Series,
        target: pd.Series,
        shocks_region: pd.DataFrame,
        shocks_province: pd.DataFrame,
        groups: pd.Series,
        names: list[str],
        others: str,
        n_pass: int = 2
    ) -> pd.DataFrame:
        """
        Apply multiplicative regional and provincial shocks to the provincial shares of the swing, keeping
        the national share of each party (its weighted mean over the provinces) and the
        provincial totals (100 with the residual): shares × exp(ε[group, party] + η[province, party]), then
        `n_pass` rounds of rescaling each party to its `target` mean and renormalising each province.

        Parameters
        ----------
        shares : pd.DataFrame
            Provincial shares (index: province, columns: `names` plus `others`), NaN where a party is absent.
        weights : pd.Series
            Valid votes of each province (the weights of the national mean).
        target : pd.Series
            National share of each party to preserve.
        shocks_region : pd.DataFrame
            ε by group (index) and party (columns).
        shocks_province : pd.DataFrame
            η by province (index) and party (columns).
        groups : pd.Series
            Group (autonomous community) of each province.
        names : list of str
            Parties that receive the shocks.
        others : str
            Residual category, untouched by the shocks and adjusted by the renormalisation.
        """
        index, columns = shares.index, shares.columns
        cols = [n for n in names if n in columns]
        w = weights.reindex(index).to_numpy(dtype=float)
        grp = groups.reindex(index).to_numpy()

        def shocks(table: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
            """Shocks of `table` for the labels `rows` and the parties `cols`, 0 where it has none."""
            out = np.zeros((len(rows), len(cols)))
            if table.shape[0] == 0 or table.shape[1] == 0:
                return out
            i, j = table.index.get_indexer(rows), table.columns.get_indexer(cols)
            found = np.ix_(i >= 0, j >= 0)
            out[found] = _zero_nan(table.to_numpy(dtype=float)[np.ix_(i[i >= 0], j[j >= 0])])

            return out

        eps = shocks(shocks_region, grp)
        eta = shocks(shocks_province, index.to_numpy())
        target = [float(target.get(n, np.nan)) for n in cols]

        out = Simulator._swing_noise(
            shares.to_numpy(dtype=float), columns.get_indexer(cols), w, np.array(target), eps + eta, n_pass
        )

        return pd.DataFrame(out, index=index, columns=columns)

    @staticmethod
    def _swing_noise(
        shares: np.ndarray,
        cols: np.ndarray,
        weights: np.ndarray,
        target: np.ndarray,
        shocks: np.ndarray,
        n_pass: int = 2
    ) -> np.ndarray:
        """
        `apply_swing_noise` over arrays: `shares` by province (rows) and category (columns), `cols` the
        positions of the parties that receive the shocks, `target` and `shocks` (ε + η, by province) in the
        order of `cols`.
        """
        out = np.array(shares, dtype=float)
        out[:, cols] = out[:, cols] * np.exp(shocks)
        w_total = _zero_nan(weights).sum()

        for _ in range(max(int(n_pass), 1)):
            # Each party back to its national share
            for k, c in enumerate(cols):
                col = out[:, c]
                present = np.isfinite(col)
                mean = float((col[present] * weights[present]).sum() / w_total) if present.any() else 0.
                if mean > 0 and np.isfinite(target[k]):
                    out[:, c] = col * (target[k] / mean)
            # Each province back to 100 with the residual
            total = _row_sums(out)
            total[total == 0.] = np.nan
            out = out * (100. / total)[:, None]

        return out

    @staticmethod
    def equicorrelation(
        sigmas: np.ndarray,
        r: float
    ) -> tuple[float, np.ndarray]:
        """
        Common correlation between the national parties that makes the variance of the sum of their errors
        equal to `r` times the sum of their variances: `rho = (r - 1) · Σσ² / ((Σσ)² - Σσ²)`, exact whatever
        the sizes of the parties. `rho` is floored at `-1 / (k - 1)` (plus a margin) so that the matrix stays
        positive definite. Returns `rho` and the `k × k` correlation matrix.

        Parameters
        ----------
        sigmas : np.ndarray
            Standard deviation of the error of each party.
        r : float
            Ratio of the variance of the sum to the sum of the variances (1: independent).
        """
        s = np.asarray(sigmas, dtype=float)
        k = len(s)
        if k < 2 or r >= 1:
            return 0., np.eye(k)

        cross = np.square(s.sum()) - np.square(s).sum()
        rho = float((r - 1.) * np.square(s).sum() / cross) if cross > 0 else 0.
        floor = -1. / (k - 1) + 1e-6
        if rho < floor:
            warnings.warn('Composition ratio {:.3f} needs a correlation below -1/(k-1) with {} parties: floored'.format(r, k))
            rho = floor

        return rho, (1. - rho) * np.eye(k) + rho * np.ones((k, k))

    @staticmethod
    def draw_correlated_t(
        rng: np.random.Generator,
        dof: np.ndarray,
        corr: np.ndarray,
        size: Optional[int] = None
    ) -> np.ndarray:
        """
        Draw Student t variables with the given degrees of freedom per coordinate and the correlation
        structure `corr`, through a Gaussian copula: the marginals are exactly `t(dof)` and the correlation
        of the underlying normals is `corr`.

        Parameters
        ----------
        rng : np.random.Generator
            Random generator.
        dof : np.ndarray
            Degrees of freedom of each coordinate.
        corr : np.ndarray
            Correlation matrix (positive definite).
        size : int, optional
            Number of draws (`(size, k)`); a single draw (`(k,)`) by default.
        """
        k = corr.shape[0]
        chol = np.linalg.cholesky(corr)
        z = rng.standard_normal((size, k) if size is not None else k) @ chol.T
        u = np.clip(norm.cdf(z), 1e-12, 1 - 1e-12)

        return student_t.ppf(u, np.asarray(dof, dtype=float))

    def clip_rate(self) -> float:
        """
        Fraction of the simulations in which the residual `'-'` was clipped to 0 (the drawn shares of the
        parties summed more than 100): a diagnostic of the joint noise.
        """
        if self.frames is None:
            raise ValueError('No simulations available: call `run()` first.')

        vpred = self.frames[:, self.categories().index(self.OTHERS), self.cols_frame.index('vpred')]

        return float(np.mean(vpred <= 0))

    @staticmethod
    def horizon_candidates(
        kind: str | np.ndarray | list | tuple,
        horizon_max: int,
        elapsed_days: Optional[int] = None,
        durations: Optional[list[int]] = None
    ) -> np.ndarray:
        """
        Candidate horizons (days until the election) of a prior on the election date.

        Parameters
        ----------
        kind : str or array-like
            `'deadline'`: the legislature runs to its end (`horizon_max`); `'uniform'`: every day from 0 to
            `horizon_max`; `'historical'`: the past legislatures that lasted at least `elapsed_days`, each one
            giving the candidate `duration - elapsed_days` capped at `horizon_max` (equally likely); or an
            explicit array of days, clipped to `[0, horizon_max]`.
        horizon_max : int
            Days from the anchor to the deadline.
        elapsed_days : int, optional
            Days elapsed since the previous election (`'historical'` only).
        durations : list of int, optional
            Durations (days) of the past legislatures (`'historical'` only).
        """
        horizon_max = int(horizon_max)

        if isinstance(kind, str):
            if kind == 'deadline':
                return np.array([horizon_max], dtype=int)
            if kind == 'uniform':
                return np.arange(horizon_max + 1, dtype=int)
            if kind == 'historical':
                cands = [
                    min(int(d) - int(elapsed_days), horizon_max)
                    for d in (durations or []) if int(d) >= int(elapsed_days)
                ]
                if len(cands) == 0:
                    warnings.warn('No past legislature lasted {} days or more: using a uniform prior'.format(elapsed_days))
                    return np.arange(horizon_max + 1, dtype=int)

                return np.array(sorted(cands), dtype=int)

            raise ValueError("Unknown date prior '{}'".format(kind))

        return np.clip(np.asarray(kind, dtype=int), 0, horizon_max)

    @staticmethod
    def horizon_sampler(
        kind: str | np.ndarray | list | tuple,
        horizon_max: int,
        elapsed_days: Optional[int] = None,
        durations: Optional[list[int]] = None
    ) -> Callable[[np.random.Generator, Optional[int]], np.ndarray]:
        """
        Sampler of horizons: a function `(rng, size) -> days` drawing uniformly from `horizon_candidates`.
        """
        cands = Simulator.horizon_candidates(kind, horizon_max, elapsed_days=elapsed_days, durations=durations)

        return lambda rng, size=None: rng.choice(cands, size=size)

    def build_horizons(self) -> np.ndarray:
        """
        Horizon (days from `as_of`) of each of the `n_sim` simulations, from the `horizon` param: `None` (0,
        nowcast), an integer, `'deadline'` (`horizon_max`) or `'random'` (drawn once from the `date_prior`
        with the simulation generator, before any other draw).
        """
        n, horizon = self.params['n_sim'], self.params['horizon']

        if horizon is None:
            return np.zeros(n, dtype=int)

        if self.horizon_max is None:
            raise ValueError('No forecast available: call `fit_forecast()` first.')

        if horizon == 'deadline':
            return np.full(n, self.horizon_max, dtype=int)

        if horizon == 'random':
            if self.rng is None:
                raise ValueError("`horizon='random'` requires `random=True`")

            elapsed = int((self.as_of - pd.Timestamp(self.prev_date)).days)
            sampler = self.horizon_sampler(self.params['date_prior'], self.horizon_max, elapsed, self.durations)

            return np.asarray(sampler(self.rng, n), dtype=int)

        return np.full(n, int(horizon), dtype=int)

    def build_frame(self, horizon: Optional[int] = None) -> pd.DataFrame:
        """
        Build a feature frame to be used as input for the simulation.

        Each row represents the feature space for a single party, with its forecast result
        and an estimation of vote percentage for each simulation.

        Parameters
        ----------
        horizon : int, optional
            Days from `as_of` to the simulated election: the drift of the opinion over that period
            (`drift`, proportional to the level of the party, see `Computer.get_drift_estimator`) is added
            in quadrature to the polling error.
            `None` or 0 is the nowcast.

        Returns
        -------
        pd.DataFrame
            The feature frame for the simulation.
        """

        weeks = self.TERMINAL_WEEKS

        cats = self.categories()
        names = self.params['names']
        n_names = len(names)  # The parties come first in `cats`, then the residual

        # The frame is filled as one array per column (it is built in every simulation) and assembled at the end
        col = {c: np.full(len(cats), np.nan) for c in self.cols_frame}
        # Forecasted results for each party and the residual '-'
        forecast = self.forecast.loc[cats].to_numpy(dtype=float)
        if forecast.shape[1] != len(self.cols_forecast):
            raise ValueError('The forecast must carry the columns {}'.format(self.cols_forecast))
        for j, c in enumerate(self.cols_forecast):
            col[c] = forecast[:, j].copy()
        # Is the party a regional party (only representing a certain region)? An integer flag
        col['regional'] = np.trunc(col['regional'])

        pct = col['pct'] = col['mean'].copy()  # Estimated global vote percentage calculated by the forcaster for this party
        vind = pct > 0  # Only parties with a forecasted percentage greater than 0 are considered
        vind[cats.index(self.OTHERS)] = False  # The residual is never drawn: it absorbs the deviation of the parties' draws

        # If random is set to True, add noise to the forecasted percentage, based on the forcasted error
        if self.params['random']:
            # Drift of the opinion over the horizon (relative to the level of each party), added in quadrature
            if self.v2drift is not None and horizon:
                drawn = pd.Index(cats)[vind]
                ages = self.ages.reindex(drawn).to_numpy(dtype=float) if self.ages is not None else None
                level = pd.Series(pct[vind], index=drawn, name='pct')
                drift = np.asarray(self.v2drift.sigma(horizon, level, age=ages), dtype=float)
            else:
                drift = 0.
            col['drift'][vind] = drift

            if self.v2err is not None:
                # If an error estimator is available, use it to estimate the error of the forecasted percentage
                # This estimator uses historical data to estimate the error of the forecasted percentage
                # See Computer.get_error_estimator() for more details
                p = np.column_stack([
                    _zero_nan(pct[vind]), _zero_nan(col['regional'][vind]),
                    np.repeat(weeks, int(vind.sum()))
                ])
                col['pct_err'][vind] = np.asarray(self.v2err.predict(p)).reshape(-1)
                col['std_err'][vind] = np.sqrt(
                    np.square(col['err'][vind]) + np.square(col['pct_err'][vind]) + np.square(drift)
                )
            else:
                # If no error estimator available, use the purely statistical error provided by the forcaster
                col['std_err'][vind] = np.sqrt(np.square(col['err'][vind]) + np.square(drift))

            # Add noise to the forecasted percentage, based on the calculated error: a Student t per party
            # (`nobs - 2` degrees of freedom, or `tail_dof` for all, see `degrees_of_freedom`), drawn jointly for
            # the national parties with the common negative correlation set by `composition_ratio` (Gaussian
            # copula, so the marginals are the same), or independently when the ratio is 1. The frame keeps them
            # (`dof`) for every category with a positive share: the residual, never drawn, carries the one it
            # would have (3, without polls, or `tail_dof`)
            positive = pct > 0
            col['dof'][positive] = self.degrees_of_freedom(col['nobs'][positive])
            dof = col['dof'][vind]
            sig = col['std_err'][vind]
            national = (col['regional'][vind] == 0) & np.isfinite(sig)
            if self.composition_ratio < 1 and national.sum() >= 2:
                rho, corr_nat = self.equicorrelation(sig[national], self.composition_ratio)
                corr = np.eye(len(sig))
                idx = np.flatnonzero(national)
                corr[np.ix_(idx, idx)] = corr_nat
                self.composition_rho = rho
                noise = self.draw_correlated_t(self.rng, dof, corr)
            else:
                self.composition_rho = 0.
                noise = self.rng.standard_t(dof)
            col['rand'][vind] = np.clip(pct[vind] + sig * noise, 0, None)

            col['vpred'] = col['rand'].copy()
        else:
            col['vpred'] = pct.copy()

        # Other candidatures and blank votes: the remainder of the simulated national shares
        col['vpred'][cats.index(self.OTHERS)] = max(0., 100. - _zero_nan(col['vpred'][:n_names]).sum())

        df = pd.DataFrame(np.column_stack([col[c] for c in self.cols_frame]), index=cats, columns=self.cols_frame)
        df['regional'] = df['regional'].astype(int)

        return df

    def geo_rules(self) -> list[tuple[str, list[str], list[int]]]:
        """
        Rules `geo` of the source map that apply: ``(party, names, province codes)`` of each simulated party
        with one, in the order of `smap`.
        """
        rules = []
        for key, items in self.smap.items():
            if key not in self.params['names']:
                continue
            for rule in (items if isinstance(items, list) else [items]):
                if rule.get('type') == 'geo' and rule.get('names') and rule.get('regions') is not None:
                    rules.append((key, list(rule['names']), [int(r) for r in rule['regions']]))

        return rules

    def geo_polls(self, key: str, names: list[str]) -> pd.DataFrame:
        """
        Shares of the polls that break the vote of `key` down by `names` (`geo_poll_shares`), cached per rule
        until the next fit (the weights of the polls are those of the series of the model).
        """
        labels = getattr(self.model, 'series_labels', None)
        cache_key = (key, tuple(names), id(labels))
        if cache_key not in self.geo_cache:
            block = self.poll_blocks(self.params['names'], self.smap).get(key, [key])
            self.geo_cache[cache_key] = self.geo_poll_shares(labels, block, names)

        return self.geo_cache[cache_key]

    def apply_geo_rules(self, vpred_pcts: pd.DataFrame, valid: pd.Series) -> pd.DataFrame:
        """
        Apply the rules `geo` to the provincial shares after the swing (see `apply_geo_share`).
        The share is the estimate of the polls shrunk towards the one of the previous geography
        (`geo_share_estimate`); with `random` it is drawn in each simulation with `rng_geo`. Without `random`
        (the central allocation) the estimate is kept in `geo_summary`.
        """
        for key, names, regions in self.geo_rules():
            polls = self.geo_polls(key, names)
            _, base = self.apply_geo_share(vpred_pcts, key, regions, 0., valid, self.default_region)
            share, sd, n_eff = self.geo_share_estimate(polls['share'], polls['weight'], base)
            if self.params['random'] and self.rng_geo is not None and sd > 0:
                share = float(np.clip(self.rng_geo.normal(share, sd), 0., 1.))
            else:
                self.geo_summary[key] = {'names': names, 'regions': regions, 'share': share, 'sd': sd,
                                         'prior': base, 'n_polls': int(len(polls)), 'n_eff': n_eff}
            vpred_pcts, _ = self.apply_geo_share(vpred_pcts, key, regions, share, valid, self.default_region)

        return vpred_pcts

    def swing_shares(
        self,
        prev_pcts: pd.DataFrame,
        ratios: pd.Series,
        valid: pd.Series
    ) -> pd.DataFrame:
        """
        Project the previous shares of each party to its national ratio with the rule of the simulator
        (`swing`): the same factor on the odds of every district (`utils.logistic_swing`, weighted by the
        valid votes) or on the shares themselves (`'proportional'`). The total of the scope and the list voted
        by the whole scope are not districts: they take the national ratio in both rules.

        Parameters
        ----------
        prev_pcts : pd.DataFrame
            Previous shares by `region_id` and party, NaN where a party has no base.
        ratios : pd.Series
            National ratio of each party, forecast over previous votes.
        valid : pd.Series
            Valid votes of the previous election by `region_id`.

        Returns
        -------
        pd.DataFrame
            The projected shares, with the layout of `prev_pcts` (not yet renormalized by province).
        """
        if self.swing == 'proportional':
            return prev_pcts.mul(ratios)

        districts = [r for r in prev_pcts.index if r not in (self.default_region, REGIONAL_LIST_ID)]

        return logistic_swing(prev_pcts, ratios, valid, districts)

    def unit_columns(self) -> pd.MultiIndex:
        """
        Columns of the table of `build_umat`: `cols_unit` by `categories()`. Kept between simulations (the
        table is built in each one) and renewed when the parties change.
        """
        cats = tuple(self.categories())
        cached = getattr(self, '_unit_columns', None)
        if cached is None or cached[0] != cats:
            cached = (cats, pd.MultiIndex.from_product([self.cols_unit, list(cats)], names=[None, 'party']))
            self._unit_columns = cached

        return cached[1]

    def build_umat(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        Shares of one simulation by region: the previous ones after the rules of the source map (`prev_pct`)
        and the projected ones (`vpred_pct`: swing to the national shares of `frame`, rules `geo`, regional
        and provincial deviations), for each category. The arithmetic between the steps runs over arrays (it
        is repeated in every simulation); the steps take and return tables.

        Returns
        -------
        pd.DataFrame
            Indexed by `region_id` (`params['regions']`), with the columns of `unit_columns`, rounded to 2
            decimals.
        """
        census_pcts = getattr(self, 'census_pcts', None)  # Only with `census` (see `apply_census`)
        base = self.prev_results['pct'].fillna(0) if census_pcts is None else census_pcts
        prev_pcts = self.apply_source_rules(base, self.smap, frame, self.default_region, self.prev_totals['votes'])

        names = self.params['names']
        index = prev_pcts.index
        default = index.get_loc(self.default_region)
        prev = prev_pcts[names].to_numpy(dtype=float)
        prev = np.where(prev > 0, prev, np.nan)

        # Base: valid votes (candidatures + blank) of the previous election, per region
        valid = self.prev_totals['votes']
        votes = _aligned(valid, index)
        blank = _aligned(self.prev_totals['blank_pct'], index)
        # Other candidatures: everything not simulated (nor moved by the smap rules), net of blank votes
        prev_otros = np.round(np.clip(100. - _row_sums(prev) - blank, 0., None), 2)

        n_votes = votes[default]
        prev_votes = np.round(prev * (votes / 100)[:, None])
        vpred = frame['vpred']
        fc_votes = np.round(vpred.reindex(names).to_numpy(dtype=float) * n_votes / 100)

        # Swing: each party keeps its previous geography, moved to its national ratio with the rule of `swing`
        with np.errstate(divide='ignore', invalid='ignore'):
            fmul = fc_votes / prev_votes[default]
        vpred_pcts = self.swing_shares(
            pd.DataFrame(prev, index=index, columns=names), pd.Series(fmul, index=names), valid
        )

        # Rules `geo`: the share of the vote of a party cast in some provinces comes from the polls that break it
        # down (drawn in each simulation with its standard error), not from the previous geography alone
        vpred_pcts = self.apply_geo_rules(vpred_pcts, valid)

        if self.verbose > 0:
            orphans = [n for n, v, f in zip(names, fc_votes, fmul) if v > 0 and not np.isfinite(f)]
            if len(orphans) > 0:
                warnings.warn('Parties without previous results nor an applicable smap rule get no seats: {}'.format(orphans))

        # The residual of the poll average, net of the (constant) blank share, swings like any other party
        otros_fc = max(0., vpred.loc[self.OTHERS] - blank[default])
        if prev_otros[default] > 0:
            ratio = pd.Series({self.OTHERS: otros_fc / prev_otros[default]})
            vpred_otros = self.swing_shares(
                pd.DataFrame({self.OTHERS: prev_otros}, index=index), ratio, valid
            )[self.OTHERS].to_numpy(dtype=float)
        else:
            vpred_otros = np.full(len(index), otros_fc)

        cats = names + [self.OTHERS]
        prev = np.column_stack([prev, prev_otros + blank])
        vpred_pcts = pd.DataFrame(
            np.column_stack([vpred_pcts[names].to_numpy(dtype=float), vpred_otros + blank]), index=index, columns=cats
        )

        # Regional and provincial deviations from the swing (M9), keeping the national shares
        if self.regional_noise and self.params['random'] and self.v2swing is not None and self.rng_swing is not None:
            vpred_pcts = self._add_swing_noise(vpred_pcts, names, valid)

        # Shares fed to the allocation: renormalized over all the categories, so that only the small
        # inconsistencies of the swing are corrected (not the votes to other candidatures)
        pred = vpred_pcts[cats].to_numpy(dtype=float)
        total = _row_sums(pred)
        total[total == 0.] = np.nan
        pred = pred * (100. / total)[:, None]

        rows = index.get_indexer(self.params['regions'])
        if (rows < 0).any():
            raise KeyError([r for r, i in zip(self.params['regions'], rows) if i < 0])

        return pd.DataFrame(
            np.round(np.hstack([prev[rows], pred[rows]]), 2),
            index=pd.Index(self.params['regions'], name='region_id'), columns=self.unit_columns()
        )

    def _add_swing_noise(
        self,
        vpred_pcts: pd.DataFrame,
        names: list[str],
        valid: pd.Series
    ) -> pd.DataFrame:
        """
        Draw the regional (autonomous community) and provincial shocks of one simulation with `rng_swing`,
        with relative standard deviations from `v2swing` at the predicted level of each party in the community
        and in the province, and apply them with `apply_swing_noise` (national shares preserved).
        """
        # The Canarian regional list is voted by the whole scope: it is not one more district to perturb, and
        # with the valid votes of the whole archipelago it would dominate the mean the shocks must preserve
        index, columns = vpred_pcts.index, vpred_pcts.columns
        outside = (self.default_region, REGIONAL_LIST_ID)
        rows = np.array([i for i, r in enumerate(index.tolist()) if r not in outside], dtype=int)
        if len(rows) < 2:
            return vpred_pcts  # A single district is the whole scope: nothing to redistribute
        provinces = index[rows]
        cols = columns.get_indexer(names)
        if (cols < 0).any():
            raise KeyError([n for n, c in zip(names, cols) if c < 0])
        # Work on the provincial shares as the allocation will see them (each province renormalised to 100
        # with the residual): the shocks must keep the mean structure of the deterministic projection, whose
        # raw swing rows do not sum to 100 (e.g. below it in the Basque provinces)
        out = vpred_pcts.to_numpy(dtype=float, copy=True)
        prov = out[rows]
        total = _row_sums(prov)
        total[total == 0.] = np.nan
        prov = prov * (100. / total)[:, None]
        groups = pd.Series({r: self.region_groups.get(int(r), np.nan) for r in provinces})
        w = _aligned(valid, index)[rows].astype(float)
        w_total = _zero_nan(w).sum()
        # Target: the national share implied by the (normalised) provincial projection itself, so that the
        # shocks never shift a province on average
        level_prov = _zero_nan(prov[:, cols])
        target = _col_sums(level_prov * w[:, None]) / w_total

        if groups.nunique(dropna=False) > 1:
            keys = groups.to_numpy()
            weights = pd.Series(w, index=provinces)
            level_reg = pd.DataFrame(level_prov * w[:, None], index=provinces, columns=names).groupby(keys).sum().div(
                weights.groupby(keys).sum(), axis=0
            )

            eps = self.lognormal_shocks(self.rng_swing, self.v2swing.sigma_region(level_reg.to_numpy()))
            # Shock of the community of each province (none where the province has no community)
            loc = level_reg.index.get_indexer(keys)
            eps = np.where((loc >= 0)[:, None], eps[np.clip(loc, 0, None)], 0.)
        else:
            # Every district belongs to the same community (a regional scope): no shock per community, which
            # would be a shift of the whole scope
            eps = np.zeros(level_prov.shape)
        eta = self.lognormal_shocks(self.rng_swing, self.v2swing.sigma_province(level_prov))

        out[rows] = self._swing_noise(prov, cols, w, target, _zero_nan(eps) + _zero_nan(eta))

        return pd.DataFrame(out, index=index, columns=columns)

    def unit_summary(
        self,
        region: int | str,
        alpha: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Summary of one province over the simulations: median and interval of the share of each party
        (`pct`, `pct_lo`, `pct_hi`), its headline seats (`seats`: the central allocation of the province, see
        `central_result`, or the median of the simulations without it), the median, mean and interval of the
        simulated seats (`seats_median`, `seats_mean`, `seats_lo`, `seats_hi`) and the probability of at least
        one seat (`p_seats`).

        Parameters
        ----------
        region : int or str
            `region_id` or region name.
        alpha : float, optional
            Confidence level of the intervals; the one given to the constructor by default.
        """
        if self.units is None or self.results is None:
            raise ValueError('No simulations available: call `run()` first.')

        alpha = self.alpha if alpha is None else alpha
        rloc = self.params['regions'].index(self.region_id(region))
        names = self.params['names']
        pct = pd.DataFrame(self.units[:, rloc, :, self.cols_unit.index('vpred_pct')], columns=self.categories())[names]
        seats = pd.DataFrame(self.results[:, rloc, :], columns=names)
        lo, hi = alpha / 2, 1 - alpha / 2
        central = self.central_result()
        seats_central = central.iloc[rloc] if central is not None else seats.median()

        return pd.DataFrame({
            'pct': pct.median(), 'pct_lo': pct.quantile(lo), 'pct_hi': pct.quantile(hi),
            'seats': seats_central, 'seats_median': seats.median(), 'seats_mean': seats.mean(),
            'seats_lo': seats.quantile(lo), 'seats_hi': seats.quantile(hi),
            'p_seats': (seats > 0).mean()
        })

    def seat_reach(self, region: int | str) -> dict[str, list[int]]:
        """
        In how many simulations each party reaches at least `k` seats in one region, for `k = 1..maximum`.

        Parameters
        ----------
        region : int or str
            `region_id` or region name.

        Returns
        -------
        dict
            `{party: [count of simulations with seats >= k for k = 1..max]}` for each party of
            `params['names']`, in its order; an empty list when the party never wins a seat. Counts are
            integers (not shares), so the page can say "in N of M simulations".

        Raises
        ------
        ValueError
            Without simulations.
        """
        if self.units is None or self.results is None:
            raise ValueError('No simulations available: call `run()` first.')

        rloc = self.params['regions'].index(self.region_id(region))
        reach = {}
        for position, name in enumerate(self.params['names']):
            seats = self.results[:, rloc, position]
            top = int(seats.max()) if len(seats) else 0
            reach[name] = [int((seats >= k).sum()) for k in range(1, top + 1)]

        return reach

    def simulate(
        self,
        frame: Optional[pd.DataFrame] = None,
        umat: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Allocate the seats of one simulation. With `split=True`, D'Hondt with the legal threshold in each
        province over the provincial shares of `umat`; otherwise the national seats estimator.
        The residual `'-'` never gets seats.
        """
        if frame is None:
            frame = self.build_frame()

        names, regions = self.params['names'], self.params['regions']

        if self.params['split']:
            if umat is None:
                umat = self.build_umat(frame)

            # Shares of the whole scope in this simulation, for the alternative threshold of some communities
            located = frame.index.get_indexer(names)
            if (located < 0).any():
                raise KeyError([n for n, i in zip(names, located) if i < 0])
            scope_shares = dict(zip(names, _zero_nan(frame['vpred'].to_numpy(dtype=float)[located]).tolist()))

            # The tables are read once as arrays (one row per region, in the order of `regions`): indexing them
            # region by region took far longer than the allocation itself
            # Shares over valid votes (already summing 100 with the residual, see `build_umat`)
            shares = umat['vpred_pct'].loc[regions, names].fillna(0).to_numpy(dtype=float)
            valid = self.prev_totals['votes'].loc[regions].to_numpy(dtype=float)
            seats = self.reg_totals['seats'].loc[regions].to_numpy()
            votes = np.round(shares * valid[:, None] / 100)

            values = np.full((len(regions), len(names)), np.nan)
            for loc, region in enumerate(regions):
                if region == self.default_region:
                    continue

                allocated = self.alloc_seats(
                    dict(zip(names, votes[loc].tolist())), int(seats[loc]), valid_votes=float(valid[loc]),
                    threshold=self.threshold, scope_shares=scope_shares, threshold_scope=self.threshold_scope
                )
                values[loc] = [allocated[name] for name in names]

            result = pd.DataFrame(values, index=regions, columns=names)
            result.loc[self.default_region] = result.loc[result.index != self.default_region].sum(axis=0)
        else:
            result = pd.DataFrame(index=regions, columns=names, dtype=float)
            p = frame.loc[self.params['names'], ['vpred', 'regional']].fillna(0).values

            # The estimator predicts the share of the seats of the chamber (see `Computer.get_seats_estimator`)
            result.loc[self.default_region] = self.v2seats.predict(p).clip(0).values * self.n_seats

        return result

    def run(self, reset: bool = True, **kwargs) -> Self:
        """
        Run `n_sim` simulations. Each one draws the national shares (`build_frame`), projects them to the
        provinces (`build_umat`) and allocates the seats (`simulate`), storing `frames`, `units` and `results`.

        Params (`set_params`): `n_sim`, `split`, `random`, `names`, `regions`, and the horizon of the
        simulated election: `horizon=None` (nowcast: the election is held now, only the polling error),
        an integer (days from `as_of`, adding the drift of the opinion), `'deadline'` (the legislature runs
        to its end) or `'random'` (each simulation draws its horizon from `date_prior`: `'historical'`,
        `'uniform'` or an array of days, see `horizon_candidates`). The horizons are stored in `horizons`.
        Without `horizon`, the one of the `mode` given to the constructor (`None` in a nowcast,
        `'deadline'` in a forecast).
        """
        self.set_params(reset=reset, **kwargs)
        self.central_table = None

        cats = self.categories()
        self.horizons = self.build_horizons()

        self.frames = np.zeros((self.params['n_sim'], len(cats), len(self.cols_frame)))
        self.units = np.zeros((self.params['n_sim'], len(self.params['regions']), len(cats), len(self.cols_unit)))
        self.results = np.zeros((self.params['n_sim'], len(self.params['regions']), len(self.params['names'])))

        if not self.params['split'] and self.v2seats is None:
            if self.verbose > 0:
                print('Seats estimator not available')

            return self

        _iters = tqdm(np.arange(self.params['n_sim'])) if self.verbose > 0 else np.arange(self.params['n_sim'])
        for i in _iters:
            frame = self.build_frame(horizon=int(self.horizons[i]))
            umat = self.build_umat(frame)
            if umat.columns is self.unit_columns() and umat.index.tolist() == self.params['regions']:
                # The table of `build_umat`: its values, by region, measure and category
                units = umat.to_numpy().reshape(len(umat), len(self.cols_unit), len(cats)).transpose(0, 2, 1)
            else:
                units = np.stack([umat[m].loc[self.params['regions'], cats].values for m in self.cols_unit], axis=-1)

            result = self.simulate(frame, umat)

            if frame.index.tolist() == cats and frame.columns.tolist() == self.cols_frame:
                self.frames[i] = frame.to_numpy(dtype=float)
            else:
                self.frames[i] = frame.loc[cats, self.cols_frame].values
            self.units[i] = units
            self.results[i] = np.array(result)

        self.frames = self.frames.round(2).astype(float)
        self.units = self.units.round(2).astype(float)
        self.results = self.results.round().astype(int)

        return self

    def get_path(self, name=None):
        if name:
            return '{}/{}'.format(self.path, name)
