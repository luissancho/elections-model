"""
Backtest of the model on past elections.

For each election with official results and each horizon `d` (days before the election), the model is
frozen at `limit_date = election - d`: only polls published at least `d` days before the election enter
the average, the pollster ratings and the estimators of the `Computer` use previous elections only (by
construction of `Simulator`), and the forecast and the seat simulation are compared with the official
results. The errors of the individual polls stored by `Computer` are the backtest of the pollsters; this
module is the backtest of the model itself: the poll average, its intervals, the seats and the majority
probabilities. Each case is simulated twice: as a nowcast (the election held at the anchor of the forecast,
only the polling error) and at the true horizon (adding the drift of the opinion up to the election, columns
with the suffix `_h`).
"""
import json
import os
import time
import warnings

from datetime import datetime
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .data import get_event_dates, get_event_results, get_poll_series
from .mtypes import DROP_MTYPES
from .simulator import Simulator

DEFAULT_EVENTS = ['2015-12-20', '2016-06-26', '2019-04-28', '2019-11-10', '2023-07-23', '2026-11-29']
DEFAULT_HORIZONS = [6, 14, 30, 60, 90, 180]
LEVELS = [0.5, 0.8, 0.95]
# Quantiles of the simulated distributions exported by every table, from 5 % to 95 % in steps of 5 (`q05`…`q95`)
QUANTILES = [round(0.05 * k, 2) for k in range(1, 20)]
# Horizon groups of the calibration summary (`summarize_calibration`): name -> (first, last) horizon, inclusive
HORIZON_GROUPS = {'6-14': (6, 14), '30-60': (30, 60), '90-180': (90, 180)}
# Folder of the results in the file system of the app (local `files/` or S3) when no local folder is given:
# `es` at its root, the other scopes in a subfolder each (see `results_fs`)
RESULTS_PREFIX = 'backtest/results'

# Probabilities of each party in the seats of a case (`seats.csv`), with their `_h` from the horizon run
SEAT_PROBS = ('p_seats', 'p_first', 'p_majority')
# Files of the results of a scope in its folder
RESULT_FILES = ('shares.csv', 'seats.csv', 'blocks.csv', 'provinces.csv', 'series.csv', 'meta.csv', 'metrics.csv',
                'by_horizon.csv', 'calibration.csv', 'ban.csv', 'run.json')

# Columns of the `shares` table of a nowcast case (the ban table of `run_backtest` when no ban case ran); not the
# poll columns of the event part `ban` (`publish.BAN_COLUMNS`)
BAN_SHARES_COLUMNS = ['event_date', 'horizon', 'party', 'main', 'official', 'model', 'fc_lo', 'fc_hi', 'last_poll', 'mean_4w',
               'prev_result', 'lo50', 'hi50', 'lo80', 'hi80', 'lo95', 'hi95'] + ['q{:02d}'.format(q) for q in range(5, 100, 5)]

# Root of the repository (to show local folders relative to it)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Repository copy of the results (`backtest/results`, committed): the local folder of `run_backtest.py`,
# `results_dir` and the `push`/`pull` actions of the backtest job
RESULTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'backtest', 'results'))

# Keys of a tuned configuration of the average (`tuning.default_config`, the `best.json` of the search) that are
# also loose arguments of the backtest: with a configuration, its values win (see `run_case` and `backtest_scope`)
CONFIG_SWITCHES = ('house_effects', 'dispersion', 'herding', 'max_fc')


# --- Metrics ----------------------------------------------------------------------------------------

def crps_from_samples(samples: np.ndarray, y: float) -> float:
    """
    Continuous ranked probability score of an empirical distribution: `E|X - y| - E|X - X'| / 2`.
    Lower is better; it equals the absolute error when the distribution is a point mass.
    """
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    if n == 0:
        return np.nan

    term1 = np.mean(np.abs(x - y))
    # E|X - X'| for the empirical distribution, via the sorted sample: 2 / n^2 * sum_i (2i - n - 1) x_i
    i = np.arange(1, n + 1)
    term2 = 2. * np.sum((2 * i - n - 1) * x) / (n * n)

    return float(term1 - term2 / 2.)


def brier(p: float, y: bool | int) -> float:
    """Brier score of a probability `p` for a binary outcome `y`."""
    return float((p - float(y)) ** 2)


def log_score(p: float, y: bool | int, eps: float = 1e-3) -> float:
    """Negative log-likelihood of the outcome (probabilities clipped to `[eps, 1 - eps]`)."""
    p = float(np.clip(p, eps, 1 - eps))

    return float(-np.log(p if y else 1 - p))


def covered(lo: float, hi: float, y: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and lo <= y <= hi)


def pit(samples: np.ndarray, y: float) -> float:
    """
    Probability integral transform of an outcome under an empirical distribution.

    Parameters
    ----------
    samples : numpy.ndarray
        Simulated values; the missing ones (NaN) are ignored.
    y : float
        Observed outcome.

    Returns
    -------
    float
        Fraction of the samples strictly below `y` plus half the fraction equal to it (uniform on [0, 1] when the
        distribution is calibrated); NaN when `y` is not finite or there is no finite sample.
    """
    if not np.isfinite(y):
        return np.nan
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan

    return float((np.sum(x < y) + 0.5 * np.sum(x == y)) / len(x))


def default_events(scope: str, since: str = '2019-01-01') -> list[str]:
    """
    Elections evaluated by default in the backtest of a scope: `DEFAULT_EVENTS` in the national one; in the
    others, their featured elections (official result and enough polls) held from `since`.
    """
    if scope == 'es':
        return list(DEFAULT_EVENTS)

    return get_event_dates(scope=scope, date_from=since, featured=True)


def has_ban_polls(scope: str, event_date: str) -> bool:
    """
    Whether an election has polls published abroad during the electoral ban (context `wban`).

    Parameters
    ----------
    scope : str
        Scope of the election.
    event_date : str
        Date of the election.

    Returns
    -------
    bool
        True when any poll of the election has `ctype == 'wban'`: every poll of the cycle is read, as the ban
        case takes every `wban` poll (those with `days = 6` included, published on the first day of the ban with
        the fieldwork ended the day before).
    """
    polls = get_poll_series(scope, [event_date])

    return 'ctype' in polls.columns and bool((polls['ctype'] == 'wban').any())


def official_provinces(scope: str, event_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Official provincial results of an election: `pct` and `seats` per province (`region_id`) and party.
    """
    df = get_event_results(scope, [event_date])
    df = df.loc[(df['region_id'].astype(int) > 0) & (df['party_id'] > 0)].copy()
    df['region_id'] = df['region_id'].astype(int)
    pct = df.pivot_table(index='region_id', columns='party', values='pct', aggfunc='sum', observed=True)
    seats = df.pivot_table(index='region_id', columns='party', values='seats', aggfunc='sum', observed=True)

    return pct, seats


def official_results(scope: str, event_date: str) -> pd.DataFrame:
    """
    Official national results of an election: `pct` (over valid votes) and `seats` per party.
    """
    df = get_event_results(scope, [event_date])
    df = df.loc[(df['region_id'].astype(int) == 0) & (df['party_id'] > 0)]

    return df.set_index('party')[['pct', 'seats']].astype(float)


# --- One case ---------------------------------------------------------------------------------------

def _quantile_cols(x: np.ndarray, suffix: str = '') -> dict[str, float]:
    """
    Bounds of the central intervals of `LEVELS` of a sample, as `lo{level}` / `hi{level}` columns, followed by its
    `QUANTILES` as `q05`…`q95` columns (all with `suffix` appended).
    """
    out = {}
    for level in LEVELS:
        lo, hi = np.nanquantile(x, [(1 - level) / 2, 1 - (1 - level) / 2])
        out['lo{}{}'.format(int(level * 100), suffix)] = lo
        out['hi{}{}'.format(int(level * 100), suffix)] = hi
    for q, value in zip(QUANTILES, np.nanquantile(x, QUANTILES)):
        out['q{:02d}{}'.format(int(round(q * 100)), suffix)] = value

    return out


def _block_quantiles(dist: pd.DataFrame, parties: list, suffix: str = '') -> dict[str, float]:
    """
    Bounds of the central intervals of `LEVELS` of the seats of a block, as `lo{level}` / `hi{level}` columns.

    The block is summed simulation by simulation (the quantiles of the sum, not the sum of the quantiles of its
    parties, which would ignore their correlation).

    Parameters
    ----------
    dist : pandas.DataFrame
        Seats of each party per simulation (`Simulator.dist`).
    parties : list of str
        Parties of the block; those not in `dist` are ignored.
    suffix : str, optional
        Suffix of the column names (`'_h'` for the horizon run).

    Returns
    -------
    dict of str to float
        The bounds, or an empty dict when none of the parties is simulated.
    """
    cols = [p for p in parties if p in dist.columns]
    if not cols:
        return {}

    return _quantile_cols(dist[cols].sum(axis=1).to_numpy(dtype=float), suffix)


def _provinces(sim: Simulator, scope: str, event_date: str, horizon: int, main: set) -> pd.DataFrame:
    """
    Provincial evaluation of the nowcast run: one row per province and party with the official and simulated
    share (median, intervals, PIT) and seats (central allocation, median, intervals, CRPS, PIT), for the cells with
    an official or simulated share of at least 1 %. A cell without an official share is recorded with a share of 0
    but a NaN `pit_pct`; one without official seats counts as 0 seats.
    """
    off_pct, off_seats = official_provinces(scope, event_date)
    names = sim.params['names']
    cats = sim.categories()
    ci = sim.cols_unit.index('vpred_pct')
    central = sim.central_result()
    rows = []
    for ri, r in enumerate(sim.params['regions']):
        if r == sim.default_region:
            continue
        for n in names:
            pct = sim.units[:, ri, cats.index(n), ci].astype(float)
            seats = sim.results[:, ri, names.index(n)].astype(float)
            y_pct = float(off_pct.loc[r, n]) if (r in off_pct.index and n in off_pct.columns) else np.nan
            y_seats = float(off_seats.loc[r, n]) if (r in off_seats.index and n in off_seats.columns) else 0.
            pit_pct = pit(pct, y_pct)  # Before filling a missing official share with 0
            if not np.isfinite(y_pct):
                y_pct = 0.
            med = float(np.nanmedian(pct)) if np.isfinite(pct).any() else np.nan
            if not (y_pct >= 1 or (np.isfinite(med) and med >= 1)):
                continue
            row = {
                'event_date': event_date, 'horizon': horizon, 'region': int(r), 'region_name': sim.region_names.get(r, r),
                'party': n, 'main': n in main, 'official_pct': y_pct, 'model_pct': med, 'sd_pct': float(np.nanstd(pct)),
                'official_seats': y_seats, 'model_seats': (
                    float(central.loc[sim.region_names.get(r, r), n]) if central is not None else float(np.median(seats))
                ),
                'median_seats': float(np.median(seats)), 'crps_seats': crps_from_samples(seats, y_seats),
                'pit_pct': pit_pct, 'pit_seats': pit(seats, y_seats)
            }
            row.update({k + '_pct': v for k, v in _quantile_cols(pct).items()})
            row.update({k + '_seats': v for k, v in _quantile_cols(seats).items()})
            rows.append(row)

    return pd.DataFrame(rows)


def _calibration(
    scope: str,
    event_date: str,
    horizon: int,
    names: list,
    main: set,
    official: pd.DataFrame,
    now: dict[str, Any],
    fwd: Optional[dict[str, Any]],
    provinces: pd.DataFrame,
    seats_valid: bool
) -> pd.DataFrame:
    """
    PIT of every cell of a case: the official result placed in its simulated distribution.

    Parameters
    ----------
    scope : str
        Scope code (with the date, it identifies the election: several scopes vote on the same day).
    event_date : str
        Election date, `YYYY-MM-DD`.
    horizon : int
        Days before the election the model was frozen at.
    names : list of str
        Simulated parties.
    main : set of str
        Main parties of the election.
    official : pandas.DataFrame
        Official national `pct` and `seats` indexed by party (NaN for a party without official result).
    now, fwd : dict
        Outputs of the nowcast and the horizon runs (`_collect`); `fwd` is `None` without the horizon run.
    provinces : pandas.DataFrame
        Provincial rows of the nowcast run (`_provinces`), with `pit_pct` and `pit_seats`.
    seats_valid : bool
        Whether the seats of the case are meaningful (no orphan party); otherwise the national and provincial seats
        are left out (as `summarize_case` leaves them out of every seat metric).

    Returns
    -------
    pandas.DataFrame
        One row per cell: `scope`, `event_date`, `horizon`, `kind` (`shares`, `seats`, `prov_shares`, `prov_seats`),
        `mode` (`now`, or `h` for the horizon run; the provincial cells only `now`; the seats only with valid
        seats), `party`, `region_id`
        (the province, empty for the national cells), `main`, `official`, `model` and `pit`.
    """
    case = {'scope': scope, 'event_date': event_date, 'horizon': horizon}
    rows = []
    for mode, run in (('now', now), ('h', fwd)):
        if run is None:
            continue
        kinds = [('shares', run['shares'], 'pct')] + ([('seats', run['dist'], 'seats')] if seats_valid else [])
        for kind, samples, col in kinds:
            for n in names:
                y = float(official.loc[n, col])
                rows.append(case | {'kind': kind, 'mode': mode, 'party': n, 'region_id': None, 'main': n in main,
                                    'official': y, 'model': float(run['summary'].loc[n, col]),
                                    'pit': pit(samples[n].to_numpy(dtype=float), y)})
    kinds = [('prov_shares', 'pct')] + ([('prov_seats', 'seats')] if seats_valid else [])
    for kind, col in kinds:
        for p in provinces.itertuples(index=False):
            rows.append(case | {'kind': kind, 'mode': 'now', 'party': p.party, 'region_id': int(p.region),
                                'main': bool(p.main), 'official': float(getattr(p, 'official_' + col)),
                                'model': float(getattr(p, 'model_' + col)), 'pit': float(getattr(p, 'pit_' + col))})
    out = pd.DataFrame(rows, columns=['scope', 'event_date', 'horizon', 'kind', 'mode', 'party', 'region_id', 'main',
                                      'official', 'model', 'pit'])
    out['region_id'] = out['region_id'].astype('Int64')

    return out


def _collect(sim: Simulator, vs: dict[str, Any]) -> dict[str, Any]:
    """Outputs of one run of the simulator used by the backtest."""
    return {
        'summary': sim.summary(), 'shares': sim.shares(), 'dist': sim.dist(),
        'probs': sim.probabilities(vs, majority=sim.n_seats // 2 + 1)
    }


def case_series(sim: Simulator, event_date: str, horizon: int) -> pd.DataFrame:
    """
    Daily series of the poll average of a backtest case, as the detail of the election draws it.

    The fitted series of the Forecaster of the simulator (`sim.model`, after `fit_forecast`) up to the anchor
    `sim.as_of` included: the day the model was frozen, so the last day of the series carries the figures of
    the case. The shape is the one of `publish.export_series` (`date`, `name`, `mean`, `lo`, `hi`), with the
    election and the horizon in front.

    Parameters
    ----------
    sim : Simulator
        Fitted simulator of the case.
    event_date : str
        Election date, `YYYY-MM-DD`.
    horizon : int
        Days before the election the model was frozen at.

    Returns
    -------
    pandas.DataFrame
        One row per day and party, then per day and block (Izquierda and Derecha, fitted on the sum per poll):
        `event_date`, `horizon`, `date`, `name`, `kind` (`party` or `block`), `mean`, `lo`, `hi`.
    """
    from .publish.forecast import export_series, series_blocks  # lazy: the publish package is not needed to run the model

    _, frame = export_series(sim.model, sim.params['names'], end=sim.as_of, blocks=series_blocks(sim))
    frame.insert(0, 'horizon', int(horizon))
    frame.insert(0, 'event_date', event_date)

    return frame


def matched_overrides(model: Any, overrides: Optional[pd.DataFrame]) -> int:
    """
    Number of polls in the series of a fitted model (`Forecaster`, its raw series when there is one) whose
    weights `overrides` replaced (`weight_overrides`, indexed by `date`, `pollster_id` and `sponsor_id`); rows
    without a pollster (the results) do not count. 0 without overrides. `tuning.run_cut` counts the same.
    """
    if overrides is None:
        return 0
    raw = model.series_raw if model.series_raw is not None else model.series
    series_polls = raw.index[raw['pollster'].notnull().to_numpy()]

    return int(overrides.index.isin(series_polls).sum())


def run_case(
    scope: str,
    event_date: str,
    horizon: int,
    n_sim: int = 1000,
    seed: int = 42,
    max_fc: int = 10,
    min_polls: int = 5,
    nowcast_only: bool = False,
    house_effects: bool = True,
    industry_bias: bool = False,
    dispersion: bool = True,
    herding: bool = True,
    composition: Optional[float | str] = None,
    regional_noise: bool = True,
    swing: str = 'logistic',
    census: bool = True,
    min_events: Optional[int] = None,
    error_model: str = 'polls',
    drift_scale: Optional[str | float] = None,
    tail_dof: Optional[int] = None,
    weight_ratings: Optional[pd.Series | str] = None,
    config: Optional[dict[str, Any]] = None,
    rating_exponent: float = 1.0,
    drop_ctypes: Optional[list[str]] = None,
    verbose: int = 0
) -> dict[str, pd.DataFrame]:
    """
    Freeze the model `horizon` days before `event_date` and compare it with the official results.
    Cases with fewer than `min_polls` usable polls are rejected (`ValueError`).

    Two runs of the simulator share the fit and the seed: the nowcast (the election held at the anchor
    `as_of`, only the polling error: columns without suffix) and, unless `nowcast_only`, the forecast at
    the true horizon (`horizon='deadline'`: the deadline of a past election is the election itself, so the
    drift of the opinion from `as_of` to the election is added: columns with the suffix `_h`).

    `house_effects` and `industry_bias` are passed to the `Simulator` (M6): the effects of the cycle are
    estimated with the polls up to `limit_date` only, and their prior with the elections before `event_date`;
    the baselines are computed on the raw polls. `dispersion` weighs each pollster by its effective sample,
    measured on the same polls (M12); `herding` also reduces the weight of the pollsters less dispersed than
    their samples allow (M13). `composition` sets the joint noise of the national parties
    (M7): `'auto'` estimates the ratio from the elections before `event_date`; `None` or 1 (default) draws
    them independently. `swing` is the rule that projects the national shares to the provinces
    (`Simulator(swing=...)`: `'logistic'`, the default, or `'proportional'`, the rule used up to 2026-11-10);
    `meta` records it. `census` weighs each district by its previous valid votes times the change of its
    resident census (`Simulator(census=...)`, on by default since 2026-11-21); `meta` records whether the scope had the census
    to apply it. `min_events` is the number of featured elections of the scope before the event from
    which its estimators are fitted on the scope itself instead of its parent (M11, `Simulator.estimator_scope`;
    `None`, the default, always takes the parent); `meta` records the scope used (`est_scope`) and the count
    (`n_featured`). `error_model` is the terminal error of the `Simulator` (`'polls'`, the default, a single
    poll; `'average'`, the poll average itself, out of sample: its estimator Computer only holds the elections
    before `event_date`); `meta` records the model actually used (`'average'` falls back to `'polls'` without
    rows). `drift_scale` multiplies the drift variance of the `Simulator` (`'auto'`: fitted on the errors of the
    poll average of the elections before `event_date`, see `DriftEstimator.fit_scale`; a number fixes it; `None`,
    the default, leaves 1); `meta` records the scale used (`drift_scale`) and the rows of its fit
    (`drift_scale_rows`, 0 when not fitted). `tail_dof` fixes the degrees of freedom of the Student t of the draw
    of the `Simulator` for every party (`None`, the default, `nobs - 2` per party, at least 3); `meta` records it
    (`tail_dof`, NaN when unset). `weight_ratings` (see `rating_overrides`) replaces the stored ratings of the
    polls with ratings recomputed in memory (the string `'flat'` weighs every poll with rating 1). `rating_exponent`
    is passed to the `Simulator` (phase C2a): the rating weight of every poll is raised to it (1, the default, is the
    model as it is; 0 weighs every poll with rating 1, as `'flat'`); `meta` records it (`rating_exponent`).

    `drop_ctypes` lists the poll contexts left out (`wban`, published abroad during the electoral ban, and `exit` polls);
    `None`, the default, leaves the default of the `Simulator` (both out), which is how the backtest has always run;
    it is passed to the `Simulator` only when given.

    `config` is a tuned configuration of the average (`tuning.default_config`, the `best.json` of the search,
    validated by the backtest job): its `reg_params`, `he_params` and `disp_params` (with its `herding`) go to the
    `Simulator`, its `house_effects`, `dispersion`, `herding` and `max_fc` replace the loose arguments of the same
    name (the configuration wins), and its `weights` (`wspan`, optionally `ol_max`), when set, recompute the
    `weight_over` and `weight_sample` of the polls of the freeze on those polls alone (`tuning.reweighted_overrides`
    on the polls published at least `horizon` days before the election, without the excluded methodology types, as
    the search does at a cut); `meta` records its `label` (`config`, NaN without one) and the number of polls of the
    average whose weights were recomputed (`n_overrides`, `matched_overrides`: 0 with `weights` unset, NaN without a
    config). `None`, the default, runs the model as it is.

    Returns
    -------
    dict
        `shares` (one row per party: forecast, intervals, baselines and official share), `seats` (one row
        per party: headline, intervals, CRPS and official seats), `blocks` (one row per block of the `vs`
        map: probability of absolute majority and outcome), `provinces` (one row per province and party),
        `series` (the daily series of the average up to the anchor, `case_series`), `calibration` (the PIT of
        every party and province, `_calibration`) and `meta` (one row).
    """
    t0 = time.time()
    tuned = {}
    disp_params = {}
    if config is not None:
        house_effects, dispersion, herding, max_fc = (config[key] for key in CONFIG_SWITCHES)
        tuned = {'reg_params': dict(config['reg_params']), 'he_params': dict(config['he_params']),
                 'weight_overrides': None}
        disp_params = dict(config['disp_params'])
    extra = {} if drop_ctypes is None else {'drop_ctypes': drop_ctypes}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if config is not None and config.get('weights'):
            # Imported here: `tuning` imports this module
            from .tuning import reweighted_overrides
            polls = get_poll_series(
                scope, [event_date], drange=(horizon, None), drop_mtypes=list(DROP_MTYPES),
                drop_contexts=drop_ctypes if drop_ctypes is not None else ['wban', 'exit']
            )
            tuned['weight_overrides'] = reweighted_overrides(polls, config['weights'])
        sim = Simulator(
            scope=scope, event_date=event_date, drange=horizon, seed=seed, verbose=verbose,
            house_effects=house_effects, industry_bias=industry_bias, dispersion=dispersion, composition=composition,
            disp_params=disp_params | {'herding': bool(herding)}, regional_noise=regional_noise, swing=swing,
            census=census, min_events=min_events,
            error_model=error_model, drift_scale=drift_scale, tail_dof=tail_dof, weight_ratings=weight_ratings,
            rating_exponent=rating_exponent, **tuned, **extra
        )
        sim.fit_forecast(names=sim.params['names'], max_fc=max_fc, fillna=True)
        n_overrides = matched_overrides(sim.model, tuned['weight_overrides']) if config is not None else np.nan
        vs = sim.event_params['bmaps']['vs']

        sim.run(split=True, random=True, n_sim=n_sim)
        now = _collect(sim, vs)
        clip_rate = sim.clip_rate()
        provinces_df = _provinces(sim, scope, event_date, horizon, set(sim.event_params['bmaps'].get('main', [])))
        composition_rho = float(sim.composition_rho)  # Of the nowcast draws (the horizon run adds the drift)

        fwd = None
        if not nowcast_only:
            sim.run(split=True, random=True, n_sim=n_sim, horizon='deadline')
            fwd = _collect(sim, vs)

    names = sim.params['names']
    official = official_results(scope, event_date).reindex(names)
    # Baselines are computed on the raw polls: the house effects correction must not leak into them
    raw = sim.model.series_raw if sim.model.series_raw is not None else sim.model.series
    polls = raw.loc[raw['pollster'].notnull()].reset_index(raw.index.names[1:])
    if polls.shape[0] < min_polls:
        raise ValueError('Only {} polls published at least {} days before {} (minimum {})'.format(
            polls.shape[0], horizon, event_date, min_polls
        ))
    main = set(sim.event_params['bmaps'].get('main', []))

    # Baselines: last published poll, simple mean of the polls of the last four weeks, previous election
    last_date = polls.index.max()
    last_poll = polls.loc[[last_date], names].mean()
    mean_4w = polls.loc[polls.index >= last_date - pd.Timedelta(days=28), names].mean()
    prev = sim.prev_results['pct'].loc[sim.default_region].reindex(names)

    summary = now['summary']

    rows = []
    for n in names:
        fc_stat = sim.model.fc_stat[n].loc[sim.as_of]
        fc_stat = fc_stat if isinstance(fc_stat, dict) else {}
        row = {
            'event_date': event_date, 'horizon': horizon, 'party': n, 'main': n in main,
            'official': official.loc[n, 'pct'],
            'model': summary.loc[n, 'pct'],
            'fc_lo': fc_stat.get('cmin', np.nan), 'fc_hi': fc_stat.get('cmax', np.nan),
            'last_poll': last_poll.get(n, np.nan), 'mean_4w': mean_4w.get(n, np.nan), 'prev_result': prev.get(n, np.nan)
        }
        row.update(_quantile_cols(now['shares'][n].to_numpy(dtype=float)))
        if fwd is not None:
            row.update(_quantile_cols(fwd['shares'][n].to_numpy(dtype=float), suffix='_h'))
        rows.append(row)
    shares_df = pd.DataFrame(rows)

    # Seats: parties whose vote has nowhere to go (no previous result nor smap rule) make the seat forecast
    # of the event meaningless; flag them
    orphans = [
        n for n in names
        if summary.loc[n, 'pct'] >= 1 and np.isnan(prev.get(n, np.nan)) and len(sim.smap.get(n, [])) == 0
    ]
    rows = []
    for n in names:
        x = now['dist'][n].to_numpy(dtype=float)
        y = official.loc[n, 'seats']
        row = {
            'event_date': event_date, 'horizon': horizon, 'party': n, 'main': n in main,
            'official': y, 'model': summary.loc[n, 'seats'], 'mean': summary.loc[n, 'seats_mean'],
            'crps': crps_from_samples(x, y) if np.isfinite(y) else np.nan,
            'seats_valid': len(orphans) == 0
        }
        # the probabilities of the seats table of Promedios (`Simulator.summarize_seats`), shown on the detail of
        # the election: at least one seat, the most seats and an absolute majority
        row.update({col: float(summary.loc[n, col]) for col in SEAT_PROBS})
        row.update(_quantile_cols(x))
        if fwd is not None:
            xh = fwd['dist'][n].to_numpy(dtype=float)
            row['model_h'] = fwd['summary'].loc[n, 'seats']
            row['mean_h'] = fwd['summary'].loc[n, 'seats_mean']
            row.update({col + '_h': float(fwd['summary'].loc[n, col]) for col in SEAT_PROBS})
            row['crps_h'] = crps_from_samples(xh, y) if np.isfinite(y) else np.nan
            row.update(_quantile_cols(xh, suffix='_h'))
        rows.append(row)
    seats_df = pd.DataFrame(rows)

    majority = sim.n_seats // 2 + 1
    rows = []
    for block, parties in vs.items():
        parties = [parties] if isinstance(parties, str) else list(parties)
        y_seats = official.loc[[p for p in parties if p in official.index], 'seats'].sum()
        y = bool(y_seats >= majority)
        p = float(now['probs'].get(block, np.nan))
        row = {
            'event_date': event_date, 'horizon': horizon, 'block': block, 'parties': '+'.join(parties),
            'official_seats': y_seats, 'model_seats': float(summary.loc[[p for p in parties if p in summary.index], 'seats'].sum()),
            'p_majority': p, 'majority': y,
            'brier': brier(p, y) if np.isfinite(p) else np.nan, 'log_score': log_score(p, y) if np.isfinite(p) else np.nan,
            'seats_valid': len(orphans) == 0
        }
        row.update(_block_quantiles(now['dist'], parties))
        if fwd is not None:
            ph = float(fwd['probs'].get(block, np.nan))
            row['model_seats_h'] = float(fwd['summary'].loc[[p for p in parties if p in fwd['summary'].index], 'seats'].sum())
            row['p_majority_h'] = ph
            row['brier_h'] = brier(ph, y) if np.isfinite(ph) else np.nan
            row['log_score_h'] = log_score(ph, y) if np.isfinite(ph) else np.nan
            row.update(_block_quantiles(fwd['dist'], parties, suffix='_h'))
        rows.append(row)
    blocks_df = pd.DataFrame(rows)

    he = sim.model.house_effects
    he_main = he.loc[he.index.get_level_values('name').isin(names)] if he is not None else None
    # Houses informed by the cycle (enough polls: finite deviation error); the others sit at their prior
    he_active = he_main.loc[np.isfinite(he_main['dev_err'].astype(float))] if he_main is not None else None

    meta = pd.DataFrame([{
        'event_date': event_date, 'horizon': horizon, 'limit_date': sim.limit_date, 'prev_date': sim.prev_date,
        'as_of': str(sim.as_of.date()), 'horizon_max': sim.horizon_max,
        'drift_k': sim.v2drift.k if sim.v2drift is not None else np.nan,
        'drift_multiplier': sim.v2drift.multiplier if sim.v2drift is not None else np.nan,
        'drift_scale': sim.v2drift.scale if sim.v2drift is not None else np.nan,
        'drift_scale_rows': sim.v2drift.scale_rows if sim.v2drift is not None else np.nan,
        'tail_dof': int(sim.tail_dof) if sim.tail_dof is not None else np.nan,
        'young_parties': '+'.join(sorted(
            n for n in names if sim.v2drift is not None and sim.ages is not None and sim.ages.get(n, np.nan) < sim.v2drift.age_max
        )),
        'house_effects': bool(house_effects), 'industry_bias': bool(industry_bias), 'dispersion': bool(dispersion), 'herding': bool(herding),
        'composition_ratio': float(sim.composition_ratio), 'composition_rho': composition_rho,
        'regional_noise': bool(regional_noise), 'swing': swing, 'census': bool(getattr(sim, 'census_applied', False)),
        'est_scope': sim.est_scope, 'n_featured': int(sim.n_featured), 'error_model': sim.error_model_used,
        'min_events': int(min_events) if min_events is not None else np.nan,
        'swing_ar': sim.v2swing.a_r if sim.v2swing is not None else np.nan, 'swing_br': sim.v2swing.b_r if sim.v2swing is not None else np.nan,
        'clip_rate': float(clip_rate),
        'he_pollsters': int(he_active.index.get_level_values('pollster_id').nunique()) if he_active is not None else 0,
        'he_mean_abs': float(he_active['effect'].abs().mean()) if he_active is not None and len(he_active) else np.nan,
        'he_max_abs': float(he_active['effect'].abs().max()) if he_active is not None and len(he_active) else np.nan,
        'n_polls': int(polls.shape[0]), 'last_poll': str(last_date.date()), 'n_parties': len(names),
        'orphans': '+'.join(orphans), 'n_sim': n_sim, 'seed': seed, 'seconds': round(time.time() - t0, 1),
        'config': config['label'] if config is not None else np.nan, 'n_overrides': n_overrides,
        'flat_ratings': isinstance(weight_ratings, str), 'rating_exponent': float(rating_exponent)
    }])

    calibration = _calibration(scope, event_date, horizon, names, main, official, now, fwd, provinces_df,
                               len(orphans) == 0)

    return {'shares': shares_df, 'seats': seats_df, 'blocks': blocks_df, 'provinces': provinces_df,
            'series': case_series(sim, event_date, horizon), 'calibration': calibration, 'meta': meta}


# --- Aggregation ------------------------------------------------------------------------------------

def _mae(df: pd.DataFrame, col: str) -> float:
    d = (df[col] - df['official']).abs()

    return float(d.mean()) if d.notnull().any() else np.nan


def summarize_case(
    shares: pd.DataFrame,
    seats: pd.DataFrame,
    blocks: pd.DataFrame,
    provinces: Optional[pd.DataFrame] = None
) -> dict[str, Any]:
    """
    Metrics of one (event, horizon) case, over the main parties for the shares and the seats, plus the
    provincial metrics (shares and seats per province and party, all parties) when `provinces` is given.
    """
    s = shares.loc[shares['main']] if shares['main'].any() else shares
    t = seats.loc[seats['main']] if seats['main'].any() else seats
    valid = bool(seats['seats_valid'].all()) if len(seats) else False
    # Horizon run (columns with the suffix `_h`): optional, see `run_case`
    has_h = 'lo95_h' in shares.columns and 'lo95_h' in seats.columns
    has_h_blocks = 'brier_h' in blocks.columns

    out = {
        'mae_shares': _mae(s, 'model'),
        'mae_last_poll': _mae(s, 'last_poll'),
        'mae_mean_4w': _mae(s, 'mean_4w'),
        'mae_prev_result': _mae(s, 'prev_result'),
        'rmse_shares': float(np.sqrt(((s['model'] - s['official']) ** 2).mean())),
        'bias_sum': float((s['model'] - s['official']).sum()),  # signed error of the sum of the main parties
        'cov_fc95': float(np.mean([covered(a, b, y) for a, b, y in zip(s['fc_lo'], s['fc_hi'], s['official'])])),
    }
    for level in LEVELS:
        lo, hi = 'lo{}'.format(int(level * 100)), 'hi{}'.format(int(level * 100))
        out['cov_shares{}'.format(int(level * 100))] = float(np.mean([covered(a, b, y) for a, b, y in zip(s[lo], s[hi], s['official'])]))
        out['cov_seats{}'.format(int(level * 100))] = float(np.mean([covered(a, b, y) for a, b, y in zip(t[lo], t[hi], t['official'])])) if valid else np.nan

    out['mae_seats'] = _mae(t, 'model') if valid else np.nan
    out['mae_seats_all'] = _mae(seats, 'model') if valid else np.nan
    out['crps_seats'] = float(t['crps'].mean()) if valid else np.nan
    out['brier_vs'] = float(blocks['brier'].mean()) if valid and len(blocks) else np.nan
    out['log_score_vs'] = float(blocks['log_score'].mean()) if valid and len(blocks) else np.nan

    for level in LEVELS:
        lo, hi = 'lo{}_h'.format(int(level * 100)), 'hi{}_h'.format(int(level * 100))
        out['cov_shares{}_h'.format(int(level * 100))] = float(np.mean([covered(a, b, y) for a, b, y in zip(s[lo], s[hi], s['official'])])) if has_h else np.nan
        out['cov_seats{}_h'.format(int(level * 100))] = float(np.mean([covered(a, b, y) for a, b, y in zip(t[lo], t[hi], t['official'])])) if valid and has_h else np.nan
    out['mae_seats_h'] = _mae(t, 'model_h') if valid and has_h else np.nan
    out['crps_seats_h'] = float(t['crps_h'].mean()) if valid and has_h else np.nan
    out['brier_vs_h'] = float(blocks['brier_h'].mean()) if valid and has_h_blocks and len(blocks) else np.nan
    out['log_score_vs_h'] = float(blocks['log_score_h'].mean()) if valid and has_h_blocks and len(blocks) else np.nan

    # Provincial metrics (M9): shares and seats per province and party. Only the cases with valid seats (an
    # orphan party without previous geography leaves the whole provincial projection meaningless); the share
    # metrics over the cells the model projects (finite median), so coverage and error share the denominator,
    # and the unprojected cells (official share above 1 % with no projection) are counted apart. The seat
    # metrics keep every cell: an unprojected party is a prediction of zero seats.
    has_p = provinces is not None and len(provinces) > 0 and valid
    p = provinces.loc[np.isfinite(provinces['model_pct'].astype(float))] if has_p else None
    out['n_prov_cells'] = float(p.shape[0]) if has_p else np.nan
    out['n_prov_missing'] = float(provinces.shape[0] - p.shape[0]) if has_p else np.nan
    for level in LEVELS:
        lo, hi = 'lo{}_pct'.format(int(level * 100)), 'hi{}_pct'.format(int(level * 100))
        out['cov_prov_shares{}'.format(int(level * 100))] = float(np.mean([covered(a, b, y) for a, b, y in zip(p[lo], p[hi], p['official_pct'])])) if has_p else np.nan
    out['mae_prov_shares'] = float((p['model_pct'] - p['official_pct']).abs().mean()) if has_p else np.nan
    out['rmse_prov_shares'] = float(np.sqrt(((p['model_pct'] - p['official_pct']) ** 2).mean())) if has_p else np.nan
    out['cov_prov_seats95'] = float(np.mean([covered(a, b, y) for a, b, y in zip(provinces['lo95_seats'], provinces['hi95_seats'], provinces['official_seats'])])) if has_p else np.nan
    out['crps_prov_seats'] = float(provinces['crps_seats'].mean()) if has_p else np.nan
    out['mae_prov_seats'] = float((provinces['model_seats'] - provinces['official_seats']).abs().mean()) if has_p else np.nan
    out['seats_valid'] = valid

    return out


def summarize_calibration(
    calibration: pd.DataFrame,
    bins: int = 10,
    groups: dict[str, tuple[int, int]] = HORIZON_GROUPS,
    main_only: bool = True
) -> pd.DataFrame:
    """
    Histogram of the PIT of the cells of the backtest, per population, kind, mode and group of horizons.

    Every election (its `scope`, when the frame has it, and its `event_date`) weighs the same inside its
    population: each cell weighs `1 / n` with `n` its cells of the same election, population, kind, mode and
    group, so that an election with many parties does not dominate. The cells without a finite PIT (no official
    result) are left out, and so are the horizons outside every group.

    Parameters
    ----------
    calibration : pandas.DataFrame
        Rows of `calibration.csv` (`_calibration`) with a `population` column set by the caller (`'generales'`,
        `'autonomicas'`); the rows whose `kind` starts with `prov_` always go to the `'provincias'` population.
    bins : int, default 10
        Number of equal bins of [0, 1]; a PIT goes to `min(int(pit * bins), bins - 1)`.
    groups : dict of str to (int, int), default HORIZON_GROUPS
        Groups of horizons: name -> (first, last) horizon, both included.
    main_only : bool, default True
        Keep only the cells of the main parties (column `main`) of the national kinds `shares` and `seats`: the
        populations of the generales and autonómicas are their main parties (spec 11); the provincial kinds keep
        every cell. A frame without the `main` column counts every cell as main.

    Returns
    -------
    pandas.DataFrame
        One row per population, kind, mode, group and bin (every bin, empty ones at 0): `expected` (`1 / bins`),
        `observed` (weighted fraction of the elections in the bin; the bins of a group sum to 1), `n_cells`
        (cells of the group) and `n_events` (elections of the group).
    """
    keys = ['population', 'kind', 'mode', 'group']
    columns = keys + ['bin', 'expected', 'observed', 'n_cells', 'n_events']
    df = calibration.loc[np.isfinite(calibration['pit'].astype(float))].copy()
    if main_only and 'main' in df.columns:
        df = df.loc[df['main'].eq(True) | ~df['kind'].isin(['shares', 'seats'])]
    if 'population' not in df.columns:
        df['population'] = None
    df.loc[df['kind'].astype(str).str.startswith('prov_'), 'population'] = 'provincias'

    parts = [df.loc[df['horizon'].between(first, last)].assign(group=name) for name, (first, last) in groups.items()]
    df = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0].assign(group=None)
    df = df.loc[df['population'].notnull()]
    if df.empty:
        return pd.DataFrame(columns=columns)

    df['bin'] = np.minimum((df['pit'].astype(float) * bins).astype(int), bins - 1)
    # An election is its scope and date (several scopes vote on the same day); a frame without `scope`, its date
    election = [c for c in ('scope', 'event_date') if c in df.columns]
    df['weight'] = 1. / df.groupby(keys + election)['pit'].transform('size')
    counts = pd.concat({'n_cells': df.groupby(keys).size(),
                        'n_events': df.drop_duplicates(keys + election).groupby(keys).size()}, axis=1)
    mass = df.groupby(keys + ['bin'])['weight'].sum()

    grid = pd.MultiIndex.from_tuples(
        [key + (b,) for key in counts.index for b in range(bins)], names=keys + ['bin']
    )
    out = mass.reindex(grid, fill_value=0.).rename('observed').reset_index()
    out = out.join(counts, on=keys)
    out['observed'] = out['observed'] / out['n_events']
    out['expected'] = 1. / bins
    # Groups in the order given (not alphabetical)
    out['group'] = pd.Categorical(out['group'], categories=list(groups), ordered=True)
    out = out.sort_values(keys + ['bin']).reset_index(drop=True)
    out['group'] = out['group'].astype(str)

    return out[columns]


COMPARE_METRICS = ('mae_shares', 'crps_seats', 'brier_vs', 'cov_shares95')
HIGHER_IS_BETTER = ('cov_shares95',)
COMPARE_KEYS = ('scope', 'event_date', 'horizon')
COMPARE_POPULATIONS = ('generales', 'autonomicas', 'all')
COMPARE_LABELS = {
    'mae_shares': 'MAE de voto (puntos)', 'crps_seats': 'CRPS de escaños', 'brier_vs': 'Brier de mayorías',
    'cov_shares95': 'Cobertura del 95 %', 'generales': 'Generales', 'autonomicas': 'Autonómicas', 'all': 'Todas'}


def load_results(folder: str, scopes: Sequence[str]) -> pd.DataFrame:
    """
    Concatenate the `metrics.csv` of several scopes of a results folder.

    Parameters
    ----------
    folder : str
        Results folder: the national scope `es` writes at its root, every other scope in `folder/{scope}`.
    scopes : sequence of str
        Scopes to read; one without `metrics.csv` is skipped with a warning.

    Returns
    -------
    pandas.DataFrame
        The rows of every `metrics.csv` found with a `scope` column first (empty when none was found).
    """
    frames = []
    for scope in scopes:
        path = os.path.join(folder, 'metrics.csv' if scope == 'es' else os.path.join(scope, 'metrics.csv'))
        if not os.path.isfile(path):
            warnings.warn('no metrics.csv for scope {} in {}'.format(scope, folder))
            continue
        frames.append(pd.read_csv(path).assign(scope=scope))
    if not frames:
        return pd.DataFrame(columns=['scope'])
    df = pd.concat(frames, ignore_index=True)
    return df[['scope'] + [c for c in df.columns if c != 'scope']]


def pair_results(
    a: pd.DataFrame,
    b: pd.DataFrame,
    metrics: Sequence[str] = COMPARE_METRICS,
    keys: Sequence[str] = COMPARE_KEYS
) -> pd.DataFrame:
    """
    Pair the cases of two backtest results (inner join on the case keys).

    Parameters
    ----------
    a, b : pandas.DataFrame
        Rows of the `metrics.csv` of two runs (see `load_results`), with the `keys` and `metrics` columns.
    metrics : sequence of str, default COMPARE_METRICS
        Metrics to keep.
    keys : sequence of str, default COMPARE_KEYS
        Columns that identify a case; the cases that are only in one of the two frames are left out.

    Returns
    -------
    pandas.DataFrame
        One row per case: the `keys`, then `{metric}_a` and `{metric}_b` for every metric.
    """
    keys, metrics = list(keys), list(metrics)
    return a[keys + metrics].merge(b[keys + metrics], on=keys, how='inner', suffixes=('_a', '_b'))


def compare_paired(paired: pd.DataFrame, metrics: Sequence[str] = COMPARE_METRICS) -> pd.DataFrame:
    """
    Summarise paired cases per population and metric, from the point of view of the candidate `b`.

    Parameters
    ----------
    paired : pandas.DataFrame
        Output of `pair_results`.
    metrics : sequence of str, default COMPARE_METRICS
        Metrics to summarise; those in `HIGHER_IS_BETTER` win with the larger value, the rest with the smaller.

    Returns
    -------
    pandas.DataFrame
        One row per population (`generales` is `scope == 'es'`, `autonomicas` the rest, `all`) and metric:
        `n` (cases where both values are finite), `mean_a`, `mean_b`, `diff` (`mean_b - mean_a`), `pct`
        (`100 * diff / mean_a`, NaN when `mean_a` is 0) and `better`, `worse`, `ties` (cases of `b` against `a`).
        A population without cases has `n = 0` and NaN in the rest.
    """
    is_national = paired['scope'].eq('es')
    masks = {'generales': is_national, 'autonomicas': ~is_national, 'all': pd.Series(True, index=paired.index)}
    rows = []
    for population in COMPARE_POPULATIONS:
        for metric in metrics:
            va = paired.loc[masks[population], metric + '_a'].astype(float)
            vb = paired.loc[masks[population], metric + '_b'].astype(float)
            ok = np.isfinite(va) & np.isfinite(vb)
            va, vb = va[ok], vb[ok]
            n = int(ok.sum())
            row = {'population': population, 'metric': metric, 'n': n, 'mean_a': np.nan, 'mean_b': np.nan,
                   'diff': np.nan, 'pct': np.nan, 'better': np.nan, 'worse': np.nan, 'ties': np.nan}
            if n:
                mean_a, mean_b = float(va.mean()), float(vb.mean())
                gain = (vb - va) if metric in HIGHER_IS_BETTER else (va - vb)
                row.update(mean_a=mean_a, mean_b=mean_b, diff=mean_b - mean_a,
                           pct=100 * (mean_b - mean_a) / mean_a if mean_a != 0 else np.nan,
                           better=int((gain > 0).sum()), worse=int((gain < 0).sum()), ties=int((gain == 0).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def compare_markdown(table: pd.DataFrame, label_a: str, label_b: str) -> str:
    """
    Render the output of `compare_paired` as a markdown table.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of `compare_paired`.
    label_a, label_b : str
        Names of the two runs for the headers of their means.

    Returns
    -------
    str
        Markdown table, one row per population and metric: cases, mean of each run, difference with its
        percentage and cases where `b` is better / worse (ties); 4 decimals in the means, 1 in the percentage.
    """
    def num(x, fmt):
        return fmt.format(x) if np.isfinite(x) else '–'

    lines = ['| Población | Métrica | Casos | {} | {} | Diferencia (%) | Mejor / peor (empates) |'.format(label_a, label_b),
             '|---|---|---:|---:|---:|---:|---:|']
    for r in table.itertuples():
        counts = '{} / {} ({})'.format(int(r.better), int(r.worse), int(r.ties)) if r.n else '–'
        diff = '{} ({}%)'.format(num(r.diff, '{:+.4f}'), num(r.pct, '{:+.1f}')) if r.n else '–'
        lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
            COMPARE_LABELS[r.population], COMPARE_LABELS.get(r.metric, r.metric), r.n,
            num(r.mean_a, '{:.4f}'), num(r.mean_b, '{:.4f}'), diff, counts))
    return '\n'.join(lines)


def majority_reliability(blocks: pd.DataFrame, bins: tuple = (0, .1, .3, .5, .7, .9, 1.)) -> pd.DataFrame:
    """
    Reliability of the probabilities of absolute majority of the blocks: how often the outcome happened among
    the cases given each range of probability.

    Parameters
    ----------
    blocks : pandas.DataFrame
        Rows of `blocks.csv`: `p_majority`, `majority` and, with the horizon run, `p_majority_h`; the rows with
        `seats_valid` false (orphan parties) are left out.
    bins : tuple of float, default (0, .1, .3, .5, .7, .9, 1.)
        Edges of the bins of probability: `[lo, hi)`, the last one closed.

    Returns
    -------
    pandas.DataFrame
        One row per mode (`now`, and `h` when `p_majority_h` exists) and bin (every bin): `bin` (its position),
        `lo`, `hi`, `p_mean` (mean probability), `observed` (fraction of `majority`; NaN in an empty bin) and `n`.
    """
    edges = np.asarray(bins, dtype=float)
    if 'seats_valid' in blocks.columns:
        # A missing flag (NaN read from the CSV) is not valid: `astype(bool)` alone would read it as true
        valid = blocks['seats_valid'].astype('boolean').fillna(False).astype(bool)
    else:
        valid = pd.Series(True, index=blocks.index)
    rows = []
    for mode, col in (('now', 'p_majority'), ('h', 'p_majority_h')):
        if col not in blocks.columns:
            continue
        p = blocks.loc[valid, col].astype(float)
        y = blocks.loc[valid, 'majority'].astype(float)
        finite = np.isfinite(p)
        p, y = p.loc[finite], y.loc[finite]
        position = np.clip(np.searchsorted(edges, p.to_numpy(), side='right') - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            inside = position == b
            n = int(inside.sum())
            rows.append({'mode': mode, 'bin': b, 'lo': edges[b], 'hi': edges[b + 1],
                         'p_mean': float(p.loc[inside].mean()) if n else np.nan,
                         'observed': float(y.loc[inside].mean()) if n else np.nan, 'n': n})

    return pd.DataFrame(rows, columns=['mode', 'bin', 'lo', 'hi', 'p_mean', 'observed', 'n'])


def shortest_horizon(series: pd.DataFrame) -> pd.DataFrame:
    """
    Rows of the shortest horizon of each election of a `series` table.

    Parameters
    ----------
    series : pandas.DataFrame
        Series rows of several cases, with `event_date` and `horizon` (`case_series`).

    Returns
    -------
    pandas.DataFrame
        The rows whose `horizon` is the minimum of their `event_date`; an empty table keeps its columns.
    """
    if series.empty:
        return series

    shortest = series.groupby('event_date')['horizon'].transform('min')

    return series.loc[series['horizon'] == shortest].reset_index(drop=True)


def run_backtest(
    scope: str = 'es',
    events: Optional[list[str]] = None,
    horizons: Optional[list[int]] = None,
    n_sim: int = 1000,
    seed: int = 42,
    max_fc: int = 10,
    min_polls: int = 5,
    nowcast_only: bool = False,
    house_effects: bool = True,
    industry_bias: bool = False,
    dispersion: bool = True,
    herding: bool = True,
    composition: Optional[float | str] = None,
    regional_noise: bool = True,
    swing: str = 'logistic',
    census: bool = True,
    min_events: Optional[int] = None,
    error_model: str = 'polls',
    drift_scale: Optional[str | float] = None,
    tail_dof: Optional[int] = None,
    weight_ratings: Optional[pd.Series | str] = None,
    config: Optional[dict[str, Any]] = None,
    rating_exponent: float = 1.0,
    drop_ctypes: Optional[list[str]] = None,
    ban: bool = False,
    verbose: int = 0
) -> dict[str, pd.DataFrame]:
    """
    Run every (event, horizon) case and aggregate the metrics (see `run_case` for the two runs per case).
    `error_model`, `drift_scale`, `tail_dof`, `weight_ratings`, `config` and `rating_exponent` are passed to every
    case (`weight_ratings` may be the string `'flat'`: every poll weighs with rating 1; `rating_exponent` raises the
    rating weight of every poll to that power, phase C2a). `drop_ctypes` (poll contexts left out, see `run_case`)
    is passed to every case when given. With `ban`, each election that has polls published during the ban
    (`has_ban_polls`) gets one extra nowcast case at horizon 0 with them inside (only the `exit` polls left out);
    its `shares` rows go to `ban` and nowhere else.

    Returns
    -------
    dict
        `shares`, `seats`, `blocks`, `provinces`, `calibration`, `meta` (concatenated per case), `series` (the
        daily series of the average of the shortest horizon that ran of each election, `shortest_horizon`),
        `metrics` (one row per case) and `by_horizon` (means over the events, per horizon); with `ban`, also `ban`
        (the `shares` rows of the ban cases, empty with the `shares` columns when none ran).
    """
    events = events or default_events(scope)
    horizons = horizons or DEFAULT_HORIZONS

    parts = {'shares': [], 'seats': [], 'blocks': [], 'provinces': [], 'calibration': [], 'series': [], 'meta': []}
    parts_ban = []
    metrics = []
    for event_date in events:
        for horizon in horizons:
            if verbose > 0:
                print('Backtest {} at {} days...'.format(event_date, horizon))

            try:
                case = run_case(
                    scope, event_date, horizon, n_sim=n_sim, seed=seed, max_fc=max_fc, min_polls=min_polls,
                    nowcast_only=nowcast_only, house_effects=house_effects, industry_bias=industry_bias, dispersion=dispersion,
                    herding=herding, composition=composition, regional_noise=regional_noise, swing=swing,
                    census=census, min_events=min_events, error_model=error_model, drift_scale=drift_scale, tail_dof=tail_dof,
                    weight_ratings=weight_ratings, config=config, rating_exponent=rating_exponent,
                    drop_ctypes=drop_ctypes
                )
            except Exception as e:
                # A case without usable polls (e.g. a 6-month cycle at a 180-day horizon) is recorded, not fatal
                warnings.warn('Backtest {} at {} days skipped: {}'.format(event_date, horizon, e))
                parts['meta'].append(pd.DataFrame([{'event_date': event_date, 'horizon': horizon, 'error': str(e)}]))
                continue

            for key in parts:
                parts[key].append(case[key])
            metrics.append({'event_date': event_date, 'horizon': horizon} | summarize_case(case['shares'], case['seats'], case['blocks'], case['provinces']))

        if ban:
            # The lookup goes inside the `try` too: a failed query skips the ban case of this election, not the scope
            try:
                case = None
                if has_ban_polls(scope, event_date):
                    if verbose > 0:
                        print('Backtest {} with the ban polls...'.format(event_date))
                    case = run_case(
                        scope, event_date, 0, n_sim=n_sim, seed=seed, max_fc=max_fc, min_polls=min_polls,
                        nowcast_only=True, house_effects=house_effects, industry_bias=industry_bias,
                        dispersion=dispersion, herding=herding, composition=composition,
                        regional_noise=regional_noise, swing=swing, census=census, min_events=min_events,
                        error_model=error_model, drift_scale=drift_scale, tail_dof=tail_dof, weight_ratings=weight_ratings, config=config,
                        rating_exponent=rating_exponent, drop_ctypes=['exit']
                    )
            except Exception as e:
                warnings.warn('Backtest {} with the ban polls skipped: {}'.format(event_date, e))
                parts['meta'].append(pd.DataFrame([{'event_date': event_date, 'horizon': 0, 'error': str(e)}]))
            else:
                if case is not None:
                    parts_ban.append(case['shares'])

    out = {key: pd.concat(frames, ignore_index=True) if len(frames) > 0 else pd.DataFrame() for key, frames in parts.items()}
    if ban:
        out['ban'] = pd.concat(parts_ban, ignore_index=True) if len(parts_ban) > 0 else pd.DataFrame(columns=BAN_SHARES_COLUMNS)
    out['series'] = shortest_horizon(out['series'])
    out['metrics'] = pd.DataFrame(metrics)
    if len(metrics) == 0:
        # Every case was skipped (recorded in `meta`): nothing to aggregate
        out['by_horizon'] = pd.DataFrame()
        return out

    numeric = [c for c in out['metrics'].columns if c not in ('event_date', 'horizon', 'seats_valid')]
    by_horizon = out['metrics'].groupby('horizon')[numeric].mean()
    by_horizon.insert(0, 'n_cases', out['metrics'].groupby('horizon')['mae_shares'].count())
    by_horizon.insert(1, 'n_seats_cases', out['metrics'].groupby('horizon')['mae_seats'].count())
    out['by_horizon'] = by_horizon.reset_index()

    return out


class NothingToEvaluate(Exception):
    """A scope with no election to evaluate, or none of whose cases could be evaluated: nothing is written."""


def rating_overrides(scope: str) -> pd.Series:
    """
    Recompute the pollster ratings of a scope in memory with the current code, without saving anything.

    Parameters
    ----------
    scope : str
        Scope code.

    Returns
    -------
    pd.Series
        `weight_rating` of every pollster in every election of the scope, indexed by (`event_date`,
        `pollster_id`); the input `weight_ratings` of `run_backtest`.
    """
    from .computer import Computer

    comp = Computer(scope=scope, verbose=0).build_series()
    comp.compute_ratings(save=False, scopes='all')

    return comp.ratings['weight_rating']


def results_dir(root: Optional[str], scope: str) -> str:
    """
    Output directory of the backtest of a scope.

    Parameters
    ----------
    root : str or None
        Results folder; `RESULTS_ROOT` (`backtest/results` of the repository) when `None`.
    scope : str
        Scope code.

    Returns
    -------
    str
        `root` for the national scope (`es`), a subdirectory named after the scope for the others.
    """
    root = root or RESULTS_ROOT

    return root if scope == 'es' else os.path.join(root, scope)


def results_fs(root: Optional[str], scope: str) -> tuple:
    """
    File system and folder where the tables of the backtest of a scope live.

    Parameters
    ----------
    root : str or None
        Local results folder. Without it the file system of the app (`App.get_().fs`: local or S3) and the
        `RESULTS_PREFIX` folder are used.
    scope : str
        Scope code.

    Returns
    -------
    tuple of (FileSystem, str)
        The file system and the folder in it: `''` (the root of the file system) for `es` with `root`, the
        scope code for the others; `RESULTS_PREFIX` (plus `/{scope}` for the regional scopes) without `root`.

    Raises
    ------
    RuntimeError
        There is no `root` and the app has no file system.
    """
    from ..core.io import FileSystem

    if root:
        return FileSystem(os.path.abspath(root)), '' if scope == 'es' else scope
    from ..core.app import App

    fs = App.get_().fs
    if fs is None:
        raise RuntimeError('backtest: no file system configured (set S3_BUCKET or run with a local files/ root)')

    return fs, RESULTS_PREFIX if scope == 'es' else RESULTS_PREFIX + '/' + scope


def results_path(folder: str, name: str) -> str:
    """
    Path of a file of the results inside the file system.

    Parameters
    ----------
    folder : str
        Folder in the file system (`''` for its root).
    name : str
        File name.

    Returns
    -------
    str
        `name` when `folder` is empty, `folder/name` otherwise.
    """
    return name if folder == '' else folder + '/' + name


def describe_source(fs, folder: str) -> str:
    """
    Human-readable location of a results folder.

    Parameters
    ----------
    fs : FileSystem
        File system of the results (`S3` or local).
    folder : str
        Folder in the file system (`''` for its root).

    Returns
    -------
    str
        `s3://{bucket}/{folder}` for S3; the absolute path otherwise, relative to the repository when inside it.
    """
    from ..core.services.s3 import S3  # lazy: it pulls s3fs

    if isinstance(fs, S3):
        return 's3://{}/{}'.format(fs.bucket, folder)
    path = os.path.abspath(fs.path if folder == '' else fs.get_path(folder))
    if path == REPO_ROOT or path.startswith(REPO_ROOT + os.sep):
        path = os.path.relpath(path, REPO_ROOT)

    return path


def public_source(fs, folder: str) -> str:
    """
    Location of a results folder fit for a public document (no bucket name).

    Parameters
    ----------
    fs : FileSystem
        File system of the results (`S3` or local).
    folder : str
        Folder in the file system (`''` for its root).

    Returns
    -------
    str
        `folder` alone for S3 (the prefix in the file system of the app, e.g. `backtest/results/es-md`);
        `describe_source` otherwise (relative to the repository when inside it).
    """
    from ..core.services.s3 import S3  # lazy: it pulls s3fs

    if isinstance(fs, S3):
        return folder

    return describe_source(fs, folder)


def copy_results(scope: str, src: tuple, dst: tuple) -> dict:
    """
    Copy the backtest tables of a scope from one results folder to another, mirroring the source.

    Parameters
    ----------
    scope : str
        Scope code (only for messages).
    src, dst : tuple[FileSystem, str]
        File system and folder of the source and the destination, as `results_fs` returns them.

    Returns
    -------
    dict
        `copied`: names of `RESULT_FILES` written to the destination; `removed`: names the source does not
        have that were deleted from the destination.

    Raises
    ------
    NothingToEvaluate
        If the source has no `metrics.csv` (nothing is touched).
    """
    src_fs, src_folder = src
    dst_fs, dst_folder = dst
    if not src_fs.exists(results_path(src_folder, 'metrics.csv')):
        raise NothingToEvaluate('no backtest results for {} in {}'.format(scope, describe_source(src_fs, src_folder)))
    copied, removed = [], []
    for name in RESULT_FILES:
        src_path = results_path(src_folder, name)
        dst_path = results_path(dst_folder, name)
        if src_fs.exists(src_path):
            dst_fs.write_bytes(src_fs.read_bytes(src_path), dst_path)
            copied.append(name)
        elif dst_fs.exists(dst_path):
            dst_fs.remove(dst_path)
            removed.append(name)

    return {'copied': copied, 'removed': removed}


def poll_stats(scope: str) -> dict:
    """
    State of the polls of a scope in the database, recorded in `run.json`.

    Parameters
    ----------
    scope : str
        Scope code.

    Returns
    -------
    dict
        `db_polls` (number of polls of the scope) and `db_last_poll` (`YYYY-MM-DD` of the latest one, `None`
        without polls).
    """
    from ..models import elections as models

    polls = models.Polls().get_results(query=dict(filters=["event_scope = '{}'".format(scope)]), formatted=True)
    last = None if polls.shape[0] == 0 else str(polls['date'].max().date())

    return {'db_polls': int(polls.shape[0]), 'db_last_poll': last}


def backtest_scope(
    scope: str,
    out: Optional[str] = None,
    events: Optional[list[str]] = None,
    horizons: Optional[list[int]] = None,
    n_sim: int = 1000,
    seed: int = 42,
    max_fc: int = 10,
    nowcast_only: bool = False,
    house_effects: bool = True,
    industry_bias: bool = False,
    dispersion: bool = True,
    herding: bool = True,
    composition: Optional[float | str] = None,
    regional_noise: bool = True,
    swing: str = 'logistic',
    census: bool = True,
    min_events: Optional[int] = None,
    error_model: str = 'polls',
    drift_scale: Optional[str | float] = None,
    tail_dof: Optional[int] = None,
    config: Optional[dict[str, Any]] = None,
    recompute_ratings: bool = False,
    flat_ratings: bool = False,
    rating_exponent: float = 1.0,
    ban: bool = False,
    verbose: int = 0,
    runner=None,
    stats=None,
    prov=None
) -> dict:
    """
    Run the backtest of one scope and write its tables and `run.json` to `results_fs(out, scope)`.

    Parameters
    ----------
    scope : str
        Scope code.
    out : str, optional
        Local results folder: the national scope writes at its root, the others in `out/{scope}`. By default
        the file system of the app (local `files/` or S3) under `RESULTS_PREFIX` (`backtest/results`).
    events : list of str, optional
        Elections to evaluate; by default `default_events(scope)` (`DEFAULT_EVENTS` for `es`, the featured
        elections held since 2019 for a regional scope).
    horizons : list of int, optional
        Horizons in days; `DEFAULT_HORIZONS` by default.
    n_sim, seed, max_fc, nowcast_only, house_effects, industry_bias, dispersion, herding, composition, regional_noise, \
swing, census, min_events, error_model, drift_scale, tail_dof
        Parameters of `run_backtest`, recorded in `run.json` (`error_model` and `drift_scale` as requested;
        `meta.csv` has the ones each case used).
    config : dict, optional
        Tuned configuration of the average passed to every case (see `run_case`), recorded whole in `run.json`
        (its `label` and settings; `meta.csv` carries the label). Its `house_effects`, `dispersion`, `herding` and
        `max_fc` replace the arguments of the same name, here and in `run.json`. `None` runs the model as it is.
    recompute_ratings : bool, default False
        Recompute the ratings of the scope in memory once (`rating_overrides`) and use them in every case
        instead of the stored ones; recorded in `run.json`.
    flat_ratings : bool, default False
        Weigh every poll with rating 1 (`weight_ratings='flat'`, the average without the rating, phase C); recorded
        in `run.json` and in the `meta.csv` of every case. Exclusive with `recompute_ratings`.
    rating_exponent : float, default 1.0
        Power the rating weight of every poll is raised to (phase C2a: 1 is the model as it is, 0 the flat rating);
        passed to every case and recorded in `run.json` and in the `meta.csv` of every case.
    ban : bool, default False
        Add to every election with polls published during the ban a nowcast case at horizon 0 that includes
        them; its `shares` rows go to `ban.csv` only. Recorded in `run.json`; without it a stale `ban.csv` of the
        folder is removed.
    verbose : int, default 0
        Verbosity of `run_backtest` (1 prints one line per case).
    runner : callable, optional
        Replacement of `run_backtest`, with its signature (for tests).
    stats : callable, optional
        Replacement of `poll_stats` (for tests).
    prov : callable, optional
        Replacement of `publish.provenance`, whose `commit` goes to `run.json` (for tests).

    Returns
    -------
    dict
        `n_cases`, `n_events` and `n_horizons` evaluated, `events` and `horizons` (as written in `run.json`),
        `folder` written, `by_horizon` (the table, to print) and `seconds` (`run`, `write` and `total`).

    Raises
    ------
    ValueError
        If `flat_ratings` and `recompute_ratings` are both true (nothing is evaluated).
    NothingToEvaluate
        The scope has no election to evaluate or no case could be evaluated; nothing is written.
    """
    if flat_ratings and recompute_ratings:
        raise ValueError('backtest: flat_ratings and recompute_ratings are exclusive')
    start = time.perf_counter()
    events = events or default_events(scope)
    if len(events) == 0:
        raise NothingToEvaluate('no elections to evaluate')

    params = dict(n_sim=n_sim, seed=seed, max_fc=max_fc, nowcast_only=nowcast_only, house_effects=house_effects,
                  industry_bias=industry_bias, dispersion=dispersion, herding=herding, composition=composition,
                  regional_noise=regional_noise, min_events=min_events, error_model=error_model,
                  drift_scale=drift_scale, tail_dof=tail_dof, config=config, rating_exponent=rating_exponent, ban=ban,
                  swing=swing, census=census)
    if config is not None:
        params.update({key: config[key] for key in CONFIG_SWITCHES})
    weight_ratings = 'flat' if flat_ratings else (rating_overrides(scope) if recompute_ratings else None)
    results = (runner or run_backtest)(scope=scope, events=events, horizons=horizons, verbose=verbose,
                                       weight_ratings=weight_ratings, **params)
    if results['metrics'].shape[0] == 0:
        raise NothingToEvaluate('no case could be evaluated')
    seconds = {'run': time.perf_counter() - start}

    fs, folder = results_fs(out, scope)
    for key, frame in results.items():
        fs.write_csv(frame, results_path(folder, '{}.csv'.format(key)))
    if 'ban' not in results and fs.exists(results_path(folder, 'ban.csv')):
        fs.remove(results_path(folder, 'ban.csv'))
    if prov is None:
        from .publish.common import provenance as prov
    evaluated = results['metrics']['event_date'].unique().tolist()
    spans = sorted(results['metrics']['horizon'].unique().tolist())
    record = {'run_at': datetime.now().isoformat(timespec='seconds'), 'commit': prov()['commit'], 'scope': scope,
              **params, 'recompute_ratings': recompute_ratings, 'flat_ratings': flat_ratings, 'events': evaluated, 'horizons': spans, **(stats or poll_stats)(scope)}
    fs.write_bytes(json.dumps(record, indent=1).encode('utf-8'), results_path(folder, 'run.json'))
    seconds['write'] = time.perf_counter() - start - seconds['run']
    seconds['total'] = time.perf_counter() - start

    return {'n_cases': int(results['metrics'].shape[0]), 'n_events': len(evaluated), 'n_horizons': len(spans),
            'events': evaluated, 'horizons': spans, 'folder': describe_source(fs, folder), 'by_horizon': results['by_horizon'],
            'seconds': seconds}
