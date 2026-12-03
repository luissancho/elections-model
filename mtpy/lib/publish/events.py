"""Exporters and ``publish_event`` for one past election of a scope."""
import os
import time
from datetime import date, datetime
from typing import Callable, Optional, Sequence

import pandas as pd

from .. import bundle
from ..bundle import BundleWriter
from ..computer import Computer
from ...core.io import FileSystem
from ..data import get_district_communities, get_event_data, get_event_results, get_events, get_pollsters
from ..forecaster import published_seats
from .analysis import export_poll_errors
from .backtest import BACKTEST_FILES, backtest_source, export_backtest_table
from .common import NothingToPublish, PCT_DECIMALS, provenance, PublishRefused, REPO_ROOT, round_cols, _iso_dates, _iso_day, _today, _weighted_mean
from .forecast import export_poll_rows, POLL_COLUMNS
from ..utils import first_poll_dates, party_entries, REST_BLOCK, web_blocks


# ---------------------------------------------------------------------------------------------------------------
# Events: one past election of a scope (poll errors by house, official results and the model backtest of the event)
# ---------------------------------------------------------------------------------------------------------------

EVENT_POLLSTER_COLUMNS = ['pollster_id', 'pollster', 'n_polls', 'sample_size', 'error_avg', 'error_blocks',
                          'bias_blocks', 'last_days', 'last_error_avg', 'last_error_blocks', 'last_bias_blocks']


EVENT_MODEL_PARTS = ('shares', 'seats', 'blocks')
EVENT_BAN_FILE = 'ban.csv'
# The provincial evaluation of the backtest (``backtest._provinces``): one row per case, province and party
EVENT_PROVINCES_FILE = 'provinces.csv'
# Columns of that table the ``model-districts`` part keeps: the official and the simulated share (median and 95%
# interval) and seats (central allocation and 95% interval) of each party in each district
MODEL_DISTRICT_COLUMNS = ['horizon', 'region', 'region_name', 'party', 'official_pct', 'model_pct', 'lo95_pct',
                          'hi95_pct', 'official_seats', 'model_seats', 'lo95_seats', 'hi95_seats']
MODEL_DISTRICT_SEATS = ('official_seats', 'model_seats', 'lo95_seats', 'hi95_seats')
# Counts of the scrutiny of an election (``events_data``) the ``participation`` of a territory publishes, by the
# column they come from: the census, the voters (``counted``), the valid votes (``votes``: the candidacies plus
# the blank ones), the blank and the invalid votes and the abstention
TURNOUT_COUNTS = {'registered': 'registered', 'voters': 'counted', 'valid': 'votes', 'blank': 'blank',
                  'invalid': 'invalid', 'abstentions': 'abstentions'}
# A national column of the territory table: a party with a seat or with at least this share of the vote
DISTRICT_MIN_PCT = 1.0


def _records(table: pd.DataFrame) -> list:
    """Rows of a table as dicts, with ``None`` for missing values."""
    return [{key: None if value is pd.NA else value for key, value in row.items()}
            for row in table.to_dict(orient='records')]


def _present_blocks(frame: pd.DataFrame, blocks: Sequence[str]) -> list:
    """The blocks that are columns of a table of poll errors, in the order of ``blocks``."""
    return [b for b in blocks if b in frame.columns]


def export_event_polls(frame: pd.DataFrame, blocks: Sequence[str], ids: dict) -> tuple:
    """Export the polls of a past election with their errors, the most recent first.

    Parameters
    ----------
    frame : pandas.DataFrame
        Result of ``Computer.get_polls_metric('error', bmap='vs')`` (see ``export_poll_errors``).
    blocks : sequence of str
        Names of the blocks.
    ids : dict
        Pollster id by pollster name.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Data for the ``event-polls`` schema and its CSV twin: the rows of ``export_poll_errors`` plus
        ``pollster_id`` (integer, or null for a pollster missing from ``ids``), ascending by ``days``.
    """
    data, table = export_poll_errors(frame, blocks)
    table = table.copy()
    table['pollster'] = table['pollster'].astype(str)
    table.insert(table.columns.get_loc('pollster') + 1, 'pollster_id', table['pollster'].map(ids).astype('Int64'))
    table = table.sort_values('days', kind='stable', ignore_index=True)

    return {'blocks': data['blocks'], 'rows': _records(table)}, table


def export_event_cycle(frame: pd.DataFrame, names: Sequence[str], seats: Optional[dict] = None,
                       order: Sequence[str] = ('date', 'pollster_id')) -> tuple:
    """Export the polls of the cycle of a past election as they were published, the oldest first.

    Parameters
    ----------
    frame : pandas.DataFrame
        Polls of the election, as ``Computer.filter_polls('results')`` gives them (indexed by
        ``event_date``, ``date``, ``pollster_id`` and ``sponsor_id``, with ``pollster``, ``sponsor``,
        ``start_date``, ``end_date``, ``sample_size``, ``mtype``, ``rating``, ``weight_sample``,
        ``weight_over`` and one share per party).
    names : sequence of str
        Party names to export, in column order; one missing from the frame is skipped.
    seats : dict, optional
        Seat projections by ``(date, pollster_id, sponsor_id)`` (``published_seats``); none by default.
    order : sequence of str, optional
        Columns to sort by; ascending by date and pollster by default.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Data for the ``event-cycle`` schema (``parties``, ``columns`` and ``polls``, the same shape as the
        ``polls`` part of a run so the pages draw both alike) and its CSV twin: ascending by date and pollster,
        an unknown ``sample_size`` (zero) null and ``weight`` the product of the overall and sample weights.
    """
    table = frame.reset_index()
    names = [name for name in names if name in table.columns]
    for column in ('pollster', 'sponsor'):
        if column in table.columns:
            table[column] = table[column].astype(object).where(table[column].notna(), None)
    if 'sample_size' in table.columns:
        table['sample_size'] = table['sample_size'].where(table['sample_size'] > 0).astype('Int64')
    if 'weight' not in table.columns and {'weight_over', 'weight_sample'} <= set(table.columns):
        table['weight'] = table['weight_over'].astype(float) * table['weight_sample'].astype(float)
    table = table.sort_values(list(order), kind='stable', ignore_index=True)
    records, polls = export_poll_rows(table, names, seats)

    return {'parties': list(names), 'columns': list(POLL_COLUMNS), 'polls': records}, polls


BAN_COLUMNS = POLL_COLUMNS + ['days', 'error_avg', 'error_blocks', 'bias_blocks']
BAN_EXTRA_COLUMNS = BAN_COLUMNS[len(POLL_COLUMNS):]


def _ban_rows(frame: pd.DataFrame, names: Sequence[str], order: Sequence[str] = ('date', 'pollster_id')) -> tuple:
    """Records and CSV table of polls sorted by ``order`` with the ``BAN_COLUMNS``: the poll shape of the cycle plus
    ``days`` and the errors."""
    data, table = export_event_cycle(frame, names, order=order)
    extras = frame.reset_index().sort_values(list(order), kind='stable', ignore_index=True)
    extras = extras.reindex(columns=BAN_EXTRA_COLUMNS)
    extras['days'] = extras['days'].astype('Int64')
    for column in BAN_EXTRA_COLUMNS[1:]:
        extras[column] = extras[column].astype(float).round(PCT_DECIMALS)
    records = data['polls']
    assert len(records) == len(extras)
    for record, extra in zip(records, extras.astype(object).where(extras.notna(), None).to_dict(orient='records')):
        record.update(extra)
        record.pop('seats', None)
    columns = POLL_COLUMNS + BAN_EXTRA_COLUMNS
    table = pd.concat([table[POLL_COLUMNS], extras, table[[n for n in names if n in table.columns]]], axis=1)
    return records, table[columns + [c for c in table.columns if c not in columns]]


def export_event_ban(polls: pd.DataFrame, legal: pd.DataFrame, names: Sequence[str]) -> tuple:
    """Export the polls published during the electoral ban of a past election and the last legal poll of each house.

    Parameters
    ----------
    polls : pandas.DataFrame
        Polls of the ban (``ctype == 'wban'``), as the ``Computer.series`` rows are, with ``date`` and
        ``pollster_id`` as columns or index levels (see ``export_event_cycle``), plus ``days``, ``error_avg``,
        ``error_blocks`` and ``bias_blocks``.
    legal : pandas.DataFrame
        Legal polls of the election (without the ban and the exit polls, online panels included), same shape.
    names : sequence of str
        Party names to export, in column order; one missing from the frame is skipped.

    Returns
    -------
    tuple of (dict, dict of pandas.DataFrame)
        Data for the ``event-ban`` schema (``parties``, ``columns``, ``polls`` and ``legal``) and the CSV twins
        ``{'ban': ..., 'ban-legal': ...}``. ``polls`` ascend by date and pollster; ``legal`` ascends by pollster id and has the poll with
        the fewest ``days`` of each house that has a poll of the ban (ties: the latest ``date``). ``days`` are
        integers and the errors are rounded to ``PCT_DECIMALS`` (null when missing); no seat projections.
    """
    polls = polls.reset_index() if 'date' not in polls.columns else polls
    legal = legal.reset_index() if 'date' not in legal.columns else legal
    legal = legal[legal['pollster_id'].isin(polls['pollster_id'].unique())]
    legal = legal.sort_values(['days', 'date'], ascending=[True, False]).drop_duplicates('pollster_id')
    legal = legal.sort_values('pollster_id')  # the houses in the order of their ids, not of their dates
    names = [name for name in names if name in polls.columns]
    ban_records, ban_table = _ban_rows(polls, names)
    legal_records, legal_table = _ban_rows(legal, names, order=('pollster_id', 'date'))
    data = {'parties': list(names), 'columns': list(BAN_COLUMNS), 'polls': ban_records, 'legal': legal_records}
    return data, {'ban': ban_table, 'ban-legal': legal_table}


def export_event_pollsters(frame: pd.DataFrame, blocks: Sequence[str], ids: dict) -> tuple:
    """Export the accuracy of each pollster in a past election.

    Parameters
    ----------
    frame : pandas.DataFrame
        Result of ``Computer.get_polls_metric('error', bmap='vs')`` (see ``export_poll_errors``).
    blocks : sequence of str
        Names of the blocks.
    ids : dict
        Pollster id by pollster name.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Data for the ``event-pollsters`` schema and its CSV twin: one row per pollster with ``n_polls``,
        the median ``sample_size`` (null when unknown), the mean ``error_avg``, ``error_blocks`` and
        ``bias_blocks`` and the ``last_*`` values (days, errors and signed deviation of each block) of its
        poll with the fewest ``days``. Ascending by ``error_blocks``, nulls last.
    """
    present = _present_blocks(frame, blocks)
    table = frame.reset_index()
    table['pollster'] = table['pollster'].astype(str)  # the index level is categorical in the real frame
    table['sample_size'] = table['sample_size'].where(table['sample_size'] > 0)
    summary = table.groupby('pollster', sort=False, observed=True).agg(
        n_polls=('days', 'size'), sample_size=('sample_size', 'median'), error_avg=('error_avg', 'mean'),
        error_blocks=('error_blocks', 'mean'), bias_blocks=('bias_blocks', 'mean'))
    cols = ['days', 'error_avg', 'error_blocks', 'bias_blocks'] + present
    last = table.sort_values('days', kind='stable').drop_duplicates('pollster').set_index('pollster')[cols]
    last.columns = ['last_' + col for col in cols]
    out = summary.join(last).reset_index()
    out['pollster_id'] = out['pollster'].map(ids).astype('Int64')
    out['sample_size'] = out['sample_size'].round().astype('Int64')
    out['last_days'] = out['last_days'].astype(int)
    out = out.sort_values('error_blocks', na_position='last', kind='stable', ignore_index=True)
    out = out.reindex(columns=EVENT_POLLSTER_COLUMNS + ['last_' + b for b in present])
    out = round_cols(out, pct=[col for col in out.columns if col.endswith(('error_avg', 'error_blocks', 'bias_blocks'))
                               or col.startswith('last_') and col != 'last_days'])

    return {'blocks': present, 'rows': _records(out)}, out


def export_event_results(frame: pd.DataFrame) -> tuple:
    """Export the official national results of a past election.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows of ``data.get_event_results`` with ``party_id``, ``party``, ``votes``, ``pct`` and ``seats``.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        Data for the ``event-results`` schema and its CSV twin: rows descending by ``votes``, with integer
        ``votes`` and ``seats`` and ``pct`` rounded to ``PCT_DECIMALS``; ``n_seats`` is the sum of ``seats``.
    """
    table = frame.reindex(columns=['party_id', 'party', 'votes', 'pct', 'seats']).copy()
    table[['party_id', 'votes', 'seats']] = table[['party_id', 'votes', 'seats']].astype(int)
    table = round_cols(table, pct=('pct',)).sort_values('votes', ascending=False, kind='stable', ignore_index=True)

    return {'n_seats': int(table['seats'].sum()), 'rows': _records(table)}, table


def _count(value) -> Optional[int]:
    """An integer count of the scrutiny, ``None`` when it is missing."""
    return None if value is None or pd.isna(value) else int(value)


def _share(part: Optional[int], whole: Optional[int]) -> Optional[float]:
    """``part`` as a percentage of ``whole``, rounded to ``PCT_DECIMALS``; ``None`` without both or with no whole."""
    if part is None or not whole:
        return None

    return round(100 * part / whole, PCT_DECIMALS)


def export_participation(row) -> Optional[dict]:
    """Participation of one territory in an election, from its row of ``events_data``.

    Parameters
    ----------
    row : mapping or None
        One row of ``data.get_event_data`` (``registered``, ``counted``, ``votes``, ``blank``, ``invalid``,
        ``abstentions``, ``estimated``).

    Returns
    -------
    dict or None
        The counts of ``TURNOUT_COUNTS`` (integers, ``None`` when missing), ``turnout`` (voters over the census),
        ``blank_pct`` (blank over the valid votes, as the official results give it) and ``invalid_pct`` (invalid
        over the voters), in percent with ``PCT_DECIMALS``, and ``estimated`` (the counts were estimated, not
        scrutinised); ``None`` without a row or with neither census nor voters.
    """
    if row is None:
        return None
    out = {key: _count(row.get(col)) for key, col in TURNOUT_COUNTS.items()}
    if out['registered'] is None and out['voters'] is None:
        return None
    out['turnout'] = _share(out['voters'], out['registered'])
    out['blank_pct'] = _share(out['blank'], out['valid'])
    out['invalid_pct'] = _share(out['invalid'], out['voters'])
    out['estimated'] = bool(row.get('estimated')) if not pd.isna(row.get('estimated')) else False

    return out


def _region_rows(frame: Optional[pd.DataFrame]) -> dict:
    """The rows of ``events_data`` by ``region_id`` (dicts), empty without a table."""
    if frame is None or frame.empty:
        return {}

    return {int(row['region_id']): row for row in frame.to_dict(orient='records')}


def export_event_districts(results: pd.DataFrame, turnout: Optional[pd.DataFrame] = None,
                           communities: Optional[dict] = None) -> tuple:
    """Export the official result of each district of a past election, with its participation.

    The shape is that of the ``districts`` part of a run (``parties``, ``regions`` and ``rows``, each row with
    ``name``, ``pct`` and ``seats``), so the election page draws «Resultado por territorio» with the code of the
    territory table of Promedios.

    Parameters
    ----------
    results : pandas.DataFrame
        Rows of ``data.get_event_results`` of every region (``region_id``, ``region``, ``party_id``, ``party``,
        ``votes``, ``pct``, ``seats``); region 0 is the whole scope.
    turnout : pandas.DataFrame, optional
        Rows of ``data.get_event_data`` of the election (one per region): the seats, the census and the counts of
        each district. A district without its row keeps the seats and votes of its results and no participation.
    communities : dict, optional
        ``{region_id: {'code', 'name'} | None}`` (``data.get_district_communities``); without it every
        ``community`` is ``None``.

    Returns
    -------
    tuple
        ``(data, frame)``: ``parties`` (the parties with a seat or with at least ``DISTRICT_MIN_PCT`` of the vote
        of the whole scope, by seats and then votes, descending; the rest of the candidacies, ``-``, never),
        ``regions`` (``id``, ``name``, ``seats``, ``community``, ``votes`` (valid votes: what the territory
        table weighs the communities with) and ``participation``, ``export_participation``, by ``id``) and
        ``rows`` (``region_id``, ``region``, ``name``, ``votes``, ``pct`` and ``seats`` of every candidacy of
        each district, by district and then votes, descending); and the CSV twin, one row per district and
        candidacy with the counts of its district. ``(None, None)`` with fewer than two districts: a single
        district is the whole scope, already in ``results``.
    """
    table = results.loc[results['region_id'].astype(int) > 0].copy()
    if table['region_id'].nunique() < 2:
        return None, None
    table['region_id'] = table['region_id'].astype(int)
    table[['votes', 'seats']] = table[['votes', 'seats']].fillna(0).astype(int)
    table = round_cols(table, pct=('pct',)).sort_values(['region_id', 'votes'], ascending=[True, False], kind='stable')
    whole = results.loc[(results['region_id'].astype(int) == 0) & (results['party_id'].astype(int) > 0)]
    if whole.empty:  # no row of the whole scope: the sum of the districts
        whole = table.loc[table['party_id'].astype(int) > 0].groupby('party', observed=True, as_index=False)[['votes', 'seats']].sum()
        whole['pct'] = 100 * whole['votes'] / max(int(table['votes'].sum()), 1)
    whole = whole.sort_values(['seats', 'votes'], ascending=False, kind='stable')
    parties = [str(row['party']) for row in whole.to_dict(orient='records')
               if (row['seats'] or 0) > 0 or (row['pct'] or 0) >= DISTRICT_MIN_PCT]

    counts = _region_rows(turnout)
    regions = []
    for region_id, rows in table.groupby('region_id', sort=True):
        row = counts.get(int(region_id))
        seats = _count(row.get('seats')) if row is not None else None
        votes = _count(row.get('votes')) if row is not None else None
        name = rows['region'].dropna().iloc[0] if rows['region'].notna().any() else (row or {}).get('region')
        regions.append({'id': int(region_id), 'name': str(name),
                        'seats': int(rows['seats'].sum()) if seats is None else seats,
                        'community': (communities or {}).get(int(region_id)),
                        'votes': int(rows['votes'].sum()) if votes is None else votes,
                        'participation': export_participation(row)})

    rows = [{'region_id': int(row['region_id']), 'region': str(row['region']), 'name': str(row['party']),
             'votes': int(row['votes']), 'pct': None if pd.isna(row['pct']) else float(row['pct']),
             'seats': int(row['seats'])}
            for row in table.to_dict(orient='records')]
    frame = pd.DataFrame(rows, columns=['region_id', 'region', 'name', 'votes', 'pct', 'seats'])
    turnout_cols = list(TURNOUT_COUNTS) + ['turnout']
    by_region = pd.DataFrame([{'region_id': region['id'], **{key: (region['participation'] or {}).get(key)
                                                             for key in turnout_cols}} for region in regions])
    frame = frame.merge(by_region, on='region_id', how='left')
    frame = frame[['region_id', 'region', *turnout_cols, 'name', 'votes', 'pct', 'seats']]
    for col in TURNOUT_COUNTS:
        frame[col] = frame[col].astype('Int64')

    return {'parties': parties, 'regions': regions, 'rows': rows}, frame


def export_event_model_districts(source, event_date: str) -> tuple:
    """Slice the provincial evaluation of the model backtest (``provinces.csv``) to one election.

    Parameters
    ----------
    source : str or tuple, optional
        Local folder of the backtest tables or the ``(fs, folder)`` of ``backtest_source``.
    event_date : str
        Election date, ``YYYY-MM-DD``.

    Returns
    -------
    tuple
        ``(data, frame)``: ``horizons`` (ascending) and ``rows`` (``MODEL_DISTRICT_COLUMNS``, by horizon, region
        and then official seats and share, descending; shares rounded to ``PCT_DECIMALS``, seats to integers: the
        model seats are the central allocation of the nowcast run of the case, the one its national seats add
        up to; a missing official seat count is 0, a missing model one ``None``) and its CSV twin; ``(None, None)``
        without a source, a file or rows of the election. The backtest
        keeps only the cells with an official or simulated share of at least 1%: a party missing from a
        district there got neither a seat nor 1% in it.
    """
    source = _source(source)
    path = _results_path(source[1], EVENT_PROVINCES_FILE) if source else None
    if path is None or not source[0].exists(path):
        return None, None
    table = source[0].read_csv(path)
    table = table.loc[table['event_date'].astype(str) == event_date]
    if table.empty:
        return None, None

    table = table.reindex(columns=MODEL_DISTRICT_COLUMNS).copy()
    table = round_cols(table, pct=[col for col in MODEL_DISTRICT_COLUMNS if col.endswith('_pct')])
    # a party that did not stand in a district has no official seats there in the table (Canarias 2023, Castilla y
    # León 2026): none, as the backtest counts it
    table['official_seats'] = table['official_seats'].fillna(0)
    for col in MODEL_DISTRICT_SEATS:
        table[col] = table[col].round().astype('Int64')
    table[['horizon', 'region']] = table[['horizon', 'region']].astype(int)
    table = table.sort_values(['horizon', 'region', 'official_seats', 'official_pct'],
                              ascending=[True, True, False, False], kind='stable', ignore_index=True)
    rows = [{key: (None if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value))
                   else int(value) if key in MODEL_DISTRICT_SEATS or key in ('horizon', 'region') else value)
             for key, value in row.items()} for row in table.to_dict(orient='records')]

    return {'horizons': sorted(int(h) for h in table['horizon'].unique()), 'rows': rows}, table


def _source(source) -> Optional[tuple]:
    """Normalise a backtest source: ``None``, a local folder (``str``) or a ``(fs, folder)`` pair."""
    if isinstance(source, str):
        return FileSystem(os.path.abspath(source)), ''

    return source


def _results_path(folder: str, name: str) -> str:
    """Path of a results file in its folder (the one-liner of ``backtest.results_path``, not imported eagerly)."""
    return name if folder == '' else folder + '/' + name


def export_event_model(source: Optional[str], event_date: str) -> tuple:
    """Slice the model backtest (``shares``, ``seats`` and ``blocks``) to one election.

    Parameters
    ----------
    source : str or tuple, optional
        Local folder of the backtest tables or the ``(fs, folder)`` of ``backtest_source``. A table whose file is missing, or a missing
        folder, gives an empty slice.
    event_date : str
        Election date, ``YYYY-MM-DD``.

    Returns
    -------
    tuple of (dict, dict of pandas.DataFrame)
        Data for the ``event-model`` schema (``horizons``, ascending, and the rows of each slice) and the CSV
        twins ``model-shares``, ``model-seats`` and ``model-blocks`` of the tables found. Rounded as
        ``export_backtest_table``. When ``ban.csv`` has rows of the election they go apart, in ``ban`` and
        ``model-ban``, never in ``horizons`` (the election page reads the shortest horizon).
    """
    source = _source(source)
    data = {'horizons': [], **{part: [] for part in EVENT_MODEL_PARTS}}
    frames = {}
    horizons = set()
    for part in EVENT_MODEL_PARTS:
        path = _results_path(source[1], BACKTEST_FILES[part]) if source else None
        if path is None or not source[0].exists(path):
            continue
        table = source[0].read_csv(path)
        table = table.loc[table['event_date'].astype(str) == event_date].reset_index(drop=True)
        slice_, frame = export_backtest_table(table)
        data[part] = slice_['rows']
        frames['model-' + part] = frame
        horizons.update(int(h) for h in table['horizon'].unique())
    data['horizons'] = sorted(horizons)
    path = _results_path(source[1], EVENT_BAN_FILE) if source else None
    if path is not None and source[0].exists(path):
        table = source[0].read_csv(path)
        table = table.loc[table['event_date'].astype(str) == event_date].reset_index(drop=True)
        if len(table):
            slice_, frame = export_backtest_table(table)
            data['ban'] = slice_['rows']
            frames['model-ban'] = frame

    return data, frames


def export_event_series(source: Optional[str], event_date: str, first_polls: Optional[dict] = None) -> tuple:
    """Slice the daily series of the model backtest (``series.csv``) to one election.

    Parameters
    ----------
    source : str or tuple, optional
        Local folder of the backtest tables or the ``(fs, folder)`` of ``backtest_source``. Without it, without the file or without rows
        of the election there is nothing to publish.
    event_date : str
        Election date, ``YYYY-MM-DD``.
    first_polls : dict, optional
        Entries of parties halfway through the cycle (``event_entries``), published as they come.

    Returns
    -------
    tuple
        ``(data, frame)``: the data for the ``event-series`` schema (``horizon``, the shortest horizon found,
        ``dates`` ascending, ``parties`` by first appearance and ``mean``, ``lo`` and ``hi`` by party, aligned
        to ``dates`` with ``None`` in the gaps, rounded to ``PCT_DECIMALS``; ``blocks``, the same for the rows of
        ``kind`` ``block``, empty when the backtest has none; ``first_polls``) and its long-format CSV twin
        (``date``, ``name``, ``kind``, ``mean``, ``lo``, ``hi``, by party then date, then the blocks); ``(None,
        None)`` without a series. A row without ``kind`` (tables written before 2026-11-09) is a party.
    """
    source = _source(source)
    path = _results_path(source[1], 'series.csv') if source else None
    if path is None or not source[0].exists(path):
        return None, None
    table = source[0].read_csv(path)
    table = table.loc[table['event_date'].astype(str) == event_date]
    if table.empty:
        return None, None

    horizon = int(table['horizon'].min())
    kind = table['kind'].fillna('party') if 'kind' in table.columns else 'party'
    table = table.assign(kind=kind)
    table = table.loc[table['horizon'] == horizon, ['date', 'name', 'kind', 'mean', 'lo', 'hi']]
    table = round_cols(table.assign(date=table['date'].astype(str)), pct=['mean', 'lo', 'hi'])
    is_party = table['kind'] != 'block'
    dates = sorted(table.loc[is_party, 'date'].unique())
    parties = list(dict.fromkeys(table.loc[is_party, 'name']))
    blocks = list(dict.fromkeys(table.loc[~is_party, 'name']))
    frame = pd.concat([table.loc[is_party & (table['name'] == name)].sort_values('date') for name in parties]
                      + [table.loc[~is_party & (table['name'] == name)].sort_values('date') for name in blocks],
                      ignore_index=True)

    def column(name, col, kind):
        """Values of ``col`` of a party or block aligned to ``dates`` (``None`` where it has no row)."""
        rows = frame.loc[(frame['name'] == name) & (frame['kind'] == kind)]
        values = rows.set_index('date')[col].reindex(dates)
        return [None if pd.isna(value) else float(value) for value in values]

    data = {'horizon': horizon, 'dates': dates, 'parties': parties,
            **{col: {name: column(name, col, 'party') for name in parties} for col in ('mean', 'lo', 'hi')},
            'blocks': {'parties': blocks,
                       **{col: {name: column(name, col, 'block') for name in blocks} for col in ('mean', 'lo', 'hi')}},
            'first_polls': dict(first_polls or {})}

    return data, frame


def event_entries(comp, event_date: str, polls: pd.DataFrame, known: Optional[Sequence] = None) -> dict:
    """Parties of Izquierda or Derecha that pollsters started listing halfway through the cycle of a past election.

    The same rule as the ``first_polls`` of a run (``utils.party_entries``): the simulated parties of the election
    (``parties.event``, the ones the backtest fits the blocks with), each with the poll labels it inherits through
    the source map (``Simulator.poll_blocks``), over the polls of the cycle.

    Parameters
    ----------
    comp : Computer
        Computer of the election, with its ``event_params``.
    event_date : str
        Election date, ``YYYY-MM-DD``.
    polls : pandas.DataFrame
        Polls of the cycle (``Computer.filter_polls``), with a ``date`` level and the poll labels as columns.
    known : sequence, optional
        Parties with a result in the previous election (``previous_parties``): never new.

    Returns
    -------
    dict
        ``{party: 'YYYY-MM-DD'}``, ascending by date; empty when the election lacks parties, blocks or polls.
    """
    from ..simulator import Simulator  # lazy, as elsewhere in the package

    params = (getattr(comp, 'event_params', None) or {}).get(event_date) or {}
    names = list((params.get('parties') or {}).get('event') or [])
    bmap = web_blocks((params.get('bmaps') or {}).get('vs') or {}, names) if names else None
    if not bmap or polls is None or polls.empty:
        return {}
    members = [name for block, group in bmap.items() if block != REST_BLOCK for name in group]
    labels = Simulator.poll_blocks(names, params.get('smap') or {})
    every = list(dict.fromkeys(label for name in members for label in labels.get(name, [name])))

    return party_entries(first_poll_dates(polls, every), members, labels, known=known)


def previous_parties(table: pd.DataFrame, event_date: str, results: Callable, scope: str) -> list:
    """Parties with votes in the election before ``event_date`` (``table`` of ``get_events``; none without one).

    Parameters
    ----------
    table : pandas.DataFrame
        Elections of the scope (``date``, ``has_results``).
    event_date : str
        Election date, ``YYYY-MM-DD``.
    results : callable
        ``get_event_results(scope, date, region)``.
    scope : str
        Scope of the election.

    Returns
    -------
    list
        Names of the parties of the previous election with votes, nationwide (region 0).
    """
    dates = _iso_dates(table['date'])
    before = sorted(d for d, has in zip(dates, table['has_results'].astype(bool)) if has and d < event_date)
    if not before:
        return []
    previous = results(scope, before[-1], 0)
    if previous is None or previous.empty or 'party' not in previous.columns:
        return []
    votes = previous['votes'] if 'votes' in previous.columns else pd.Series(1, index=previous.index)

    return [str(p) for p in previous.loc[votes.fillna(0).to_numpy() > 0, 'party']]


def event_summary(frame: pd.DataFrame, blocks: Sequence[str]) -> dict:
    """Summarise the polls of a past election.

    Parameters
    ----------
    frame : pandas.DataFrame
        Result of ``Computer.get_polls_metric('error', bmap='vs')`` (see ``export_poll_errors``).
    blocks : sequence of str
        Names of the blocks.

    Returns
    -------
    dict
        ``n_polls`` and ``n_pollsters`` of the whole cycle; ``n_final``, the polls of the final stretch (``days``
        within ``bundle.POLL_ERRORS_WINDOW``, 6 to 42 days before the vote, as the charts of the detail of an
        election: a poll of months before is no error); and the means over the final stretch weighted by ``weight``
        (``PCT_DECIMALS``, ``None`` without polls there) of ``error_avg``, ``error_blocks`` (signed: the block bias),
        ``error_blocks_abs`` (the block error, without sign: polls that err to opposite sides do not cancel out) and
        ``bias_blocks``, plus ``bias``: ``{block: weighted mean of its signed deviation}``.
    """
    table = frame.reset_index()
    table['pollster'] = table['pollster'].astype(str)
    summary = {'n_polls': int(len(table)), 'n_pollsters': int(table['pollster'].nunique())}
    low, high = bundle.POLL_ERRORS_WINDOW
    days = pd.to_numeric(table['days'], errors='coerce')
    final = table.loc[days.between(low, high)]
    weights = final['weight']
    summary['n_final'] = int(len(final))
    for col in ('error_avg', 'error_blocks', 'bias_blocks'):
        summary[col] = _weighted_mean(final[col], weights)
    summary['error_blocks_abs'] = _weighted_mean(pd.to_numeric(final['error_blocks'], errors='coerce').abs(), weights)
    summary['bias'] = {b: _weighted_mean(final[b], weights) for b in _present_blocks(table, blocks)}

    return summary


def export_event_meta(scope: str, event_date: str, name: Optional[str], blocks: dict, main: Sequence[str],
                      summary: dict, model: dict, prov: dict, seconds: dict, featured: bool = True,
                      n_ban: int = 0) -> dict:
    """Build the ``event-meta`` document describing a published past election.

    Parameters
    ----------
    scope : str
        Scope code.
    event_date : str
        Election date, ``YYYY-MM-DD``.
    name : str, optional
        Name of the election.
    blocks : dict
        Parties of each ``vs`` block of the election.
    main : sequence of str
        Main parties of the election.
    summary : dict
        Result of ``event_summary``.
    model : dict
        Data of ``export_event_model``; ``has_model`` is whether it has ``horizons`` (so it agrees with them).
    prov : dict
        Result of ``provenance``.
    seconds : dict
        Seconds spent in each step.
    featured : bool, optional
        Whether the election is analysed (``featured``: it feeds the model, the ratings and the backtest) or only
        published (it has an official result but too few useful polls).
    n_ban : int, optional
        Number of polls published during the electoral ban (the ``ban`` part).

    Returns
    -------
    dict
        Data for the ``event-meta`` schema.
    """
    return {'scope': scope, 'event_date': event_date, 'name': name, 'n_polls': summary['n_polls'],
            'n_pollsters': summary['n_pollsters'], 'blocks': {k: list(v) for k, v in blocks.items()},
            'main': list(main), 'summary': summary, 'has_model': bool(model['horizons']), 'featured': bool(featured),
            'horizons': list(model['horizons']), 'commit': prov['commit'], 'dirty': bool(prov['dirty']),
            'versions': prov['versions'], 'seconds': seconds, 'n_ban': int(n_ban)}


def event_dates_to_publish(scope: str, event_date, events: Optional[Callable] = None,
                           today: Optional[str | date | datetime] = None) -> list:
    """Resolve the ``event_date`` argument of ``publish event`` into election dates.

    Parameters
    ----------
    scope : str
        Scope code.
    event_date : str or list of str
        ``'all'`` (the elections of the scope with an official result before today), one date or a list of dates.
    events : callable, optional
        Injectable replacement of ``data.get_events``.
    today : str, datetime.date or datetime.datetime, optional
        Date taken as today (see ``_today``).

    Returns
    -------
    list of str
        ISO dates: ascending for ``'all'``, in the given order otherwise.

    Raises
    ------
    ValueError
        A date is not a real ISO date.
    """
    if event_date == 'all':
        table = (events or get_events)(scope)
        days = _iso_dates(table['date'])
        past = table['has_results'].astype(bool).to_numpy() & (days < _today(today).isoformat()).to_numpy()

        return sorted(days[past].unique())

    return [_iso_day(day) for day in ([event_date] if isinstance(event_date, str) else list(event_date))]


def publish_event(scope: str, event_date: str, writer: BundleWriter, computer: Optional[Callable] = None,
                  events: Optional[Callable] = None, results: Optional[Callable] = None,
                  pollsters: Optional[Callable] = None, seats: Optional[Callable] = None,
                  source: Optional[str] = None, prov: Optional[Callable] = None, verbose: int = 0,
                  force: bool = False, turnout: Optional[Callable] = None,
                  communities: Optional[Callable] = None) -> dict:
    """Write one past election of a scope into the bundle, overwriting the previous publication.

    The parts are written in the order ``pollsters``, ``polls``, ``cycle``, ``ban``, ``results``, ``districts``, ``model``,
    ``model-districts`` and ``series`` (each JSON
    with its CSV twins) and ``meta`` last, so a failure halfway leaves the previous ``meta.json`` in place. Any
    election with an official result is published, ``featured`` or not (``meta.featured`` tells which). The polls
    errors come from a ``Computer`` of the election alone (``get_polls_metric('error', bmap='vs',
    featured='results')``), the polls of the cycle as published from the same polls (``filter_polls('results')``,
    so every poll of the table has its error), the polls of the ban from ``comp.series`` (every ``wban`` poll of the
    election, even the zero-weight rows of a daily tracking; ``legal`` from ``filter_polls`` without ban nor exit polls) with the seat projections of the loader, the results from the
    database and the model from the backtest tables (see ``export_event_model``). The manifest and the runs are
    not touched. The backtest tables are read before anything is written: when the live publication has a model
    slice (``meta.has_model``) or a daily series and the tables found lack it, the publication is refused unless
    ``force`` (missing tables are usually a source that was never pushed, not a model without backtest).

    Parameters
    ----------
    scope : str
        Scope code.
    event_date : str
        Election date, ``YYYY-MM-DD``.
    writer : BundleWriter
        Bundle destination.
    computer : callable, optional
        Injectable replacement of ``Computer``.
    events, results, pollsters : callable, optional
        Injectable replacements of ``data.get_events(scope)``, ``data.get_event_results(scope, date, region_id)``
        (``region_id`` 0 for the whole scope, ``None`` for every district) and ``data.get_pollsters()``.
    turnout, communities : callable, optional
        Injectable replacements of ``data.get_event_data(scope, date)`` (the census and the counts of the
        scrutiny of every region: the ``participation`` of ``results`` and of each district) and
        ``data.get_district_communities(scope)``.
    seats : callable, optional
        Injectable replacement of ``forecaster.published_seats(scope, event_date, names)``.
    source : str, optional
        Results folder of the backtest (see ``backtest_source``).
    prov : callable, optional
        Injectable replacement of ``provenance``.
    verbose : int
        Computer verbosity.
    force : bool, default False
        Publish even when the backtest tables lack the model slice or the series of the live publication (they
        are removed then).

    Returns
    -------
    dict
        ``{'scope', 'event_date', 'n_polls', 'n_pollsters', 'n_ban', 'has_model', 'has_series', 'seconds'}``;
        ``has_series`` is whether the backtest had the daily series of the election (``export_event_series``):
        without it the part ``series`` and its CSV are not written, and those of a previous publication are
        removed. The same holds for ``districts`` (``export_event_districts``: without two districts with
        results) and ``model-districts`` (``export_event_model_districts``: without the provincial table of the
        backtest), reported as ``has_districts`` and ``has_model_districts``.

    Raises
    ------
    NothingToPublish
        The date is not an election of the scope with official results, or the ``Computer`` raised
        ``ValueError`` or gave no polls; nothing is written then.
    PublishRefused
        The live publication has a model slice (or a series) that the backtest tables found lack, and not
        ``force``; nothing is written then.
    ValueError
        The date is not a real ISO date.
    """
    start = mark = time.perf_counter()

    def lap():
        """Seconds since the previous lap (or the start); restart the lap."""
        nonlocal mark
        now = time.perf_counter()
        elapsed, mark = now - mark, now
        return elapsed

    event_date = _iso_day(event_date)
    table = (events or get_events)(scope)
    row = table.loc[(_iso_dates(table['date']) == event_date).to_numpy() & table['has_results'].astype(bool).to_numpy()]
    if row.empty:
        raise NothingToPublish(f'{event_date} is not an election of {scope} with official results')
    featured = bool(row['featured'].iloc[0])
    name = row['name'].iloc[0]
    name = None if pd.isna(name) else str(name)
    official = (results or get_event_results)(scope, event_date, 0)
    if official.empty:
        raise NothingToPublish(f'no official results for {scope} {event_date}')

    try:
        comp = (computer or Computer)(scope=scope, event_dates=[event_date], path='.', verbose=verbose).build_series()
        bmaps = comp.event_params[event_date]['bmaps']
        blocks, main = bmaps['vs'], list(bmaps.get('main', []))
        errors = comp.get_polls_metric('error', bmap='vs', featured='results')
        cycle = comp.filter_polls('results')
        series = comp.series  # ``filter_polls`` drops the rows without weight: a daily tracking of the ban has them
        ban = series.loc[series['pollster'].notnull() & (series['ctype'] == 'wban')]
        legal = comp.filter_polls('results', drop_mtypes=[], drop_ctypes=['wban', 'exit'])
    except ValueError as e:
        raise NothingToPublish(str(e)) from e
    if errors.empty:
        raise NothingToPublish(f'no polls for {scope} {event_date}')
    seconds = {'build': lap()}

    src = backtest_source(scope, source)
    model, model_frames = export_event_model(src, event_date)
    seconds['model'] = lap()
    known = previous_parties(table, event_date, results or get_event_results, scope)
    series_data, series_frame = export_event_series(src, event_date, event_entries(comp, event_date, cycle, known))
    seconds['series'] = lap()
    model_districts, model_districts_frame = export_event_model_districts(src, event_date)
    seconds['model-districts'] = lap()
    live_meta = bundle.path_event(scope, event_date, 'meta')
    live_model = writer.exists(live_meta) and bool(writer.read_json(live_meta)['data'].get('has_model'))
    live_series = writer.exists(bundle.path_event(scope, event_date, 'series'))
    if not force and ((live_model and not model['horizons']) or (live_series and series_data is None)):
        from ..backtest import describe_source  # lazy, as in ``backtest_source``
        raise PublishRefused('backtest tables for {} missing in {}: run backtest push (or force)'.format(
            scope, describe_source(*src)))

    houses = (pollsters or get_pollsters)()
    ids = {str(pname): int(pid) for pid, pname in zip(houses['id'], houses['name'])}

    def write(part, data, frames):
        """Write the JSON of a part and its CSV twins (``{csv name: frame}``)."""
        writer.write_json(bundle.path_event(scope, event_date, part), bundle.EVENT_SCHEMAS[part], data, scope)
        for csv_name, frame in frames.items():
            writer.write_csv(bundle.path_event_csv(scope, event_date, csv_name), frame)

    def write_or_remove(part, data, frames):
        """Write a part that may be missing, or remove the files of a previous publication of it."""
        if data is not None:
            write(part, data, frames)
            return
        for stale in (bundle.path_event(scope, event_date, part), *(bundle.path_event_csv(scope, event_date, name)
                                                                    for name in frames)):
            if writer.exists(stale):
                writer.remove(stale)

    data, frame = export_event_pollsters(errors, list(blocks), ids)
    write('pollsters', data, {'pollsters': frame})
    data, frame = export_event_polls(errors, list(blocks), ids)
    write('polls', data, {'polls': frame})
    names = [name for name in comp.names if name in cycle.columns]
    data, frame = export_event_cycle(cycle, names, (seats or published_seats)(scope, event_date, names))
    write('cycle', data, {'cycle': frame})
    data, frames = export_event_ban(ban, legal, names)
    write('ban', data, frames)
    n_ban = len(data['polls'])
    seconds['polls'] = lap()
    counts = (turnout or get_event_data)(scope, event_date)
    data, frame = export_event_results(official)
    data['participation'] = export_participation(_region_rows(counts).get(0))
    write('results', data, {'results': frame})
    every = (results or get_event_results)(scope, event_date, None)
    n_districts = every.loc[every['region_id'].astype(int) > 0, 'region_id'].nunique() if every is not None else 0
    districts, districts_frame = (export_event_districts(every, counts, (communities or get_district_communities)(scope))
                                  if n_districts >= 2 else (None, None))
    write_or_remove('districts', districts, {'districts': districts_frame})
    seconds['results'] = lap()
    write('model', model, model_frames)
    for csv_name in bundle.EVENT_CSV:  # twins of tables this publication lacks would describe an older one
        stale = bundle.path_event_csv(scope, event_date, csv_name)
        if (csv_name.startswith('model-') and csv_name not in model_frames and csv_name != 'model-districts'
                and writer.exists(stale)):
            writer.remove(stale)
    # a series or a provincial slice of an older backtest would describe another model
    write_or_remove('model-districts', model_districts, {'model-districts': model_districts_frame})
    write_or_remove('series', series_data, {'series': series_frame})

    summary = event_summary(errors, list(blocks))
    seconds['total'] = time.perf_counter() - start
    seconds = {step: round(value, 1) for step, value in seconds.items()}
    prov = prov or (lambda: provenance(cwd=REPO_ROOT))
    meta = export_event_meta(scope, event_date, name, blocks, main, summary, model, prov(), seconds, featured=featured,
                             n_ban=n_ban)
    write('meta', meta, {})

    return {'scope': scope, 'event_date': event_date, 'n_polls': summary['n_polls'],
            'n_pollsters': summary['n_pollsters'], 'has_model': meta['has_model'],
            'has_series': series_data is not None, 'has_districts': districts is not None,
            'has_model_districts': model_districts is not None, 'n_ban': n_ban, 'seconds': seconds}
