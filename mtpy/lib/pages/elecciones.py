"""
Past elections page context: the list of published elections and the detail of one.
"""
from datetime import date, datetime, timedelta
from typing import Callable, Optional, Sequence

from ...core.api import HttpError
from .. import bundle
from ..bundle import POLL_ERRORS_WINDOW
from ..webapi import check_date, event_params, site
from .common import (NATIONAL_SCOPE, OTHERS_COLOR, REST_BLOCK, Catalog, analysis_part, api_url, block_color,
                     bundle_part, chamber_text, common_context, event_title, ink_color, key_dates, parse_state)
from .escanos import _sort_name, has_communities
from .filters import MONTHS, _is_missing, _madrid_tz, delta_text, fmt_date, fmt_int, fmt_num, fmt_pct
from .previews import PREVIEW_ROWS, preview_change, preview_version, with_figures
from .promedios import (BLOCK_ORDER, _leaders, chart_polls, fitted_blocks, inherited_results, poll_months,
                        polls_table, pollster_options, round_series)
from .slugs import event_href

SUMMARY_KEYS = ('n_polls', 'n_pollsters', 'error_avg', 'error_blocks', 'bias_blocks', 'bias')
# Block drawn to the left in the chart that splits the error of the last polls by block (its mate goes right).
LEFT_BLOCK = 'Izquierda'
HISTORY_COLUMNS = ('scope', 'scope_name', 'year', 'event_date', 'event', 'pollster', 'days', 'error_avg',
                   'error_blocks', 'error_blocks_abs', 'bias')
# CSV links of the detail: part, table of the part (``model`` only), label (``{h}``: the horizon of the series) and
# what the link needs published (``None``: nothing; ``'model'``: the backtest; ``'series'``: the daily series).
EVENT_CSV = (
    ('pollsters', None, 'Encuestadoras en esta elección', None),
    ('polls', None, 'Sondeos de esta elección, con su error', None),
    ('cycle', None, 'Sondeos del ciclo, tal como se publicaron', None),
    ('results', None, 'Resultados oficiales', None),
    ('districts', None, 'Resultados oficiales por circunscripción, con su participación', 'districts'),
    ('series', None, 'Promedio de sondeos del modelo a {h} días', 'series'),
    ('model', 'shares', 'Modelo: voto a cada horizonte', 'model'),
    ('model', 'seats', 'Modelo: escaños a cada horizonte', 'model'),
    ('model', 'blocks', 'Modelo: bloques a cada horizonte', 'model'),
    ('model-districts', None, 'Modelo: voto y escaños por provincia a cada horizonte', 'model-districts'),
)
# Rows of the results table the detail shows before "Ver más" when the election has no list of parties in
# ``data/params.json`` (``parties.event``), or when none of its results is in that list.
RESULTS_SHOWN = 15
# Keys of a last-poll row the detail embeds for its charts (plus the signed error of each block).
LAST_KEYS = ('pollster', 'pollster_id', 'days', 'sample_size', 'error_avg', 'error_blocks', 'error_blocks_abs')
# The name of the model in the table of the last polls, where it is scored like a pollster
MODEL_ROW = 'Modelo (promedio)'
# The row of a result that is not a party: the rest of the candidacies (``Simulator.OTHERS``)
REST_PARTY = '-'
# Decimals of the participation figures (the turnout, the blank and the invalid votes), as the official results
TURNOUT_DIGITS = 2
# Decimals of the errors and biases in points (poll minus result) on the detail of an election (Luis, 2026-12-02: with
# one, the rounding confused, as a margin that was not the difference of the two block columns)
ERROR_DIGITS = 2
# Index of the detail of a past election in its event bar, as Promedios (Luis, 2026-12-02): ``(id, label)`` of each
# section in page order; the ids are the anchors. The page drops the ones it does not render
ELECTION_SECTIONS = (
    ('resultados', 'Resultados'),
    ('circunscripciones', 'Territorio'),
    ('promedio', 'Promedio'),
    ('modelo', 'Modelo'),
    ('encuestadoras', 'Encuestadoras'),
    ('tabla', 'Tabla'),
)


def event_part(scope: str, date: str, name: str) -> Optional[dict]:
    """
    Data of a part of a published past election.

    Parameters
    ----------
    scope : str
        Scope code.
    date : str
        Election date.
    name : str
        Part name, one of ``bundle.EVENT_PARTS``.

    Returns
    -------
    dict or None
        The ``data`` member of the part envelope, or ``None`` when the part is not published.

    Raises
    ------
    HttpError
        Any error of the bundle other than the 404 of an unpublished part.
    """
    return bundle_part(site().event, scope, date, name)


def with_abs(rows: list) -> list:
    """
    Copy rows adding the absolute value of their signed block error.

    Parameters
    ----------
    rows : list of dict
        Rows with the signed ``error_blocks`` of the published bundle.

    Returns
    -------
    list of dict
        New dicts with ``error_blocks_abs`` and ``last_error_blocks_abs`` (absolute values of ``error_blocks`` and
        ``last_error_blocks`` (this one only on rows that have it), ``None`` when missing).
    """
    result = []

    for row in rows:
        error = row.get('error_blocks')
        new = dict(row, error_blocks_abs=None if error is None else abs(error))

        if 'last_error_blocks' in row:
            last = row['last_error_blocks']
            new['last_error_blocks_abs'] = None if last is None else abs(last)

        result.append(new)

    return result


def last_poll_rows(rows: list) -> list:
    """
    The last poll of each pollster of a past election.

    Parameters
    ----------
    rows : list of dict
        Rows of the ``polls`` part (``with_abs``): one per poll with ``pollster`` and ``days``.

    Returns
    -------
    list of dict
        One copy per pollster of its poll with the fewest ``days`` (the first one of the part on a tie, as the
        rows come ascending by ``days``; a row without a pollster is skipped), from the smallest to the largest
        ``error_blocks_abs`` (``None`` last).
    """
    last = {}

    for row in rows:
        name = row.get('pollster')

        if name is None:
            continue

        current = last.get(name)
        days = row.get('days')

        if current is None or (days is not None and (current.get('days') is None or days < current['days'])):
            last[name] = row

    return sorted((dict(row) for row in last.values()),
                  key=lambda row: (row['error_blocks_abs'] is None, row['error_blocks_abs'] or 0.0))


def with_model_row(last_rows: list, table: Optional[dict], blocks: Sequence[str]) -> list:
    """
    The rows of the table of the last polls with the model among them, scored like a pollster.

    Parameters
    ----------
    last_rows : list of dict
        ``last_poll_rows``, ordered by ``error_blocks_abs``.
    table : dict or None
        The ``horizon_tables`` entry the model is compared at (the shortest horizon), ``None`` without a model.
    blocks : sequence of str
        The blocks of the columns of the table (``blocks`` of the polls part).

    Returns
    -------
    list of dict
        ``last_rows`` plus, when there is a table, one row with ``model`` true: ``pollster`` «Modelo (promedio)»,
        ``days`` the horizon, ``sample_size`` ``None``, its ``error_avg``, ``error_blocks`` and ``error_blocks_abs``
        and the error of each block; in the order of ``last_poll_rows`` (``None`` last).
    """
    if table is None:
        return list(last_rows)

    errors = {row['block']: row.get('error') for row in table.get('blocks') or []}
    error = table.get('error_blocks')
    row = {'pollster': MODEL_ROW, 'model': True, 'pollster_id': None, 'days': table['horizon'], 'sample_size': None,
           'error_avg': table.get('error_avg'), 'error_blocks': error,
           'error_blocks_abs': None if error is None else abs(error),
           **{block: errors.get(block) for block in blocks}}

    return sorted(list(last_rows) + [row], key=lambda row: (row['error_blocks_abs'] is None, row['error_blocks_abs'] or 0.0))


def published_events(scope: str) -> list:
    """
    Summary of every published past election of a scope.

    Parameters
    ----------
    scope : str
        Scope code.

    Returns
    -------
    list of dict
        One dict per published date, newest first, with ``date``, ``name``, ``n_polls``,
        ``n_pollsters``, ``error_avg``, ``error_blocks`` (signed), ``error_blocks_abs``, ``bias_blocks``,
        ``bias`` (by block), ``has_model`` and ``featured`` (the election feeds the model and the ratings; an
        election published without analysis says ``False``, an old meta without the key counts as ``True``), all
        from its ``meta`` part. A date without ``meta`` is skipped.
    """
    events = []

    for date, raw in sorted(site().event_metas(scope).items(), reverse=True):
        meta = bundle.loads(raw)['data']
        summary = meta.get('summary') or {}
        event = {'date': date, 'name': meta.get('name')}
        event.update({key: summary.get(key) for key in SUMMARY_KEYS})
        event['has_model'] = bool(meta.get('has_model'))
        event['featured'] = bool(meta.get('featured', True))
        events.append(event)

    return with_abs(events)


def election_results(scope: str, date: str, catalog: Optional[Catalog] = None) -> Optional[dict]:
    """
    Official results of one published election of a scope, by party and, optionally, by block.

    Parameters
    ----------
    scope : str
        Scope code.
    date : str
        Date of the election.
    catalog : Catalog, optional
        Switch only: with a catalogue the results also carry ``blocks``; the blocks themselves come from the
        ``vs`` of the election (``party_blocks``), not from the catalogue.

    Returns
    -------
    dict or None
        ``{'date': ISO date, 'year': int, 'parties': {name: {'seats', 'pct'}}, 'n_seats', 'participation'}`` (the
        last two as the ``results`` part has them), plus ``blocks`` (``{name: {'seats', 'pct'}}``, the sums of
        ``event_block_rows`` with each party of that election in the block of its ``vs``, ``party_blocks``) when a
        catalogue is given; ``None`` when the election has no ``results`` part with rows.
    """
    results = event_part(scope, date, 'results')

    if not results or not results.get('rows'):
        return None

    rows = results['rows']
    out = {
        'date': date,
        'year': int(date[:4]),
        'parties': {row['party']: {'seats': row.get('seats'), 'pct': row.get('pct')} for row in rows},
        'n_seats': results.get('n_seats'),
        'participation': results.get('participation'),
    }

    if catalog is not None:
        meta = event_part(scope, date, 'meta') or {}
        blocks_of = party_blocks([row['party'] for row in rows], event_params(scope, date), meta.get('blocks'))
        out['blocks'] = {row['name']: {'seats': row['seats'], 'pct': row['pct']}
                         for row in event_block_rows(rows, blocks_of, lambda block: OTHERS_COLOR)}

    return out


def last_results(scope: str, catalog: Optional[Catalog] = None, before: Optional[str] = None) -> Optional[dict]:
    """
    Official results of the most recent published election of a scope (before a date, if given).

    Parameters
    ----------
    scope : str
        Scope code.
    catalog : Catalog, optional
        Switch only: with a catalogue the results also carry ``blocks`` (``election_results``).
    before : str, optional
        ISO date: only the elections held before it count. The pages of an election compare with the one before
        it, never with itself once it is held and published (the forecast of 29-N against 2023, not against 29-N).

    Returns
    -------
    dict or None
        ``election_results`` of the newest published election with a ``results`` part (before ``before``);
        ``None`` without one.
    """
    for event in published_events(scope):
        if before is not None and event['date'] >= before:
            continue

        out = election_results(scope, event['date'], catalog)

        if out:
            return out

    return None


def error_rows(scope: str, dates: list, errors: Optional[dict] = None) -> Optional[list]:
    """
    Rows of the published ``poll-errors`` analysis of the given elections.

    Only the published elections count (the analysis has every election of the scope with results and polls), so
    the filters, the histogram, the bullseye and the weeks table speak of the same elections as the list (and, through
    ``final_stretch_rows``, of the final stretch only).

    Parameters
    ----------
    scope : str
        Scope code.
    dates : list of str
        Dates of the published elections.
    errors : dict, optional
        The ``poll-errors`` part of the scope when the caller has already read it; read here when not given.

    Returns
    -------
    list of dict or None
        The rows whose ``event_date`` is in ``dates``, in their order, with ``error_blocks_abs`` (``with_abs``);
        ``None`` when the analysis of the scope is not published (no ``meta`` part).
    """
    if analysis_part(scope, 'meta') is None:
        return None

    errors = errors if errors is not None else analysis_part(scope, 'poll-errors') or {}
    wanted = set(dates)

    return with_abs([row for row in errors.get('rows') or [] if row.get('event_date') in wanted])


def history_scopes() -> list:
    """
    Scopes whose past elections are published, in catalogue order.

    Returns
    -------
    list of dict
        ``{'code', 'name', 'analysis'}`` for each catalogue scope with at least one published election (the
        detail of each of them exists, with or without a published forecast of the scope); ``analysis`` is
        whether its houses analysis is published (``meta`` part). A scope with analysis but without elections
        does not appear.
    """
    return [{'code': row['code'], 'name': row['name'], 'analysis': analysis_part(row['code'], 'meta') is not None}
            for row in site().scopes()['scopes'] if site().events(row['code'])]


def history_events(scopes: list) -> list:
    """
    Published elections of several scopes in one list.

    Parameters
    ----------
    scopes : list of dict
        ``history_scopes`` rows.

    Returns
    -------
    list of dict
        ``published_events`` of each scope with ``scope``, ``scope_name`` and ``href`` (``event_href``) added, newest
        first and, on the same date, in catalogue order.
    """
    events = []

    for scope in scopes:
        dates = site().events(scope['code'])

        for event in published_events(scope['code']):
            event.update(scope=scope['code'], scope_name=scope['name'], href=event_href(scope['code'], event['date'], dates))
            events.append(event)

    order = {scope['code']: index for index, scope in enumerate(scopes)}
    events.sort(key=lambda event: order[event['scope']])
    events.sort(key=lambda event: event['date'], reverse=True)

    return events


def history_rows(scopes: list, events: list, parts: Optional[dict] = None) -> list:
    """
    Error rows of the published elections of every scope with analysis.

    Parameters
    ----------
    scopes : list of dict
        ``history_scopes`` rows; only those with ``analysis`` are read.
    events : list of dict
        ``history_events`` rows.
    parts : dict, optional
        ``{code: poll-errors part}`` as ``poll_error_parts`` returns; read here when not given.

    Returns
    -------
    list of dict
        ``error_rows`` of each scope with ``scope``, ``scope_name`` and ``year`` (int) added, reduced to
        ``HISTORY_COLUMNS`` plus the block columns of the scope.
    """
    rows = []
    parts = poll_error_parts(scopes) if parts is None else parts

    for scope in scopes:
        if not scope['analysis']:
            continue

        code = scope['code']
        part = parts.get(code) or {}
        blocks = list(part.get('blocks') or [])

        for row in error_rows(code, [event['date'] for event in events if event['scope'] == code], part) or []:
            row = dict(row, scope=code, scope_name=scope['name'], year=int(row['event_date'][:4]))
            rows.append({key: row.get(key) for key in HISTORY_COLUMNS + tuple(blocks)})

    return rows


def final_stretch_rows(rows: list) -> list:
    """
    The rows of ``poll-errors`` within the final stretch of their election.

    The part is published with the window (``POLL_ERRORS_PARAMS``); the pages that speak of «the last poll of each
    house before the election» keep the rows of the final stretch themselves too, whatever the part carries (Luis
    tried the part without an upper bound on 2026-11-06 and reverted it the same day). The detail of an election
    applies it to the ``polls`` part, which has every poll of the cycle (Luis, 2026-12-01).

    Parameters
    ----------
    rows : list of dict
        ``poll-errors`` rows (``history_rows`` or ``error_rows``) or ``polls`` rows of an election, with ``days``.

    Returns
    -------
    list of dict
        The rows whose ``days`` is a number within ``bundle.POLL_ERRORS_WINDOW`` (6 to 42, both included, as the
        ``drange`` the part is published with), in their order; a row without ``days`` stays out.
    """
    low, high = POLL_ERRORS_WINDOW

    return [row for row in rows if isinstance(row.get('days'), (int, float)) and low <= row['days'] <= high]


def poll_error_parts(scopes: list) -> dict:
    """
    The ``poll-errors`` part of every scope with analysis, each read once.

    Parameters
    ----------
    scopes : list of dict
        ``history_scopes`` rows.

    Returns
    -------
    dict
        ``{code: part}`` for the scopes with analysis; an unpublished part is ``{}``.
    """
    return {scope['code']: analysis_part(scope['code'], 'poll-errors') or {} for scope in scopes if scope['analysis']}


def error_blocks(scopes: list, parts: dict) -> list:
    """
    Blocks of the bullseye axes: the pair of the first analysed scope that has at least two.

    Parameters
    ----------
    scopes : list of dict
        ``history_scopes`` rows.
    parts : dict
        ``poll_error_parts`` result.

    Returns
    -------
    list of str
        The blocks of the first analysed scope with two or more (``es`` first if analysed, then catalogue
        order); the bullseye leaves out the rows of the other scopes that lack those columns. Empty when no
        scope has two blocks.
    """
    ordered = sorted((scope for scope in scopes if scope['analysis']), key=lambda scope: scope['code'] != 'es')

    for scope in ordered:
        blocks = list((parts.get(scope['code']) or {}).get('blocks') or [])

        if len(blocks) >= 2:
            return blocks

    return []


def year_range(years, today: Optional[date] = None) -> list:
    """
    Every year from the first of ``years`` to today: the options of a filter of years that also offers the years
    without elections (Luis, 2026-10-15).

    Parameters
    ----------
    years : iterable of int
        Years with an election.
    today : datetime.date, optional
        The day whose year closes the range, unless ``years`` reaches further; today in Madrid by default.

    Returns
    -------
    list of int
        The years, ascending; empty without ``years``.
    """
    years = set(years)

    if not years:
        return []

    last = (today or datetime.now(_madrid_tz()).date()).year

    return list(range(min(years), max(max(years), last) + 1))


def table_blocks(blocks: list) -> list:
    """
    The blocks in the order of the columns of a table: ``LEFT_BLOCK`` first (``split_sides``), the rest as published.
    The axes of the bullseye keep the published order.

    Parameters
    ----------
    blocks : list of str
        Blocks of the election, as published.

    Returns
    -------
    list of str
        The first two blocks with the left one first, then the others; a copy of ``blocks`` with fewer than two.
    """
    split = split_sides(blocks)

    if split is None:
        return list(blocks)

    return [split['left'], split['right']] + list(blocks[2:])


def bias_colors(blocks: list, meta: dict, parties: Catalog) -> dict:
    """
    Colour of each side of the diverging bar of «Sesgo bloques»: a positive bias favours the first block and a
    negative one the second, so each side takes the colour of its block (``block_color``).

    Parameters
    ----------
    blocks : list of str
        The two blocks of the margin, the first one first (the sign convention of ``error_blocks``).
    meta : dict
        Data of the meta part of the run (``bmaps``).
    parties : Catalog
        Party catalogue of the run.

    Returns
    -------
    dict
        ``{'pos', 'neg', 'zero'}``; ``OTHERS_COLOR`` for a missing block and for an empty bar.
    """
    return {
        'pos': block_color(blocks[0], meta, parties) if blocks else OTHERS_COLOR,
        'neg': block_color(blocks[1], meta, parties) if len(blocks) > 1 else OTHERS_COLOR,
        'zero': OTHERS_COLOR,
    }


def elecciones_context(state: dict, active: str = '/elecciones', today: Optional[date] = None) -> dict:
    """
    Template context of the list of past elections, of every scope.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``); its raw ``scope`` (before ``common_context`` resolves
        it) only preselects the scope filter.
    active : str, optional
        ``href`` of the page in the navigation.

    Returns
    -------
    dict
        The common context with ``scopes`` replaced by ``history_scopes``, plus ``events``
        (``history_events``), ``errors`` (``history_rows`` of the final stretch, ``final_stretch_rows``), ``error_blocks``
        (``error_blocks``), ``bias_colors``
        (``bias_colors`` of that pair, for the bar of «Sesgo bloques» in the table of elections),
        ``filter_events`` (``key`` ``scope:date``, ``date``, ``name``, ``scope`` and ``scope_name``),
        ``filter_pollsters`` (house names, alphabetical), ``years`` (every year from the first election to
        ``today``, ascending), ``analysis_missing`` (no scope
        has analysis), ``selected_scope`` (the raw ``scope`` when it has analysis, else ``None``),
        only with events, ``initial`` (``state``, ``scopes``,
        ``events``: ``filter_events``, ``errors``, ``error_blocks``, ``years`` and ``selected_scope``).

    Raises
    ------
    HttpError
        503 without a bundle; 404 for an unpublished scope or a missing run.
    """
    raw_scope = state['scope']
    context = common_context(state, active)
    # the page goes over every scope: read their elections and their analysis at once, not scope by scope
    codes = [row['code'] for row in site().scopes()['scopes']]
    site().warm_events(codes)
    site().warm_analysis([code for code in codes if site().events(code)], ('meta', 'poll-errors'))
    scopes = history_scopes()
    events = history_events(scopes)
    parts = poll_error_parts(scopes)
    errors = final_stretch_rows(history_rows(scopes, events, parts))
    with_analysis = {scope['code'] for scope in scopes if scope['analysis']}
    filter_events = [{'key': f"{event['scope']}:{event['date']}", 'date': event['date'], 'name': event['name'],
                      'scope': event['scope'], 'scope_name': event['scope_name'], 'href': event['href']}
                     for event in events]

    context['scopes'] = scopes
    context['events'] = events
    context['analysis_missing'] = not with_analysis
    context['errors'] = errors
    context['error_blocks'] = error_blocks(scopes, parts)
    context['filter_events'] = filter_events
    context['filter_pollsters'] = sorted({row['pollster'] for row in errors if row.get('pollster')}, key=str.casefold)
    # every year from the first election analysed to today, so the range filter also offers the years without
    # elections (Luis, 2026-10-15)
    context['years'] = year_range({row['year'] for row in errors}, today)
    # the sides of the bar of «Sesgo bloques» take the colours of the pair of blocks of the analysis; without one (no
    # analysis published yet) those of the two blocks of the run (``bmaps.vs``), which name the same margin
    pair = context['error_blocks'] or list(((context['meta'] or {}).get('bmaps') or {}).get('vs') or [])[:2]
    context['bias_colors'] = bias_colors(pair, context['meta'], context['catalog'])
    context['selected_scope'] = raw_scope if raw_scope in with_analysis else None

    if events:
        context['initial'] = {'state': context['state'], 'scopes': scopes, 'events': filter_events,
                              'errors': errors, 'error_blocks': context['error_blocks'], 'years': context['years'],
                              'selected_scope': context['selected_scope']}

    return context


def resolve_event(scope: str, date: str) -> str:
    """
    Validate an election date and check that it is published.

    Parameters
    ----------
    scope : str
        Scope code.
    date : str
        Raw ``date`` parameter.

    Returns
    -------
    str
        The validated date.

    Raises
    ------
    HttpError
        400 ``invalid date``; 404 ``event not published``.
    """
    date = check_date(date)

    if date not in site().events(scope):
        raise HttpError(404, 'event not published')

    return date


def shown_parties(params: dict) -> Optional[list]:
    """
    Parties the results table of an election shows before "Ver más", from its parameters.

    Parameters
    ----------
    params : dict
        Parameters of the election (``webapi.event_params``).

    Returns
    -------
    list of str or None
        ``parties.event`` of the parameters, or ``None`` when the election has no such list.
    """
    parties = (params.get('parties') or {}).get('event') if isinstance(params, dict) else None

    return list(parties) if isinstance(parties, (list, tuple)) else None


def mark_shown(rows: list, parties: Optional[list], limit: int = RESULTS_SHOWN) -> list:
    """
    Copy results rows marking the ones the table shows before "Ver más".

    Parameters
    ----------
    rows : list of dict
        Results rows with ``party``.
    parties : list of str or None
        Parties to show (``shown_parties``), or ``None`` to show the first rows.
    limit : int, optional
        Rows shown without a list, or when no row is in it.

    Returns
    -------
    list of dict
        Each row with ``shown``: whether its party is in ``parties`` or won a seat (a result is shown whether or
        not the model listed the party); without a list, or when no row qualifies, whether the row is among the
        first ``limit``.
    """
    wanted = set(parties) if parties is not None else set()
    shown = [row.get('party') in wanted or (row.get('seats') or 0) > 0 for row in rows]

    if parties is not None and any(shown):
        return [dict(row, shown=flag) for row, flag in zip(rows, shown)]

    return [dict(row, shown=index < limit) for index, row in enumerate(rows)]


def _by_seats_then_vote(row: dict, share: str) -> tuple:
    """Sort key of Promedios: seats and then vote, both descending; a missing figure counts as 0."""
    return -(row.get('seats') or 0), -(row.get(share) or 0)


def ranked_results(rows: list) -> list:
    """
    Results rows of a past election in the order of Promedios.

    Parameters
    ----------
    rows : list of dict
        Results rows with ``party``, ``pct`` and ``seats`` (``publish`` writes them by votes).

    Returns
    -------
    list of dict
        The same rows by seats and then by vote, both descending (a missing figure counts as 0), as the results
        table of Promedios (``promedios.result_rows``, Luis 2026-12-01); the row of the rest (``REST_PARTY``) last.
    """
    return sorted(rows, key=lambda row: (row.get('party') == REST_PARTY, *_by_seats_then_vote(row, 'pct')))


def cycle_parties(parties: list, results_rows: list, polls: list) -> list:
    """
    Columns of the polls table of a past election: the parties some poll gives, in the order of the results.

    The ``cycle`` part lists its parties in the order of the catalogue (PSOE before PP, FA near the end in 2026),
    not by vote, and with every party of the election, even those no poll gives (33 in 2026, most of them a column
    of dashes): the table, its dropdown and the browser take this list instead.

    Parameters
    ----------
    parties : list of str
        Parties of the ``cycle`` part.
    results_rows : list of dict
        Results rows of the election (``party``), already ranked (``ranked_results``).
    polls : list of dict
        Polls of the ``cycle`` part (one share per party, ``None`` when the poll does not give it, and ``seats``,
        ``{party: [min, max]}``, when it projects them).

    Returns
    -------
    list of str
        The parties some poll gives, a vote share or seats: those with a result first, in the order of the results;
        then those without one, by the mean of the shares of the polls that give them, descending, and last those
        with seats only, in the order of the part.
    """
    def shares(name):
        return [poll[name] for poll in polls if isinstance(poll.get(name), (int, float))]

    seated = {name for poll in polls for name in (poll.get('seats') or {})}
    given = [name for name in parties if shares(name) or name in seated]
    ranked = [row['party'] for row in results_rows if row.get('party') in given]
    means = {name: sum(shares(name)) / len(shares(name)) for name in given if name not in ranked and shares(name)}
    polled = sorted(means, key=lambda name: -means[name])

    return ranked + polled + [name for name in given if name not in ranked and name not in means]


def run_less_colours(meta: dict) -> dict:
    """
    Stand-in for the run meta of a scope without a published forecast, for ``block_color``: the colour of
    Izquierda and Derecha is that of their first party in the margin of the election; Otros is always grey.

    Parameters
    ----------
    meta : dict
        Meta part of the election (``blocks``: the parties of the two blocks of its ``vs``).

    Returns
    -------
    dict
        ``{'bmaps': {'vs': ..., 'blocks': {}}}``, ``vs`` the blocks of the margin of the election.
    """
    return {'bmaps': {'vs': dict(meta.get('blocks') or {}), 'blocks': {}}}


def party_blocks(names: list, params: dict, event_blocks: Optional[dict]) -> dict:
    """
    Block of each party of a past election: Izquierda, Derecha or Otros (the rest).

    Parameters
    ----------
    names : list of str
        Parties of the results.
    params : dict
        Parameters of the election (``webapi.event_params``); ``bmaps.vs`` lists the parties of its blocks.
    event_blocks : dict or None
        ``blocks`` of the event meta: the ``vs`` of the election, used when the parameters do not have both
        blocks.

    Returns
    -------
    dict
        ``{name: block}``: the block of the first source (the parameters ``vs`` when it has both Izquierda and
        Derecha, else the event meta) that lists the party; every other party goes to ``REST_BLOCK``. When
        neither source has both blocks, the parties of the blocks that exist keep theirs and the rest go to
        Otros (``event_block_rows`` then gives Otros no value).
    """
    chosen = block_map(params, event_blocks)
    owner = {party: block for block, parties in chosen.items() if block in ('Izquierda', 'Derecha')
             for party in (parties or [])}

    return {name: owner.get(name, REST_BLOCK) for name in names}


def block_map(params: dict, event_blocks: Optional[dict]) -> dict:
    """
    The map of blocks of a past election: the ``bmaps.vs`` of its parameters when it has both Izquierda and Derecha,
    else the ``blocks`` of the event meta (the rule of ``party_blocks``).

    Parameters
    ----------
    params : dict
        Parameters of the election (``webapi.event_params``).
    event_blocks : dict or None
        ``blocks`` of the event meta.

    Returns
    -------
    dict
        ``{block: [parties]}``; empty without either source.
    """
    vs = (params.get('bmaps') or {}).get('vs') if isinstance(params, dict) else None
    sources = [source for source in (vs, event_blocks) if isinstance(source, dict)]

    return next((source for source in sources if all(source.get(side) for side in ('Izquierda', 'Derecha'))),
                sources[0] if sources else {})


def event_block_rows(rows: list, blocks: dict, color: Callable) -> list:
    """
    Rows of the results table by block of a past election.

    Parameters
    ----------
    rows : list of dict
        Results rows with ``party``, ``votes``, ``pct`` and ``seats``.
    blocks : dict
        Block of each party (``party_blocks``, Izquierda or Derecha); a party without one counts toward Otros,
        through the totals of the table.
    color : callable
        ``block -> colour``.

    Returns
    -------
    list of dict
        ``{'name', 'votes', 'pct', 'seats', 'color'}`` for Izquierda, Derecha and Otros, by seats and then by vote, both
        descending, as the blocks of Promedios (``promedios.block_result_rows``; a missing figure counts as 0; Luis
        2026-12-01, until then in ``BLOCK_ORDER``), empty when no party is in Izquierda or Derecha. Izquierda and Derecha are the sums of their parties (``pct`` to 2
        decimals; ``None`` when no party has the value); Otros is the rest: ``pct`` 100 minus both, ``seats`` and
        ``votes`` those of every row minus both, and ``None`` when Izquierda or Derecha has no value.
    """
    totals = {block: {'votes': None, 'pct': None, 'seats': None} for block in BLOCK_ORDER}
    whole = {'votes': None, 'seats': None}
    assigned = False

    for row in rows:
        block = blocks.get(row.get('party'))

        for key in whole:
            if row.get(key) is not None:
                whole[key] = row[key] if whole[key] is None else whole[key] + row[key]

        if block not in ('Izquierda', 'Derecha'):
            continue

        assigned = True

        for key in ('votes', 'pct', 'seats'):
            value = row.get(key)

            if value is not None:
                totals[block][key] = value if totals[block][key] is None else totals[block][key] + value

    if not assigned:
        return []

    left, right = totals['Izquierda'], totals['Derecha']
    both = None not in (left['pct'], right['pct'])
    totals[REST_BLOCK]['pct'] = round(100 - left['pct'] - right['pct'], 2) if both else None

    for key in ('votes', 'seats'):
        both = None not in (left[key], right[key], whole[key])
        totals[REST_BLOCK][key] = whole[key] - left[key] - right[key] if both else None

    rows = [{'name': block, 'votes': totals[block]['votes'],
             'pct': None if totals[block]['pct'] is None else round(totals[block]['pct'], 2),
             'seats': totals[block]['seats'], 'color': color(block)} for block in BLOCK_ORDER]

    return sorted(rows, key=lambda row: _by_seats_then_vote(row, 'pct'))


def majority_of(n_seats) -> Optional[int]:
    """
    Absolute majority of a chamber.

    Parameters
    ----------
    n_seats : int or None
        Seats of the chamber.

    Returns
    -------
    int or None
        ``n_seats // 2 + 1``, or ``None`` when ``n_seats`` is not a positive integer.
    """
    if isinstance(n_seats, bool) or not isinstance(n_seats, int) or n_seats <= 0:
        return None

    return n_seats // 2 + 1


def split_sides(blocks: list) -> Optional[dict]:
    """
    Sides of the chart that splits the block error of the last poll of each house.

    Parameters
    ----------
    blocks : list of str
        Blocks of the election, as published.

    Returns
    -------
    dict or None
        ``{'left': block, 'right': block}`` with the first two blocks: ``LEFT_BLOCK`` goes left when it is the
        first one, otherwise the second block goes left and the first right (the notebook's deviation chart);
        ``None`` with fewer than two blocks.
    """
    if len(blocks) < 2:
        return None

    first, second = blocks[0], blocks[1]

    if first == LEFT_BLOCK:
        return {'left': first, 'right': second}

    return {'left': second, 'right': first}


def chart_parties(catalog: Catalog, *groups: list) -> list:
    """
    Parties of the browser's catalogue of the detail of an election.

    Parameters
    ----------
    catalog : Catalog
        Party catalogue of the run.
    *groups : list of str
        Lists of party names (the parties of the polls table, those of the results).

    Returns
    -------
    list of str
        Every name of the groups once: those of the run catalogue first, in its order, then the rest by
        appearance.
    """
    wanted = []

    for group in groups:
        for name in group:
            if name not in wanted:
                wanted.append(name)

    known = [name for name in catalog if name in wanted]

    return known + [name for name in wanted if name not in known]


def _horizon_value(row: dict, key: str):
    """Value of ``key`` of a backtest row from the horizon run (``key_h``) when it has one, else the nowcast."""
    value = row.get(key + '_h')

    return value if value is not None else row.get(key)


def _difference(model, official) -> Optional[float]:
    """``model - official`` rounded to 2 decimals, ``None`` when either is missing."""
    return None if model is None or official is None else round(model - official, 2)


def _block_share(parties: Optional[str], shares: dict, key: str) -> Optional[float]:
    """
    Vote of a block: the sum of the ``key`` share (``official`` or ``model``) of its parties that have one.

    The backtest adds up the seats of a block the same way (the parties the simulation lacks are ignored), so the
    vote and the seats of a row count the same parties. A name of the block has no row when it went inside another
    candidacy (``SUMAR`` in ``FA``) or did not stand, and no ``model`` when the model had no polls of it at that
    horizon.

    Parameters
    ----------
    parties : str or None
        The parties of the block as the backtest writes them (``PP+VOX``).
    shares : dict
        ``{party: shares row}`` of one horizon.
    key : str
        ``official`` or ``model``.

    Returns
    -------
    float or None
        The sum, rounded to 2 decimals; ``None`` without parties or when none of them has a value.
    """
    names = [name for name in (parties or '').split('+') if name]
    values = [(shares.get(name) or {}).get(key) for name in names]
    values = [value for value in values if value is not None]

    if not values:
        return None

    return round(sum(values), 2)


def horizon_tables(model: dict, margin: Optional[Sequence[str]] = None) -> list:
    """
    Tables of the backtest of an election, one per horizon, with the measures of the pollsters for the model.

    Parameters
    ----------
    model : dict
        Data of the ``model`` part (``horizons``, ``shares``, ``seats``, ``blocks``).
    margin : sequence of str, optional
        The two blocks of the margin of the election, in its order (``blocks`` of the polls part): the sign of
        ``error_blocks``. Without two, ``error_blocks`` is ``None``.

    Returns
    -------
    list of dict
        By horizon ascending: ``{'horizon', 'seats_valid', 'rows', 'blocks', 'error_avg', 'error_blocks'}``.
        ``seats_valid`` is ``False`` when any seats or blocks row of the horizon has it ``False`` (a case whose
        seats could not be projected). ``rows`` has the ``main`` parties of ``shares``: ``name``, ``official``,
        ``model``, ``error = model - official`` (2 decimals), ``official_seats``, ``model_seats`` (the seats
        row of the party, ``None`` without one), ``p_seats``, ``p_first`` and ``p_majority`` (the probabilities of the
        seats table of Promedios, ``None`` in a backtest written before 2026-12-02) and ``seats_lo``, ``seats_hi``, the bounds of the 95 % interval of
        the seats (``None`` when the row lacks them); ``blocks`` the ``block``, its vote ``official`` and
        ``model`` (the sum of its parties with a value, ``_block_share``) and their ``error``, ``official_seats``,
        ``model_seats``, ``seats_lo``, ``seats_hi`` (``None`` in a part published before the backtest wrote the
        intervals of the blocks), ``p_majority`` and ``majority``. The seats, their bounds and the probability
        come from the horizon run (``model_h``, ``lo95_h``, ``hi95_h``, ``model_seats_h``, ``p_majority_h``) when
        the row has them, else from the nowcast. The measures of the pollsters, with their definitions:
        ``error_avg``, the mean absolute error of the main parties weighted by their official vote (as the
        ``error_avg`` of the pollsters; not the plain mean, the MAE of the backtest), and ``error_blocks``, the
        signed error of the margin (first block minus second, model minus result); both rounded to 2 decimals,
        ``None`` without values.
    """
    tables = []

    for horizon in sorted(model.get('horizons') or []):
        shares = {row['party']: row for row in model.get('shares') or [] if row['horizon'] == horizon}
        seats = {row['party']: row for row in model.get('seats') or [] if row['horizon'] == horizon}
        rows = [
            {'name': row['party'], 'official': row['official'], 'model': row['model'],
             'error': None if row['official'] is None or row['model'] is None
             else round(row['model'] - row['official'], 2),
             'official_seats': seats.get(row['party'], {}).get('official'),
             'model_seats': _horizon_value(seats.get(row['party'], {}), 'model'),
             'seats_lo': _horizon_value(seats.get(row['party'], {}), 'lo95'),
             'seats_hi': _horizon_value(seats.get(row['party'], {}), 'hi95'),
             # the probabilities of the seats table of Promedios; a backtest before 2026-12-02 has none
             **{key: _horizon_value(seats.get(row['party'], {}), key) for key in ('p_seats', 'p_first', 'p_majority')}}
            for row in model.get('shares') or [] if row['horizon'] == horizon and row.get('main')
        ]
        blocks = []

        for row in model.get('blocks') or []:
            if row['horizon'] != horizon:
                continue

            official = _block_share(row.get('parties'), shares, 'official')
            predicted = _block_share(row.get('parties'), shares, 'model')
            blocks.append({'block': row.get('block'), 'official': official, 'model': predicted,
                           'error': _difference(predicted, official), 'official_seats': row.get('official_seats'),
                           'model_seats': _horizon_value(row, 'model_seats'),
                           'seats_lo': _horizon_value(row, 'lo95'), 'seats_hi': _horizon_value(row, 'hi95'),
                           'p_majority': _horizon_value(row, 'p_majority'), 'majority': row.get('majority')})

        # the error of the main parties weighted by their result, as `Computer` scores the pollsters (`error_avg`):
        # the model row competes with them in the table of the last polls and in /metodo/backtest (Luis, 2026-12-01)
        scored = [(abs(row['error']), row['official']) for row in rows if row['error'] is not None and row['official'] > 0]
        weight = sum(official for _, official in scored)
        by_block = {row['block']: row for row in blocks}
        pair = [by_block.get(name) or {} for name in list(margin or [])[:2]]
        error_blocks = None

        if len(pair) == 2 and all(row.get('error') is not None for row in pair):
            error_blocks = round(pair[0]['error'] - pair[1]['error'], 2)

        seats_valid = all(row.get('seats_valid') is not False
                          for part in ('seats', 'blocks') for row in model.get(part) or []
                          if row['horizon'] == horizon)
        tables.append({'horizon': horizon, 'seats_valid': seats_valid, 'rows': rows, 'blocks': blocks,
                       'error_avg': round(sum(error * official for error, official in scored) / weight, 2)
                       if weight else None,
                       'error_blocks': error_blocks})

    return tables


def curve_block_colors(blocks_map: dict, block_colors: dict, catalog: Catalog) -> dict:
    """
    Colour of each block of the poll-average curve of a past election.

    Parameters
    ----------
    blocks_map : dict
        ``{block: [parties]}`` of the curve (the blocks the page assigns to its parties).
    block_colors : dict
        ``{block: colour}`` the page already uses for its blocks (the hemicycle and the results by block).
    catalog : Catalog
        Party catalogue of the page.

    Returns
    -------
    dict
        ``{block: colour}``: the colour the page uses for the block when it has one, else the colour of the
        first party of the block (grey for a block with no parties, such as Otros), so the curve, the hemicycle
        and the results by block agree.
    """
    return {block: block_colors.get(block) or (catalog[parties[0]]['color'] if parties else OTHERS_COLOR)
            for block, parties in blocks_map.items()}


def model_last(model: dict, event_date: str) -> Optional[dict]:
    """
    What the model said at the shortest horizon of the backtest of an election.

    Parameters
    ----------
    model : dict
        Data of the ``model`` part (``horizons``, ``shares``, ``seats``, ``blocks``).
    event_date : str
        Election date, ``YYYY-MM-DD``.

    Returns
    -------
    dict or None
        ``{'horizon', 'date', 'pct', 'seats', 'seats_valid'}`` of the shortest horizon: ``date`` the day the
        model was frozen (the election minus the horizon, ISO), ``pct`` the vote of every party of ``shares``
        (``{party: model}``), ``seats`` those of every party of ``seats`` from the horizon run (``model_h``,
        else ``model``) and ``seats_valid`` whether every seats row of the horizon is valid. ``None`` without
        horizons.
    """
    horizons = sorted(model.get('horizons') or [])

    if not horizons:
        return None

    horizon = horizons[0]
    shares = [row for row in model.get('shares') or [] if row['horizon'] == horizon]
    seats = [row for row in model.get('seats') or [] if row['horizon'] == horizon]

    return {
        'horizon': horizon,
        'date': (date.fromisoformat(event_date) - timedelta(days=horizon)).isoformat(),
        'pct': {row['party']: row.get('model') for row in shares},
        'seats': {row['party']: _horizon_value(row, 'model') for row in seats},
        'seats_valid': all(row.get('seats_valid') is not False for row in seats),
    }


def fixed_rows(last: Optional[dict], results_rows: list, parties: list, colors: dict, event_date: str) -> list:
    """
    Fixed rows of the footer of the polls table of a past election: the model at its shortest horizon and the
    official result, in the vote view.

    Parameters
    ----------
    last : dict or None
        ``model_last`` of the election; ``None`` gives no rows.
    results_rows : list of dict
        Results rows (``party``, ``pct``).
    parties : list of str
        Columns of the table, in order.
    colors : dict
        Colour by party name; a party without one gets ``OTHERS_COLOR``.
    event_date : str
        Election date, ``YYYY-MM-DD``.

    Returns
    -------
    list of dict
        ``{'label', 'small', 'title', 'cells'}`` per row, the cells as in ``polls_table`` (``value`` at one
        decimal or the dash, ``leader``, ``color``): «Promedio de sondeos» (``modelo · a {h} días``, with the
        freeze day as ``title``) and «Resultado» (the election date, no ``title``).
    """
    if last is None:
        return []

    def cells(values):
        return [{'value': fmt_num(value, 1), 'leader': leader, 'color': colors.get(name, OTHERS_COLOR)}
                for name, value, leader in zip(parties, values, _leaders(values))]

    pct = {row.get('party'): row.get('pct') for row in results_rows}

    return [
        {'label': 'Promedio de sondeos', 'small': 'modelo · a {} días'.format(last['horizon']),
         'title': 'Congelado el {}: sólo los sondeos publicados hasta entonces'.format(fmt_date(last['date'])),
         'cells': cells([last['pct'].get(name) for name in parties])},
        {'label': 'Resultado', 'small': fmt_date(event_date), 'title': None,
         'cells': cells([pct.get(name) for name in parties])},
    ]


def previous_result(scope: str, date: str) -> Optional[dict]:
    """
    Official result of the published election of a scope right before another one.

    Parameters
    ----------
    scope : str
        Scope code.
    date : str
        Date of an election of the scope, ``YYYY-MM-DD``.

    Returns
    -------
    dict or None
        ``date`` (of the election before), ``pct`` and ``seats`` (``{party: value}`` of its ``results`` part, as
        published) and ``participation`` (that of its ``results`` part, ``None`` for one published before it had
        it); ``None`` when no election of the scope is published before ``date``.
    """
    before = [day for day in site().events(scope) if day < date]

    if not before:
        return None

    results = event_part(scope, max(before), 'results') or {}
    rows = results.get('rows') or []

    return {'date': max(before), 'pct': {row['party']: row.get('pct') for row in rows},
            'seats': {row['party']: row.get('seats') for row in rows},
            'participation': results.get('participation')}


def inherit_previous(previous: Optional[dict], params: dict, standing: Sequence[str] = (),
                     blocks: Optional[dict] = None) -> Optional[dict]:
    """
    The result of the election before with the lineage of the source map of this one, as the cards of Promedios
    compare (``inherited_results``): a party that absorbs others through a nationwide ``agg`` rule of its ``smap``
    compares with its own result plus theirs (FA with SUMAR, PP with UPN), unless a source stands on its own in this
    election (``parties.event`` or ``standing``: Cs in 2023, absorbed by PP in the source map, still had its list).

    Parameters
    ----------
    previous : dict or None
        ``previous_result`` of the election.
    params : dict
        Parameters of the election (``event_params``: ``smap``, ``parties``).
    standing : sequence of str, optional
        Parties with a result in the election: never summed into another.
    blocks : dict, optional
        The map of blocks of the election (``block_map``): with both Izquierda and Derecha, ``blocks`` of the
        result is the election before regrouped by it (``lineage_blocks``, as Promedios: a previous party goes to
        the block of the party that inherits it).

    Returns
    -------
    dict or None
        A copy of ``previous`` whose ``pct`` and ``seats`` carry the sums of the parties that inherit, plus
        ``inherited`` (``{party: [the parties summed]}``, only for those that inherit) and ``blocks``
        (``{block: {'pct', 'seats'}}``, empty without both sides in ``blocks``); ``None`` without an election
        before.
    """
    if not previous:
        return previous

    names = [name for name in previous.get('pct') or {} if name != REST_PARTY]
    results = {'parties': {name: {'pct': previous['pct'].get(name), 'seats': (previous.get('seats') or {}).get(name)}
                           for name in names}}
    simulated = list((params.get('parties') or {}).get('event') or []) + [name for name in standing if name != REST_PARTY]
    meta = {'parties': [{'name': name} for name in dict.fromkeys(simulated)],
            'smap': params.get('smap') or {}, 'bmaps': {'vs': dict(blocks or {})}}
    lineage = inherited_results(results, meta)
    parties = lineage['parties']
    inherited = {name: list(value['inherited']) for name, value in parties.items() if value.get('inherited')}

    return dict(previous, pct=dict(previous['pct'], **{name: parties[name]['pct'] for name in inherited}),
                seats=dict(previous.get('seats') or {}, **{name: parties[name]['seats'] for name in inherited}),
                inherited=inherited, blocks=dict(lineage.get('blocks') or {}))


def previous_label(previous: Optional[dict], date: str) -> Optional[str]:
    """
    The header of the columns of change: ``'vs 2023'``, or ``'vs abr 2019'`` when both elections are of the same year.

    Parameters
    ----------
    previous : dict or None
        ``previous_result`` of the election.
    date : str
        Date of the election, ``YYYY-MM-DD``.

    Returns
    -------
    str or None
        The label; ``None`` without an election before.
    """
    if not previous:
        return None

    year, month = previous['date'][:4], int(previous['date'][5:7])

    return 'vs {}'.format(year if year != date[:4] else '{} {}'.format(MONTHS[month - 1], year))


def with_changes(rows: list, previous: Optional[dict]) -> list:
    """
    The results of an election with their change against the election before.

    Parameters
    ----------
    rows : list of dict
        Rows of the results table (``party``, ``pct``, ``seats``).
    previous : dict or None
        ``previous_result`` of the election, after ``inherit_previous``.

    Returns
    -------
    list of dict
        Copies of ``rows`` with ``pct_change`` (points), ``seats_change`` and ``prev_from`` (the parties of the
        election before the change sums, when it is not the party's own result): the difference with the party of
        the same name or with what it inherits; ``None`` for a party new in this election, for the rest of the
        candidacies (its make-up changes from one election to the next) and without an election before.
    """
    pct = (previous or {}).get('pct') or {}
    seats = (previous or {}).get('seats') or {}
    inherited = (previous or {}).get('inherited') or {}
    out = []

    for row in rows:
        name = row['party']
        known = name != REST_PARTY and pct.get(name) is not None
        out.append(dict(row,
                        pct_change=row['pct'] - pct[name] if known and row.get('pct') is not None else None,
                        seats_change=(row['seats'] - seats[name] if known and row.get('seats') is not None
                                      and seats.get(name) is not None else None),
                        prev_from=inherited.get(name) if known else None))

    return out


def with_block_changes(rows: list, previous: Optional[dict]) -> list:
    """
    The results by block of an election with their change against the election before, regrouped by this one's
    blocks (``inherit_previous``).

    Parameters
    ----------
    rows : list of dict
        ``event_block_rows`` (``name``, ``pct``, ``seats``).
    previous : dict or None
        ``inherit_previous`` of the election, with its ``blocks``.

    Returns
    -------
    list of dict
        Copies of ``rows`` with ``pct_change`` and ``seats_change`` (``None`` where either side has no value).
    """
    before = (previous or {}).get('blocks') or {}
    out = []

    for row in rows:
        prev = before.get(row['name']) or {}
        out.append(dict(row,
                        pct_change=None if row.get('pct') is None or prev.get('pct') is None
                        else round(row['pct'] - prev['pct'], 2),
                        seats_change=None if row.get('seats') is None or prev.get('seats') is None
                        else row['seats'] - prev['seats']))

    return out


def block_composition(results_rows: list, blocks_of: dict) -> dict:
    """
    The parties of each block in the election, for the caption of the table of results by block: the text of the
    line Promedios writes under it (``promedios.block_members``).

    Parameters
    ----------
    results_rows : list of dict
        Rows of the results table, in its order (``party``, ``pct``).
    blocks_of : dict
        ``party_blocks`` of the election.

    Returns
    -------
    dict
        ``{'Izquierda': 'PSOE + FA + UP', 'Derecha': …}``: the parties of the block that stood (with a vote), in
        the order of the table, joined with « + »; Otros is left out, as in Promedios (it goes without saying),
        and so is a block without parties.
    """
    members = {}

    for row in results_rows:
        block = blocks_of.get(row['party'])

        if block in ('Izquierda', 'Derecha') and row.get('pct'):
            members.setdefault(block, []).append(row['party'])

    return {block: ' + '.join(members[block]) for block in ('Izquierda', 'Derecha') if block in members}


def election_bar(scope: str, date: str, n_seats: Optional[int], sections: Sequence[str], scopes: list) -> dict:
    """
    The event bar of the detail of a past election, as the one of Promedios (``_event_bar.html``): its name, date and
    chamber over the index of its sections, without the line of the run.

    Parameters
    ----------
    scope : str
        Scope code.
    date : str
        Election date, ``YYYY-MM-DD``.
    n_seats : int or None
        Seats of the chamber in the official result.
    sections : sequence of str
        Ids of ``ELECTION_SECTIONS`` the page renders.
    scopes : list of dict
        Rows of ``published_scopes()`` (the name of a regional scope).

    Returns
    -------
    dict
        ``title`` (``event_title``), ``date``, ``days_text`` (``None``: the election is past), ``chamber``
        (``chamber_text`` with ``n_seats``), ``run_at`` and ``n_polls`` (``None``: the bar has no line of the run)
        and ``sections`` (``{'id', 'label', 'href'}`` of each section rendered, ``href`` its anchor), in page order.
    """
    return {
        'title': event_title(scope, scopes),
        'date': date,
        'days_text': None,
        'chamber': chamber_text(scope, {'n_seats': n_seats}),
        'run_at': None,
        'n_polls': None,
        'sections': [{'id': key, 'label': label, 'href': '#' + key} for key, label in ELECTION_SECTIONS if key in sections],
    }


def summary_kpis(event: dict, blocks: Sequence[str]) -> list:
    """
    The figures of the polls of an election, in the grey boxes on top of its page: how many polls and pollsters
    in the whole cycle, and the mean errors against the official result of the polls of the final stretch (6 to 42
    days before the vote, as the charts of the page), as published (``ERROR_DIGITS`` decimals, as the rest of the
    page). «Error de bloques» is the mean of the block errors without sign (``error_blocks_abs``) and «Sesgo
    bloques» that with sign (``error_blocks``), so polls that err to opposite sides cancel out only in the second.

    Parameters
    ----------
    event : dict
        The meta of the election with its ``summary`` (``error_avg``, ``error_blocks``, ``error_blocks_abs``; a meta
        published before ``error_blocks_abs`` leaves «Error de bloques» empty).
    blocks : sequence of str
        The blocks of the margin, the first one first (the sign of «Sesgo bloques»).

    Returns
    -------
    list of dict
        KPI rows of ``_macros.kpis`` (``label``, ``value``, ``unit``, ``support``, ``ok`` and ``color``).
    """
    summary = event.get('summary') or {}
    bias = summary.get('error_blocks')
    first = blocks[0] if blocks else 'el primer bloque'
    second = blocks[1] if len(blocks) > 1 else 'el segundo'
    lean = None if _is_missing(bias) or bias == 0 else 'más margen a {} del que hubo'.format(first if bias > 0 else second)
    rows = [
        {'label': 'Sondeos', 'value': fmt_int(event.get('n_polls')), 'unit': '', 'support': 'de todo el ciclo'},
        {'label': 'Encuestadoras', 'value': fmt_int(event.get('n_pollsters')), 'unit': '', 'support': None},
        {'label': 'Error medio', 'value': fmt_num(summary.get('error_avg'), ERROR_DIGITS), 'unit': '',
         'support': 'puntos por partido'},
        {'label': 'Error de bloques', 'value': fmt_num(summary.get('error_blocks_abs'), ERROR_DIGITS), 'unit': '',
         'support': 'puntos de margen'},
        {'label': 'Sesgo bloques', 'value': fmt_num(bias, ERROR_DIGITS), 'unit': '', 'support': lean},
    ]

    return [dict(row, ok=False, color=None) for row in rows]


def election_cards(results_rows: list) -> list:
    """
    The party cards of a past election, as those of Promedios: every party the results table shows, with its
    official seats and vote, their changes against the election before and, drawn by the browser, the trend of its
    poll average over the last year before the vote.

    Parameters
    ----------
    results_rows : list of dict
        ``results_rows`` of the page (``with_changes``: ranked by seats and then by vote, ``shown`` marked).

    Returns
    -------
    list of dict
        One card per shown party but the rest (``-``), in the order of the table: ``name``, ``fullname``,
        ``color``, ``rank`` (1-based), ``seats``, ``pct``, ``delta_seats``, ``delta_pct`` and ``prev_from`` (the
        parties it is compared with, ``None`` when it is itself).
    """
    rows = [row for row in results_rows if row.get('shown') and row['party'] != REST_PARTY]

    return [{'name': row['party'], 'fullname': row['fullname'], 'color': row['color'], 'rank': index + 1,
             'seats': row.get('seats'), 'pct': row.get('pct'), 'delta_seats': row.get('seats_change'),
             'delta_pct': row.get('pct_change'), 'prev_from': row.get('prev_from')}
            for index, row in enumerate(rows)]


def participation_kpis(current: Optional[dict], previous: Optional[dict] = None) -> list:
    """
    The boxes of the participation at the top of the page of an election: the turnout, the voters, the abstention,
    the census, the blank and the invalid votes. The turnout, the voters and the census carry their change against
    the election before (Luis, 2026-12-03: the census is said once, in its box, and not again under the voters).

    Parameters
    ----------
    current : dict or None
        ``participation`` of the ``results`` part of the election.
    previous : dict or None
        ``previous_result`` of the election: its ``participation`` gives the change of the turnout, of the voters
        and of the census («Cómo leerlo» names the election).

    Returns
    -------
    list of dict
        KPI rows of ``_macros.kpis`` (``label``, ``value``, ``unit``, ``support``, ``ok`` and ``color``), the
        counts in full and the shares with ``TURNOUT_DIGITS``; empty without the participation of the election.
    """
    if not current:
        return []

    before = (previous or {}).get('participation') or {}

    def change(key, digits, unit):
        """The change of a figure against the election before (the subtitle of the card names it), or ``None``."""
        if current.get(key) is None or before.get(key) is None:
            return None
        return '{} {}'.format(delta_text(current[key] - before[key], digits), unit)

    turnout = current.get('turnout')
    abstention = None if turnout is None else 100 - turnout
    pct = lambda x: fmt_num(x, TURNOUT_DIGITS)
    rows = [
        {'label': 'Participación', 'value': pct(turnout), 'unit': '%' if turnout is not None else '',
         'support': change('turnout', TURNOUT_DIGITS, 'puntos')},
        {'label': 'Votantes', 'value': fmt_int(current.get('voters')), 'unit': '',
         'support': change('voters', 0, 'votantes')},
        {'label': 'Abstención', 'value': fmt_int(current.get('abstentions')), 'unit': '',
         'support': '{}% del censo'.format(pct(abstention)) if abstention is not None else None},
        {'label': 'Censo', 'value': fmt_int(current.get('registered')), 'unit': '',
         'support': change('registered', 0, 'electores')},
        {'label': 'En blanco', 'value': fmt_int(current.get('blank')), 'unit': '',
         'support': '{}% de los votos válidos'.format(pct(current['blank_pct']))
         if current.get('blank_pct') is not None else None},
        {'label': 'Nulos', 'value': fmt_int(current.get('invalid')), 'unit': '',
         'support': '{}% de los votantes'.format(pct(current['invalid_pct']))
         if current.get('invalid_pct') is not None else None},
    ]

    return [dict(row, ok=False, color=None) for row in rows]


def territory_table(districts: Optional[dict], results_rows: list) -> Optional[dict]:
    """
    The table of «Resultado por territorio» as the server draws it: the seats of each party in each district.

    Parameters
    ----------
    districts : dict or None
        Data of the ``districts`` part of the election.
    results_rows : list of dict
        Rows of the results table (``party``, ``seats``): the TOTAL row.

    Returns
    -------
    dict or None
        ``parties`` (the columns of the part, by seats and then votes of the whole scope), ``rows`` (``id``,
        ``name``, ``seats`` and ``cells``, the seats of each party or ``None`` where it won none, by name) and
        ``total`` (``seats`` and ``cells`` of the whole scope); ``None`` without the part or with fewer than two
        districts.
    """
    regions = (districts or {}).get('regions') or []

    if len(regions) < 2:
        return None

    parties = list(districts.get('parties') or [])
    seats = {(row['region_id'], row['name']): row.get('seats') for row in districts.get('rows') or []}
    whole = {row['party']: row.get('seats') for row in results_rows}

    return {
        'parties': parties,
        'rows': [{'id': region['id'], 'name': region['name'], 'seats': region.get('seats'),
                  'cells': [seats.get((region['id'], name)) or None for name in parties]}
                 for region in sorted(regions, key=lambda region: _sort_name(region['name']))],
        'total': {'seats': sum(region.get('seats') or 0 for region in regions),
                  'cells': [whole.get(name) or None for name in parties]},
    }


def territory_data(districts: Optional[dict], results_rows: list, participation: Optional[dict]) -> Optional[dict]:
    """
    What the browser needs to redraw «Resultado por territorio» by community, by vote and by participation, in
    the shape the territory table of Promedios reads (``territory.js``).

    Parameters
    ----------
    districts : dict or None
        Data of the ``districts`` part.
    results_rows : list of dict
        Rows of the results table (``party``, ``pct``, ``seats``).
    participation : dict or None
        ``participation`` of the ``results`` part: the TOTAL row of the participation view.

    Returns
    -------
    dict or None
        ``districts`` (``parties``, ``regions`` and the ``rows`` of the parties of the columns only), ``scenario``
        (``parties`` and, by district and for the whole scope (``region_id`` 0), the ``seats`` of each),
        ``summary`` (``parties`` with the ``pct`` of the whole scope) and ``participation``; ``None`` without two
        districts.
    """
    regions = (districts or {}).get('regions') or []

    if len(regions) < 2:
        return None

    parties = list(districts.get('parties') or [])
    rows = [row for row in districts.get('rows') or [] if row['name'] in parties]
    seats = {(row['region_id'], row['name']): row.get('seats') or 0 for row in rows}
    whole = {row['party']: row for row in results_rows}

    return {
        'districts': {'parties': parties, 'regions': regions,
                      'rows': [{key: row.get(key) for key in ('region_id', 'name', 'pct', 'seats')} for row in rows]},
        'scenario': {'parties': parties,
                     'rows': [{'region_id': 0, 'seats': [(whole.get(name) or {}).get('seats') or 0 for name in parties]}]
                     + [{'region_id': region['id'], 'seats': [seats.get((region['id'], name), 0) for name in parties]}
                        for region in regions]},
        'summary': {'parties': [{'name': name, 'pct': (whole.get(name) or {}).get('pct')} for name in parties]},
        'participation': participation,
    }


def model_district_tables(part: Optional[dict], horizons: Optional[Sequence] = None) -> list:
    """
    The tables of «El modelo, provincia a provincia»: the seats the model gave each party in each district at
    each horizon, against the official ones.

    Parameters
    ----------
    part : dict or None
        Data of the ``model-districts`` part.
    horizons : sequence of int, optional
        The horizons to keep, in their order (those of «Lo que dijo el modelo»); all of the part by default.

    Returns
    -------
    list of dict
        One per horizon with two districts or more: ``horizon``, ``parties`` (every party with an official or a
        model seat in some district, by official and then model seats of the whole scope), ``rows`` (``id``,
        ``name``, ``seats`` (official), ``misses`` (seats in another party: half the sum of the absolute
        differences) and ``cells`` (``model``, ``official`` and ``miss`` of each party), by name), ``n_regions``,
        ``exact`` (districts without a miss), ``misplaced`` (the sum of ``misses``) and ``n_seats``. A party
        missing from a district in the part had neither 1% nor a seat there in the result or in the model: 0
        and 0.
    """
    rows = (part or {}).get('rows') or []
    wanted = list(horizons) if horizons is not None else list((part or {}).get('horizons') or [])
    tables = []

    for horizon in wanted:
        cut = [row for row in rows if row.get('horizon') == horizon]
        regions = {row['region']: row['region_name'] for row in cut}

        if len(regions) < 2:
            continue

        official = {}
        model = {}

        for row in cut:
            official[row['party']] = official.get(row['party'], 0) + (row.get('official_seats') or 0)
            model[row['party']] = model.get(row['party'], 0) + (row.get('model_seats') or 0)

        parties = sorted((name for name in official if official[name] or model[name]),
                         key=lambda name: (-official[name], -model[name]))
        cells = {(row['region'], row['party']): row for row in cut}
        table_rows = []

        for region_id, name in sorted(regions.items(), key=lambda item: _sort_name(item[1])):
            line = []

            for party in parties:
                row = cells.get((region_id, party)) or {}
                said, got = row.get('model_seats') or 0, row.get('official_seats') or 0
                line.append({'model': said, 'official': got, 'miss': said != got})

            misses = sum(abs(cell['model'] - cell['official']) for cell in line) // 2
            table_rows.append({'id': region_id, 'name': name, 'seats': sum(cell['official'] for cell in line),
                               'misses': misses, 'cells': line})

        tables.append({'horizon': int(horizon), 'parties': parties, 'rows': table_rows, 'n_regions': len(table_rows),
                       'exact': sum(1 for row in table_rows if not row['misses']),
                       'misplaced': sum(row['misses'] for row in table_rows),
                       'n_seats': sum(row['seats'] for row in table_rows)})

    return tables


def result_title(meta: dict, date: str) -> str:
    """
    Name of a past election in its link previews.

    Parameters
    ----------
    meta : dict
        Data of its ``meta`` part.
    date : str
        Its date, ``YYYY-MM-DD``.

    Returns
    -------
    str
        Its ``name``, or ``'Elección del 23 jul 2023'`` without one.
    """
    return meta.get('name') or 'Elección del ' + fmt_date(date)


def result_preview(title: str, date: str, rows: list, previous: Optional[dict], host: str) -> dict:
    """
    What the link previews of a past election say, as plain data: its image and its description.

    It has the shape of the preview of a poll (``sondeos.preview_of``), so the same card draws both
    (``images.poll_card``): the official result where the poll has its estimate, the change against the previous
    election where the poll has the change against the previous delivery of its house.

    Parameters
    ----------
    title : str
        Name of the election (``result_title``).
    date : str
        Its date, ``YYYY-MM-DD``.
    rows : list of dict
        Its result as published, a row per candidacy (``party``, ``pct``, ``seats``, ``color``).
    previous : dict or None
        ``previous_result`` of the election; ``None`` for the first one of its scope.
    host : str
        Host of the site (``'demoscopio.es'``), for the footnote.

    Returns
    -------
    dict
        ``title``; ``subtitle`` (``'Resultado oficial del 23 jul 2023'``, followed by ``' · Cambio frente a la
        elección anterior (10 nov 2019)'`` when a shown party has a change); ``rows`` (the ``PREVIEW_ROWS`` parties
        with most vote, by vote, without ``REST_PARTY`` nor the rows without a share: ``name``, ``color``, ``value``,
        ``share`` (``fmt_pct``), ``change`` (``preview_change`` of the share minus the one of the same party in the
        previous election, in points with one decimal; ``None`` for a party that is not in it) and ``seats`` (the
        seats won as a text, or ``None``)); ``has_seats`` (whether a shown party has seats published); ``more``
        (``'y 5 partidos más con escaño en demoscopio.es'``: the parties with a seat that are not shown, ``None``
        without any); ``alt`` (the text alternative of the image: the title, the date and the shares shown);
        ``description`` (the description of the page: the title and the shares shown that fit whole, each with its
        seats, the word only on the first one, ``with_figures``; ``None`` without rows) and ``version``
        (``preview_version`` of what is drawn: the title, the subtitle, the rows and the footnote).
    """
    parties = sorted((row for row in rows if row.get('party') != REST_PARTY and not _is_missing(row.get('pct'))),
                     key=lambda row: -row['pct'])
    before = (previous or {}).get('pct') or {}
    shown, figures, worded = [], [], False

    for row in parties[:PREVIEW_ROWS]:
        earlier = before.get(row['party'])
        change = None if _is_missing(earlier) else preview_change(round(row['pct'] - earlier, 1))
        seats = None if _is_missing(row.get('seats')) else str(int(row['seats']))
        shown.append({'name': row['party'], 'color': row.get('color'), 'value': row['pct'],
                      'share': fmt_pct(row['pct']), 'change': change, 'seats': seats})
        figure = '{} {}'.format(row['party'], shown[-1]['share'])

        if seats is not None:
            # the word once: the figures that follow are read like the first one
            figure += ' ({})'.format(seats if worded else seats + (' escaño' if seats == '1' else ' escaños'))
            worded = True

        figures.append(figure)

    names = {row['name'] for row in shown}
    left = sum(1 for row in parties
               if row['party'] not in names and not _is_missing(row.get('seats')) and row['seats'] > 0)
    more = None

    if left:
        more = 'y {} con escaño'.format('1 partido más' if left == 1 else f'{left} partidos más') \
            + (f' en {host}' if host else '')

    day = fmt_date(date)
    subtitle = 'Resultado oficial del {}'.format(day)

    if any(row['change'] for row in shown):
        subtitle += ' · Cambio frente a la elección anterior ({})'.format(fmt_date(previous['date']))

    shares = ', '.join('{} {}'.format(row['name'], row['share']) for row in shown)
    drawn = {'title': title, 'subtitle': subtitle, 'rows': shown, 'more': more}

    return dict(drawn, has_seats=any(row['seats'] is not None for row in shown),
                alt='{}, resultado oficial del {}{}.'.format(title, day, ': ' + shares if shares else ''),
                description=with_figures(title + ': ', figures) if figures else None,
                version=preview_version(drawn))


def event_common(state: dict, active: Optional[str]) -> dict:
    """
    Common context of the detail of a past election.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).
    active : str or None
        ``href`` of the page in the navigation.

    Returns
    -------
    dict
        ``common_context`` of the scope; of the national scope, with its latest run, for a scope without a
        published forecast (just voted, or with too few polls), which still has the detail of its elections.
    """
    has_run = state['scope'] in site().manifest_data()['scopes']

    return common_context(state if has_run else dict(state, scope=NATIONAL_SCOPE, run=None), active)


def event_preview(state: dict, date: str) -> dict:
    """
    What the link previews of a published past election say.

    It reads the catalogue of the run, the ``meta`` and the ``results`` parts of the election and the result of the
    election before, nothing else of what its page needs.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``), the scope taken from the route.
    date : str
        Raw date of the election, validated by ``resolve_event``.

    Returns
    -------
    dict
        See ``result_preview``; the same data as ``eleccion_context(...)['preview']`` for the same state.

    Raises
    ------
    HttpError
        400 for an invalid date; 404 ``event not published``; those of ``common_context``.
    """
    scope = state['scope']
    date = resolve_event(scope, date)
    meta = event_part(scope, date, 'meta')

    if meta is None:
        raise HttpError(404, 'event not published')

    context = event_common(state, None)
    catalog = context['catalog']
    results = event_part(scope, date, 'results') or {}
    rows = [{'party': row['party'], 'pct': row.get('pct'), 'seats': row.get('seats'),
             'color': catalog[row['party']]['color']} for row in results.get('rows') or []]

    # the change against the election before with the lineage of this one, as the results table of the page
    previous = inherit_previous(previous_result(scope, date), event_params(scope, date), [row['party'] for row in rows])

    return result_preview(result_title(meta, date), date, rows, previous, context['site_host'])


def latest_event_preview(scope: str, date: str) -> Optional[dict]:
    """
    What the image of a past election says with the latest published run of its scope, which is what its address
    draws whatever run a page pins.

    Parameters
    ----------
    scope : str
        Scope code (already resolved).
    date : str
        Date of the election.

    Returns
    -------
    dict or None
        See ``result_preview``; ``None`` when the election is not published (its image answers 404).

    Raises
    ------
    HttpError
        Any error of ``event_preview`` other than a 404.
    """
    try:
        return event_preview(parse_state({}, scope), date)
    except HttpError as error:
        if error.status == 404:
            return None

        raise


def eleccion_context(state: dict, date: str, active: str = '/elecciones') -> dict:
    """
    Template context of the detail of a past election.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).
    date : str
        Raw ``date`` parameter, validated by ``resolve_event``.
    active : str, optional
        ``href`` of the page in the navigation.

    Returns
    -------
    dict
        The common context plus ``event`` (its ``meta``), ``results_rows`` (``ranked_results``: by seats and
        then by vote, as Promedios, with the ``fullname`` and ``color`` of the run catalogue, or the fallback of an unknown party, and ``shown``:
        ``mark_shown`` with the ``parties.event`` of the election in ``data/params.json`` plus every party with a
        seat, else the first ``RESULTS_SHOWN``), ``results_hidden`` (the rows not shown, behind "Ver más"),
        ``block_result_rows`` (``event_block_rows``: the results by block, ``party_blocks`` from the parameters,
        the event meta and the run catalogue, coloured by ``block_color``, by seats and then by vote; empty when no
        party is in Izquierda or Derecha), ``n_seats``,
        ``last_rows`` (``last_poll_rows`` of ``poll_rows``: the last poll of each pollster in the final stretch,
        from the smallest block error),
        ``last_table_rows`` (``with_model_row``: the same rows with the model among them, scored at its shortest
        horizon; the table only, the charts keep ``last_rows``),
        ``poll_rows`` (the polls of the ``polls`` part between 6 and 42 days before the election,
        ``final_stretch_rows``; they also feed the histogram), ``has_polls`` (whether the part has any poll, of
        whatever date), ``blocks`` (as published: the axes of the bullseye), ``table_blocks`` (``table_blocks``: the
        columns of the last-poll table, the left block first), ``bias_colors`` (``bias_colors``: the sides of the
        bar of «Sesgo bloques»), ``split_blocks`` (``split_sides``: the block of each side of the chart that
        splits the error of the last polls, ``None`` without two blocks), ``horizon_tables`` (with the margin of
        ``blocks``), ``model_block_colors`` (``{block: colour}`` of the blocks of those tables, for their seat
        ranges: the colour the page uses for the block), ``has_model``, ``analysed`` (``featured`` of the meta:
        the election feeds the ratings and the
        backtest; a meta published before it carried the flag counts as analysed),
        ``has_series`` (whether the ``series`` part is published), ``series_horizon`` (the horizon of the
        series, else of the shortest horizon of the model), ``series_blocks`` (the blocks of the curve: those
        of ``party_blocks`` over the parties of the series, the table and the results, the same assignment the
        hemicycle uses; Otros has no parties, so its list is empty and it is the rest up to 100), ``model_last`` (``model_last``), ``fixed_rows`` (``fixed_rows``: the model and the
        result at the foot of the polls table), ``csv_links`` (the model ones only with a backtest, the series
        one only when published), the keys of the "Todas las encuestas" table of
        Promedios drawn from the ``cycle`` part (``has_cycle``, ``table``, ``table_parties``, ``table_total``,
        ``has_seats``, ``months``, ``pollsters`` and ``csv_href``; ``has_cycle`` is false for an election
        published before the part existed, and the table then gives way to a notice), ``key_dates`` (``key_dates``
        of the parameters of the election: the marks of the chart of the average) and ``initial`` (``state``,
        ``meta``, ``results`` (``n_seats``, ``majority`` (``majority_of``), ``rows`` (``name``, ``seats`` and
        ``pct`` of each party, as published) and ``blocks`` (``name`` and ``seats`` of each block) for the
        hemicycle), ``result`` (``date`` and ``values``, the ``pct`` of every party with one: the official
        result the series chart marks), ``model_last``, ``inks`` (text colour over the colour of each party
        and block, for the legend pills), ``last`` (``LAST_KEYS`` and the signed error of each block of every
        last poll, for the bars, the split by block and the bullseye), ``model_point`` (the model row of
        ``last_table_rows`` with the same keys, the highlighted point of the bullseye; ``None`` without a model),
        ``blocks``, ``split`` (``split_blocks``),
        ``block_colors`` (``{block: colour}`` of the error blocks and of the result blocks, from the run's
        ``bmaps``, ``block_color``, plus the blocks of the curve, ``curve_block_colors``, so the curve is painted
        like the hemicycle), ``poll_errors`` (``error_avg`` and ``error_blocks_abs`` of each poll, for
        the error histogram), ``catalog`` (``parties`` of the table, of the results and of the series,
        ``chart_parties``, plus ``bmaps`` (``main`` of the meta and the ``blocks`` of the curve), for the
        browser's catalogue), ``key_dates``, with the series, ``series`` (rounded to two decimals,
        ``round_series``) and, with the cycle, ``polls`` (``chart_polls``)), and ``preview`` (``result_preview``:
        what the link previews of the page say, its image and its description), ``previous`` (``date`` and
        ``href`` of the published election before, ``None`` for the first one), ``has_changes`` (whether some
        row of ``results_rows`` has its ``pct_change``, ``with_changes``), ``participation``
        (``participation_kpis``) and ``participation_compared`` (whether the election before has its
        participation), ``territory`` and ``territory_levels`` (``territory_table`` of the ``districts`` part and
        whether it can be grouped by community) and ``model_districts`` (``model_district_tables`` of the
        ``model-districts`` part at the horizons of ``horizon_tables``), ``event_bar`` (``election_bar``, with the
        ``ELECTION_SECTIONS`` the page renders) and ``show_event_bar`` (``True``: ``base.html`` draws the bar),
        ``summary_kpis`` (``summary_kpis``) and ``cards`` (``election_cards``), the top of the page as Promedios,
        ``provisional`` (whether the scrutiny is provisional, ``scrutiny`` of the parameters: then the participation
        is not compared with the election before); with
        the ``districts`` part, ``initial['territory']`` (``territory_data``).

    Raises
    ------
    HttpError
        400 for an invalid date; 404 for an unpublished election, scope or missing run; 503 without a bundle.
        A scope without a published forecast (just voted, or with too few polls) still has the detail of its
        elections: the common part of the page (party catalogue, footer, menus and ``state``) is then the
        national run's, and Izquierda and Derecha take the colour of their first party in the election (the two
        of its margin, ``blocks`` of the meta); Otros is always grey.
    """
    scope = state['scope']
    has_run = scope in site().manifest_data()['scopes']
    context = event_common(state, active)
    full = context['state']
    date = resolve_event(scope, date)
    meta = event_part(scope, date, 'meta')

    if meta is None:
        raise HttpError(404, 'event not published')

    polls = event_part(scope, date, 'polls') or {}
    cycle = event_part(scope, date, 'cycle')
    results = event_part(scope, date, 'results') or {}
    model = event_part(scope, date, 'model') or {}
    series = event_part(scope, date, 'series')
    districts = event_part(scope, date, 'districts')
    model_districts = event_part(scope, date, 'model-districts')
    params = event_params(scope, date)
    # the election before, with the lineage of this one's source map (FA with SUMAR), as Promedios compares
    previous = inherit_previous(previous_result(scope, date), params,
                                [row['party'] for row in results.get('rows') or []], block_map(params, meta.get('blocks')))
    has_model = bool(meta.get('has_model'))
    has_series = series is not None
    last = model_last(model, date) if has_model else None
    series_horizon = (series or {}).get('horizon') or (last or {}).get('horizon')
    blocks = list(polls.get('blocks') or meta.get('blocks') or [])
    # the polls of the final stretch only, as /elecciones and the profile: a poll of months before is no error
    poll_rows = final_stretch_rows(with_abs(polls.get('rows') or []))
    last_rows = last_poll_rows(poll_rows)
    catalog = context['catalog']
    results_rows = with_changes(mark_shown(ranked_results([
        {'party': row['party'], 'fullname': catalog[row['party']]['fullname'],
         'color': catalog[row['party']]['color'], 'votes': row.get('votes'), 'pct': row.get('pct'),
         'seats': row.get('seats')}
        for row in results.get('rows') or []
    ]), shown_parties(params)), previous)
    blocks_of = party_blocks([row['party'] for row in results_rows], params, meta.get('blocks'))
    colour_meta = context['meta'] if has_run else run_less_colours(meta)
    block_rows = with_block_changes(
        event_block_rows(results_rows, blocks_of, lambda block: block_color(block, colour_meta, catalog)), previous)
    links = [
        {'label': label.format(h=series_horizon), 'href': api_url(scope, name, fmt='csv', kind='event', date=date, table=table)}
        for name, table, label, needs in EVENT_CSV
        if needs is None or (needs == 'model' and has_model) or (needs == 'series' and has_series)
        or (needs == 'districts' and districts is not None) or (needs == 'model-districts' and model_districts is not None)
    ]

    summary = dict(meta.get('summary') or {})
    cycle_polls = (cycle or {}).get('polls') or []
    table_parties = cycle_parties(list((cycle or {}).get('parties') or []), results_rows, cycle_polls)

    if cycle is not None:
        # the browser draws the table again in this order (the dropdown of parties and its data)
        cycle = dict(cycle, parties=table_parties)

    colors = {name: catalog[name]['color'] for name in table_parties}
    n_seats = results.get('n_seats')
    split = split_sides(blocks)
    parties = chart_parties(catalog, table_parties, [row['party'] for row in results_rows],
                            list((series or {}).get('parties') or []))
    # the blocks of the curve: the assignment of the hemicycle and the results by block, over every party drawn
    curve_blocks = party_blocks(parties, params, meta.get('blocks'))
    # Otros is listed empty: the browser draws it as the rest of the other two, whatever their parties
    blocks_map = {block: [] for block in BLOCK_ORDER}

    for name in parties:
        if curve_blocks.get(name) in ('Izquierda', 'Derecha'):
            blocks_map[curve_blocks[name]].append(name)

    block_colors = {block: block_color(block, colour_meta, catalog) for block in blocks} \
        | {row['name']: row['color'] for row in block_rows}
    curve_colors = curve_block_colors(blocks_map, block_colors, catalog)
    context['event'] = dict(meta, summary=summary)
    context['results_rows'] = results_rows
    context['results_hidden'] = sum(1 for row in results_rows if not row['shown'])
    context['majority'] = majority_of(n_seats)
    context['block_result_rows'] = block_rows
    context['block_members'] = block_composition(results_rows, blocks_of)
    context['has_block_changes'] = any(row['pct_change'] is not None for row in block_rows)
    context['n_seats'] = n_seats
    context['last_rows'] = last_rows
    context['poll_rows'] = poll_rows
    context['has_polls'] = bool(polls.get('rows'))
    context['blocks'] = blocks
    context['table_blocks'] = table_blocks(blocks)
    context['bias_colors'] = bias_colors(blocks, colour_meta, catalog)
    context['split_blocks'] = split
    context['horizon_tables'] = horizon_tables(model, blocks) if has_model else []
    # the colour of the range of each block of «Lo que dijo el modelo»: the one the page uses for the block
    context['model_block_colors'] = {
        row['block']: block_colors.get(row['block']) or block_color(row['block'], colour_meta, catalog)
        for table in context['horizon_tables'] for row in table['blocks']}
    # the model in the table of the last polls, at its shortest horizon: the measures of the pollsters
    context['last_table_rows'] = with_model_row(
        last_rows, context['horizon_tables'][0] if context['horizon_tables'] else None, blocks)
    context['has_model'] = has_model
    context['analysed'] = bool(meta.get('featured', True))
    context['has_series'] = has_series
    context['fitted_blocks'] = fitted_blocks(series)
    context['series_horizon'] = series_horizon
    context['series_blocks'] = list(blocks_map)
    context['model_last'] = last
    context['fixed_rows'] = fixed_rows(last, results_rows, table_parties, colors, date)
    context['csv_links'] = links
    context['has_cycle'] = cycle is not None
    context['table_parties'] = table_parties
    context['table'] = polls_table(cycle_polls, table_parties, colors)
    context['table_total'] = len(cycle_polls)
    context['has_seats'] = any(poll.get('seats') for poll in cycle_polls)
    context['months'] = poll_months(cycle_polls)
    context['pollsters'] = pollster_options(cycle_polls)
    context['csv_href'] = api_url(scope, 'cycle', fmt='csv', kind='event', date=date)
    # the key dates of the election (its call, the start of its campaign…): the marks of the chart of the average
    context['key_dates'] = key_dates(params)
    context['preview'] = result_preview(result_title(meta, date), date, results_rows, previous, context['site_host'])
    # the election before, the reference of the changes of the results and of the participation
    context['previous'] = ({'date': previous['date'], 'href': event_href(scope, previous['date']),
                            'label': previous_label(previous, date)} if previous else None)
    context['has_changes'] = any(row['pct_change'] is not None for row in results_rows)
    # a provisional scrutiny (``scrutiny`` of the parameters of the election, Luis 2026-12-02) has no vote from abroad
    # and gives the turnout over the census of residents, as the Interior ministry does: it is not compared with the
    # election before, a final scrutiny that has both
    provisional = params.get('scrutiny') == 'provisional'
    context['provisional'] = provisional
    context['participation'] = participation_kpis(results.get('participation'), None if provisional else previous)
    # the changes of the participation need the participation of the election before, published since 2026-12-02
    context['participation_compared'] = bool(previous and previous.get('participation')) and not provisional
    context['territory'] = territory_table(districts, results_rows)
    context['territory_levels'] = has_communities((districts or {}).get('regions') or [])
    # the provincial tables at the horizons of «Lo que dijo el modelo», in its order
    context['model_districts'] = model_district_tables(
        model_districts, [table['horizon'] for table in context['horizon_tables']] if context['horizon_tables'] else None)
    # the top of the page, as Promedios (Luis, 2026-12-02): the event bar with the index of the sections rendered,
    # the grey boxes of the participation and of the polls, and a card per party with its trend in the polls
    sections = (['resultados'] + (['circunscripciones'] if context['territory'] else []) + (['promedio'] if has_model else [])
                + (['modelo'] if context['horizon_tables'] or context['model_districts'] else [])
                + ['encuestadoras', 'tabla'])
    context['event_bar'] = election_bar(scope, date, n_seats, sections, context['scopes'])
    context['show_event_bar'] = True
    context['summary_kpis'] = summary_kpis(context['event'], blocks)
    context['cards'] = election_cards(results_rows)
    context['initial'] = {
        'state': full,
        'meta': meta,
        'results': {'n_seats': n_seats, 'majority': majority_of(n_seats),
                    'rows': [{'name': row['party'], 'seats': row['seats'], 'pct': row.get('pct')} for row in results_rows],
                    'blocks': [{'name': row['name'], 'seats': row['seats']} for row in block_rows]},
        'result': {'date': date, 'values': {row['party']: row['pct'] for row in results_rows if row.get('pct') is not None}},
        'model_last': last,
        'inks': {name: ink_color(catalog[name]['color']) for name in parties}
        | {block: ink_color(color) for block, color in curve_colors.items()},
        'last': [dict({key: row.get(key) for key in LAST_KEYS}, **{block: row.get(block) for block in blocks})
                 for row in last_rows],
        # the model at its shortest horizon, the highlighted point of the bullseye (``None`` without a model)
        'model_point': next((dict({key: row.get(key) for key in LAST_KEYS}, **{block: row.get(block) for block in blocks})
                             for row in context['last_table_rows'] if row.get('model')), None),
        'blocks': blocks,
        'split': split,
        'block_colors': block_colors | curve_colors,
        'poll_errors': [{key: row.get(key) for key in ('error_avg', 'error_blocks_abs')} for row in poll_rows],
        'catalog': {'parties': [dict(catalog[name], name=name) for name in parties],
                    'bmaps': {'main': list(meta.get('main') or []), 'blocks': blocks_map}},
        'key_dates': context['key_dates'],
    }

    territory = territory_data(districts, results_rows, results.get('participation'))

    if territory is not None:
        context['initial']['territory'] = territory

    if cycle is not None:
        context['initial']['polls'] = chart_polls(cycle)

    if has_series:
        context['initial']['series'] = round_series(series)

    return context
