"""
Context of the event page (``/{scope}``, «Encuestas»): the poll average with its window, party and block views, the
hemicycle and the results by party and by block, the coalition calculator, the evolution of the updates, one house
against the average, the districts and the polls of the cycle, in the sections of ``EVENT_SECTIONS``. The seats come
from ``escanos.seats_context``.
"""
from collections import Counter
from typing import Optional

from .. import bundle
from ..webapi import site
from .common import (OTHERS_COLOR, REST_BLOCK, Catalog, api_url, block_color, bundle_part, common_context, ink_color,
                     part, run_key_dates)
from .filters import (DASH, _is_missing, _parse_datetime, delta_text, fmt_date, fmt_date_short, fmt_int, fmt_num, fmt_pct,
                      fmt_prob, fmt_range, gradient)
from .slugs import poll_detail_href, pollster_href

PAGE_SIZE = 15
MONTH_LABELS = ('Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic')
BLOCK_ORDER = ('Izquierda', 'Derecha', REST_BLOCK)


def _deltas(row: dict, before: Optional[dict]) -> dict:
    """
    The values of the last election and the differences of a row of the results tables against them.

    Parameters
    ----------
    row : dict
        Row of the summary (``pct``, ``seats``).
    before : dict or None
        ``{'pct', 'seats'}`` of the same party or block in the last election; ``None`` when it was not there.

    Returns
    -------
    dict
        ``{'prev_pct', 'prev_seats', 'delta_pct', 'delta_seats', 'prev_from'}``: a difference is ``None`` when either
        value is missing; the vote difference keeps two decimals; ``prev_from`` lists the parties whose results the
        comparison sums (``inherited_results``), empty when it is the party's own.
    """
    prev_pct = before.get('pct') if before else None
    prev_seats = before.get('seats') if before else None
    pct, seats = row.get('pct'), row.get('seats')

    return {
        'prev_pct': prev_pct,
        'prev_seats': prev_seats,
        'delta_pct': None if pct is None or prev_pct is None else round(pct - prev_pct, 2),
        'delta_seats': None if seats is None or prev_seats is None else seats - prev_seats,
        'prev_from': list(before.get('inherited') or []) if before else [],
    }


def inherited_results(results: Optional[dict], meta: dict) -> Optional[dict]:
    """
    The last results with the lineage of the run's source map: the previous result of a party that absorbs others
    (``agg`` rules of ``meta.smap`` without a regional restriction, the lineage of its poll average,
    ``Simulator.poll_blocks``) is its own plus theirs, so that a successor (FA after Sumar) and a coalition (PP with
    UPN) compare with what those parties obtained. ``sub`` and regional rules do not count, nor a source the run
    simulates on its own.

    Parameters
    ----------
    results : dict or None
        ``last_results`` of the scope, or ``None`` without a published election.
    meta : dict
        Data of the meta part (``parties``, ``smap``, ``bmaps``).

    Returns
    -------
    dict or None
        A copy of ``results`` whose ``parties`` has, for every party with sources in the results, ``{'seats', 'pct',
        'inherited'}``: the sums (``None`` when no part has a value, the vote with two decimals) and the parties
        summed, the party itself first when it had a result; the other entries untouched. When ``meta.bmaps.vs``
        has both ``Izquierda`` and ``Derecha``, ``blocks`` is replaced by ``lineage_blocks(...)``, the previous
        election regrouped by today's ``vs``; otherwise it stays as it was. ``None`` without results.
    """
    if results is None:
        return None

    parties = dict(results.get('parties') or {})
    simulated = {party.get('name') for party in meta.get('parties') or []}

    for name, rules in (meta.get('smap') or {}).items():
        sources = []

        for rule in rules if isinstance(rules, list) else [rules]:
            regions = rule.get('regions') if isinstance(rule, dict) else None
            # nationwide rules only: without `regions`, or leaving out a few provinces (`Simulator.poll_blocks`)
            regional = regions is not None and not (isinstance(regions, dict) and 'exclude' in regions)
            if not isinstance(rule, dict) or rule.get('type') != 'agg' or regional:
                continue

            for source in rule.get('names') or []:
                if source != name and source not in simulated and source in parties and source not in sources:
                    sources.append(source)

        if not sources:
            continue

        members = ([name] if name in parties else []) + sources

        def total(key, digits=None):
            values = [parties[member].get(key) for member in members]
            values = [value for value in values if value is not None]

            if not values:
                return None

            return sum(values) if digits is None else round(sum(values), digits)

        parties[name] = {'seats': total('seats'), 'pct': total('pct', 2), 'inherited': members}

    vs = (meta.get('bmaps') or {}).get('vs') or {}
    if not (vs.get('Izquierda') and vs.get('Derecha')):
        return results | {'parties': parties}

    return results | {'parties': parties, 'blocks': lineage_blocks(results.get('parties') or {}, parties, vs)}


def lineage_blocks(previous: dict, inherited: dict, vs: dict) -> dict:
    """
    The blocks of the last election regrouped by today's ``vs`` through the lineage of the source map: a previous
    party goes to the block that lists it or that lists the party which inherits it, and counts once.

    Parameters
    ----------
    previous : dict
        Original ``results['parties']``, ``{name: {'pct', 'seats'}}``.
    inherited : dict
        The same parties after ``inherited_results``; ``inherited[name]['inherited']`` lists the parties summed.
    vs : dict
        ``meta.bmaps.vs``: ``{'Izquierda': [names], 'Derecha': [names]}``.

    Returns
    -------
    dict
        ``{'Izquierda'|'Derecha'|REST_BLOCK: {'pct', 'seats'}}``; the rest block is what is left up to 100 % and
        up to the seats of all the previous parties. A side with no mapped party (or none with a value) has ``None``
        and so does the rest block, which needs both sides.
    """
    sides = ('Izquierda', 'Derecha')
    mapped = {side: [] for side in sides}

    for name, result in previous.items():
        for side in sides:
            members = vs.get(side) or []
            if name in members or any(name in ((inherited.get(heir) or {}).get('inherited') or []) for heir in members):
                mapped[side].append(result)
                break

    def total(results, key, digits=None):
        values = [result.get(key) for result in results if result.get(key) is not None]
        if not values:
            return None
        return sum(values) if digits is None else round(sum(values), digits)

    blocks = {side: {'pct': total(mapped[side], 'pct', 2), 'seats': total(mapped[side], 'seats')} for side in sides}
    everything = list(previous.values())
    left, right = blocks['Izquierda'], blocks['Derecha']
    blocks[REST_BLOCK] = {
        'pct': None if left['pct'] is None or right['pct'] is None else round(100 - left['pct'] - right['pct'], 2),
        'seats': None if None in (left['seats'], right['seats'], total(everything, 'seats'))
        else total(everything, 'seats') - left['seats'] - right['seats'],
    }

    return blocks


def result_rows(summary: dict, results: Optional[dict] = None) -> list:
    """
    Rows of the table of results by party.

    Parameters
    ----------
    summary : dict
        Data of the summary part (``parties``).
    results : dict, optional
        ``last_results`` of the scope, for the differences against the last election.

    Returns
    -------
    list of dict
        ``{'name', 'pct', 'seats', 'seats_lo', 'seats_hi', 'p_seats', 'p_first', 'p_majority'}`` per party of the
        summary, by seats and then by vote, both descending (as ``party_cards``, the territory table and the ridges
        of the browser; a missing figure counts as 0), unformatted (a missing probability is ``None``), plus
        ``prev_pct``, ``prev_seats``, ``delta_pct`` and ``delta_seats`` (``_deltas``: ``None`` without results or
        for a party that was not in them).
    """
    previous = (results or {}).get('parties') or {}
    ranked = sorted((summary or {}).get('parties') or [],
                    key=lambda row: (-(row.get('seats') or 0), -(row.get('pct') or 0)))

    return [
        {key: row.get(key)
         for key in ('name', 'pct', 'seats', 'seats_lo', 'seats_hi', 'p_seats', 'p_first', 'p_majority')}
        | _deltas(row, previous.get(row.get('name')))
        for row in ranked
    ]


def block_members(blocks: Optional[dict]) -> dict:
    """
    The parties of each block, for the caption of the table of results by block: the same text as ``blockMembers``
    of ``web/dist/js/blocks.js``, which names them under the legend of the block views of the charts.

    Parameters
    ----------
    blocks : dict, optional
        ``meta.bmaps.blocks``: block → party names.

    Returns
    -------
    dict
        ``{block: parties}`` in the order of the map, the parties joined with « + » («PSOE + FA + UP», Luis
        2026-11-09); ``REST_BLOCK`` is left out (it goes without saying), and so is any block without parties.
        Empty without a map.
    """
    if not isinstance(blocks, dict):
        return {}

    return {block: ' + '.join(members) for block, members in blocks.items() if block != REST_BLOCK and members}


def block_result_rows(summary: dict, meta: dict, parties: Catalog, results: Optional[dict] = None) -> list:
    """
    Rows of the table of results by block.

    Parameters
    ----------
    summary : dict
        Data of the summary part (``blocks``).
    meta : dict
        Data of the meta part.
    parties : Catalog
        Party catalogue of the run.
    results : dict, optional
        ``last_results`` of the scope with its ``blocks``, for the differences against the last election.

    Returns
    -------
    list of dict
        ``{'name', 'pct', 'seats', 'seats_lo', 'seats_hi', 'p_majority', 'color'}`` per block with parties
        (``seats`` not ``None``), unformatted, by seats and then by vote, both descending, as the parties of
        ``result_rows`` and the block ridges of the browser (Luis, 2026-11-09; until then in ``BLOCK_ORDER``; a missing
        vote counts as 0); ``p_majority`` is ``None`` for ``REST_BLOCK``, which is no side that could govern on its own; plus ``prev_pct``, ``prev_seats``, ``delta_pct`` and ``delta_seats`` (``_deltas``: ``None``
        without results or for a block that had no party then).
    """
    blocks = [row for row in (summary or {}).get('blocks') or [] if row.get('seats') is not None]
    blocks.sort(key=lambda row: (-row['seats'], -(row.get('pct') or 0)))
    previous = (results or {}).get('blocks') or {}

    return [
        {key: row.get(key) for key in ('name', 'pct', 'seats', 'seats_lo', 'seats_hi')}
        | {'p_majority': None if row['name'] == REST_BLOCK else row.get('p_majority'),
           'color': block_color(row['name'], meta, parties)}
        | _deltas(row, previous.get(row['name']))
        for row in blocks
    ]


def seat_deltas(summary: dict, meta: dict, parties: Catalog, results: Optional[dict]) -> dict:
    """
    The seat differences against the last election that the hemicycles and the seats bar write next to each seat count.

    Parameters
    ----------
    summary : dict
        Data of the summary part of the mode shown.
    meta : dict
        Data of the meta part.
    parties : Catalog
        Party catalogue of the run.
    results : dict or None
        ``last_results`` of the scope with its ``blocks``, or ``None`` without a published election.

    Returns
    -------
    dict
        ``{'parties': {name: seats difference}, 'blocks': {name: seats difference}, 'year'}``: only the parties and
        blocks that have one (``result_rows``, ``block_result_rows``), and the year of that election (``None``
        without one).
    """
    return {
        'parties': {row['name']: row['delta_seats'] for row in result_rows(summary, results) if row['delta_seats'] is not None},
        'blocks': {row['name']: row['delta_seats']
                   for row in block_result_rows(summary, meta, parties, results) if row['delta_seats'] is not None},
        'year': results.get('year') if results else None,
    }


# Stops of the rating badge of the polls tables, from 0 to 100: red, grey at 50 and green; mirrored by
# ``RATING_COLORS`` of ``web/dist/js/pages/polls-dom.js``.
RATING_COLORS = ('#d62728', '#7f7f7f', '#2ca02c')


def poll_href(poll: dict) -> Optional[str]:
    """
    Link to the profile of the pollster of a poll.

    Parameters
    ----------
    poll : dict
        Poll record (``pollster``, ``pollster_id``).

    Returns
    -------
    str or None
        ``pollster_href`` of its pollster, or ``None`` without a ``pollster_id``.
    """
    pollster_id = poll.get('pollster_id')

    return None if _is_missing(pollster_id) else pollster_href(poll.get('pollster'), int(pollster_id))


def poll_name(poll: dict) -> str:
    """
    Name of a poll as the loader builds it: the pollster, plus ``' / '`` and the sponsor when there is one.

    Parameters
    ----------
    poll : dict
        Poll record (``pollster``, ``sponsor``).

    Returns
    -------
    str
        ``'{pollster} / {sponsor}'``, or the pollster alone when the sponsor is missing or empty; an empty
        string without a pollster.
    """
    pollster = poll.get('pollster') or ''
    sponsor = poll.get('sponsor')

    return pollster + ' / ' + sponsor if sponsor else pollster


def chart_polls(polls: dict, scope: Optional[str] = None) -> dict:
    """
    Polls part reduced to the columns the charts draw.

    Parameters
    ----------
    polls : dict
        Data of the polls part (``parties``, ``columns``, ``polls``, ``results``).
    scope : str, optional
        Scope of the polls, for the link to the page of each one; without it the polls have no page (past elections).

    Returns
    -------
    dict
        ``{'parties': list, 'polls': list of dict}`` where each poll keeps ``date``, ``pollster_id``, ``seats``
        (the pollster's projections, when it has them), ``rating`` (the pollster's rating the run used),
        ``pollster``, ``sponsor``, ``start_date``, ``end_date`` and one value per party (the keys it has),
        plus ``name`` (``poll_name``), ``sample_size`` (``None`` when missing) and ``href`` (``poll_href``) and ``detail_href``
        (``poll_detail_href``, ``None`` without ``scope``): the box of each poll of the charts and the table of all the polls are drawn from them.
    """
    parties = list(polls.get('parties') or [])
    keys = ['date', 'pollster_id', 'pollster', 'sponsor', 'start_date', 'end_date', 'seats', 'rating'] + parties

    return {
        'parties': parties,
        'polls': [
            {key: poll.get(key) for key in keys if key in poll}
            | {'name': poll_name(poll), 'sample_size': poll.get('sample_size'), 'href': poll_href(poll),
               'detail_href': poll_detail_href(scope, poll) if scope else None}
            for poll in polls.get('polls') or []
        ],
    }


def fieldwork_label(start, end, date=None) -> str:
    """
    Days of the fieldwork of a poll, without the year: ``'29–30 Oct'``, ``'1 Sep–1 Nov'``, ``'30 Oct'``.

    Parameters
    ----------
    start, end : str or datetime.date or None
        First and last day of the fieldwork (ISO date or date-time); an invalid one counts as missing.
    date : str or datetime.date or None, optional
        Date of the poll, used when neither day is known.

    Returns
    -------
    str
        The two days with the month (``MONTH_LABELS``) and the en dash: ``'{d1}–{d2} {Mes}'`` within a month,
        ``'{d1} {Mes1}–{d2} {Mes2}'`` across months (or years), a single ``'{d} {Mes}'`` when both are the same
        day or only one is known; ``date`` alone when neither is; ``DASH`` without any valid date.
    """
    first, last = _parse_datetime(start), _parse_datetime(end)

    if first is None and last is None:
        first = _parse_datetime(date)

    days = [day for day in (first, last) if day is not None]

    if not days:
        return DASH

    labels = ['{} {}'.format(day.day, MONTH_LABELS[day.month - 1]) for day in days]

    if len(days) == 1 or (first.year, first.month, first.day) == (last.year, last.month, last.day):
        return labels[0]

    if (first.year, first.month) == (last.year, last.month):
        return '{}–{} {}'.format(first.day, last.day, MONTH_LABELS[first.month - 1])

    return '–'.join(labels)


def poll_months(polls: list) -> list:
    """
    Months with polls, for the "Desde" and "Hasta" selectors of the polls table.

    Parameters
    ----------
    polls : list of dict
        Polls of the polls part (``date``); a poll without a valid date is not counted.

    Returns
    -------
    list of dict
        ``{'value': 'YYYY-MM', 'label': 'Ago 2023'}`` per month, ascending.
    """
    months = set()

    for poll in polls:
        parsed = _parse_datetime(poll.get('date'))

        if parsed is not None:
            months.add((parsed.year, parsed.month))

    return [
        {'value': '{:04d}-{:02d}'.format(year, month), 'label': '{} {}'.format(MONTH_LABELS[month - 1], year)}
        for year, month in sorted(months)
    ]


def _leaders(values: list) -> list:
    """
    Flags of the highest value.

    Parameters
    ----------
    values : list of float or None
        One value per party.

    Returns
    -------
    list of bool
        ``True`` where the value equals the maximum of the present ones (every tied value); all ``False``
        without values.
    """
    present = [value for value in values if not _is_missing(value)]

    return [not _is_missing(value) and value == max(present) for value in values]


def polls_table(polls: list, parties: list, colors: dict, n: Optional[int] = PAGE_SIZE,
                scope: Optional[str] = None) -> dict:
    """
    Formatted rows of the polls table, the most recent first, with the simple mean of all the polls.

    Parameters
    ----------
    polls : list of dict
        Polls of the polls part (``date``, ``pollster``, ``pollster_id``, ``rating``, ``sponsor``, ``sample_size``,
        ``start_date``, ``end_date`` and one percentage per party), in publication order.
    parties : list of str
        Parties to show, in column order.
    colors : dict
        Colour by party name; a party without one gets ``OTHERS_COLOR``.
    n : int, optional
        Maximum number of rows; ``None`` for all of them. The mean always covers every poll.
    scope : str, optional
        Scope of the polls, for the link to the page of each one; without it the rows do not link (past elections).

    Returns
    -------
    dict
        ``{'rows', 'mean', 'total'}``: ``total`` is ``len(polls)``; each row of the last ``n`` polls by date
        (ties keep the later published first) is ``{'pollster', 'href' (``poll_href``), 'rating' (at one decimal,
        or the dash), 'rating_color' (``gradient`` over ``RATING_COLORS``, ``None`` without rating), 'sponsor',
        'date' (the days of the fieldwork, ``fieldwork_label``), 'fieldwork' (the tooltip with the full dates,
        ``None`` without fieldwork dates), 'detail_href' (``poll_detail_href``, ``None`` without ``scope``),
        'sample', 'cells'}`` with a
        ``{'value', 'leader', 'color'}`` cell per party (``leader``: the highest of the row, every tied one);
        ``mean`` is ``{'n', 'cells'}``, the
        unweighted mean of all the polls (``n`` is ``total``) at one decimal in the same cells, the figure the
        browser shows before any filter.
    """
    latest = sorted(reversed(polls), key=lambda poll: poll.get('date') or '', reverse=True)[:n]
    rows = []

    for poll in latest:
        start, end = poll.get('start_date'), poll.get('end_date')
        fieldwork = None

        if start or end:
            fieldwork = 'Trabajo de campo: {} – {}'.format(fmt_date(start or end), fmt_date(end or start))

        values = [poll.get(name) for name in parties]
        color = gradient(poll.get('rating'), 0, 100, RATING_COLORS)
        rows.append({
            'pollster': poll.get('pollster') or DASH,
            'href': poll_href(poll),
            'rating': fmt_num(poll.get('rating'), 1),
            'rating_color': None if color == 'transparent' else color,
            'sponsor': poll.get('sponsor') or None,
            'date': fieldwork_label(start, end, poll.get('date')),
            'fieldwork': fieldwork,
            'detail_href': poll_detail_href(scope, poll) if scope else None,
            'sample': fmt_int(poll.get('sample_size')),
            'cells': [
                {'value': fmt_num(value, 1), 'leader': leader, 'color': colors.get(name, OTHERS_COLOR)}
                for name, value, leader in zip(parties, values, _leaders(values))
            ],
        })

    means = []

    for name in parties:
        present = [poll[name] for poll in polls if not _is_missing(poll.get(name))]
        means.append(round(sum(present) / len(present), 1) if present else None)

    return {
        'rows': rows,
        'mean': {
            'n': len(polls),
            'cells': [
                {'value': fmt_num(value, 1), 'leader': leader, 'color': colors.get(name, OTHERS_COLOR)}
                for name, value, leader in zip(parties, means, _leaders(means))
            ],
        },
        'total': len(polls),
    }


def pollster_options(polls: list) -> list:
    """
    Options of the house selector: the houses with polls in the cycle.

    Parameters
    ----------
    polls : list of dict
        Polls of the polls part (``pollster``); a poll without a house is not counted.

    Returns
    -------
    list of dict
        ``{'name', 'n'}`` per house, by number of polls descending and then by name.
    """
    counts = Counter(poll.get('pollster') for poll in polls if poll.get('pollster'))

    return [{'name': name, 'n': n} for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def round_series(series: dict, digits: int = 2) -> dict:
    """
    Series part with the ``mean``, ``lo`` and ``hi`` values rounded, to keep the page light.

    Two decimals by default: with one, the vertical axis of the series chart, which follows the parties shown,
    drew the average as a staircase of 0.1-point steps once a race filled the height (2026-10-19).

    Parameters
    ----------
    series : dict
        Data of the series part (``dates``, ``parties``, ``mean``, ``lo``, ``hi``).
    digits : int, optional
        Decimals kept.

    Returns
    -------
    dict
        A copy of ``series`` with every number of ``mean``, ``lo`` and ``hi`` rounded to ``digits``
        decimals, those of the fitted ``blocks`` too; missing values stay ``None`` and the other members are kept
        as they are.
    """
    def rounded(values):
        return [None if _is_missing(value) else round(value, digits) for value in values]

    def rounded_part(part):
        out = dict(part)
        for key in ('mean', 'lo', 'hi'):
            out[key] = {name: rounded(values) for name, values in (part.get(key) or {}).items()}
        return out

    out = rounded_part(series)
    if series.get('blocks'):
        out['blocks'] = rounded_part(series['blocks'])

    return out


def fitted_blocks(series: Optional[dict]) -> bool:
    """
    Whether a series part carries the blocks fitted on the sum per poll (runs and elections published since
    2026-11-09), so that the page says how its block view is drawn.

    Parameters
    ----------
    series : dict or None
        Data of the series part.

    Returns
    -------
    bool
        ``True`` when ``series.blocks.parties`` is not empty.
    """
    return bool(((series or {}).get('blocks') or {}).get('parties'))


def poll_sample(poll: dict):
    """
    Sample size of a poll record (``sample_size`` in the published part, ``sample`` in older records).

    Parameters
    ----------
    poll : dict
        Poll record.

    Returns
    -------
    int or float or None
        The sample, or ``None``.
    """
    return poll.get('sample_size', poll.get('sample'))


def leader_of(rows: list) -> Optional[dict]:
    """
    Row with the most seats (ties broken by the vote share).

    Parameters
    ----------
    rows : list of dict
        Party rows with ``seats`` and ``pct``.

    Returns
    -------
    dict or None
        The leading row, or ``None`` without rows.
    """
    if not rows:
        return None

    return max(rows, key=lambda row: (row.get('seats') or 0, row.get('pct') or 0))


def kpi_rows(summary: dict, meta: dict, parties: Catalog, polls: list) -> list:
    """
    The KPI row of Promedios: leading party, its seats, the absolute majority, the polls of the cycle and the
    last poll.

    Parameters
    ----------
    summary : dict
        Data of the summary part of the mode shown.
    meta : dict
        Data of the meta part (``n_seats``, ``n_polls``, ``n_pollsters``, ``bmaps``).
    parties : Catalog
        Party catalogue of the run.
    polls : list of dict
        Polls of the polls part (empty without the part).

    Returns
    -------
    list of dict
        Up to five ``{'label', 'value', 'unit', 'support', 'ok', 'color'}``: the majority KPI needs
        ``summary.p_majority`` and the last-poll KPI needs polls.
    """
    rows = summary.get('parties') or []
    leader = leader_of(rows)
    n_seats = summary.get('n_seats') or meta.get('n_seats')
    kpis = []

    if leader:
        kpis.append({'label': 'Primer partido', 'value': leader['name'], 'unit': fmt_pct(leader.get('pct')) + ' del voto',
                     'support': 'P(primero) ' + fmt_prob(leader.get('p_first')), 'ok': False,
                     'color': parties[leader['name']]['color']})
        kpis.append({'label': 'Escaños del líder', 'value': fmt_int(leader.get('seats')), 'unit': 'de ' + fmt_int(n_seats),
                     'support': 'Rango 95%: ' + fmt_range(leader.get('seats_lo'), leader.get('seats_hi'), 0),
                     'ok': False, 'color': None})

    probs = summary.get('p_majority') or {}

    if probs:
        block = max(probs, key=probs.get)
        seats = next((row.get('seats') for row in (summary.get('vs') or []) + (summary.get('blocks') or [])
                      if row.get('name') == block), None)
        members = ((meta.get('bmaps') or {}).get('vs') or {}).get(block) or []
        support = ' + '.join(members) + ': ' + fmt_int(seats) + ' escaños' if members and seats is not None else ''
        kpis.append({'label': 'Mayoría absoluta', 'value': fmt_prob(probs[block]), 'unit': block, 'support': support,
                     'ok': probs[block] >= 0.5, 'color': None})

    dated = [poll for poll in polls if poll.get('date')]
    first = min(dated, key=lambda poll: poll['date'])['date'] if dated else None
    kpis.append({'label': 'Sondeos del ciclo', 'value': fmt_int(meta.get('n_polls')),
                 'unit': 'de ' + fmt_int(meta.get('n_pollsters')) + ' encuestadoras',
                 'support': 'Desde el ' + fmt_date(first) if first else '', 'ok': False, 'color': None})

    if dated:
        last = max(dated, key=lambda poll: poll['date'])
        sample = poll_sample(last)
        bits = [bit for bit in ('para ' + last['sponsor'] if last.get('sponsor') else '',
                                fmt_int(sample) + ' entrevistas' if sample else '') if bit]
        kpis.append({'label': 'Último sondeo', 'value': fmt_date_short(last['date']), 'unit': last.get('pollster') or '',
                     'support': ' · '.join(bits), 'ok': False, 'color': None})

    return kpis


def party_cards(summary: dict, meta: dict, parties: Catalog, results: Optional[dict]) -> list:
    """
    The party cards of Promedios: every party of the run with its seats, vote and deltas, slid in a carousel.

    Parameters
    ----------
    summary : dict
        Data of the summary part of the mode shown.
    meta : dict
        Data of the meta part. Unused since the cards cover every party (2026-10-30); kept for the callers.
    parties : Catalog
        Party catalogue of the run.
    results : dict or None
        ``last_results`` of the scope (deltas against it), or ``None``.

    Returns
    -------
    list of dict
        One card per party of the summary (all the parties in contention, Luis 2026-10-30), by seats and then by
        vote, as the territory table: ``name``, ``fullname``, ``color``, ``rank`` (its position, 1-based),
        ``seats``, ``pct``, ``delta_seats`` and ``delta_pct`` (``_deltas``: the differences against the last
        election, ``None`` without results or for a party that was not in them).
    """
    rows = summary.get('parties') or []
    ranked = sorted(rows, key=lambda row: (-(row.get('seats') or 0), -(row.get('pct') or 0)))
    ranks = {row['name']: index + 1 for index, row in enumerate(ranked)}
    previous = (results or {}).get('parties') or {}
    cards = []

    for row in ranked:
        name = row['name']
        deltas = _deltas(row, previous.get(name))
        cards.append({
            'name': name,
            'fullname': parties[name]['fullname'],
            'color': parties[name]['color'],
            'rank': ranks[name],
            'seats': row.get('seats'),
            'pct': row.get('pct'),
            'delta_seats': deltas['delta_seats'],
            'delta_pct': deltas['delta_pct'],
            'prev_from': deltas['prev_from'],
        })

    return cards


def promedios_context(state: dict, region=None) -> dict:
    """
    Template context of the event page (``/{scope}``): the Promedios and the Escaños of the event in one page.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``), the scope taken from the route.
    region : str, optional
        ``region`` query parameter: id of the district the detail table shows (the largest by default).

    Returns
    -------
    dict
        ``common_context`` of an event page, its ``event_bar['sections']`` without ``escanos`` when the run has
        neither the card «Escaños que bailan» (``seat_odds``) nor districts and without ``evolucion`` when the page
        has neither of its two cards (``tabla`` stays without polls: it also holds the fan and the downloads),
        ``key_dates`` (``run_key_dates``: the key dates of the election, the marks of the time charts),
        ``evolution`` (whether the election is called: the card of the evolution of the updates is only drawn then,
        its table compares with the call and the start of the campaign), plus the keys of ``seats_context`` (but
        ``initial_extra``), ``headline`` (the headline of the mode), ``result_rows`` and ``block_result_rows`` (the
        one results table of the summary, with its probabilities and its differences against the last election),
        ``n_seats``, ``majority``, ``kpis`` (``kpi_rows``), ``cards`` (``party_cards``), ``results_year`` and
        ``results_date`` (of the last election with results, for the deltas; ``None`` without one),
        ``table_parties`` (every party of the polls part), ``table`` (``polls_table``, the ``PAGE_SIZE`` most recent
        polls the server renders), ``table_total`` (the polls of the polls part), ``months`` (``poll_months``),
        ``csv_href``, ``pollsters`` (``pollster_options``), ``blocks`` (the names of ``meta.bmaps.blocks``, empty
        without them) and ``initial``, in this order: ``state``, ``meta``, ``headline``, ``series``
        (``round_series``), ``polls`` (``chart_polls``, which also feeds the whole table, filtered, sorted and
        paginated in the browser), ``projection``, ``vote``, ``summary``, the ``initial_extra`` of the seats
        (``dist_href``, ``fan``, ``districts``, ``scenario``: the simulations themselves are asked for to the API),
        ``runs``, ``key_dates``, ``cards`` (name and colour of the party cards, for the sparklines), ``deltas``
        (``seat_deltas``, for the hemicycle), ``catalog`` (``parties``: the run's parties, those of the polls table
        and those of the last election, ``chart_parties``, with the entries of the page catalogue; ``bmaps``: those
        of the run; the browser's ``Catalog``) and ``inks`` (the ink over the colour of every party of the run and
        of the series and of every block, for the pills of the legends).

    Raises
    ------
    HttpError
        503 without a bundle; 404 for an unpublished scope, a missing run, a missing part or an unknown district;
        400 for an invalid ``region``.
    """
    # imported here: ``elecciones`` and ``escanos`` import this module
    from .elecciones import chart_parties, last_results
    from .escanos import seats_context

    context = common_context(state, None, event=True)
    full, meta, parties = context['state'], context['meta'], context['catalog']
    scope, mode, run = full['scope'], full['mode'], full['run']
    seats = seats_context(context, region)
    extra = seats.pop('initial_extra')
    context.update(seats)
    headline = part(scope, run, 'headline')
    current = headline[mode]
    series = part(scope, run, 'series')
    # a run without the polls part still shows the average: no polls table, no last-poll KPI
    polls = bundle_part(site().run_file, scope, run, 'polls') or {'parties': [], 'polls': []}
    poll_rows = polls.get('polls') or []
    bmaps = meta.get('bmaps') or {}
    blocks = bmaps.get('blocks')

    context['headline'] = current
    summary = seats['summary']
    # the election before the one of the run: once held and published, the run is not compared with its own result
    results = last_results(scope, parties, before=meta.get('event_date'))
    # the deltas follow the lineage of the smap: a successor compares with the parties it absorbs
    previous = inherited_results(results, meta)
    context['result_rows'] = result_rows(summary, previous)
    context['block_result_rows'] = block_result_rows(summary, meta, parties, previous)
    context['block_members'] = block_members(blocks)
    context['n_seats'] = summary.get('n_seats') or meta.get('n_seats')
    context['majority'] = summary.get('majority') or meta.get('majority')
    context['kpis'] = kpi_rows(summary, meta, parties, poll_rows)
    context['cards'] = party_cards(summary, meta, parties, previous)
    context['results_year'] = results['year'] if results else None
    context['results_date'] = results['date'] if results else None
    context['table_parties'] = list(polls.get('parties') or [])
    colors = {name: parties[name]['color'] for name in context['table_parties']}
    context['table'] = polls_table(poll_rows, context['table_parties'], colors, scope=scope)
    from .sondeos import house_changes  # local: that module imports this one
    context['house_changes'] = house_changes(poll_rows, context['table_parties'], colors, meta.get('as_of'), scope)
    context['fixed_rows'] = []  # only the detail of a past election pins the model and the result to the foot
    context['table_total'] = len(poll_rows)
    context['has_seats'] = any(poll.get('seats') for poll in poll_rows)  # the % de voto / Escaños switch
    context['months'] = poll_months(poll_rows)
    context['csv_href'] = api_url(scope, 'polls', run=run, fmt='csv')
    context['pollsters'] = pollster_options(poll_rows)
    context['blocks'] = list(blocks) if isinstance(blocks, dict) else []
    # the key dates of the election, the marks of the time charts; the evolution of the updates compares with them, so
    # its card waits for the call (Luis, 2026-11-23)
    dates = run_key_dates(scope, meta)
    context['key_dates'] = dates
    context['evolution'] = any(entry['kind'] == 'call' for entry in dates)
    # the index offers only the sections the page renders: all but the seats by district without the card «Escaños que
    # bailan» nor districts (the table section always holds the fan and the downloads), and but the evolution without
    # its two cards (the evolution of the updates and the house against the average)
    missing = {'escanos'} if not context['seat_odds'] and not context['district_table'] else set()

    if not context['evolution'] and not context['pollsters']:
        missing.add('evolucion')

    context['event_bar'] = dict(context['event_bar'], sections=[
        entry for entry in context['event_bar']['sections'] if entry['id'] not in missing])
    run_parties = [party['name'] for party in meta.get('parties') or []]
    context['fitted_blocks'] = fitted_blocks(series)
    context['initial'] = {
        'state': full,
        'meta': meta,
        'headline': headline,
        'series': round_series(series),
        'polls': chart_polls(polls, scope),
        'projection': part(scope, run, 'projection', mode=mode),
        'vote': part(scope, run, 'vote', mode=mode),
        'summary': summary,
        **extra,
        'runs': bundle.loads(site().history(scope))['data'],
        'key_dates': dates,
        'cards': [{'name': card['name'], 'color': card['color']} for card in context['cards']],
        'deltas': seat_deltas(summary, meta, parties, previous),
        # the browser's catalogue: the run's parties, those of the polls table and those of the last election, with
        # the colour, name and block of the published catalogue for the ones the run does not simulate
        'catalog': {'parties': [dict(parties[name], name=name) for name in chart_parties(
            parties, run_parties, context['table_parties'], list((results or {}).get('parties') or []))],
            'bmaps': bmaps},
        # ink of every party and block of the series and the evolution charts, for the pills of their legends
        'inks': {**{name: ink_color(parties[name]['color'])
                    for name in run_parties + list(series.get('parties') or [])},
                 **{block: ink_color(block_color(block, meta, parties)) for block in context['blocks']}},
    }

    return context
