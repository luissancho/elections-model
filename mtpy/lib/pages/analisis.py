"""
Contexts of the Análisis section: the index of the studies (``/analisis``), their band in the home and the page of
each study (``/analisis/{study}``).

Everything is read from the published parts of the study (``site().study``): the figures that the texts quote, the
three KPI rows, the CSV downloads and the ``initial`` island with only what the charts draw. A part or a key that is
missing gives ``None`` (the templates guard it), never an error.
"""
from typing import Optional

from markupsafe import Markup

from ...core.api import HttpError
from .. import bundle
from ..webapi import site
from .common import api_url, bundle_part, common_context
from .cera import (MONTHS_LONG, _census_version, _check, _debate, _get, _increment, _majority, _question_1,
                   _question_2, _two_periods, _version)
from . import ban, herd, lean, profile, shy
from .filters import delta_badge, fmt_int, fmt_pct

# Page template of each study with a page; a published study missing here has no page (404)
STUDIES = {'voto-cera': {'template': 'analisis_voto_cera.html'},
           'sesgo-cis': {'template': 'analisis_sesgo_cis.html'},
           'rebano': {'template': 'analisis_rebano.html'},
           'voto-oculto': {'template': 'analisis_voto_oculto.html'},
           'andorra': {'template': 'analisis_andorra.html'},
           'perfil-voto': {'template': 'analisis_perfil_voto.html'}}
CERA = 'voto-cera'
# Verdict of each of the three questions of the CERA study and the colour class of its card
VERDICTS = [('SÍ', 'q1'), ('SIN EVIDENCIA', 'q2'), ('NO', 'q3')]
QUESTIONS = ('¿Se dispara el censo de los españoles en el exterior?',
             '¿Sesgo de izquierdas o reparto en provincias «estratégicas»?',
             '¿Puede arrebatar la mayoría absoluta a la Derecha el 29-N?')
ARTICLE = {'url': 'https://medium.com/@luis_sancho/el-voto-cera-en-espa%C3%B1a-y-el-efecto-de-la-ley-de-nietos-ae2cd1b063a5',
           'date': '2026-06-30'}
# First auto of the Supreme Court that suspended the inscriptions in litigation: a fact of the context, not of the
# data (spec D7); the second one is the ``as_of`` of ``params.litigation``
SUSPENDED_ON = '2026-09-10'
REPORT_KEYS = ('n_mean', 'n_max', 'votes_mean', 'votes_max')
CSV_LABELS = {
    'voto-cera': {
        'census-series': 'Serie mensual del censo CERA',
        'census-provinces': 'Censo CERA por provincia',
        'census-countries': 'Censo CERA por país',
        'participation': 'Participación CERA por origen y en las generales',
        'vote': 'Voto CERA por proceso electoral',
        'ecological': 'Inferencia ecológica por provincia',
        'last-seat': 'Último escaño por provincia (sobre 2023)',
        'sensitivity-grid': 'Rejilla de participación y voto a la izquierda (sobre 2023)',
        'sensitivity-scenarios': 'Escenarios de censo, participación y sesgo (sobre 2023)',
        'placement-grid': 'Rejilla de colocación óptima (sobre 2023)',
        'majority-grid': 'Mayoría: rejilla de todo el censo',
        'majority-new-electors': 'Mayoría: rejilla de los electores nuevos',
        'majority-placement': 'Mayoría: colocación de electores',
        'majority-provinces': 'Mayoría: provincias',
        'check': 'Comprobación con y sin voto CERA por provincia',
    },
    'sesgo-cis': {
        'elections': 'Las elecciones del CIS, con y sin Tezanos',
        'houses': 'Ranking de encuestadoras desde 2018',
        'matrix': 'Matriz casa por elección',
        'election-houses': 'Últimos sondeos de las generales de 2023 por bloques',
    },
    'rebano': {
        'elections': 'Comparaciones por elección: las mismas parejas de casas en cada tramo',
        'weeks': 'Separación entre casas por elección y tramo de semanas (generales desde 2008 y la elección en curso)',
        'chance': 'Distribución nula del cambio de la separación (barajas) de «¿Podría ser azar?»',
        'robustness': ('Robustez: recuentos y cambio conjunto con otros días entre sondeos y otro mínimo de '
                       'comparaciones'),
    },
    'voto-oculto': {
        'elections': 'Error de los sondeos finales por elección, bloque y partido',
        'groups': 'Resumen por grupo de elecciones y por partido',
    },
    'andorra': {
        'pairs': 'Pares casa a casa: último legal frente a sondeo clandestino',
        'elections': 'Resumen por elección',
        'cells': 'Cifra a cifra: promedio congelado, consenso clandestino y resultado',
        'houses': 'Casas y sondeos de la jornada',
        'latest-polls': 'Sondeos clandestinos de la última elección',
    },
    'perfil-voto': {
        'profiles': 'perfiles, con toda la estadística',
        'estimate': 'estimación de voto y errores',
    },
}


def study_part(study: str, part: str) -> Optional[dict]:
    """
    Data of a part of a published study.

    Parameters
    ----------
    study : str
        Study slug, one of ``bundle.STUDIES``.
    part : str
        Part name, one of ``bundle.STUDY_PARTS[study]``.

    Returns
    -------
    dict or None
        The ``data`` of the part, or ``None`` when it is not published.
    """
    return bundle_part(site().study, study, part)


def verdict_rows() -> list:
    """
    The three questions of the CERA study with their verdict.

    Returns
    -------
    list of dict
        ``{'label', 'tone', 'question'}`` per question, in order: ``label`` the verdict (``VERDICTS``), ``tone`` the
        colour class (``q1``...) and ``question`` its short title (``QUESTIONS``).
    """
    return [{'label': label, 'tone': tone, 'question': question}
            for (label, tone), question in zip(VERDICTS, QUESTIONS)]


def study_cards() -> list:
    """
    One card per published study with a page, for the index and the band of the home.

    Returns
    -------
    list of dict
        ``{'study', 'href', 'title', 'subtitle'}`` per study of ``site().studies()`` with a published ``meta`` and
        an entry in ``STUDIES``, in that order; ``title`` and ``subtitle`` come from the ``meta``.
    """
    cards = []

    for study in site().studies():
        meta = study_part(study, 'meta') if study in STUDIES else None

        if meta is None:
            continue

        cards.append({
            'study': study,
            'href': '/analisis/' + study,
            'title': meta.get('title'),
            'subtitle': meta.get('subtitle'),
        })

    return cards


def analisis_context(state: dict) -> dict:
    """
    Template context of the index of the studies.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``studies`` (``study_cards``).
    """
    context = common_context(state, '/analisis')
    context['studies'] = study_cards()

    return context


def study_context(state: dict, study: str) -> dict:
    """
    Template context of the page of a study.

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).
    study : str
        Study slug of the route.

    Returns
    -------
    dict
        The context of the study (``CONTEXTS[study]``: ``cera_context``, ``lean_context``, ``herd_context``,
        ``shy_context``, ``ban_context`` or ``profile_context``).

    Raises
    ------
    HttpError
        404 ``study not found`` when the study has no page (not in ``STUDIES``) or is not published (no ``meta``).
    """
    if study not in STUDIES or study_part(study, 'meta') is None:
        raise HttpError(404, 'study not found')

    return CONTEXTS[study](state)


def _day_month(iso: Optional[str], year: bool = False) -> Optional[str]:
    """
    Compact date of the KPI notes: ``'10-09'`` or, with the year, ``'1-8-2026'``.

    Parameters
    ----------
    iso : str or None
        ISO date ``YYYY-MM-DD``.
    year : bool, optional
        Whether to add the year (then the day and the month go without leading zeros, as in the infographic).

    Returns
    -------
    str or None
        The date, or ``None`` without a valid date.
    """
    try:
        y, m, d = (int(piece) for piece in (iso or '').split('-'))
    except ValueError:
        return None

    return '{}-{}-{}'.format(d, m, y) if year else '{:02d}-{:02d}'.format(d, m)


def _previous_election(check: dict, meta: dict) -> dict:
    """
    Check of the last general election before the one of the study (2023 for the 29-N).

    Parameters
    ----------
    check : dict
        Data of the ``check`` part.
    meta : dict
        Data of the ``meta`` part (``election.date``).

    Returns
    -------
    dict
        The entry of ``check.elections`` with the latest date before the election of the study, or ``{}``.
    """
    day = _get(meta, 'election', 'date') or '9999-12-31'
    rows = [row for row in check.get('elections') or [] if (row.get('date') or '') < day]

    return max(rows, key=lambda row: row['date']) if rows else {}


def _long_date(iso: Optional[str], year: bool = True) -> Optional[str]:
    """
    Date in words, as the pill of the election says it: ``'29 de noviembre de 2026'``.

    Parameters
    ----------
    iso : str or None
        ISO date ``YYYY-MM-DD``.
    year : bool, optional
        Whether to add the year (without it, ``'23 de noviembre'``, as the card of question 3 dates its snapshot).

    Returns
    -------
    str or None
        The date, or ``None`` without a valid date.
    """
    try:
        y, m, d = (int(piece) for piece in (iso or '').split('-'))
    except ValueError:
        return None

    if not 1 <= m <= len(MONTHS_LONG):
        return None

    return '{} de {}'.format(d, MONTHS_LONG[m - 1]) + (' de {}'.format(y) if year else '')


def _figures(parts: dict) -> dict:
    """
    The figures that the texts of the CERA page quote, all taken from the parts.

    Parameters
    ----------
    parts : dict
        The data of every part by name (``{}`` for a missing one).

    Returns
    -------
    dict
        ``census_total``, ``electors_2023`` (the monthly close of the baseline date of the study, the base of
        the increment), ``growth_abs``, ``growth_pct``, ``baseline_year``, ``net_before``, ``net_after``, ``g1``,
        ``g2`` and ``ratio`` (the additions of the two periods the page shows and their pace: ``periods_version``
        says which, ``now`` or, when the part lacks it, ``article``), ``g1_article``, ``g2_article``,
        ``ratio_article`` (the replication of the article with its window), ``latam_rate``, ``rest_rate``,
        ``p_slope``, ``r``, ``n_ecological``, ``n_over_gap_2023``, ``decided_2023``, ``net_psoe_2023``,
        ``voters_projected``, ``votes_projected``, ``voters_2023``, ``litigation``, ``max_gain``, ``pool``,
        ``report``, ``sensitive_all`` and ``sensitive_countries`` (the shares of the sensitive provinces in the
        version of ``placement.sensitive`` the page shows, ``sensitive_version``), ``changed`` and ``n_changed``
        (the provinces whose seats change in the ``convocatoria`` scenario); ``None`` for what the parts do not
        have.
    """
    meta, census, vote = parts['meta'], parts['census'], parts['vote']
    placement, prediction, sensitivity = parts['placement'], parts['prediction'], parts['sensitivity']
    params = meta.get('params') or {}
    scenario = _get(prediction, 'scenarios', 'convocatoria') or {}
    census_new, new_electors = scenario.get('census'), scenario.get('new_electors')
    electors_2023 = census_new - new_electors if census_new is not None and new_electors is not None else None
    provinces = census.get('provinces') or []
    version = _census_version(census)
    shown = [_two_periods(row, version) for row in provinces]
    g1 = sum(row['g1'] or 0 for row in shown) if provinces else None
    g2 = sum(row['g2'] or 0 for row in shown) if provinces else None
    g1_article = sum(row.get('g1') or 0 for row in provinces) if provinces else None
    g2_article = sum(row.get('g2') or 0 for row in provinces) if provinces else None
    sensitive = placement.get('sensitive')
    sensitive_version = _version(sensitive)
    previous = _previous_election(parts['check'], meta)
    rates = params.get('participation') or {}
    voters = scenario.get('voters_projected')
    max_gain = _get(params, 'check', 'max_gain')
    report = prediction.get('report') or {}

    return {
        'census_total': _get(meta, 'election', 'census_total'),
        'electors_2023': electors_2023,
        'growth_abs': new_electors,
        'growth_pct': 100 * new_electors / electors_2023 if electors_2023 else None,
        'baseline_year': (_get(params, 'election', 'baseline') or previous.get('date') or '')[:4] or None,
        'net_before': _get(meta, 'regression', 'net_before'),
        'net_after': _get(meta, 'regression', 'net_after'),
        'g1': g1,
        'g2': g2,
        'ratio': g2 / g1 if g1 else None,
        'periods_version': version,
        'g1_article': g1_article,
        'g2_article': g2_article,
        'ratio_article': g2_article / g1_article if g1_article else None,
        'latam_rate': round(100 * rates['latam'], 2) if rates.get('latam') is not None else None,
        'rest_rate': round(100 * rates['rest'], 2) if rates.get('rest') is not None else None,
        'p_slope': _get(meta, 'regression', 'p_slope'),
        'r': _get(vote, 'ecological', 'r'),
        'n_ecological': _get(vote, 'ecological', 'n'),
        'n_over_gap_2023': previous.get('n_over_gap'),
        'decided_2023': [row.get('name') for row in previous.get('decided') or []],
        'net_psoe_2023': previous.get('net_psoe'),
        'voters_projected': voters,
        'votes_projected': scenario.get('votes_projected'),
        'voters_2023': scenario.get('voters_2023'),
        'litigation': _get(params, 'litigation', 'count'),
        'max_gain': max_gain if max_gain is not None else _get(meta, 'registered', 'max_gain'),
        'pool': _get(sensitivity, 'placement', 'pool'),
        'report': {key: report.get(key) for key in REPORT_KEYS},
        'sensitive_all': _get(sensitive, sensitive_version, 'all'),
        'sensitive_countries': _get(sensitive, sensitive_version, 'countries'),
        'sensitive_version': sensitive_version,
        'changed': bool(scenario.get('changed')) or any(row.get('change') for row in scenario.get('by_block') or []),
        'n_changed': len(scenario.get('changed') or []),
    }


def _kpis(figures: dict, meta: dict) -> list:
    """
    The three KPI rows of the head of the CERA page, for ``_macros.kpis``.

    Parameters
    ----------
    figures : dict
        ``_figures`` of the page.
    meta : dict
        Data of the ``meta`` part (``params.litigation.as_of``, ``election.census_closed``).

    Returns
    -------
    list of dict
        ``{'label', 'value', 'unit', 'support', 'ok', 'color'}``: the census of the election (with the growth
        against the previous general election as a ``.dlt`` arrow, so ``support`` is ``Markup``), the inscriptions
        in litigation (with the dates of the autos and the close of the census in force) and the expected CERA
        voters (with the participation rates by origin and the voters of the previous general election). A missing
        figure shows a dash and drops its piece of the note.
    """
    year = figures['baseline_year']
    census_note = ''

    if figures['growth_pct'] is not None:
        badge = delta_badge(figures['growth_pct'])
        census_note = Markup('<span class="dlt {}">{}</span> frente a {} ({})').format(
            badge['dir'], badge['text'] + ('%' if badge['dir'] != 'flat' else ''), year or 'la anterior',
            fmt_int(figures['electors_2023']))

    litigation = []

    if figures['litigation'] is not None:
        maintained = _day_month(_get(meta, 'params', 'litigation', 'as_of'))
        litigation.append('suspendidas por el Supremo el {}'.format(_day_month(SUSPENDED_ON))
                          + (', mantenido el {}'.format(maintained) if maintained else ''))

    closed = _day_month(_get(meta, 'election', 'census_closed'), year=True)

    if closed:
        litigation.append('censo vigente: cerrado el {}'.format(closed))

    voters = []

    if figures['latam_rate'] is not None:
        voters.append('~{} Latam'.format(fmt_pct(figures['latam_rate'], 0)))

    if figures['rest_rate'] is not None:
        voters.append('~{} resto'.format(fmt_pct(figures['rest_rate'], 0)))

    if figures['voters_2023'] is not None and year:
        voters.append('{}: {}'.format(year, fmt_int(figures['voters_2023'])))

    row = {'unit': '', 'ok': False, 'color': None}

    return [
        dict(row, label='Censo CERA 29-N', value=fmt_int(figures['census_total']), support=census_note),
        dict(row, label='Inscripciones en litigio', value=fmt_int(figures['litigation']), support=' · '.join(litigation)),
        dict(row, label='Votantes CERA esperados', value=fmt_int(figures['voters_projected']), support=' · '.join(voters)),
    ]


def _csv_links(study: str) -> list:
    """
    The CSV downloads of a study (``CSV_LABELS[study]``).

    Parameters
    ----------
    study : str
        Study slug.

    Returns
    -------
    list of dict
        ``{'label', 'href'}`` per CSV of ``bundle.STUDY_CSV[study]``, in that order; ``href`` is the ``api_url`` of its part
        with ``format=csv`` and its ``table``.
    """
    part_of = {name: part for part, names in bundle.STUDY_CSV_OF[study].items() for name in names}

    return [{'label': CSV_LABELS[study][name], 'href': api_url(study, part_of[name], kind='study', fmt='csv', table=name)}
            for name in bundle.STUDY_CSV[study]]


def _island(state: dict, parts: dict) -> dict:
    """
    The ``initial`` island of the CERA page: only what the charts draw (those of questions 1 and 2; the card of
    question 3 draws in HTML and CSS).

    Parameters
    ----------
    state : dict
        ``state`` of the common context.
    parts : dict
        The data of every part by name.

    Returns
    -------
    dict
        ``state``; ``census`` (``series``, ``marks`` and ``periods``, the two ``[start, end]`` periods the page
        shows: ``now``, or the article's when the part lacks them); ``origins`` (``name``, ``g1``, ``g2``,
        ``ratio`` of those two periods per origin); ``participation`` (``process``, ``origin``, ``rate``);
        ``ecological`` (``rows`` with ``name``, ``latam_share``, ``left_share``, ``census``, plus ``r`` and
        ``slope``); ``slope`` (the block margin of each regional election, ``community``, ``previous``, ``last``);
        ``cannibal`` (``community``, ``d_psoe``, ``d_other_left``) and ``sensitive`` (the version of
        ``placement.sensitive`` the page shows: ``period``, ``countries`` and ``all``).
    """
    census, vote, participation = parts['census'], parts['vote'], parts['participation']
    version = _census_version(census)
    sensitive = parts['placement'].get('sensitive') or {}
    ecological = vote.get('ecological') or {}
    regional = participation.get('autonomicas') or []

    return {
        'state': state,
        'census': {'series': census.get('series'), 'marks': census.get('marks'),
                   'periods': _get(census, 'periods', version)},
        'origins': [{'name': row.get('name'), **{key: value for key, value in _two_periods(row, version).items()
                                                 if key != 'c2_start'}} for row in census.get('origins') or []],
        'participation': [{key: row.get(key) for key in ('process', 'origin', 'rate')}
                          for row in participation.get('origin') or []],
        'ecological': {
            'rows': [{key: row.get(key) for key in ('name', 'latam_share', 'left_share', 'census')}
                     for row in ecological.get('rows') or []],
            'r': ecological.get('r'),
            'slope': ecological.get('slope'),
        },
        'slope': [{'community': row.get('community'), 'previous': _get(row, 'previous', 'margin'),
                   'last': _get(row, 'last', 'margin')} for row in regional],
        'cannibal': [{key: row.get(key) for key in ('community', 'd_psoe', 'd_other_left')} for row in regional],
        'sensitive': sensitive.get(_version(sensitive)),
    }


def cera_context(state: dict) -> dict:
    """
    Template context of the page of the CERA study (``/analisis/voto-cera``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus the data of the eight parts after ``meta`` under their names
        (``census``, ``participation``, ``vote``, ``placement``, ``prediction``, ``sensitivity``, ``majority``,
        ``check``) and the one of ``meta`` as ``study_meta`` (``meta`` stays the run metadata of the common
        context, which the footer reads); ``verdicts`` (``verdict_rows``), ``figures`` (``_figures``), ``kpis``
        (``_kpis``), ``registered`` (``{'at', 'claim'}`` of the registration, or ``None`` while it is a draft),
        ``checked`` (whether ``check.verdict`` is set), ``sources`` (``meta.sources``), ``csv_links``
        (``_csv_links``), ``article`` (``ARTICLE``), ``initial`` (``_island``) and ``election_day`` (the date of
        the election in words, ``_long_date``); the view models of the three questions, ``q1``, ``q2`` and ``q3``
        (``cera._question_1``, ``_question_2`` and ``_majority``, ``None`` without the ``majority`` part), and
        those of the debate and of the check, ``debate`` (``cera._debate``) and ``comprobacion`` (``cera._check``);
        ``increment`` (``cera._increment`` of ``prediction``: the two census scenarios the debate and the check
        read); for the card of question 3, ``snapshot_day`` (the ``as_of`` of its snapshot in words, without the
        year, or ``None``) and ``census_closed_day`` (the close of the census of the convocation, the same way),
        and ``words`` and ``masculine_words`` (``ban.words`` and ``ban.masculine_words``: a small count in words).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(CERA, part) or {} for part in bundle.STUDY_PARTS[CERA]}
    meta = parts['meta']
    figures = _figures(parts)
    q3 = _majority(parts['majority'], meta)
    context.update({part: data for part, data in parts.items() if part != 'meta'})
    context.update(
        study_meta=meta,
        verdicts=verdict_rows(),
        figures=figures,
        kpis=_kpis(figures, meta),
        registered={'at': meta['registered_at'], 'claim': _get(meta, 'registered', 'claim')}
        if meta.get('registered_at') else None,
        checked=parts['check'].get('verdict') is not None,
        sources=meta.get('sources') or [],
        csv_links=_csv_links(CERA),
        article=ARTICLE,
        initial=_island(context['state'], parts),
        election_day=_long_date(_get(meta, 'election', 'date')),
        q1=_question_1(parts['census'], figures),
        q2=_question_2(parts, figures),
        q3=q3,
        increment=_increment(parts['prediction']),
        snapshot_day=_long_date(q3['as_of'], year=False) if q3 else None,
        census_closed_day=_long_date(_get(meta, 'election', 'census_closed'), year=False),
        words=ban.words,
        masculine_words=ban.masculine_words,
        debate=_debate(parts, _previous_election(parts['check'], meta)),
        comprobacion=_check(parts),
    )

    return context


def study_published_at(study: str) -> Optional[str]:
    """
    Time of the last publication of a study.

    Parameters
    ----------
    study : str
        Study slug.

    Returns
    -------
    str or None
        ``published_at`` of the study in the manifest (ISO, UTC), or ``None`` without a manifest or without the
        entry.
    """
    try:
        return _get(site().manifest_data(), 'studies', study, 'published_at')
    except HttpError:
        return None


def lean_context(state: dict) -> dict:
    """
    Template context of the page of the CIS bias study (``/analisis/sesgo-cis``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``study_meta`` (the ``meta`` part), ``summary``, ``periods``
        (``meta.periods``), ``verdicts`` (``lean.verdict_rows``), ``kpis``, ``tests``, ``tech`` (``lean.tech_note``),
        ``compare`` (``lean.compare_boxes``), ``elections`` (the rows of the period with Tezanos, newest first),
        ``houses`` (the rows of the ranking with the ``href`` of the profile), ``runner_up`` (``lean.runner_up``: the
        house that follows the CIS, or ``None``), ``cis_leads`` (``lean.cis_leads``: whether the CIS tops the ranking,
        the condition of the strong titles of question 2), ``election`` (the part, or ``None``),
        ``sources``, ``csv_links``, ``initial`` (``lean.island`` plus the common ``state``), ``published_at``
        (``None`` without the entry in the manifest) and ``profile_study`` (``{'href', 'title'}`` of the profile
        study, which the page links once it is published; ``None`` before).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(lean.LEAN, part) or {} for part in bundle.STUDY_PARTS[lean.LEAN]}
    meta, summary = parts['meta'], parts['summary']
    periods = _get(meta, 'periods')
    context.update(
        study_meta=meta,
        summary=summary,
        periods=periods,
        verdicts=lean.verdict_rows(),
        kpis=lean.kpis(summary, periods),
        tests=lean.tests(summary),
        tech=lean.tech_note(summary),
        compare=lean.compare_boxes(summary, periods),
        elections=lean.election_rows(parts),
        houses=lean.house_rows(parts),
        runner_up=lean.runner_up(_get(parts['houses'], 'rows') or []),
        cis_leads=lean.cis_leads(_get(parts['houses'], 'rows') or []),
        election=parts['election'] or None,
        sources=meta.get('sources') or [],
        csv_links=_csv_links(lean.LEAN),
        initial=dict(lean.island(parts), state=context['state']),
        published_at=study_published_at(lean.LEAN),
        profile_study=_study_link(profile.PROFILE),
    )

    return context


def _study_link(study: str) -> Optional[dict]:
    """``{'href', 'title'}`` of a study with a page once it is published (its ``meta``), ``None`` before."""
    meta = study_part(study, 'meta') if study in STUDIES else None

    return {'href': '/analisis/' + study, 'title': meta.get('title') or study} if meta is not None else None


HERD_COMPARISONS = ('far_final', 'far_mid', 'mid_final')


def herd_context(state: dict) -> dict:
    """
    Template context of the page of the herd study (``/analisis/rebano``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``study_meta`` (the ``meta`` part), ``summary``, ``current`` (the
        block of the election in progress, ``None`` without it), ``weeks_text`` (``herd.weeks_text``), ``weeks_rows``
        (whether past elections have a ratio by weeks: the chart is drawn), ``weeks_since`` (``herd.weeks_since``),
        ``initial`` (the island of the page script: the ``weeks`` part, ``{}`` without it, and the common
        ``state``), ``verdicts`` (``herd.verdicts``), ``kpis``,
        ``bars`` (``herd.bars`` of the ``elections`` rows), ``squares`` (``far_mid`` and ``mid_final``), ``live``
        (``herd.live_text``), ``live_rows`` (``herd.live_rows``), ``chance`` (per comparison: the probability of its
        sign test in words), ``ci`` (the interval of the median change of ``far_final`` and ``mid_final``),
        ``pooled`` (the sentences of the joint test: ``far_final`` and ``both``), ``robustness_text`` and
        ``robustness_rows`` (the note of robustness), ``chance_test`` (the block of the ``chance`` part, the
        null-hypothesis test of question 3: ``None`` without it, and then the page leaves out card 3, its answer, its
        sentence of the method and its CSV), ``null_text`` and ``null_sentences`` (``herd.null_text`` and
        ``herd.null_sentences``), ``null_summary`` (``herd.null_summary_text``), ``null_p_one`` (the one-sided p of the
        expert note, ``herd.p_text``; ``None`` unless the observed change is a fall), ``sigmas`` (``herd.sigmas``),
        ``csv_links``, ``sources``, ``published_at`` and the flags of ``herd.flags`` (``has_run``, ``held``,
        ``days_left``, ``year``, ``election_day``, ``veda_date``, ``after_veda``, ``final_start``, ``final_started``).
        The island ``initial`` also carries ``chance`` (the block, ``None`` without it).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(herd.HERD, part) or {} for part in bundle.STUDY_PARTS[herd.HERD]}
    meta, summary = parts['meta'], parts['summary']
    current = _get(parts['current'], 'current') or None
    flag = herd.flags(meta, current)
    since = herd.weeks_since(parts['weeks'])
    chance = _get(parts['chance'], 'chance') or None
    # without the test, its CSV is not offered either: the page stays as it was before the third card
    csv_links = [link for link in _csv_links(herd.HERD) if chance or '/chance' not in link['href']]
    context.update(flag)
    context.update(
        study_meta=meta,
        summary=summary,
        current=current,
        weeks_text=herd.weeks_text(parts['weeks']),
        weeks_rows=since is not None,
        weeks_since=since,
        verdicts=herd.verdicts(summary, chance),
        kpis=herd.kpis(summary, current, flag),
        bars=herd.bars(_get(parts['elections'], 'rows') or []),
        squares={key: herd.squares(_get(summary, 'comparisons', key)) for key in ('far_mid', 'mid_final')},
        live=herd.live_text(current, flag),
        live_rows=herd.live_rows(current),
        chance={key: herd.chance_text(_get(summary, 'comparisons', key, 'sign_p')) for key in HERD_COMPARISONS},
        ci={key: herd.ci_text(_get(summary, 'comparisons', key)) for key in ('far_final', 'mid_final')},
        pooled={'far_final': herd.pooled_text(_get(summary, 'comparisons', 'far_final'), 'al final',
                                              'lejos de la votación'),
                'both': herd.pooled_both_text(_get(summary, 'comparisons', 'mid_final'),
                                              _get(summary, 'comparisons', 'far_mid'))},
        robustness_text=herd.robustness_text(summary),
        robustness_rows=herd.robustness_rows(summary),
        chance_test=chance,
        null_text=herd.null_text(chance),
        null_sentences=herd.null_sentences(chance),
        null_summary=herd.null_summary_text(chance),
        null_p_one=herd.hard_spaces(herd.p_text(_get(chance, 'p_one')))
        if (_get(chance, 'change') or 0) < 0 else None,
        sigmas=herd.sigmas(chance),
        csv_links=csv_links,
        sources=meta.get('sources') or [],
        published_at=study_published_at(herd.HERD),
        initial={'weeks': parts['weeks'], 'chance': chance, 'state': context['state']},
    )

    return context


def shy_context(state: dict) -> dict:
    """
    Template context of the page of the shy-vote study (``/analisis/voto-oculto``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``study_meta`` (the ``meta`` part), ``summary``, ``elections`` (the
        rows of the part), ``fig`` (``shy.figure_blocks``), ``verdicts`` (``shy.verdict_rows``), ``kpis``,
        ``left_rows`` (the table of question 1), ``vox_tests`` (the boxes of question 2), ``party_rows`` (the table
        of question 3), ``after`` (``shy.after_rows``: the card «Después del 29-N»), ``texts`` (``shy.texts``: the prose fragments of the
        conditioned sentences), ``csv_links``, ``sources``, ``published_at``, ``initial`` (``shy.island`` plus the
        common ``state``) and the flags of ``shy.flags`` (``has_run``, ``held``, ``p1_yes``, ``psoe_streak``...).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(shy.SHY, part) or {} for part in bundle.STUDY_PARTS[shy.SHY]}
    meta, summary = parts['meta'], parts['summary']
    elections = _get(parts['elections'], 'rows') or []
    context.update(shy.flags(summary, meta))
    context.update(
        study_meta=meta,
        summary=summary,
        elections=elections,
        fig=shy.figure_blocks(summary),
        verdicts=shy.verdict_rows(summary),
        kpis=shy.kpis(summary, meta),
        left_rows=shy.left_rows(summary, elections, meta),
        vox_tests=shy.vox_tests(summary),
        party_rows=shy.party_rows(summary),
        after=shy.after_rows(summary, elections, meta),
        texts=shy.texts(summary, elections, meta),
        csv_links=_csv_links(shy.SHY),
        sources=meta.get('sources') or [],
        published_at=study_published_at(shy.SHY),
        initial=dict(shy.island(parts), state=context['state']),
    )

    return context


def profile_context(state: dict) -> dict:
    """
    Template context of the page of the profile study (``/analisis/perfil-voto``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``study_meta`` (the ``meta`` part), ``summary``, ``provisional``
        (whether the result of the election is provisional: ``meta.election.provisional``, definitive without it),
        ``approximate`` (whether the block margin of the published estimate is approximate), ``verdicts``
        (``profile.verdicts`` with the profiles), ``kpis``, ``texts`` (``profile.texts``: the conditioned sentences
        and the figures they quote), ``sample_rows`` and ``margin`` (the two charts of question 1), ``versions`` and
        ``steps`` (the two tables of question 2), ``calibration`` and ``undecided`` (the counts of the cooking the
        method quotes, ``{}`` per layer or rule without them), ``sample_color``, ``country_color`` and
        ``main_labels`` (the colours of the chart of the sample and the parties of the two tables), ``fades`` (the
        lists of «Lo que parece y no es», ``[]`` when none fades), ``votes`` (the votes of the selector),
        ``estimate_table`` (the table of every version of «Ver los datos»), ``lean_study`` (``{'href', 'title'}``
        of «El sesgo del CIS de Tezanos» once published), ``csv_links`` (the profiles first), ``sources``,
        ``published_at`` and ``initial`` (``profile.island`` plus the common ``state``).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(profile.PROFILE, part) or {} for part in bundle.STUDY_PARTS[profile.PROFILE]}
    meta, summary, estimate = parts['meta'], parts['summary'], parts['estimate']
    profiles = _get(parts['profiles'], 'rows') or []
    ideology = _get(parts['ideology'], 'rows') or []
    provisional = profile.provisional(meta)
    approximate = profile.is_approximate(meta)
    alpha = _get(meta, 'params', 'alpha') or profile.ALPHA
    verdicts = profile.verdicts(summary, profiles, alpha)
    blocks = _get(meta, 'election', 'blocks') or {}
    catalog = context['catalog']  # a `Catalog`: a party it lacks gets the grey of the others, never a KeyError
    colors = {party: catalog[party]['color']
              for party in set(profile.MAIN) | {members[0] for members in blocks.values() if members}}
    links = dict(zip(bundle.STUDY_CSV[profile.PROFILE], _csv_links(profile.PROFILE)))
    context.update(
        study_meta=meta,
        summary=summary,
        provisional=provisional,
        approximate=approximate,
        verdicts=verdicts,
        kpis=profile.kpis(summary, approximate),
        texts=profile.texts(meta, summary, parts['sample'], estimate, verdicts),
        sample_rows=profile.sample_rows(parts['sample']),
        margin=profile.margin_rows(summary, provisional, colors),
        versions=profile.versions_table(estimate, provisional, approximate),
        steps=profile.steps_table(estimate, _get(meta, 'params', 'cooking', 'turnout_min')),
        calibration={layer: _get(estimate, 'calibration', layer) or {} for layer in ('recall', 'result')},
        undecided={rule: _get(estimate, 'undecided', rule) or {}
                   for rule in ('sympathy', 'probability', 'closeness', 'none')},
        sample_color=profile.SAMPLE_COLOR,
        country_color=profile.COUNTRY_COLOR,
        main_labels=list(profile.MAIN),
        fades=profile.fades(profiles, meta),
        votes=profile.votes_of(meta),
        estimate_table=profile.estimate_rows(estimate, provisional),
        lean_study=_study_link(lean.LEAN),
        csv_links=[links[name] for name in ('profiles', 'estimate') if name in links],
        sources=meta.get('sources') or [],
        published_at=study_published_at(profile.PROFILE),
        initial=dict(profile.island(profiles, ideology, meta, summary, colors, alpha), state=context['state']),
    )

    return context


def _scope_names() -> dict:
    """Scope code → name of the scopes catalogue crossed with the manifest (``site().scopes()``)."""
    return {row['code']: row['name'] for row in site().scopes()['scopes']}


def ban_context(state: dict) -> dict:
    """
    Template context of the page of the clandestine polls study (``/analisis/andorra``).

    Parameters
    ----------
    state : dict
        Validated page parameters (``parse_state``).

    Returns
    -------
    dict
        ``common_context`` of ``/analisis`` plus ``study_meta`` (the ``meta`` part), ``summary``, ``params``
        (``meta.params``), ``verdicts`` (``ban.verdicts``), ``lead`` (``ban.lead_text``), ``kpis``, ``tests`` (the
        three boxes of question 2, ``[]`` without a model), ``answers`` (the sentences of the summary cards),
        ``elections`` (``ban.election_rows``), ``exception`` (``ban.exception_text``, with the names of the scopes
        catalogue), ``cells`` (``ban.cell_groups``), ``model_rows``, ``sums`` (``{'p1', 'p2', 'p3'}``, the summary
        sentences of the questions; ``p2`` ``None`` without a model), ``moves`` (``ban.moves_text``), ``houses``
        (with the ``href`` of the profile), ``panels`` (``ban.panel_names``), ``big_rows``, ``latest`` (the card of
        the election in progress, ``ban.latest_card``: nothing of the ``latest`` part while it is closed), ``pills``,
        ``counts`` (``ban.counts``), ``sources``, ``csv_links``, ``published_at`` and ``initial`` (``ban.island``
        plus the common ``state``).

    Raises
    ------
    HttpError
        503 without a bundle.
    """
    context = common_context(state, '/analisis')
    parts = {part: study_part(ban.BAN, part) or {} for part in bundle.STUDY_PARTS[ban.BAN]}
    meta, summary = parts['meta'], parts['summary']
    params = _get(meta, 'params') or {}
    elections = _get(parts['elections'], 'rows') or []
    cells = _get(parts['cells'], 'rows') or []
    houses = _get(parts['houses'], 'rows') or []
    card = ban.latest_card(parts['latest'], _get(meta, 'next'))
    context.update(
        study_meta=meta,
        summary=summary,
        params=params,
        verdicts=ban.verdicts(summary, houses),
        lead=ban.lead_text(summary, cells, params),
        kpis=ban.kpis(summary, elections, cells, params),
        tests=ban.tests(summary, elections, cells),
        answers=ban.answers(summary, elections, houses),
        elections=ban.election_rows(parts['elections'], summary, params),
        exception=ban.exception_text(summary, _scope_names()),
        cells=ban.cell_groups(cells),
        model_rows=ban.model_rows(elections, summary),
        sums={'p1': ban.p1_sum(summary), 'p2': ban.p2_sum(summary, elections, cells),
              'p3': ban.p3_sum(summary, houses)},
        moves=ban.moves_text(cells),
        houses=ban.house_rows(houses),
        panels=ban.panel_names(houses, _get(parts['pairs'], 'rows') or [], params),
        big_rows=ban.big_rows(parts['houses']),
        latest=card,
        pills=ban.pills(summary, params, card),
        counts=ban.counts(summary, params),
        sources=meta.get('sources') or [],
        csv_links=_csv_links(ban.BAN),
        published_at=study_published_at(ban.BAN),
        initial=dict(ban.island(parts['pairs'], params), state=context['state']),
    )

    return context


# Context builder of each study of ``STUDIES``
CONTEXTS = {CERA: cera_context, lean.LEAN: lean_context, herd.HERD: herd_context, shy.SHY: shy_context,
            ban.BAN: ban_context, profile.PROFILE: profile_context}
