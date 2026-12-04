"""
View models of the page of the profile study (``/analisis/perfil-voto``, «Quién votó a quién el 29-N»): the verdicts
of the three questions, the KPI rows, the two HTML and CSS charts of question 1, the tables of the estimate of
question 2, the conditioned sentences of the texts, the lists of «Lo que parece y no es», the data tables and the
``initial`` island with what the selector of the six votes changes (the panels of question 3, «Lo más marcado», the
ideology and the profile table of «Ver los datos»).

``analisis.profile_context`` assembles them from the published parts; each function takes the data it reads and
returns what the template renders, with a dash, ``None`` or an empty structure for what the parts do not have, never
an error. The rules of the verdicts and of the texts are those of the approved mockup (spec «Maqueta»). PSOE − PP and
the block margin (Izquierda − Derecha) are in points of vote; an error is estimate minus result, so a positive error
of the block margin gives the left more margin than it had.
"""
from math import log
from typing import Optional

from .cera import MONTHS_LONG, _get
from .filters import DASH, fmt_int, fmt_num
from .herd import names

PROFILE = 'perfil-voto'
QUESTIONS = ('¿Por qué falló el CIS?', '¿Qué da una cocina por recuerdo de voto?', '¿Quién votó a cada partido?')
# The votes the study profiles (M10), when the parameters do not say; the parties of the tables of the estimate
VOTES = ('PP', 'PSOE', 'VOX', 'FA', 'Izquierda', 'Derecha')
MAIN = ('PP', 'PSOE', 'VOX', 'FA')
LAYERS = ('alone', 'adjusted')
# Significance of the Holm-corrected p-values, when the parameters do not say (M11)
ALPHA = 0.05
# Question 1: the share of the correction of the recall that the published estimate makes, below which it corrects
# little and «a medias»; question 2: the block-margin error below which the cooking hits the blocks (points)
SHARE_LOW, SHARE_HIGH = 0.5, 0.9
BLOCKS_HIT = 1.5
# The sum of PP and Vox «sale casi bien» within this many points of the result
SUM_CLOSE = 2
# A mean error by province «no es cosa de unas pocas provincias» when it is at least this share of the mean error
# without its sign (the signs agree in most provinces)
PROVINCES_AGREE = 0.75
# A gap in the recall of the PSOE of this many points or more is «mucho más»
RECALL_GAP = 5
# The colour of a party outside the catalogue (the site's grey of the others)
GREY = '#9298ac'
# The sample and the country in the chart of question 1
SAMPLE_COLOR, COUNTRY_COLOR = '#1d4f86', '#b9bdc8'
# How the texts name the parties and blocks: subject, after «a» and after «el voto»
PROSE = {'PP': 'el PP', 'PSOE': 'el PSOE', 'VOX': 'Vox', 'FA': 'FA', 'Izquierda': 'la izquierda',
         'Derecha': 'la derecha'}
TO = {'PP': 'al PP', 'PSOE': 'al PSOE', 'VOX': 'a Vox', 'FA': 'a FA', 'Izquierda': 'a la izquierda',
      'Derecha': 'a la derecha'}
# Public names of the cells of the recall of 2023 (the others keep their sigla)
CELLS = {'ABST': 'No votó', 'OTHER': 'Otros, blanco y nulo', 'SUMAR': 'Sumar', 'EHB': 'EH Bildu', 'JxCat': 'Junts'}
# Public names of the candidatures of the CIS added up in FA, where the sigla alone says little
CANDIDATURES = {'UPC': 'la lista canaria UPC'}
# The variables of the profiles (M9): title of the panel, short name of the verdict, name in a sentence
VARIABLES = {'sexo': 'Sexo', 'edad': 'Edad', 'estudios': 'Estudios', 'ingresos': 'Ingresos del hogar al mes',
             'religiosidad': 'Religiosidad', 'situacion_laboral': 'Situación laboral',
             'clase': 'Clase social, según cada uno', 'municipio': 'Tamaño del municipio',
             'estado_civil': 'Estado civil', 'nacimiento': 'País de nacimiento'}
SHORT = {'sexo': 'sexo', 'edad': 'edad', 'estudios': 'estudios', 'ingresos': 'ingresos', 'religiosidad': 'religión',
         'situacion_laboral': 'situación laboral', 'clase': 'clase', 'municipio': 'municipio',
         'estado_civil': 'estado civil', 'nacimiento': 'país de nacimiento'}
VARIABLE_PROSE = {'sexo': 'el sexo', 'edad': 'la edad', 'estudios': 'los estudios', 'ingresos': 'los ingresos',
                  'religiosidad': 'la religiosidad', 'situacion_laboral': 'la situación laboral',
                  'clase': 'la clase social', 'municipio': 'el tamaño del municipio',
                  'estado_civil': 'el estado civil', 'nacimiento': 'el país de nacimiento'}
# The versions of the estimate as the page names them
VERSIONS = {'result': 'Resultado del 29-N', 'published': 'CIS publicado', 'raw': 'Pesos del CIS',
            'cooked': 'Nuestra cocina', 'direct': 'Intención directa, pesos del CIS',
            'recall': 'Recuerdo de voto de 2023', 'recall_turnout': 'Recuerdo y participación'}
# The steps of the cooking, in order, and the subject of their sentence
STEPS = ('direct', 'recall', 'recall_turnout', 'cooked')
STEP_SUBJECTS = {'recall': 'El recuerdo de voto', 'recall_turnout': 'La regla de participación',
                 'cooked': 'Dar partido a los indecisos'}
# Small counts in words, masculine («seis votos», «diez variables» is feminine but the same word from two on)
WORDS = ('ninguno', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez')


def _is_num(x) -> bool:
    """Whether ``x`` is a real number (not a bool)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def number(x, digits: int = 1) -> str:
    """A number with the typographic minus: ``'−4,1'``, ``'7,8'``; a dash without one."""
    if not _is_num(x):
        return DASH

    text = fmt_num(abs(x), digits)

    return ('−' if x < 0 and any(c in '123456789' for c in text) else '') + text


def signed(x, digits: int = 1) -> str:
    """A difference with its sign, as the mockup writes it: ``'+17,6'``, ``'−4,1'`` and no sign at zero (``'0,0'``)."""
    if not _is_num(x):
        return DASH

    text = fmt_num(abs(x), digits)

    if not any(c in '123456789' for c in text):
        return text

    return ('−' if x < 0 else '+') + text


def points(x, digits: int = 1) -> str:
    """A size in points, without its sign: ``'4,1'``."""
    return fmt_num(abs(x), digits) if _is_num(x) else DASH


def pct_text(x, digits: int = 0) -> str:
    """A percentage in the prose: ``'37 %'``."""
    return fmt_num(x, digits) + ' %' if _is_num(x) else DASH


def pct_chart(x, digits: int = 0) -> str:
    """A percentage in a chart or a table: ``'37,4%'``."""
    return fmt_num(x, digits) + '%' if _is_num(x) else DASH


def ratio(x) -> str:
    """An odds ratio or a relative risk, with two decimals."""
    return fmt_num(x, 2) if _is_num(x) else DASH


def word(n) -> str:
    """A small count in words («seis»), larger ones in figures."""
    return WORDS[n] if isinstance(n, int) and 0 <= n < len(WORDS) else fmt_int(n)


def upper_first(text: str) -> str:
    """The text with its first letter in capitals."""
    return text[:1].upper() + text[1:]


def _day(iso: Optional[str]) -> Optional[tuple]:
    """``(year, month, day)`` of an ISO date, or ``None``."""
    try:
        y, m, d = (int(piece) for piece in (iso or '').split('-'))
    except ValueError:
        return None

    return (y, m, d) if 1 <= m <= 12 else None


def long_date(iso: Optional[str], year: bool = True) -> str:
    """«29 de noviembre de 2026» (without the year, «29 de noviembre»); a dash without a date."""
    day = _day(iso)

    if day is None:
        return DASH

    return '{} de {}'.format(day[2], MONTHS_LONG[day[1] - 1]) + (' de {}'.format(day[0]) if year else '')


def fieldwork_span(fieldwork) -> str:
    """The fieldwork after «del»: «7 al 30 de octubre», or «28 de septiembre al 5 de octubre»; a dash without it."""
    start, end = (_day(iso) for iso in (list(fieldwork or []) + [None, None])[:2])

    if start is None or end is None:
        return DASH

    if start[1] == end[1]:
        return '{} al {} de {}'.format(start[2], end[2], MONTHS_LONG[end[1] - 1])

    return '{} al {}'.format(long_date(fieldwork[0], year=False), long_date(fieldwork[1], year=False))


def turnout_rule(minimum) -> str:
    """The rule of turnout (M5) after «se dan»: «un 9 ó un 10», «un 10» or «del 8 al 10»."""
    if minimum == 10:
        return 'un 10'

    if minimum == 9:
        return 'un 9 ó un 10'

    return 'del {} al 10'.format(fmt_int(minimum)) if _is_num(minimum) else DASH


def _holm(layer: Optional[dict], alpha: float = ALPHA) -> bool:
    """Whether an estimate passes the Holm correction."""
    return bool(layer) and _is_num(layer.get('p_holm')) and layer['p_holm'] < alpha


def advantage(x, digits: int = 1) -> str:
    """PSOE − PP after «da»: «al PSOE 7,8 puntos de ventaja» or «al PP 2,0 puntos de ventaja»."""
    if not _is_num(x):
        return 'una ventaja de {} puntos'.format(DASH)

    return '{} {} puntos de ventaja'.format('al PSOE' if x >= 0 else 'al PP', points(x, digits))


def ahead(x, digits: int = 1) -> str:
    """PSOE − PP after «da»: «al PSOE 1,7 puntos por delante del PP» or «al PP 1,7 puntos por delante del PSOE»."""
    if not _is_num(x):
        return DASH

    return ('al PSOE {} puntos por delante del PP' if x >= 0 else 'al PP {} puntos por delante del PSOE').format(
        points(x, digits))


def winner(x, digits: int = 1) -> str:
    """The result of PSOE − PP after «ganó»: «el PP por 4,1» or «el PSOE por 4,1»."""
    if not _is_num(x):
        return DASH

    return '{} por {}'.format('el PSOE' if x > 0 else 'el PP', points(x, digits))


def provisional(meta: Optional[dict]) -> bool:
    """Whether the result of the election the study was computed on is provisional: a missing flag is definitive."""
    return bool(_get(meta, 'election', 'provisional'))


def votes_of(meta: Optional[dict]) -> list:
    """The votes the study profiles: ``params.votes`` of the ``meta``, or ``VOTES``."""
    return list(_get(meta, 'params', 'votes') or VOTES)


def variables_of(meta: Optional[dict], profiles: list = ()) -> list:
    """The variables of the profiles in the order of the parameters (M9), or in the order of the rows without them."""
    found = list(_get(meta, 'params', 'variables') or {})

    for row in profiles:
        if row.get('variable') not in found:
            found.append(row.get('variable'))

    return found


def categories_of(meta: Optional[dict], variable: str) -> list:
    """The categories of a variable in the order of the parameters (a map of codes gives each name once)."""
    categories = _get(meta, 'params', 'variables', variable, 'categories') or []

    if isinstance(categories, dict):
        return list(dict.fromkeys(categories.values()))

    return list(categories)


def variable_counts(profiles: list, alpha: float = ALPHA) -> dict:
    """
    How many effects of each variable pass the Holm correction, summing the votes.

    Returns
    -------
    dict
        ``{variable: {'alone', 'adjusted', 'effect'}}`` in the order the variables first appear: the effects that
        pass alone and with every variable, and the largest ``|log odds ratio|`` among those that pass adjusted.
    """
    counts = {}

    for row in profiles:
        variable = row.get('variable')
        entry = counts.setdefault(variable, {'alone': 0, 'adjusted': 0, 'effect': 0.0})

        if row.get('reference'):
            continue

        if _holm(row.get('alone'), alpha):
            entry['alone'] += 1

        adjusted = row.get('adjusted')

        if _holm(adjusted, alpha):
            entry['adjusted'] += 1

            if _is_num(adjusted.get('odds_ratio')) and adjusted['odds_ratio'] > 0:
                entry['effect'] = max(entry['effect'], abs(log(adjusted['odds_ratio'])))

    return counts


def _share(summary: dict) -> Optional[float]:
    """The share of the correction of PSOE − PP by the recall (raw − cooked) that the published estimate makes."""
    raw, published, cooked = (summary.get('psoe_pp_' + key) for key in ('raw', 'published', 'cooked'))

    if not all(_is_num(x) for x in (raw, published, cooked)) or raw - cooked <= 0:
        return None

    return (raw - published) / (raw - cooked)


def verdicts(summary: Optional[dict], profiles: list = (), alpha: float = ALPHA) -> dict:
    """
    The verdicts of the three questions (spec «Maqueta»).

    Parameters
    ----------
    summary : dict or None
        The ``summary`` part.
    profiles : list of dict, optional
        The rows of the ``profiles`` part, for question 3 (without them it says «NADA CLARO»).
    alpha : float, optional
        Significance of the Holm-corrected p-values.

    Returns
    -------
    dict
        ``q1``, ``q2`` and ``q3``, each ``{'label', 'tone', 'question'}`` plus: ``q1`` the ``share`` of the
        correction of the recall in PSOE − PP that the published estimate makes and its ``phrase`` («menos de la
        mitad»...); ``q2`` whether the cooking is ``closer`` to the result than the published estimate (a smaller
        block-margin error in absolute value, whatever the verdict); ``q3`` the ``top`` three
        variables by effects that pass Holm with every variable (ties by the strongest effect), the variables that
        ``vanish`` (some effect alone, none adjusted) and their ``counts`` (``variable_counts``). A dash and the
        orange tone without the figures.
    """
    summary = summary or {}
    share = _share(summary)

    if share is None:
        q1 = {'label': DASH, 'tone': 'q2', 'phrase': ''}
    elif share < SHARE_LOW:
        q1 = {'label': 'CORRIGE POCO', 'tone': 'q3', 'phrase': 'menos de la mitad'}
    elif share < SHARE_HIGH:
        q1 = {'label': 'CORRIGE A MEDIAS', 'tone': 'q2', 'phrase': 'una parte'}
    else:
        q1 = {'label': 'CORRIGE COMO EL RECUERDO', 'tone': 'q1', 'phrase': 'casi todo'}

    cooked, published = summary.get('block_margin_error_cooked'), summary.get('block_margin_error_published')

    closer = _is_num(cooked) and _is_num(published) and abs(cooked) < abs(published)

    if not _is_num(cooked):
        q2 = {'label': DASH, 'tone': 'q2'}
    elif abs(cooked) < BLOCKS_HIT:
        q2 = {'label': 'ACIERTA LOS BLOQUES', 'tone': 'q2'}
    elif closer:
        q2 = {'label': 'SE ACERCA MÁS', 'tone': 'q2'}
    else:
        q2 = {'label': 'NO MEJORA', 'tone': 'q3'}

    q2['closer'] = closer

    counts = variable_counts(list(profiles), alpha)
    order = list(counts)
    ranked = sorted(order, key=lambda v: (-counts[v]['adjusted'], -counts[v]['effect'], order.index(v)))
    top = [v for v in ranked if counts[v]['adjusted'] > 0][:3]
    vanish = [v for v in order if counts[v]['alone'] > 0 and counts[v]['adjusted'] == 0]
    q3 = {'label': names([SHORT.get(v, v) for v in top]).upper() if top else 'NADA CLARO', 'tone': 'qb',
          'top': top, 'vanish': vanish, 'counts': counts}

    return {'q1': dict(q1, question=QUESTIONS[0], share=share), 'q2': dict(q2, question=QUESTIONS[1]),
            'q3': dict(q3, question=QUESTIONS[2])}


def kpis(summary: Optional[dict], approximate: bool = True) -> list:
    """
    The three rows of the ``m.kpis`` macro: the block-margin error with the weights of the CIS (and the one of the
    published estimate), the one of our cooking (and the result) and the associations that fade when adjusted.
    """
    summary = summary or {}
    result = summary.get('block_margin_result')

    if _is_num(result) and result < 0:
        lead = 'La derecha sacó {} puntos más que la izquierda.'.format(points(result))
    elif _is_num(result):
        lead = 'La izquierda sacó {} puntos más que la derecha.'.format(points(result))
    else:
        lead = ''

    rows = [
        {'label': 'Error del margen entre bloques con los pesos del CIS',
         'value': signed(summary.get('block_margin_error_raw')), 'unit': ' puntos',
         'support': 'La estimación que publicó el CIS se desvía {}{}. En positivo, más margen para la izquierda del '
                    'que tuvo.'.format(signed(summary.get('block_margin_error_published')),
                                       ' (aproximado)' if approximate else '')},
        {'label': 'Con los mismos datos y nuestra cocina',
         'value': signed(summary.get('block_margin_error_cooked')), 'unit': ' puntos',
         'support': ('Los mismos datos, pesados por el recuerdo de voto de 2023. ' + lead).strip()},
        {'label': 'Asociaciones que se caen al ajustar',
         'value': '{} de {}'.format(fmt_int(summary.get('n_fades')), fmt_int(summary.get('n_holm_alone'))), 'unit': '',
         'support': 'De {} efectos medidos, {} pasan la corrección por comparaciones múltiples a solas y {} con todas '
                    'las variables a la vez.'.format(fmt_int(summary.get('n_coefficients')),
                                                     fmt_int(summary.get('n_holm_alone')),
                                                     fmt_int(summary.get('n_holm_adjusted')))},
    ]

    return [dict(row, ok=False, color=None) for row in rows]


def _width(x, top) -> str:
    """The width of a bar in % of the longest, for an inline style."""
    return '{:.2f}'.format(100 * x / top) if _is_num(x) and top else '0'


def sample_rows(sample: Optional[dict]) -> list:
    """
    The recall of 2023 in the sample against the country, by the vote of the country (largest first).

    Returns
    -------
    list of dict
        ``{'cell', 'label', 'sample', 'country', 'diff', 'sample_width', 'country_width'}``: the public name of the
        cell, the two shares with one decimal, their difference with its sign and the widths of the two bars (in %
        of the longest).
    """
    rows = [row for row in _get(sample, 'rows') or [] if _is_num(row.get('sample')) and _is_num(row.get('country'))]
    rows.sort(key=lambda row: -row['country'])
    top = max([max(row['sample'], row['country']) for row in rows] or [0])

    return [{'cell': row.get('cell'), 'label': CELLS.get(row.get('cell'), row.get('cell')),
             'sample': pct_chart(row['sample'], 1), 'country': pct_chart(row['country'], 1),
             'sample_value': number(row['sample'], 1), 'country_value': number(row['country'], 1),
             'diff': signed(row['sample'] - row['country']),
             'sample_width': _width(row['sample'], top), 'country_width': _width(row['country'], top)}
            for row in rows]


def _cell(sample: Optional[dict], cell: str) -> dict:
    """The row of a cell of the ``sample`` part, ``{}`` without it."""
    return next((row for row in _get(sample, 'rows') or [] if row.get('cell') == cell), {})


def margin_rows(summary: Optional[dict], is_provisional: bool, colors: Optional[dict] = None) -> dict:
    """
    The bars of PSOE − PP in four versions (question 1): from zero, to the right when the PSOE is ahead.

    Returns
    -------
    dict
        ``zero`` (the position of the zero line, in %) and ``rows``, ``{'label', 'sub', 'value', 'left', 'width',
        'color', 'side'}`` per version with a figure: the left and the width of the bar in %, its colour (the PSOE's
        to the right, the PP's to the left) and the side its label hangs from (``'left'`` with the offset from the
        left edge, ``'right'`` from the right edge, ``at`` in %).
    """
    summary, colors = summary or {}, colors or {}
    versions = [('raw', 'los microdatos tal cual'), ('published', 'su estimación de voto'),
                ('cooked', 'los mismos microdatos'),
                ('result', 'escrutinio provisional' if is_provisional else 'escrutinio')]
    found = [(key, sub, summary.get('psoe_pp_' + key)) for key, sub in versions]
    found = [(key, sub, value) for key, sub, value in found if _is_num(value)]

    if not found:
        return {'zero': '0', 'rows': []}

    values = [value for _, _, value in found]
    hi = max(5, -(-max(abs(v) for v in values) // 5) * 5)
    lo = -max(5, -(-abs(min(0, *values)) // 5) * 5)

    def x(v):
        """Position of a value on the axis, in percent of its width."""
        return 100 * (v - lo) / (hi - lo)

    zero = x(0)
    rows = []

    for key, sub, value in found:
        a, b = min(zero, x(value)), max(zero, x(value))
        rows.append({'label': VERSIONS[key], 'sub': sub, 'value': signed(value), 'left': '{:.2f}'.format(a),
                     'width': '{:.2f}'.format(b - a),
                     'color': colors.get('PSOE' if value >= 0 else 'PP', GREY),
                     'side': 'left' if value >= 0 else 'right',
                     'at': '{:.2f}'.format(b if value >= 0 else 100 - a)})

    return {'zero': '{:.2f}'.format(zero), 'rows': rows}


def _errors(estimate: Optional[dict]) -> dict:
    """The rows of ``estimate.errors`` by version and party (``psoe_pp`` and ``block_margin`` included)."""
    out = {}

    for row in _get(estimate, 'errors') or []:
        out.setdefault(row.get('version'), {})[row.get('party')] = row

    return out


def published_ranges(estimate: Optional[dict]) -> dict:
    """The seat ranges the CIS published, by sigla: ``{'PSOE': (134, 143)}``; those without a range left out."""
    return {row['sigla']: (row['lo'], row['hi']) for row in _get(estimate, 'published_seats') or []
            if row.get('sigla') and _is_num(row.get('lo')) and _is_num(row.get('hi'))}


def is_approximate(meta: Optional[dict]) -> bool:
    """Whether the block margin of the published estimate is approximate: a list of the CIS mixes blocks
    («ERC-Podemos»)."""
    return any(row.get('name') == 'ERC-Podemos' for row in _get(meta, 'params', 'published', 'candidatures') or [])


def versions_table(estimate: Optional[dict], provisional: bool = False, approximate: bool = True) -> list:
    """
    The estimate of the 29-N in four versions (question 2): the result, the published estimate, the microdata with
    the weights of the CIS and our cooking.

    Parameters
    ----------
    estimate : dict or None
        The ``estimate`` part.
    provisional : bool, optional
        Whether the result is provisional (the label of its row says so).
    approximate : bool, optional
        Whether the block margin of the published estimate is approximate (its margin and error get an asterisk).

    Returns
    -------
    list of dict
        ``{'key', 'label', 'cls', 'cells', 'psoe_pp', 'margin', 'error', 'approx'}`` per version: ``cells`` per
        party of ``MAIN`` ``{'value', 'seats'}`` (the vote with one decimal, the seats as «134 esc.», the range of the
        CIS as «98–106 esc.» or a dash), the two margins and the block-margin error with their sign (a dash for the
        result). ``[]`` without the part.
    """
    if not estimate:
        return []

    errors = _errors(estimate)
    ranges = published_ranges(estimate)
    seats = _get(estimate, 'seats') or {}
    levels = {'result': estimate.get('result') or {}, 'published': estimate.get('published') or {},
              'raw': _get(estimate, 'versions', 'raw') or {}, 'cooked': _get(estimate, 'versions', 'cooked') or {}}

    def seat_text(key, party):
        """Seats of a party in a version: the range of the published one, the central count otherwise."""
        if key == 'published':
            return '{}–{} esc.'.format(*ranges[party]) if party in ranges else DASH
        found = (seats.get(key) or {}).get(party) if key in ('result', 'cooked') else None
        return '{} esc.'.format(fmt_int(found)) if _is_num(found) else DASH

    def margin(key, party):
        """The result or the estimate of the block margin for a party row."""
        row = (errors.get('cooked' if key == 'result' else key) or {}).get(party) or {}
        return row.get('result') if key == 'result' else row.get('estimate')

    rows = []

    for key, cls in (('result', 'res'), ('published', ''), ('raw', ''), ('cooked', 'own')):
        error = None if key == 'result' else (errors.get(key) or {}).get('block_margin', {}).get('error')
        label = VERSIONS[key] if key != 'result' else ('Resultado (provisional)' if provisional else 'Resultado')
        rows.append({'key': key, 'label': label, 'cls': cls,
                     'cells': [{'value': number(levels[key].get(party), 1), 'seats': seat_text(key, party)}
                               for party in MAIN],
                     'psoe_pp': signed(margin(key, 'psoe_pp')), 'margin': signed(margin(key, 'block_margin')),
                     'error': DASH if key == 'result' else signed(error),
                     'approx': key == 'published' and approximate})

    return rows


def _direction(move) -> str:
    """The class of a move: ``'up'``, ``'down'`` or ``'flat'`` (below 0,05 points)."""
    return 'flat' if abs(move) < 0.05 else ('up' if move > 0 else 'down')


def steps_table(estimate: Optional[dict], turnout_min=9) -> list:
    """
    What each step of the cooking moves (question 2): the level after each step and its change against the previous.

    Returns
    -------
    list of dict
        ``{'key', 'label', 'cls', 'cells'}`` per step of ``STEPS``: ``cells`` per party of ``MAIN``, then PSOE − PP
        and the block margin, ``{'value', 'move', 'dir'}`` (the level, its change with its sign and the class of the
        change; ``None`` in the first row). ``[]`` without the part.
    """
    if not estimate:
        return []

    errors = _errors(estimate)
    steps = {step.get('to'): step for step in _get(estimate, 'steps') or []}
    rule = turnout_rule(turnout_min).replace('un ', '')
    labels = {'direct': VERSIONS['direct'], 'recall': '1 · Recuerdo de voto de 2023',
              'recall_turnout': '2 · Participación ({} sobre 10)'.format(rule),
              'cooked': '3 · Indecisos con partido'}
    rows = []

    for key in STEPS:
        step = steps.get(key)
        level = _get(estimate, 'versions', key) or {}
        margins = errors.get(key) or {}

        def cell(value, move, signed_value=False):
            """A table cell: the value and, when the step is known, its move."""
            if step is None or not _is_num(move):
                return {'value': signed(value) if signed_value else number(value, 1), 'move': None, 'dir': None}
            return {'value': signed(value) if signed_value else number(value, 1), 'move': signed(move),
                    'dir': _direction(move)}

        parties = (step.get('parties') or {}) if step else {}
        cells = [cell(level.get(party), parties.get(party)) for party in MAIN]
        cells += [cell((margins.get(name) or {}).get('estimate'), step.get(name) if step else None, True)
                  for name in ('psoe_pp', 'block_margin')]
        rows.append({'key': key, 'label': labels[key], 'cls': 'own' if key == 'cooked' else '', 'cells': cells})

    return rows


def step_sentences(estimate: Optional[dict]) -> str:
    """
    What each step moves, in words: the moves of a point or more, or «mueve décimas».

    Returns
    -------
    str
        «El recuerdo de voto baja al PSOE (−7,5) y sube al PP (+4,1) y a Vox (+4,1). La regla de participación mueve
        décimas. …»; ``''`` without steps.
    """
    sentences = []

    for step in _get(estimate, 'steps') or []:
        subject = STEP_SUBJECTS.get(step.get('to'))
        parties = step.get('parties') or {}

        if not subject:
            continue

        big = [party for party in MAIN if _is_num(parties.get(party)) and abs(parties[party]) >= 1]

        if not big:
            sentences.append('{} mueve décimas.'.format(subject))
            continue

        def part(group, verb):
            """The clause of the parties that moved the same way, with their change."""
            return '{} {}'.format(verb, names(['{} ({})'.format(TO[p], signed(parties[p])) for p in group])) \
                if group else ''

        bits = [part([p for p in big if parties[p] < 0], 'baja'), part([p for p in big if parties[p] > 0], 'sube')]
        sentences.append('{} {}.'.format(subject, ' y '.join(bit for bit in bits if bit)))

    return ' '.join(sentences)


def _corto(x) -> str:
    """«{x} puntos corto» or «{x} puntos largo» for an error of the cooking (estimate − result)."""
    return '{} puntos {}'.format(points(x), 'corto' if x < 0 else 'largo')


def right_note(summary: Optional[dict], estimate: Optional[dict], previous_year: str = DASH) -> Optional[str]:
    """
    The body of the note «Lo que la cocina no arregla» (question 2): the PP and Vox of the cooking against the
    result, in the country and by province, their seats and what could explain it, with the signs of the errors;
    ``previous_year`` is the year of the recall (``texts``' ``previous_year``, from ``params.previous``).

    Returns
    -------
    str or None
        The sentences after the bold title; ``None`` without the errors of the PP and of Vox.
    """
    summary = summary or {}
    pp, vox = summary.get('error_pp_cooked'), summary.get('error_vox_cooked')

    if not (_is_num(pp) and _is_num(vox)):
        return None

    pp_text = 'el PP se queda {} puntos corto'.format(points(pp)) if pp < 0 else 'el PP se pasa {} puntos'.format(
        points(pp))
    total, result = summary.get('pp_vox_cooked'), summary.get('pp_vox_result')
    sentences = []

    if (pp < 0) != (vox < 0):
        vox_text = 'Vox se pasa {}'.format(points(vox)) if vox > 0 else 'Vox se queda {} corto'.format(points(vox))
        close = 'casi bien, ' if _is_num(total) and _is_num(result) and abs(total - result) < SUM_CLOSE else ''
        sentences.append('La suma del PP y Vox sale {}{} frente a {}, pero el reparto entre los dos, no: {} y {}.'
                         .format(close, number(total, 1), number(result, 1), pp_text, vox_text))
    else:
        sentences.append('{} y Vox, {}: la suma de los dos sale {} frente a {}.'.format(
            upper_first(pp_text), points(vox) + (' corto' if vox < 0 else ' largo'), number(total, 1),
            number(result, 1)))

    provinces = {row.get('party'): row for row in _get(estimate, 'province_errors') or []}
    n = (provinces.get('PP') or {}).get('n')
    pp_mean, pp_abs = summary.get('province_mean_error_pp'), summary.get('province_mean_abs_error_pp')
    vox_mean, vox_abs = summary.get('province_mean_error_vox'), summary.get('province_mean_abs_error_vox')

    if all(_is_num(x) for x in (pp_mean, pp_abs, vox_mean, vox_abs)):
        agree = all(abs(mean) >= PROVINCES_AGREE * size for mean, size in ((pp_mean, pp_abs), (vox_mean, vox_abs)))
        where = 'No es cosa de unas pocas provincias: en las {},' if agree else 'Por provincias, en las {},'
        sentences.append((where + ' el PP sale de media {} ({} sin contar el signo) y Vox, {} ({}).').format(
            fmt_int(n), _corto(pp_mean), points(pp_abs), _corto(vox_mean).replace(' puntos', ''), points(vox_abs)))

    cooked_seats, result_seats = summary.get('seats_cooked_vox'), summary.get('seats_result_vox')

    if _is_num(cooked_seats) and _is_num(result_seats) and cooked_seats != result_seats:
        sentences.append('Y con el voto mal repartido, los escaños también: Vox saldría con {} diputados y sacó {}.'
                         .format(fmt_int(cooked_seats), fmt_int(result_seats)))

    if pp < 0 < vox:
        switch = 'voto que pasó de Vox al PP en ese mes'
    elif vox < 0 < pp:
        switch = 'voto que pasó del PP a Vox en ese mes'
    else:
        switch = 'voto que cambió de partido en ese mes'

    sentences.append('Es una encuesta de intención de voto con el campo cerrado un mes antes de votar: puede ser {} o '
                     'un desequilibrio de la muestra que el recuerdo de {} no corrige. Con estos datos no se puede '
                     'distinguir.'.format(switch, previous_year))

    return ' '.join(sentences)


def _lists(items: list) -> str:
    """The names of the candidatures in a sentence, the obscure ones explained (``CANDIDATURES``)."""
    return names([CANDIDATURES.get(item, item) for item in items])


def texts(meta: Optional[dict], summary: Optional[dict], sample: Optional[dict], estimate: Optional[dict],
          found: dict) -> dict:
    """
    The conditioned sentences and the figures the texts quote, all from the parts.

    Parameters
    ----------
    meta, summary, sample, estimate : dict or None
        The parts.
    found : dict
        The ``verdicts`` of the page.

    Returns
    -------
    dict
        Prose (``lead``, ``q1_card``, ``q2_card``, ``q3_card``, ``sample_note``, ``margin_note``, ``ranges``,
        ``approx_note``, ``fa_note``, ``steps_note``, ``right_note``, ``q1_sum``, ``q2_sum``, ``q3_sum``,
        ``regression``, ``clamped``, ``votes_prose``) and figures (``study``, ``n``, ``span``, ``election_day``,
        ``election_day_short``, ``previous_year``, ``turnout``, ``prob_min``, ``other_variables_word`` (the variables
        besides the three the intro names)...); a dash for what the parts lack.
    """
    meta, summary, estimate = meta or {}, summary or {}, estimate or {}
    params = meta.get('params') or {}
    cooking = params.get('cooking') or {}
    q1, q2, q3 = found['q1'], found['q2'], found['q3']
    psoe, pp, abst = _cell(sample, 'PSOE'), _cell(sample, 'PP'), _cell(sample, 'ABST')
    raw, published, cooked, result = (summary.get('psoe_pp_' + key) for key in ('raw', 'published', 'cooked',
                                                                                 'result'))
    err_raw, err_published, err_cooked = (summary.get('block_margin_error_' + key)
                                          for key in ('raw', 'published', 'cooked'))
    out = {
        'study': params.get('study') if params.get('study') is not None else DASH,
        'n': fmt_int(params.get('n')),
        'span': fieldwork_span(params.get('fieldwork')),
        'election_day': long_date(_get(meta, 'election', 'date')),
        'election_day_short': long_date(_get(meta, 'election', 'date'), year=False),
        'previous_year': (params.get('previous') or '')[:4] or DASH,
        'turnout': turnout_rule(cooking.get('turnout_min')),
        'prob_min': fmt_int(cooking.get('prob_min')),
        'recall_min_n': fmt_int(cooking.get('recall_min_n')),
        'result_min_n': fmt_int(cooking.get('result_min_n')),
        'bounds': [number(x, 1 if _is_num(x) and x != int(x) else 0) for x in cooking.get('factor_bounds') or []],
        'alpha': number(params.get('alpha') or ALPHA, 2),
        'votes_word': word(len(votes_of(meta))),
        'variables_word': word(len(variables_of(meta))),
        'other_variables_word': word(max(len(variables_of(meta)) - 3, 0)),
        'blocks': {block: ', '.join(parties) for block, parties in (_get(meta, 'election', 'blocks') or {}).items()},
    }
    out['lead'] = 'La estimación del CIS para el 29-N daba {} sobre el {}. Ganó {}.'.format(
        advantage(published), 'PP' if not _is_num(published) or published >= 0 else 'PSOE', winner(result))

    # question 1
    if _is_num(psoe.get('sample')) and _is_num(psoe.get('country')):
        gap = psoe['sample'] - psoe['country']
        how = ('mucho más' if gap >= RECALL_GAP else 'más') if gap > 0 else 'menos'
        recall = 'La muestra recordaba haber votado al PSOE en {} {} de lo que se votó ({} frente a {}). '.format(
            out['previous_year'], how, pct_text(psoe['sample']), pct_text(psoe['country']))
    else:
        recall = ''
    correction = (' El CIS corrige {} de lo que corrige el recuerdo.'.format(q1['phrase'])
                  if q1['share'] is not None else '')
    out['q1_card'] = ('{}Con sus pesos, la encuesta da {}; el CIS publicó {} y el recuerdo de voto la deja en {}.{}'
                      .format(recall, advantage(raw), number(published), number(cooked), correction))
    out['sample_note'] = ('El {} de la muestra dice que votó al PSOE en {}; lo votó el {} del censo. Al PP, el {} '
                          'frente al {}. Y {}el {} dice que se abstuvo, cuando se abstuvo el {}.').format(
        pct_text(psoe.get('sample')), out['previous_year'], pct_text(psoe.get('country')), pct_text(pp.get('sample')),
        pct_text(pp.get('country')),
        'sólo ' if _is_num(abst.get('sample')) and _is_num(abst.get('country')) and abst['sample'] < abst['country']
        else '', pct_text(abst.get('sample')), pct_text(abst.get('country')))

    if all(_is_num(x) for x in (raw, published, cooked)):
        def moved(new):
            """The sentence of a figure that moves the raw one to `new`."""
            return 'la {} a {}: corrige {}'.format('baja' if new < raw else 'sube', number(new), points(raw - new))

        share = ' El CIS corrige {} (el {}) de lo que corrige el recuerdo.'.format(
            q1['phrase'], pct_text(100 * q1['share'])) if q1['share'] is not None else ''
        out['margin_note'] = ('Con sus propios pesos, la encuesta da {}. La estimación que publicó el CIS {} puntos. '
                              'Pesar por el recuerdo de voto {}.{}{}').format(
            advantage(raw), moved(published), moved(cooked), share,
            ' Ganó {}.'.format(winner(result)) if _is_num(result) else '')
    else:
        out['margin_note'] = None

    ranges = published_ranges(estimate)
    out['ranges'] = ', '.join('{} {}–{}'.format('Vox' if party == 'VOX' else party, *ranges[party])
                              for party in ('PSOE', 'PP', 'VOX') if party in ranges)
    candidatures = {row.get('name'): row for row in _get(params, 'published', 'candidatures') or []}
    out['approx_note'] = ('* El margen entre bloques de la estimación publicada es aproximado: el CIS da a Podemos '
                          'el {} y, aparte, a «ERC-Podemos» el {} en Cataluña, una lista que no se puede '
                          'separar.').format(
        pct_text((estimate.get('published') or {}).get('UP'), 1), pct_text(candidatures['ERC-Podemos'].get('vote'), 1)
    ) if 'ERC-Podemos' in candidatures else None

    abstention = _is_num(abst.get('sample')) and _is_num(abst.get('country')) and abst['sample'] < abst['country']
    over = _is_num(psoe.get('sample')) and _is_num(psoe.get('country')) and psoe['sample'] > psoe['country']
    pieces = (['{} voto al PSOE del que tuvo en {}'.format(
        'mucho más' if psoe['sample'] - psoe['country'] >= RECALL_GAP else 'más', out['previous_year'])]
        if over else []) + \
        (['{} abstención de la que hubo'.format(
            'mucha menos' if abst['country'] - abst['sample'] >= RECALL_GAP else 'menos')] if abstention else [])
    out['q1_sum'] = ('La muestra del CIS recuerda {}. '.format(names(pieces)) if pieces else '') + (
        'Su estimación corrige {} de lo que corrige el recuerdo de voto, y cómo'.format(q1['phrase'])
        if q1['share'] is not None else 'Cómo') + \
        ' pasa de las entrevistas a la estimación no se puede reproducir con lo que publica.'

    # question 2
    if _is_num(err_cooked):
        distance = 'El margen entre la izquierda y la derecha queda a {} puntos del resultado'.format(
            points(err_cooked))
        distance += '.' if q2['closer'] else ', sin acercarse más que la estimación que publicó el CIS ({}).'.format(
            points(err_published))
    else:
        distance = ''
    errors_pp, errors_vox = summary.get('error_pp_cooked'), summary.get('error_vox_cooked')
    split = '{} el reparto de la derecha: el PP sale {} y Vox, {}.'.format(
        'Lo que no arregla es' if q2['label'] != 'NO MEJORA' else 'Tampoco arregla', _corto(errors_pp),
        _corto(errors_vox).replace(' puntos', '')) if _is_num(errors_pp) and _is_num(errors_vox) else ''
    out['q2_card'] = ' '.join(bit for bit in (distance, split) if bit)

    fa = _get(params, 'published', 'fa_sum') or []
    out['fa_note'] = ('FA suma las listas que el resultado cuenta en Frente Amplio: {}. El CIS da a cada una su '
                      'horquilla de escaños, y las horquillas no se pueden sumar.'.format(_lists(fa)) if fa else '')
    out['steps_note'] = step_sentences(estimate)
    out['right_note'] = right_note(summary, estimate, out['previous_year'])

    if _is_num(err_cooked):
        if q2['closer']:
            q2_sum = ('Con los mismos datos, la cocina deja el margen entre la izquierda y la derecha a {} puntos del '
                      'resultado, frente a los {} de la estimación que publicó el CIS y los {} de sus pesos.').format(
                points(err_cooked), points(err_published), points(err_raw))
        elif q2['label'] == 'ACIERTA LOS BLOQUES':
            # a hit, but the published estimate was closer still: the figures side by side, no «frente a»
            q2_sum = ('Con los mismos datos, la cocina deja el margen entre la izquierda y la derecha a {} puntos del '
                      'resultado; la estimación que publicó el CIS se queda a {} puntos{}.').format(
                points(err_cooked), points(err_published),
                ' y sus pesos, a {}'.format(points(err_raw)) if _is_num(err_raw) else '')
        else:
            q2_sum = ('Con los mismos datos, la cocina deja el margen entre la izquierda y la derecha a {} puntos del '
                      'resultado: no mejora los {} de la estimación que publicó el CIS{}.').format(
                points(err_cooked), points(err_published),
                ', aunque sí los {} de sus pesos'.format(points(err_raw))
                if _is_num(err_raw) and abs(err_cooked) < abs(err_raw) else '')
    else:
        q2_sum = ''

    if _is_num(cooked) and _is_num(result):
        same = (cooked >= 0) == (result > 0)
        q2_sum += ' {} acierta quién gana: da {}, y ganó {}.'.format('Y' if same else 'Pero no', ahead(cooked),
                                                                     winner(result))
    out['q2_sum'] = q2_sum.strip()

    # question 3
    counts = q3['counts']
    top, vanish = q3['top'], q3['vanish']

    def vanish_text(verb_one, verb_many):
        """The sentence of the variables that fade, in singular or plural."""
        return '{} {}'.format(upper_first(names([VARIABLE_PROSE.get(v, v) for v in vanish])),
                              verb_one if len(vanish) == 1 else verb_many)

    if top:
        out['q3_card'] = 'Con todas las variables a la vez, lo que más separa el voto es {}.'.format(
            names([VARIABLE_PROSE.get(v, v) for v in top]))
        out['q3_sum'] = 'De los {} efectos que aguantan la corrección con todas las variables a la vez, {}.'.format(
            fmt_int(summary.get('n_holm_adjusted')),
            names(['{} {} de {}'.format(fmt_int(counts[v]['adjusted']), 'es' if counts[v]['adjusted'] == 1 else 'son',
                                        VARIABLE_PROSE.get(v, v)) for v in top]))
    else:
        out['q3_card'] = ('Con todas las variables a la vez, ningún efecto pasa la corrección por comparaciones '
                          'múltiples.')
        out['q3_sum'] = out['q3_card']

    if vanish:
        out['q3_card'] += (' {} con el voto a solas, pero no {} ningún efecto cuando se tienen en cuenta las '
                           'demás.').format(
            vanish_text('se asocia', 'se asocian'), 'deja' if len(vanish) == 1 else 'dejan')
        out['q3_sum'] += ' {} {} a solas y ninguno con todas las variables.'.format(
            vanish_text('deja', 'dejan'), names([fmt_int(counts[v]['alone']) for v in vanish]))

    # how we did it
    clamped = _get(estimate, 'calibration', 'recall', 'clamped')
    out['clamped'] = ('la cota no actuó en ninguna casilla' if clamped == 0 else
                      'la cota actuó en 1 casilla' if clamped == 1 else
                      'la cota actuó en {} casillas'.format(fmt_int(clamped)))
    profile_counts = {row.get('vote'): row for row in summary.get('profile_counts') or []}
    regression = [row.get('n_adjusted') for row in profile_counts.values() if _is_num(row.get('n_adjusted'))]

    if regression:
        usual = max(set(regression), key=regression.count)
        others = ['{} en la de {}'.format(fmt_int(row['n_adjusted']), 'Vox' if vote == 'VOX' else vote)
                  for vote, row in profile_counts.items() if row.get('n_adjusted') != usual]
        out['regression'] = fmt_int(usual) + (' ({})'.format(names(others)) if others else '')
    else:
        out['regression'] = DASH

    out['votes_prose'] = names(['Vox' if vote == 'VOX' else vote for vote in votes_of(meta)])

    return out


def _ordered_rows(rows: list, meta: Optional[dict], variable: str) -> list:
    """The rows of a variable in the order of its categories in the parameters (the rest last)."""
    order = categories_of(meta, variable)

    return sorted(rows, key=lambda row: order.index(row.get('category')) if row.get('category') in order
                  else len(order))


def _by_vote(profiles: list) -> dict:
    """``{vote: {variable: [rows]}}`` of the profiles."""
    out = {}

    for row in profiles:
        out.setdefault(row.get('vote'), {}).setdefault(row.get('variable'), []).append(row)

    return out


def fades(profiles: list, meta: Optional[dict] = None) -> list:
    """
    «Lo que parece y no es»: the associations that pass the correction alone and do not with every variable, per
    vote.

    Returns
    -------
    list of dict
        ``{'vote', 'to', 'items'}`` per vote of ``votes_of``, ``items`` ``{'key', 'title', 'category', 'reference',
        'pct', 'ref_pct', 'alone', 'adjusted', 'lo', 'hi', 'spans_one'}`` (figures as the page writes them) in the
        order of the panels; ``[]`` when no row fades (the page then leaves the section out).
    """
    if not any(row.get('fades') for row in profiles):
        return []

    grouped = _by_vote(profiles)
    groups = []

    for vote in votes_of(meta):
        items = []

        for variable in variables_of(meta, profiles):
            rows = _ordered_rows((grouped.get(vote) or {}).get(variable) or [], meta, variable)
            reference = next((row for row in rows if row.get('reference')), {})

            for row in rows:
                if not row.get('fades'):
                    continue

                alone, adjusted = row.get('alone') or {}, row.get('adjusted') or {}
                lo, hi = adjusted.get('lo'), adjusted.get('hi')
                items.append({'key': '|'.join((vote, variable, row.get('category') or '')),
                              'title': VARIABLES.get(variable, variable), 'category': row.get('category'),
                              'reference': reference.get('category') or DASH, 'pct': pct_text(row.get('pct')),
                              'ref_pct': pct_text(reference.get('pct')), 'alone': ratio(alone.get('odds_ratio')),
                              'adjusted': ratio(adjusted.get('odds_ratio')), 'lo': ratio(lo), 'hi': ratio(hi),
                              'spans_one': _is_num(lo) and _is_num(hi) and lo <= 1 <= hi})

        groups.append({'vote': vote, 'to': TO.get(vote, vote), 'items': items})

    return groups


def estimate_rows(estimate: Optional[dict], is_provisional: bool = False) -> dict:
    """
    The table «Estimación de voto, todas las versiones» of «Ver los datos».

    Returns
    -------
    dict
        ``parties`` (those of the result, in its order) and ``rows`` ``{'label', 'cells'}``: the result, the
        published estimate, the five versions of the cooking and the seats of the result and of the cooking.
    """
    estimate = estimate or {}
    result = estimate.get('result') or {}
    parties = list(result)
    versions = estimate.get('versions') or {}
    seats = estimate.get('seats') or {}
    rows = [(VERSIONS['result'] + (' (provisional)' if is_provisional else ''), result),
            (VERSIONS['published'], estimate.get('published') or {}),
            (VERSIONS['direct'], versions.get('direct') or {}),
            ('Pesos del CIS (participación e indecisos)', versions.get('raw') or {}),
            (VERSIONS['recall'], versions.get('recall') or {}),
            (VERSIONS['recall_turnout'], versions.get('recall_turnout') or {}),
            (VERSIONS['cooked'], versions.get('cooked') or {})]
    out = [{'label': label, 'cells': [number(values.get(p), 1) for p in parties]} for label, values in rows]
    out += [{'label': label, 'cells': [fmt_int(values.get(p)) if _is_num(values.get(p)) else DASH for p in parties]}
            for label, values in (('Escaños: resultado', seats.get('result') or {}),
                                  ('Escaños: nuestra cocina', seats.get('cooked') or {}))]

    return {'parties': parties, 'rows': out}


def _panel_row(row: dict) -> dict:
    """A row of a panel of question 3 with what the page script draws and the profile table lists."""
    keys = ('category', 'n', 'pct', 'se', 'lo', 'hi', 'relative_risk', 'alone', 'adjusted')

    return {key: row.get(key) for key in keys} | {'reference': bool(row.get('reference')),
                                                    'fades': bool(row.get('fades'))}


def island(profiles: list, ideology: list, meta: Optional[dict] = None, summary: Optional[dict] = None,
           colors: Optional[dict] = None, alpha: float = ALPHA) -> dict:
    """
    What the selector of the six votes changes, for the page script: the panels of question 3, «Lo más marcado»,
    the ideology and the profile table of «Ver los datos».

    Parameters
    ----------
    profiles, ideology : list of dict
        The rows of the ``profiles`` and ``ideology`` parts.
    meta, summary : dict, optional
        The ``meta`` (the votes, the variables and their categories, the blocks) and ``summary`` (the counts of the
        profiles) parts.
    colors : dict, optional
        The colour of each party by name; a block takes the colour of its first party (as ``catalog.js``), and a vote
        without a colour the grey of the others.
    alpha : float, optional
        Significance of the Holm-corrected p-values.

    Returns
    -------
    dict
        ``order`` (the votes, in the order of the selector), ``alpha`` and ``votes``, keyed by vote: ``label`` (as
        the selector writes it), ``to`` («al PP»), ``color``, ``n`` and ``n_adjusted`` (the voters with a party and
        those in the regression), ``panels`` (``{'variable', 'title', 'reference', 'test_p', 'rows'}`` per variable,
        the rows in the order of the categories), ``top`` (the four strongest adjusted effects that pass Holm, one
        per variable: ``{'variable', 'title', 'category', 'pct', 'reference', 'ref_pct', 'odds_ratio'}``),
        ``ideology`` (``{'position', 'pct'}`` per position of the scale, a block summing its parties) and
        ``ideology_parties`` (the parties a block sums, ``[]`` for a party).
    """
    colors = colors or {}
    order = votes_of(meta)
    variables = variables_of(meta, profiles)
    grouped = _by_vote(profiles)
    blocks = _get(meta, 'election', 'blocks') or {}
    counts = {row.get('vote'): row for row in _get(summary, 'profile_counts') or []}
    positions = sorted({row.get('position') for row in ideology if _is_num(row.get('position'))})
    present = {row.get('vote') for row in ideology}
    votes = {}

    for vote in order:
        panels = []
        tops = []

        for variable in variables:
            rows = _ordered_rows((grouped.get(vote) or {}).get(variable) or [], meta, variable)

            if not rows:
                continue

            reference = next((row for row in rows if row.get('reference')), {})
            test = next((row.get('test') for row in rows if row.get('test')), None) or {}
            panels.append({'variable': variable, 'title': VARIABLES.get(variable, variable),
                           'reference': reference.get('category'), 'test_p': test.get('p'),
                           'rows': [_panel_row(row) for row in rows]})
            passing = [row for row in rows if not row.get('reference') and _holm(row.get('adjusted'), alpha)
                       and _is_num(row['adjusted'].get('odds_ratio')) and row['adjusted']['odds_ratio'] > 0]

            if passing:
                best = max(passing, key=lambda row: abs(log(row['adjusted']['odds_ratio'])))
                tops.append({'variable': variable, 'title': VARIABLES.get(variable, variable),
                             'category': best.get('category'), 'pct': best.get('pct'),
                             'reference': reference.get('category'), 'ref_pct': reference.get('pct'),
                             'odds_ratio': best['adjusted']['odds_ratio']})

        tops.sort(key=lambda item: -abs(log(item['odds_ratio'])))
        members = blocks.get(vote) or [vote]
        pct = {}

        for row in ideology:
            if row.get('vote') in members and _is_num(row.get('pct')):
                pct[row['position']] = pct.get(row['position'], 0) + row['pct']

        count = counts.get(vote) or {}
        color = colors.get(vote) or colors.get(members[0]) or GREY
        votes[vote] = {'label': vote, 'to': TO.get(vote, 'a ' + vote), 'color': color,
                       'n': count.get('n'), 'n_adjusted': count.get('n_adjusted'), 'panels': panels, 'top': tops[:4],
                       'ideology': [{'position': p, 'pct': round(pct.get(p, 0), 3)} for p in positions],
                       'ideology_parties': [p for p in blocks.get(vote) or [] if p in present]}

    return {'order': order, 'alpha': alpha, 'votes': votes}
