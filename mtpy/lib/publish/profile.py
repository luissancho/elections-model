"""Exporters of the profile study (``perfil-voto``) and its computation for ``publish_study``.

The study package (``mtpy.lib.studies.profile``) is imported inside ``compute_for_publish``, never at module level: the
web imports ``publish`` and must stay light.
"""
from typing import Optional

import pandas as pd

from .. import bundle
from .studies import INFOELECTORAL_URL, STUDY_TITLES
from ...core.io import FileSystem

PROFILE_SOURCES = [
    {'label': 'Origen de los datos: Centro de Investigaciones Sociológicas', 'url': 'https://www.cis.es/'},
    {'label': 'Ministerio del Interior, Infoelectoral: resultados del Congreso por provincia',
     'url': INFOELECTORAL_URL},
]

# Decimals of the figures of the parts; the p-values and the multiplicative figures (odds ratios, relative risks and the
# bounds of the odds ratios) keep significant digits instead: a p of 1e-12 or a bound of 0.0004 must not become 0
DECIMALS = 3
SIGNIFICANT_KEYS = ('p', 'p_holm', 'odds_ratio', 'relative_risk')
SIGNIFICANT_BOUNDS = ('lo', 'hi')
LAYERS = ('alone', 'adjusted')
P_DIGITS = 3

ESTIMATE_COLUMNS = ['version', 'party', 'estimate', 'result', 'error']
# The columns of the estimates of a regression in the flat form (`{layer}` is `alone` or `adjusted`) and their keys
ESTIMATE_FIELDS = (('or_{layer}', 'odds_ratio'), ('se_{layer}', 'se'), ('lo_{layer}', 'lo'), ('hi_{layer}', 'hi'),
                   ('p_{layer}', 'p'), ('p_{layer}_holm', 'p_holm'))
PROFILE_COLUMNS = (['vote', 'variable', 'category', 'n', 'pct', 'se', 'lo', 'hi', 'reference', 'relative_risk',
                    'test_statistic', 'test_df', 'test_p']
                   + [name.format(layer=layer) for layer in LAYERS for name, _ in ESTIMATE_FIELDS]
                   + ['fades'])


def compute_for_publish(data: FileSystem, writer: bundle.BundleWriter):
    """Compute the study from the published parts of the 29-N and the survey synthesis of the data folder (even if
    the writer is a dry run).

    Parameters
    ----------
    data : FileSystem
        The data folder (the synthesis of the survey, its parameters, the 2023 results and ``params.json``).
    writer : BundleWriter
        The writer of the publication; only its file system is used.

    Returns
    -------
    ProfileStudy
        The computed study.
    """
    from ..studies.profile.study import compute_profile

    return compute_profile(bundle.BundleReader(writer.fs, prefix=bundle.PREFIX), data)


def _tidy(obj, key: Optional[str] = None, parent: Optional[str] = None):
    """Plain numbers rounded to ``DECIMALS`` decimals, ``None`` for NaN; the study already gives ``None`` for a
    missing figure. The p-values, the odds ratios, the relative risks and the bounds of the odds ratios (``lo`` and
    ``hi`` inside ``alone`` and ``adjusted``) keep ``P_DIGITS`` significant digits instead."""
    if isinstance(obj, dict):
        return {name: _tidy(value, name, key) for name, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tidy(value, key, parent) for value in obj]
    if isinstance(obj, float):
        if obj != obj or obj in (float('inf'), float('-inf')):
            return None
        if key in SIGNIFICANT_KEYS or (key in SIGNIFICANT_BOUNDS and parent in LAYERS):
            return float(f'{obj:.{P_DIGITS}g}')
        return round(obj, DECIMALS)
    return obj


def export_profile_summary(study) -> tuple:
    """Export the figures of the texts of the page.

    Returns
    -------
    tuple
        ``(data, {})``: ``data`` for ``perfil-voto-summary``.
    """
    return _tidy(study.summary), {}


def export_profile_sample(study) -> tuple:
    """Export the recall of 2023 in the sample against the country.

    Returns
    -------
    tuple
        ``(data, {})``: ``data`` for ``perfil-voto-sample`` with ``rows`` (``cell``, ``sample``, ``country``).
    """
    return {'rows': _tidy(study.sample)}, {}


def export_profile_estimate(study) -> tuple:
    """Export the estimate of the vote: the versions of the cooking, what each step moves, the errors, the result,
    the estimate published by the CIS, the seats, the errors by province and the cooking settings.

    Returns
    -------
    tuple
        ``(data, {'estimate': frame})``: ``data`` for ``perfil-voto-estimate``; the frame has one row per version
        (the five of the cooking and ``published``) and party with ``estimate``, ``result`` and ``error``. The
        ``party`` column also carries the two margins as the rows ``psoe_pp`` and ``block_margin``.

    Raises
    ------
    KeyError
        If a row of the errors lacks one of the columns.
    """
    data = _tidy(study.estimate)
    frame = pd.DataFrame([{column: row[column] for column in ESTIMATE_COLUMNS} for row in data['errors']],
                         columns=ESTIMATE_COLUMNS)
    return data, {'estimate': frame}


def _flat_profile(row: dict) -> dict:
    """A row of the profiles with its nested estimates flattened to scalar columns: the independence test as
    ``test_*`` and the regression estimates of each layer as ``or_alone``, ``se_alone``, ``p_alone_holm``...
    (``None`` if the model gave none)."""
    flat = {key: row[key] for key in ('vote', 'variable', 'category', 'n', 'pct', 'se', 'lo', 'hi', 'reference',
                                      'relative_risk', 'fades')}
    test = row['test'] or {}
    flat |= {'test_statistic': test.get('statistic'), 'test_df': test.get('df'), 'test_p': test.get('p')}

    for layer in LAYERS:
        estimates = row[layer] or {}

        for name, key in ESTIMATE_FIELDS:
            flat[name.format(layer=layer)] = estimates.get(key)

    return flat


def export_profile_profiles(study) -> tuple:
    """Export the profiles of the vote: one row per vote, variable and category.

    Returns
    -------
    tuple
        ``(data, {'profiles': frame})``: ``data`` for ``perfil-voto-profiles`` with ``rows`` (as the study gives
        them); the frame is the flat form with every statistic.
    """
    rows = _tidy(study.profiles)
    frame = pd.DataFrame([_flat_profile(row) for row in rows], columns=PROFILE_COLUMNS)
    return {'rows': rows}, {'profiles': frame}


def export_profile_ideology(study) -> tuple:
    """Export the vote by position of the ideology scale (descriptive).

    Returns
    -------
    tuple
        ``(data, {})``: ``data`` for ``perfil-voto-ideology`` with ``rows``.
    """
    return {'rows': _tidy(study.ideology)}, {}


def _points(value: float) -> str:
    """A size in points as the page writes it: one decimal, with a comma, without sign."""
    return f'{abs(value):.1f}'.replace('.', ',')


def _subtitle(summary: dict, election: dict) -> str:
    """Write the subtitle from the summary: how far the margin between the blocks is from the result with the
    weights of the survey and with our cooking (recall of 2023, turnout and undecided). Without both figures, a plain
    sentence."""
    raw, cooked = summary.get('block_margin_error_raw'), summary.get('block_margin_error_cooked')

    if raw is None or cooked is None:
        return ('Con los microdatos de la encuesta preelectoral del CIS estimamos el voto del 29-N y medimos quién '
                'votó a cada partido.')

    provisional = ' (resultado provisional)' if election['provisional'] else ''

    return (f'Con los pesos del CIS, el margen entre el bloque de la izquierda y el de la derecha se desvía '
            f'{_points(raw)} puntos del resultado del 29-N{provisional}; con los mismos datos y nuestra cocina '
            f'(recuerdo de voto de 2023, participación e indecisos), {_points(cooked)} puntos.')


def export_profile_meta(study, study_id: str = 'perfil-voto', registration: Optional[dict] = None,
                        checked_at: Optional[str] = None, prov: Optional[dict] = None,
                        seconds: Optional[dict] = None) -> tuple:
    """Export the description of the study: titles, election, parameters, inputs, sources, provenance.

    ``registration`` and ``checked_at`` are accepted for the signature of the other studies and ignored: this
    study has nothing to register or check. ``inputs`` adds ``provisional``: whether the result of the election it
    was computed on is provisional.

    Returns
    -------
    tuple
        ``(data, {})``: ``data`` for ``perfil-voto-meta``. No CSV twin.
    """
    title, _ = STUDY_TITLES[study_id]
    prov = prov or {'commit': None, 'dirty': False, 'versions': {}}
    data = {
        'study': study_id, 'title': title, 'subtitle': _subtitle(study.summary, study.election),
        'election': _tidy(study.election), 'params': _tidy(study.params),
        'inputs': _tidy(study.inputs | {'provisional': bool(study.election['provisional'])}),
        'sources': [dict(s) for s in PROFILE_SOURCES],
        'commit': prov['commit'], 'dirty': bool(prov['dirty']), 'versions': prov['versions'], 'seconds': seconds or {},
    }
    return data, {}
