"""
The study «Quién votó a quién el 29-N» in one call: `compute_profile` reads the inputs (the synthesis of the CIS survey,
its parameters, the 2023 results and the published parts of the 29-N), cooks the survey (`estimate.cook`), measures the
errors and the seats, adjusts the weights a second time to the real result by province (M8) and profiles the voters
(`stats.profile`). `ProfileStudy` carries everything a page needs; this module only reads and wires, every figure
comes from `data`, `weights`, `estimate` and `stats`.

The dataclass is exported to JSON: every number is a plain Python number and a missing figure is `None`, never NaN.
"""
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ...bundle import BundleReader, path_event
from ....core.io import FileSystem
from ..cera.data import read_results
from .data import MissingInput, load_params, read_respondents, RESPONDENTS_FILE
from .estimate import (PROVINCE, block_margin, cook, errors, province_errors, recall_mapping, recall_targets,
                       sample_vs_country, seats)
from .stats import ideology, profile
from .weights import OTHER, SPECIAL_VOTES, calibrate, label_recall

EVENT_PARTS = ('meta', 'results', 'districts')
NONE = 'NONE'
STEP_ORDER = ('direct', 'recall', 'recall_turnout', 'cooked')
VERSIONS = ('direct', 'raw', 'recall', 'recall_turnout', 'cooked')
# Candidatures of the published estimate of the CIS that are one party of the model (the others are not split)
PUBLISHED_SIGLAS = {'PSOE': 'PSOE', 'PP': 'PP', 'VOX': 'VOX', 'Podemos': 'UP', 'EH-Bildu': 'EHB',
                    'Adelante Andalucía': 'AA', 'Junts': 'JxCat', 'BNG': 'BNG', 'EAJ-PNV': 'PNV', 'SALF': 'SALF',
                    'CC-Municipalistas Primero Canarias': 'CC'}


@dataclass
class ProfileStudy:
    """
    The study «Quién votó a quién el 29-N».

    Attributes
    ----------
    params : dict
        The parameters of the study (`perfil-voto/params.json`).
    election : dict
        `scope`, `date`, `provisional` (the scrutiny of the election is provisional) and `blocks` (the `vs` blocks).
    sample : list[dict]
        The recall of 2023 in the sample against the country: `{cell, sample, country}` in percent.
    estimate : dict
        `versions` (percent of the valid vote by sigla of each of the five versions of the cooking), `steps` (what
        each step moves: `{step, from, to, parties, psoe_pp, block_margin}`), `errors` (`estimate.errors`: the five
        versions plus `published`), `result` and `published` (percent by sigla), `published_seats` (`{name, sigla,
        lo, hi}`), `seats` (`{cooked, result}`: seats by sigla), `province_errors`, `calibration` (`recall` and
        `result`: `{cells, folded, clamped}`, the cells with respondents of every province) and `undecided` (by step
        of M6: `{n, n_turnout}`).
    profiles : list[dict]
        The rows of `stats.profile`.
    ideology : list[dict]
        The rows of `stats.ideology`.
    summary : dict
        The figures of the texts, as plain numbers (`None` where one cannot be computed); `profile_counts` has the
        `{vote, n, n_adjusted}` of `stats.profile`.
    inputs : dict
        `rows`, `files` and `dates` of what was read.
    """
    params: dict
    election: dict
    sample: list
    estimate: dict
    profiles: list
    ideology: list
    summary: dict
    inputs: dict


def _plain(value):
    """The value as JSON-safe plain Python: numpy numbers as numbers, NaN, NaT and NA as `None`."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    return value


def _kish(weights: pd.Series) -> Optional[float]:
    """Effective sample size of the weights, `(Σw)² / Σw²`; `None` without weight."""
    weights = weights.astype(float)
    total = float((weights ** 2).sum())
    return float(weights.sum() ** 2 / total) if total > 0 else None


def _event(reader: BundleReader, data: FileSystem, params: dict) -> tuple[dict, dict, dict]:
    """
    The published parts of the election and its settings.

    The `meta` part gives the `vs` blocks (`bmaps.vs`, or `blocks`) and, if it carries it, the `scrutiny`; what it
    lacks is read from the election's entry in `data/params.json`.

    Raises
    ------
    MissingInput
        If a part is not published, or there are no blocks.
    """
    scope, date = params['scope'], params['election']
    parts = {}
    for part in EVENT_PARTS:
        name = path_event(scope, date, part)
        if not reader.exists(name):
            raise MissingInput('missing {} (the {} part of the election {} {})'.format(name, part, scope, date))
        parts[part] = reader.read_json(name)['data']
    meta = parts['meta']
    entry = {}
    if data.exists('params.json'):
        entry = (json.loads(data.read('params.json', encoding='utf-8')).get(scope) or {}).get(date) or {}
    blocks = (meta.get('bmaps') or {}).get('vs') or meta.get('blocks') or (entry.get('bmaps') or {}).get('vs')
    if not blocks:
        raise MissingInput('no blocks for the election {} {} (bmaps.vs of its meta or of data/params.json)'
                           .format(scope, date))
    settings = {'blocks': {name: list(members) for name, members in blocks.items()},
                'scrutiny': meta.get('scrutiny') or entry.get('scrutiny')}
    return parts['results'], parts['districts'], settings


def _province_votes(districts: dict, labels: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    The real result by province from the `districts` part.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        The votes by province and label (a party that is not a label goes to `OTHER`; index `region_id`), the same in
        percent of the valid vote of the province (candidatures and blank) and the seats of each province in
        `n_seats`.
    """
    rows = pd.DataFrame(districts['rows'])
    table = rows.pivot_table(index='region_id', columns='name', values='votes', aggfunc='sum', fill_value=0)
    table.index = table.index.astype(int)
    folded = pd.Series({name: name if name in labels else OTHER for name in table.columns})
    votes = table.T.groupby(folded).sum().T.astype(float)
    regions = pd.DataFrame(districts['regions']).set_index('id')
    regions.index = regions.index.astype(int)
    valid = regions['votes'].astype(float).reindex(votes.index)
    percent = votes.div(valid, axis=0) * 100
    n_seats = pd.DataFrame({'n_seats': regions['seats'].astype(int)})
    return votes, percent, n_seats


def _published(params: dict) -> tuple[pd.Series, list]:
    """The estimate the CIS published by sigla (FA is the sum of its lists), and its seat ranges as given."""
    published = params['published']
    shares = {}
    for item in published['candidatures']:
        sigla = PUBLISHED_SIGLAS.get(item['name'])
        if sigla:
            shares[sigla] = shares.get(sigla, 0.0) + float(item['vote'])
    fa = [float(item['vote']) for item in published['candidatures'] if item['name'] in published['fa_sum']]
    if fa:
        shares['FA'] = sum(fa)
    ranges = [{'name': item['name'], 'sigla': PUBLISHED_SIGLAS.get(item['name']),
               'lo': item['seats'][0] if item['seats'] else None, 'hi': item['seats'][1] if item['seats'] else None}
              for item in published['candidatures']]
    return pd.Series(shares, dtype=float), ranges


def _calibration(report: pd.DataFrame) -> dict:
    """Cells with respondents of a calibration, how many folded into `OTHER` and how many hit a bound."""
    live = report[(report['n'] > 0) & (report['cell'] != NONE) & report['target'].notna()]
    return {'cells': int(len(live)), 'folded': int(live['folded'].sum()), 'clamped': int(live['clamped'].sum())}


def _steps(versions: dict, blocks: dict, parties: list) -> list:
    """What each step of the cooking moves: the change by party, in PSOE − PP and in the block margin."""
    def margin(values):
        """The margin PSOE − PP of a version, in points."""
        return float(values.get('PSOE', 0.0) - values.get('PP', 0.0))

    rows = []
    for before, after in zip(STEP_ORDER, STEP_ORDER[1:]):
        old, new = versions[before], versions[after]
        rows.append({'step': after, 'from': before, 'to': after,
                     'parties': {party: float(new.get(party, 0.0) - old.get(party, 0.0)) for party in parties},
                     'psoe_pp': margin(new) - margin(old),
                     'block_margin': block_margin(pd.Series(new, dtype=float), blocks)
                     - block_margin(pd.Series(old, dtype=float), blocks)})
    return rows


def _summary(frame: pd.DataFrame, cooked, final: pd.Series, eligible: pd.Series, sample: list, estimate: dict,
             profiles: list, counts: list, parties: list, alpha: float) -> dict:
    """The figures of the texts of the page."""
    out = {}
    by_cell = {row['cell']: row for row in sample}
    for cell, key in (('PSOE', 'psoe'), ('PP', 'pp'), ('ABST', 'abst')):
        out['recall_{}_sample'.format(key)] = by_cell[cell]['sample'] if cell in by_cell else None
        out['recall_{}_country'.format(key)] = by_cell[cell]['country'] if cell in by_cell else None
    rows = {(row['version'], row['party']): row for row in estimate['errors']}
    for version in (*VERSIONS, 'published'):
        for name in ('psoe_pp', 'block_margin'):
            row = rows.get((version, name))
            out['{}_{}'.format(name, version)] = row['estimate'] if row else None
            out['{}_error_{}'.format(name, version)] = row['error'] if row else None
    for name in ('psoe_pp', 'block_margin'):
        row = rows.get(('cooked', name))
        out['{}_result'.format(name)] = row['result'] if row else None
    for version in ('raw', 'cooked'):
        for party in parties:
            row = rows.get((version, party))
            out['error_{}_{}'.format(party.lower(), version)] = row['error'] if row else None
    cooked_shares = estimate['versions']['cooked']
    result = estimate['result']
    for party in parties:
        out['cooked_{}'.format(party.lower())] = cooked_shares.get(party)
        out['result_{}'.format(party.lower())] = result.get(party)
        out['seats_cooked_{}'.format(party.lower())] = estimate['seats']['cooked'].get(party)
        out['seats_result_{}'.format(party.lower())] = estimate['seats']['result'].get(party)
    out['pp_vox_cooked'] = cooked_shares.get('PP', 0.0) + cooked_shares.get('VOX', 0.0)
    out['pp_vox_result'] = result.get('PP', 0.0) + result.get('VOX', 0.0)
    for item in estimate['province_errors']:
        out['province_mean_error_{}'.format(item['party'].lower())] = item['mean_error']
        out['province_mean_abs_error_{}'.format(item['party'].lower())] = item['mean_abs_error']
    for name in ('recall', 'result'):
        for key, value in estimate['calibration'][name].items():
            out['{}_{}'.format(name, key)] = value
    undecided = estimate['undecided']
    out['n_undecided'] = sum(item['n_turnout'] for step, item in undecided.items() if step != 'direct')
    out['n_unresolved'] = undecided.get('none', {}).get('n_turnout', 0)
    voters = cooked.turnout
    out['n_respondents'] = int(len(frame))
    out['n_turnout'] = int(voters.sum())
    out['n_profile'] = int(eligible.sum())
    out['n_effective_cis'] = _kish(frame['PESO'])
    out['n_effective_cooked'] = _kish((cooked.weights * voters)[voters])
    out['n_effective_profile'] = _kish(final[eligible])
    for key in ('cis', 'cooked'):
        n = out['n_respondents'] if key == 'cis' else out['n_turnout']
        neff = out['n_effective_' + key]
        out['design_effect_' + key] = float(n / neff) if neff else None
    out['design_effect_profile'] = (float(out['n_profile'] / out['n_effective_profile'])
                                    if out['n_effective_profile'] else None)
    coefficients = [row for row in profiles if not row['reference']]
    alone = [row['alone'] for row in coefficients if row['alone'] and row['alone']['p'] is not None]
    adjusted = [row['adjusted'] for row in coefficients if row['adjusted'] and row['adjusted']['p'] is not None]
    out['n_coefficients'] = len(coefficients)
    out['n_estimated_alone'] = len(alone)
    out['n_estimated_adjusted'] = len(adjusted)
    out['n_holm_alone'] = sum(1 for est in alone if est['p_holm'] is not None and est['p_holm'] < alpha)
    out['n_holm_adjusted'] = sum(1 for est in adjusted if est['p_holm'] is not None and est['p_holm'] < alpha)
    out['n_fades'] = sum(1 for row in coefficients if row['fades'])
    out['profile_counts'] = counts
    return out


def compute_profile(reader: BundleReader, data: FileSystem, params: Optional[dict] = None) -> ProfileStudy:
    """
    Compute the study.

    The respondents are cooked (weights by 2023 recall, turnout rule, undecided allocated), the five versions of the
    estimate are compared with the real result, and the weights are then adjusted a second time to the real result by
    province over the voters with a candidature (M8) for the profiles.

    Parameters
    ----------
    reader : BundleReader
        Reader of the bundle, for the `meta`, `results` and `districts` parts of the election.
    data : FileSystem
        The `data/` directory: the synthesis of the survey, the 2023 results and `params.json`.
    params : dict, optional
        The parameters of the study; `perfil-voto/params.json` by default.

    Returns
    -------
    ProfileStudy
        Everything the page needs.

    Raises
    ------
    MissingInput
        If a published part, the synthesis or the parameters are missing.
    """
    params = params if params is not None else load_params(data)
    results, districts, settings = _event(reader, data, params)
    frame = read_respondents(data)
    blocks = settings['blocks']
    parties = [vote for vote in params['votes'] if vote not in blocks]
    labels = set(params['vote_codes']['map'].values()) | {OTHER}

    previous = read_results(data, params['previous'])
    targets = recall_targets(previous, recall_mapping(previous, params))
    recall = label_recall(frame['RECUERDO'], params['recall_codes'])
    sample = sample_vs_country(frame, recall, targets)
    cooked = cook(frame, params, targets)

    votes_by_province, percent_by_province, n_seats = _province_votes(districts, labels)
    wanted = set(labels) | {member for members in blocks.values() for member in members}
    result = pd.Series({row['party']: float(row['pct']) for row in results['rows'] if row['party'] in wanted},
                       dtype=float)
    published, published_seats = _published(params)
    versions = {key: cooked.versions[key] for key in VERSIONS}
    error_rows = errors(versions, published, result, blocks)

    weights = cooked.weights * cooked.turnout
    cooked_seats = seats(frame, weights, cooked.votes, n_seats)
    real_seats = {row['party']: int(row['seats']) for row in results['rows'] if row['party'] in wanted}
    by_province = province_errors(frame, weights, cooked.votes, percent_by_province)

    eligible = cooked.turnout.astype(bool) & ~cooked.votes.isin(SPECIAL_VOTES)
    cells = cooked.votes.where(eligible, NONE)
    final, adjustment = calibrate(cooked.weights, frame[PROVINCE], cells, votes_by_province,
                                  params['cooking']['result_min_n'], None, (NONE,))
    # one factor per province so that its share of the weight is its share of the real candidature votes, keeping the
    # national total: the shares inside a province do not move
    kept = final[eligible].groupby(frame.loc[eligible, PROVINCE]).sum()
    real = votes_by_province.sum(axis=1).reindex(kept.index)
    factor = real / real.sum() * kept.sum() / kept
    final = final * frame[PROVINCE].map(factor).fillna(1.0)
    rows, counts = profile(frame[eligible], cooked.votes[eligible], final[eligible], params, blocks)
    scale = ideology(frame[eligible], cooked.votes[eligible], final[eligible])

    plain_versions = {key: {str(label): float(value) for label, value in values.items()}
                      for key, values in versions.items()}
    undecided = {}
    for step, group in cooked.steps_of_votes.groupby(cooked.steps_of_votes):
        undecided[str(step)] = {'n': int(len(group)), 'n_turnout': int(cooked.turnout[group.index].sum())}
    estimate = {
        'versions': plain_versions,
        'steps': _steps(plain_versions, blocks, parties),
        'errors': error_rows,
        'result': {str(party): float(value) for party, value in result.items()},
        'published': {str(party): float(value) for party, value in published.items()},
        'published_seats': published_seats,
        'seats': {'cooked': {str(party): int(value) for party, value in cooked_seats.items()},
                  'result': real_seats},
        'province_errors': by_province,
        'calibration': {'recall': _calibration(cooked.report), 'result': _calibration(adjustment)},
        'undecided': undecided,
    }
    summary = _summary(frame, cooked, final, eligible, sample, estimate, rows, counts, parties, params['alpha'])
    election = {'scope': params['scope'], 'date': params['election'],
                'provisional': settings['scrutiny'] == 'provisional', 'blocks': blocks}
    inputs = {'rows': int(len(frame)),
              'files': {'respondents': RESPONDENTS_FILE, 'results_previous': 'infoelectoral/es/PROV_02_{}_1.xlsx'
                        .format(params['previous'][:4] + params['previous'][5:7]),
                        'parts': [path_event(params['scope'], params['election'], part) for part in EVENT_PARTS]},
              'dates': {'fieldwork': list(params['fieldwork']), 'election': params['election'],
                        'previous': params['previous']}}
    return ProfileStudy(params=_plain(params), election=_plain(election), sample=_plain(sample),
                        estimate=_plain(estimate), profiles=_plain(rows), ideology=_plain(scale),
                        summary=_plain(summary), inputs=_plain(inputs))
