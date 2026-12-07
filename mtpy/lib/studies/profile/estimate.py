"""
Estimate of the study «Quién votó a quién el 29-N»: the CIS survey cooked step by step and compared with the result.

Pure functions on frames, with no I/O: the 2023 recall targets, the five versions of the estimate (from the raw
weights to the cooked ones), the seats by province and the errors against the real result.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...simulator import Simulator
from ..cera.data import Results
from ..cera.seats import THRESHOLD
from .weights import OTHER, assign_votes, calibrate, label_recall, label_votes, turnout

PROVINCE = 'PROV'
WEIGHT = 'PESO'
TURNOUT = 'PROBVOTO'
BLANK = 'BLANK'
ABSTENTION = 'ABST'
FIXED_RECALL = ('NEW', 'UNK', ABSTENTION)
EXCLUDED = ('UND', 'ABST', 'NULL')
PROVINCE_PARTIES = ('PP', 'PSOE', 'VOX')


@dataclass
class Cooked:
    """
    The survey cooked step by step.

    Attributes
    ----------
    weights : pd.Series
        The weights calibrated by recall (M7), for every respondent.
    turnout : pd.Series
        Boolean: whether the turnout rule (M5) counts the respondent as a voter.
    votes : pd.Series
        The vote label of each respondent, with the undecided allocated (M6).
    steps_of_votes : pd.Series
        The step of `assign_votes` that gave each vote.
    report : pd.DataFrame
        The report of the calibration (`weights.calibrate`).
    versions : dict[str, pd.Series]
        Percent of valid vote by label of `direct` (`PESO`, decided only), `raw` (`PESO` with the turnout rule and the
        undecided allocated), `recall` (calibrated, decided only), `recall_turnout` (calibrated with the turnout
        rule, decided only) and `cooked` (calibrated, turnout rule and undecided allocated).
    """
    weights: pd.Series
    turnout: pd.Series
    votes: pd.Series
    steps_of_votes: pd.Series
    report: pd.DataFrame
    versions: dict[str, pd.Series]


def recall_mapping(results: Results, params: dict) -> dict[str, str | None]:
    """
    Which candidatures of an election are a cell of the recall question.

    Parameters
    ----------
    results : Results
        The results of the previous election (`Results.siglas` gives the sigla of each candidature).
    params : dict
        The parameters of the study; the cells are the siglas of `recall_codes['map']` and `recall_codes['aliases']`
        sends the sigla of a candidature to the cell its recallers are labelled with (UPN to PP).

    Returns
    -------
    dict[str, str | None]
        Candidature full name to its recall cell, `None` for the candidatures that are not one (they go to `OTHER`).
    """
    recall_codes = params['recall_codes']
    cells = set(recall_codes['map'].values())
    aliases = recall_codes.get('aliases', {})
    sigla = {name: aliases.get(results.siglas.get(name), results.siglas.get(name)) for name in results.votes.columns}
    return {name: sigla[name] if sigla[name] in cells else None for name in results.votes.columns}


def recall_targets(results: Results, mapping: dict) -> pd.DataFrame:
    """
    Targets of the recall question: the 2023 vote by province, in electors of the resident census.

    The abstention is `registered − registered_cera − counted + counted_cera`. The votes by candidature of
    `Results.votes` are not split between the CERA and the residents, so they are used as they are.
    The candidature, blank and invalid votes thus include the CERA while the electors do not, so the share of the
    abstention is slightly understated.

    Parameters
    ----------
    results : Results
        The results of the previous election.
    mapping : dict
        Candidature full name to its cell (`recall_mapping`); `None` goes to `OTHER`.

    Returns
    -------
    pd.DataFrame
        Index `region_id`; one column per cell, `OTHER` (the other candidatures plus blank and invalid votes) and
        `ABST`.
    """
    totals = results.totals
    cells = pd.Series({name: mapping.get(name) or OTHER for name in results.votes.columns})
    targets = results.votes.T.groupby(cells).sum().T.astype(float)
    if OTHER not in targets:
        targets[OTHER] = 0.0
    targets[OTHER] = targets[OTHER] + totals['blank'] + totals['invalid']
    targets[ABSTENTION] = (totals['registered'] - totals['registered_cera'] - totals['counted']
                           + totals['counted_cera']).astype(float)
    return targets


def shares(votes: pd.Series, weights: pd.Series) -> pd.Series:
    """
    Percent of the valid vote (candidatures plus blank) of each label.

    Parameters
    ----------
    votes : pd.Series
        The vote label of each respondent; `UND`, `ABST` and `NULL` are not valid vote.
    weights : pd.Series
        The weight of each respondent (same index).

    Returns
    -------
    pd.Series
        Percent by label, largest first.
    """
    valid = ~votes.isin(EXCLUDED)
    by_label = weights[valid].astype(float).groupby(votes[valid]).sum()
    return (100.0 * by_label / by_label.sum()).sort_values(ascending=False)


def block_margin(values: pd.Series, blocks: dict[str, list[str]]) -> float:
    """
    Izquierda minus Derecha.

    Parameters
    ----------
    values : pd.Series
        Percent by sigla.
    blocks : dict[str, list[str]]
        The siglas of `Izquierda` and `Derecha`; the siglas that are not in `values` count as zero, and those of no
        block (AA, ...) do not count.

    Returns
    -------
    float
        The percentage points of Izquierda over Derecha.
    """
    side = {name: float(values.reindex(blocks[name]).fillna(0.0).sum()) for name in ('Izquierda', 'Derecha')}
    return side['Izquierda'] - side['Derecha']


def sample_vs_country(frame: pd.DataFrame, recall: pd.Series, targets: pd.DataFrame) -> list[dict]:
    """
    The sample's recall of the 2023 vote against what the country did, nationally.

    The respondents who could not vote in 2023 or do not remember are out of the base of the sample, as the targets
    have no such cells.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents, with `PESO`.
    recall : pd.Series
        The recall label of each respondent (`label_recall`).
    targets : pd.DataFrame
        The recall targets (`recall_targets`).

    Returns
    -------
    list[dict]
        One `{cell, sample, country}` per column of `targets`, in percent.
    """
    weight = frame[WEIGHT].astype(float)
    by_cell = weight.groupby(recall).sum().reindex(targets.columns).fillna(0.0)
    country = targets.sum()
    return [{'cell': cell, 'sample': float(100.0 * by_cell[cell] / by_cell.sum()),
             'country': float(100.0 * country[cell] / country.sum())} for cell in targets.columns]


def cook(frame: pd.DataFrame, params: dict, targets: pd.DataFrame) -> Cooked:
    """
    Cook the survey: weight by recall (M7), turnout rule (M5) and undecided allocated (M6), one step at a time.

    The weights are calibrated by province to the recall targets, among the respondents who recall a ballot. Those who
    abstained in 2023, could not vote or do not remember keep their weight: the recalled abstainers are a third of the
    real ones, and calibrating them as one more cell would triple the weight of the few who answer.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents.
    params : dict
        The parameters of the study.
    targets : pd.DataFrame
        The recall targets (`recall_targets`).

    Returns
    -------
    Cooked
        The weights, the turnout rule, the votes, the report and the five versions.
    """
    cooking = params['cooking']
    base = frame[WEIGHT].astype(float)
    recall = label_recall(frame['RECUERDO'], params['recall_codes'])
    weights, report = calibrate(base, frame[PROVINCE], recall, targets, cooking['recall_min_n'],
                                tuple(cooking['factor_bounds']), FIXED_RECALL)
    voter = turnout(frame[TURNOUT], cooking['turnout_min']).astype(bool)
    votes, steps = assign_votes(frame, params)
    direct = label_votes(frame['INTENCIONGR'], params['vote_codes'])
    versions = {
        'direct': shares(direct, base),
        'raw': shares(votes, base * voter),
        'recall': shares(direct, weights),
        'recall_turnout': shares(direct, weights * voter),
        'cooked': shares(votes, weights * voter)
    }
    return Cooked(weights=weights, turnout=voter, votes=votes, steps_of_votes=steps, report=report, versions=versions)


def seats(frame: pd.DataFrame, weights: pd.Series, votes: pd.Series, results_2026_totals: pd.DataFrame) -> pd.Series:
    """
    National seats of each sigla: D'Hondt in every province over the weighted vote of the survey.

    The threshold is `THRESHOLD` percent of the province's estimated valid vote (candidatures plus blank); `OTHER`
    never gets seats and `BLANK` only counts in the base.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents, with their province.
    weights : pd.Series
        The weight of each respondent (with the turnout rule applied, if wanted).
    votes : pd.Series
        The vote label of each respondent.
    results_2026_totals : pd.DataFrame
        Indexed by `region_id`, with the seats of each province in `n_seats`.

    Returns
    -------
    pd.Series
        Seats by sigla, 0 for the parties that win none.
    """
    valid = ~votes.isin(EXCLUDED)
    table = weights[valid].astype(float).groupby([frame.loc[valid, PROVINCE], votes[valid]]).sum().unstack(fill_value=0)
    parties = [label for label in table.columns if label not in (OTHER, BLANK)]
    total = pd.Series(0, index=parties, dtype=int)
    for province, row in table.iterrows():
        n_seats = int(results_2026_totals.at[province, 'n_seats'])
        ordered = row[parties].sort_values(ascending=False, kind='stable').to_dict()
        allocated = Simulator.alloc_seats(ordered, n_seats, valid_votes=float(row.sum()), threshold=THRESHOLD)
        total = total.add(pd.Series(allocated, dtype=int), fill_value=0).astype(int)
    return total.sort_values(ascending=False, kind='stable')


def errors(versions: dict[str, pd.Series], published: pd.Series, result: pd.Series, blocks: dict) -> list[dict]:
    """
    Error of each version against the result, by party, in points of the valid vote.

    Parameters
    ----------
    versions : dict[str, pd.Series]
        Percent by sigla of each version (`Cooked.versions`); a party the version lacks has 0.
    published : pd.Series
        The estimate the CIS published (a party it does not publish is left out); it goes as the version `published`.
    result : pd.Series
        The real result, in percent of the valid vote; its parties are the ones compared. The block margin of the
        `published` estimate counts the parties the CIS did not publish as 0, so it is approximate.
    blocks : dict
        The siglas of `Izquierda` and `Derecha`.

    Returns
    -------
    list[dict]
        One `{version, party, estimate, result, error}` per version and party (error is estimate minus result), plus
        `psoe_pp` (PSOE − PP) and `block_margin` (Izquierda − Derecha) of every version.
    """
    rows = []
    for version, values in {**versions, 'published': published}.items():
        if version == 'published':
            values = values.reindex(result.index)
        else:
            values = values.reindex(result.index).fillna(0.0)
        for party in result.index:
            if pd.notna(values[party]):
                rows.append({'version': version, 'party': party, 'estimate': float(values[party]),
                             'result': float(result[party]), 'error': float(values[party] - result[party])})
        estimates = {'psoe_pp': float(values.get('PSOE', np.nan) - values.get('PP', np.nan)),
                     'block_margin': block_margin(values, blocks)}
        actual = {'psoe_pp': float(result['PSOE'] - result['PP']), 'block_margin': block_margin(result, blocks)}
        for name, estimate in estimates.items():
            if pd.notna(estimate):
                rows.append({'version': version, 'party': name, 'estimate': estimate, 'result': actual[name],
                             'error': estimate - actual[name]})
    return rows


def province_errors(frame: pd.DataFrame, weights: pd.Series, votes: pd.Series, result_by_province: pd.DataFrame,
                    parties: tuple[str, ...] = PROVINCE_PARTIES) -> list[dict]:
    """
    Mean error by province of the estimate of each party.

    Parameters
    ----------
    frame : pd.DataFrame
        The respondents, with their province.
    weights : pd.Series
        The weight of each respondent.
    votes : pd.Series
        The vote label of each respondent.
    result_by_province : pd.DataFrame
        The real result in percent of the valid vote: index `region_id`, one column per sigla.
    parties : tuple[str, ...]
        The parties to report.

    Returns
    -------
    list[dict]
        One `{party, mean_error, mean_abs_error, n}` per party: the mean over the provinces of the sample (that are
        in the result) of estimate minus result, signed and in absolute value.
    """
    estimates = {}
    for province, group in frame.groupby(PROVINCE):
        if province in result_by_province.index and (~votes[group.index].isin(EXCLUDED)
                                                     & (weights[group.index] > 0)).any():
            estimates[province] = shares(votes[group.index], weights[group.index])
    estimated = pd.DataFrame(estimates).T.reindex(columns=list(parties)).fillna(0.0)
    diff = estimated - result_by_province.reindex(estimated.index)[list(parties)]
    return [{'party': party, 'mean_error': float(diff[party].mean()), 'mean_abs_error': float(diff[party].abs().mean()),
             'n': int(diff[party].notna().sum())} for party in parties]
