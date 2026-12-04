"""Tests of the estimate of the study «Quién votó a quién el 29-N» (`mtpy/lib/studies/profile/estimate.py`)."""
import pandas as pd
import pytest

from mtpy.lib.studies.cera.data import Results
from mtpy.lib.studies.profile.estimate import (block_margin, cook, errors, province_errors, recall_mapping,
                                               recall_targets, sample_vs_country, seats, shares)

VOTE_CODES = {'map': {'1': 'PSOE', '2': 'PP'}, 'blank': [8996], 'null': [9977], 'abstention': [9997],
              'undecided': [9998, 9999]}
RECALL_CODES = {'map': {'1': 'PSOE', '2': 'PP'}, 'abstention': [9997], 'new': [9995, 9996], 'unknown': [9998, 9999]}
PARAMS = {'vote_codes': VOTE_CODES, 'recall_codes': RECALL_CODES,
          'prob_columns': {'PROBPARTIDOS_1': 'PP', 'PROBPARTIDOS_2': 'PSOE'},
          'cooking': {'turnout_min': 9, 'prob_min': 6, 'recall_min_n': 5, 'result_min_n': 5,
                      'factor_bounds': [0.2, 5]}}
BLOCKS = {'Izquierda': ['PSOE', 'SUMAR', 'FA', 'FV', 'UP'], 'Derecha': ['PP', 'VOX', 'SALF']}


def make_results() -> Results:
    index = pd.Index([1, 2], name='region_id')
    votes = pd.DataFrame({'PARTIDO POPULAR': [400, 300], 'PSOE X': [300, 250], 'MINI': [20, 10]}, index=index)
    totals = pd.DataFrame({'registered': [1500, 1000], 'registered_cera': [100, 50], 'counted': [800, 600],
                           'counted_cera': [30, 20], 'valid': [770, 590], 'candidates': [720, 560],
                           'blank': [30, 20], 'invalid': [20, 10], 'n_seats': [4, 3]}, index=index)
    return Results(date='2023-07-23', votes=votes, seats=votes * 0, totals=totals,
                   names=pd.Series(['A', 'B'], index=index),
                   siglas={'PARTIDO POPULAR': 'PP', 'PSOE X': 'PSOE', 'MINI': 'UPN'})


def test_recall_targets_resident_census_and_other():
    results = make_results()
    mapping = recall_mapping(results, PARAMS)
    assert mapping == {'PARTIDO POPULAR': 'PP', 'PSOE X': 'PSOE', 'MINI': None}
    targets = recall_targets(results, mapping)
    assert list(targets.index) == [1, 2]
    assert set(targets.columns) == {'PP', 'PSOE', 'OTHER', 'ABST'}
    assert targets.loc[1, 'ABST'] == 1500 - 100 - 800 + 30
    assert targets.loc[2, 'ABST'] == 1000 - 50 - 600 + 20
    assert targets.loc[1, 'OTHER'] == 20 + 30 + 20  # the small candidature + blank + invalid
    assert targets.loc[1, 'PP'] == 400 and targets.loc[2, 'PSOE'] == 250


def test_recall_aliases_fold_a_candidature_into_the_cell_of_its_recallers():
    results = make_results()
    results.votes['UNION NAVARRA'] = [15, 5]
    results.siglas['UNION NAVARRA'] = 'UPN'
    params = {**PARAMS, 'recall_codes': {**RECALL_CODES, 'aliases': {'UPN': 'PP'}}}
    mapping = recall_mapping(results, params)
    assert mapping['UNION NAVARRA'] == 'PP' and mapping['MINI'] == 'PP'
    targets = recall_targets(results, mapping)
    assert targets.loc[1, 'PP'] == 400 + 20 + 15 and targets.loc[2, 'PP'] == 300 + 10 + 5
    assert targets.loc[1, 'OTHER'] == 30 + 20  # only blank and invalid are left


def test_shares_excludes_undecided_abstention_and_null():
    votes = pd.Series(['PP', 'PSOE', 'BLANK', 'UND', 'ABST', 'NULL', 'PP'])
    weights = pd.Series([1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 1.0])
    result = shares(votes, weights)
    assert result['PP'] == pytest.approx(50.0)
    assert result['PSOE'] == pytest.approx(25.0)
    assert result['BLANK'] == pytest.approx(25.0)
    assert not {'UND', 'ABST', 'NULL'} & set(result.index)


def synthetic(n_psoe=200, n_pp=100):
    """A sample where the PSOE recall is over-represented 2:1 (the 2023 targets are 50:50), the vote follows recall."""
    rows = []
    for recall, n in ((1, n_psoe), (2, n_pp)):
        for _ in range(n):
            rows.append({'PROV': 1, 'PESO': 1.0, 'RECUERDO': recall, 'INTENCIONGR': recall, 'VOTOSIMG': 9998,
                         'CERCANIAR': 9998, 'PROBVOTO': 10, 'PROBPARTIDOS_1': 0, 'PROBPARTIDOS_2': 0})
    return pd.DataFrame(rows)


def synthetic_targets():
    return pd.DataFrame({'PSOE': [500.0], 'PP': [500.0], 'OTHER': [0.0], 'ABST': [0.0]},
                        index=pd.Index([1], name='region_id'))


def test_cook_recall_lowers_the_overrepresented_party_and_has_five_versions():
    frame = synthetic()
    cooked = cook(frame, PARAMS, synthetic_targets())
    assert set(cooked.versions) == {'direct', 'raw', 'recall', 'recall_turnout', 'cooked'}
    assert cooked.versions['raw']['PSOE'] == pytest.approx(100 * 200 / 300)
    assert cooked.versions['recall']['PSOE'] < cooked.versions['raw']['PSOE']
    assert cooked.versions['recall']['PSOE'] == pytest.approx(50.0, abs=0.5)
    assert cooked.weights.sum() == pytest.approx(len(frame))
    assert cooked.turnout.dtype == bool and cooked.turnout.all()
    assert set(cooked.steps_of_votes) == {'direct'}
    assert not cooked.report.empty


def test_cook_turnout_and_undecided_steps():
    frame = synthetic(20, 20)
    frame.loc[0, ['INTENCIONGR', 'VOTOSIMG']] = [9998, 1]  # undecided, sympathy PSOE
    frame.loc[20, 'PROBVOTO'] = 3  # a PP voter who will not vote
    cooked = cook(frame, PARAMS, synthetic_targets())
    assert cooked.votes[0] == 'PSOE' and cooked.steps_of_votes[0] == 'sympathy'
    assert not cooked.turnout[20] and cooked.turnout.sum() == len(frame) - 1
    # `direct` leaves the undecided out and keeps the abstainer-to-be; `raw` allocates the first and drops the second
    assert cooked.versions['direct']['PSOE'] == pytest.approx(100 * 19 / 39)
    assert cooked.versions['raw']['PSOE'] == pytest.approx(100 * 20 / 39)


def test_block_margin_ignores_missing_siglas_and_aa():
    values = pd.Series({'PSOE': 30.0, 'FA': 5.0, 'PP': 25.0, 'VOX': 10.0, 'AA': 1.0, 'BLANK': 1.0})
    assert block_margin(values, BLOCKS) == pytest.approx(0.0)
    assert block_margin(values.drop('FA'), BLOCKS) == pytest.approx(-5.0)


def seats_of(votes: pd.Series, n_seats: int) -> dict:
    frame = pd.DataFrame({'PROV': [1] * len(votes)})
    totals = pd.DataFrame({'n_seats': [n_seats]}, index=pd.Index([1], name='region_id'))
    return seats(frame, pd.Series(1.0, index=frame.index), votes, totals).to_dict()


def test_seats_dhondt_by_province():
    votes = pd.Series(['PP'] * 450 + ['PSOE'] * 300 + ['VOX'] * 220 + ['UP'] * 29 + ['BLANK'] * 1)
    assert seats_of(votes, 4) == {'PP': 2, 'PSOE': 1, 'VOX': 1, 'UP': 0}


def test_seats_threshold_decides_for_a_party_at_2_9_percent():
    # with 40 seats UP (2.9 %) would win one without the threshold
    votes = pd.Series(['PP'] * 500 + ['PSOE'] * 471 + ['UP'] * 29)
    assert seats_of(votes, 40) == {'PP': 21, 'PSOE': 19, 'UP': 0}


def test_seats_blank_counts_in_the_base_but_gets_no_seats():
    # UP has 3.26 % of the candidatures but 2.96 % of candidatures + blank: no seat; BLANK and OTHER never get one
    votes = pd.Series(['PP'] * 500 + ['PSOE'] * 470 + ['UP'] * 33 + ['BLANK'] * 100 + ['OTHER'] * 10)
    result = seats_of(votes, 40)
    assert result['UP'] == 0 and sum(result.values()) == 40
    assert not {'BLANK', 'OTHER'} & set(result)


def test_errors_are_estimate_minus_result():
    versions = {'raw': pd.Series({'PSOE': 30.0, 'PP': 28.0, 'BLANK': 1.0}),
                'cooked': pd.Series({'PSOE': 32.0, 'PP': 26.0})}
    published = pd.Series({'PSOE': 33.0, 'PP': 25.0})
    result = pd.Series({'PSOE': 31.0, 'PP': 27.0})
    rows = errors(versions, published, result, BLOCKS)
    by = {(row['version'], row['party']): row for row in rows}
    assert by[('raw', 'PSOE')]['error'] == pytest.approx(-1.0)
    assert by[('cooked', 'PP')]['error'] == pytest.approx(-1.0)
    assert by[('published', 'PSOE')] == {'version': 'published', 'party': 'PSOE', 'estimate': 33.0, 'result': 31.0,
                                         'error': 2.0}
    row = by[('raw', 'psoe_pp')]
    assert (row['estimate'], row['result'], row['error']) == (pytest.approx(2.0), pytest.approx(4.0),
                                                              pytest.approx(-2.0))
    row = by[('cooked', 'block_margin')]
    assert (row['estimate'], row['result'], row['error']) == (pytest.approx(6.0), pytest.approx(4.0),
                                                              pytest.approx(2.0))


def test_sample_vs_country_national_percent():
    frame = synthetic()
    recall = pd.Series(['PSOE'] * 200 + ['PP'] * 100)
    rows = sample_vs_country(frame, recall, synthetic_targets())
    by = {row['cell']: row for row in rows}
    assert by['PSOE']['sample'] == pytest.approx(200 / 3)
    assert by['PSOE']['country'] == pytest.approx(50.0)
    assert by['PP']['country'] == pytest.approx(50.0)


def test_province_errors_mean_signed_and_absolute():
    frame = pd.DataFrame({'PROV': [1, 1, 2, 2]})
    votes = pd.Series(['PP', 'PSOE', 'PP', 'PP'])
    weights = pd.Series(1.0, index=frame.index)
    result = pd.DataFrame({'PP': [40.0, 60.0], 'PSOE': [60.0, 40.0], 'VOX': [0.0, 0.0]},
                          index=pd.Index([1, 2], name='region_id'))
    rows = {row['party']: row for row in province_errors(frame, weights, votes, result)}
    assert rows['PP']['mean_error'] == pytest.approx((10.0 + 40.0) / 2)
    assert rows['PSOE']['mean_error'] == pytest.approx((-10.0 - 40.0) / 2)
    assert rows['PSOE']['mean_abs_error'] == pytest.approx(25.0)


def test_province_errors_skips_a_province_without_valid_vote():
    frame = pd.DataFrame({'PROV': [1, 1, 2, 2]})
    votes = pd.Series(['PP', 'PSOE', 'UND', 'ABST'])
    weights = pd.Series(1.0, index=frame.index)
    result = pd.DataFrame({'PP': [40.0, 60.0], 'PSOE': [60.0, 40.0], 'VOX': [0.0, 0.0]},
                          index=pd.Index([1, 2], name='region_id'))
    rows = {row['party']: row for row in province_errors(frame, weights, votes, result)}
    assert rows['PP']['n'] == 1 and rows['PP']['mean_error'] == pytest.approx(10.0)


def test_cook_leaves_the_weight_of_the_recalled_abstainers():
    frame = synthetic()
    abstainers = pd.DataFrame([{'PROV': 1, 'PESO': 1.0, 'RECUERDO': 9997, 'INTENCIONGR': 2, 'VOTOSIMG': 9998,
                                'CERCANIAR': 9998, 'PROBVOTO': 10, 'PROBPARTIDOS_1': 0, 'PROBPARTIDOS_2': 0}] * 30)
    frame = pd.concat([frame, abstainers], ignore_index=True)
    targets = synthetic_targets()
    targets['ABST'] = 5000.0
    cooked = cook(frame, PARAMS, targets)
    assert (cooked.weights.tail(30) == 1.0).all()
    assert cooked.weights.sum() == pytest.approx(len(frame))
