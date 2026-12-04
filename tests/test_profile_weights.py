"""Tests of the weights of the study «Quién votó a quién el 29-N» (`mtpy/lib/studies/profile/weights.py`)."""
import numpy as np
import pandas as pd
import pytest

from mtpy.lib.studies.profile.weights import assign_votes, calibrate, label_recall, label_votes, turnout

VOTE_CODES = {'map': {'1': 'PSOE', '2': 'PP', '3': 'VOX'}, 'blank': [8996], 'null': [9977], 'abstention': [9997],
              'undecided': [9998, 9999]}
RECALL_CODES = {'map': {'1': 'PSOE', '2': 'PP'}, 'abstention': [9997], 'new': [9995, 9996], 'unknown': [9998, 9999]}
PARAMS = {'vote_codes': VOTE_CODES,
          'prob_columns': {'PROBPARTIDOS_1': 'PP', 'PROBPARTIDOS_2': 'PSOE', 'PROBPARTIDOS_3': 'VOX',
                           'PROBPARTIDOS_24': 'PP'},
          'cooking': {'prob_min': 6}}


def sample(counts: dict, province: str) -> pd.DataFrame:
    """A frame with `counts[cell]` rows of weight 1 in `province`."""
    return pd.DataFrame([{'province': province, 'cell': cell} for cell, n in counts.items() for _ in range(n)])


def shares(weights: pd.Series, groups: pd.Series, cells: pd.Series, group: str) -> pd.Series:
    """Weighted share of each cell within a group."""
    w = weights[groups == group]
    by_cell = w.groupby(cells[groups == group]).sum()
    return by_cell / by_cell.sum()


def test_labels():
    votes = label_votes(pd.Series([1, 2, 8996, 9977, 9997, 9998, 9999, 555, np.nan]), VOTE_CODES)
    assert list(votes) == ['PSOE', 'PP', 'BLANK', 'NULL', 'ABST', 'UND', 'UND', 'OTHER', 'UND']
    recall = label_recall(pd.Series([1.0, 2, 9997, 9995, 9996, 9998, 9999, 555]), RECALL_CODES)
    assert list(recall) == ['PSOE', 'PP', 'ABST', 'NEW', 'NEW', 'UNK', 'UNK', 'OTHER']


def test_calibrate_reproduces_targets_and_group_totals():
    frame = pd.concat([sample({'PP': 60, 'PSOE': 30, 'OTHER': 10}, 'A'), sample({'PP': 20, 'PSOE': 70, 'OTHER': 30}, 'B')],
                      ignore_index=True)
    frame['weight'] = np.where(frame['province'] == 'A', 1.0, 2.0)
    targets = pd.DataFrame({'PP': [40, 30], 'PSOE': [40, 50], 'OTHER': [20, 20]}, index=['A', 'B'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], targets, 5, None)
    for group in ('A', 'B'):
        got = shares(new, frame['province'], frame['cell'], group)
        want = targets.loc[group] / targets.loc[group].sum()
        assert got[want.index].values == pytest.approx(want.values, abs=1e-9)
        assert new[frame['province'] == group].sum() == pytest.approx(frame.loc[frame['province'] == group, 'weight'].sum())
    assert set(report.columns) == {'group', 'cell', 'n', 'target', 'factor', 'folded', 'clamped'}
    assert len(report) == 6 and not report['folded'].any() and not report['clamped'].any()


def test_calibrate_folds_small_cells_into_other():
    frame = sample({'PP': 50, 'PSOE': 40, 'VOX': 3, 'OTHER': 7}, 'A')
    frame['weight'] = 1.0
    targets = pd.DataFrame({'PP': [40], 'PSOE': [40], 'VOX': [15], 'OTHER': [5]}, index=['A'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], targets, 25, None)
    cells = report.set_index('cell')
    assert bool(cells.loc['VOX', 'folded']) and cells.loc['VOX', 'target'] == 0
    assert cells.loc['OTHER', 'target'] == pytest.approx(0.2)
    got = shares(new, frame['province'], frame['cell'].where(frame['cell'] != 'VOX', 'OTHER'), 'A')
    assert got['OTHER'] == pytest.approx(0.2)
    assert new.sum() == pytest.approx(100.0)


def test_calibrate_folds_target_cell_without_rows():
    frame = sample({'PP': 50, 'PSOE': 50}, 'A')
    frame['weight'] = 1.0
    targets = pd.DataFrame({'PP': [40], 'PSOE': [40], 'VOX': [20]}, index=['A'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], targets, 5, None)
    cells = report.set_index('cell')
    assert bool(cells.loc['VOX', 'folded']) and cells.loc['VOX', 'n'] == 0
    assert cells.loc[['PP', 'PSOE'], 'target'].sum() == pytest.approx(1.0)
    got = shares(new, frame['province'], frame['cell'], 'A')
    assert got['PP'] == pytest.approx(0.5) and new.sum() == pytest.approx(100.0)


def test_calibrate_clamps_and_keeps_the_total():
    frame = sample({'PP': 50, 'PSOE': 40, 'OTHER': 10}, 'A')
    frame['weight'] = 1.0
    # OTHER (10 rows) would need a factor of 6 for 60 % of the weight.
    targets = pd.DataFrame({'PP': [20], 'PSOE': [20], 'OTHER': [60]}, index=['A'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], targets, 5, (0.2, 5))
    cells = report.set_index('cell')
    assert cells.loc['OTHER', 'factor'] == pytest.approx(5.0) and bool(cells.loc['OTHER', 'clamped'])
    assert new.sum() == pytest.approx(100.0)
    assert not cells.loc[['PP', 'PSOE'], 'clamped'].any()
    low = pd.DataFrame({'PP': [1.0], 'PSOE': [40], 'OTHER': [20]}, index=['A'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], low, 5, (0.2, 5))
    assert report.set_index('cell').loc['PP', 'factor'] == pytest.approx(0.2) and new.sum() == pytest.approx(100.0)


def test_calibrate_fixed_cells_keep_their_weight():
    frame = sample({'PP': 40, 'PSOE': 40, 'NEW': 20}, 'A')
    frame['weight'] = np.linspace(0.5, 1.5, len(frame))
    targets = pd.DataFrame({'PP': [30], 'PSOE': [70]}, index=['A'])
    new, report = calibrate(frame['weight'], frame['province'], frame['cell'], targets, 5, None, fixed=('NEW',))
    fixed = (frame['cell'] == 'NEW').to_numpy()
    assert (new[fixed] == frame['weight'][fixed]).all()
    assert new.sum() == pytest.approx(frame['weight'].sum())
    free = new[~fixed]
    assert free[frame['cell'][~fixed] == 'PP'].sum() / free.sum() == pytest.approx(0.3)
    assert report.set_index('cell').loc['NEW', 'factor'] == 1.0


def test_calibrate_group_without_targets_raises():
    frame = sample({'PP': 10}, 'Z')
    frame['weight'] = 1.0
    with pytest.raises(ValueError, match='Z'):
        calibrate(frame['weight'], frame['province'], frame['cell'], pd.DataFrame({'PP': [1]}, index=['A']), 5, None)


def test_turnout():
    got = turnout(pd.Series([10, 9, 8, 98, 99, np.nan]), 9)
    assert list(got) == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def respondents(rows: list[dict]) -> pd.DataFrame:
    """Respondents with every column of the allocation, undecided by default."""
    base = {'INTENCIONGR': 9998, 'VOTOSIMG': 9999, 'CERCANIAR': 9999}
    base.update({column: np.nan for column in PARAMS['prob_columns']})
    return pd.DataFrame([{**base, **row} for row in rows])


def test_assign_votes_steps():
    frame = respondents([
        {'INTENCIONGR': 2},                                   # decided
        {'INTENCIONGR': 9997},                                # abstention stays
        {'VOTOSIMG': 1},                                      # sympathy
        {'PROBPARTIDOS_3': 7, 'PROBPARTIDOS_2': 4},           # probability
        {'PROBPARTIDOS_3': 5, 'CERCANIAR': 2},                # top below the minimum: closeness
        {'PROBPARTIDOS_3': 8, 'PROBPARTIDOS_2': 8},           # tie: nothing
        {'PROBPARTIDOS_1': 8, 'PROBPARTIDOS_24': 7},          # two columns of one sigla: not a tie
        {'PROBPARTIDOS_3': 98, 'PROBPARTIDOS_2': 99},         # 98/99 are missing
        {},                                                   # every probability missing
        {'CERCANIAR': 3},                                     # closeness only
    ])
    votes, steps = assign_votes(frame, PARAMS)
    assert list(votes) == ['PP', 'ABST', 'PSOE', 'VOX', 'PP', 'UND', 'PP', 'UND', 'UND', 'VOX']
    assert list(steps) == ['direct', 'direct', 'sympathy', 'probability', 'closeness', 'none', 'probability', 'none',
                           'none', 'closeness']
    assert list(votes.index) == list(frame.index)
