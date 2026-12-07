"""Tests of the profile statistics of the study «Quién votó a quién el 29-N»."""
import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats as sps
from statsmodels.api import families

from mtpy.lib.studies.profile import stats


def _cat(values, categories):
    return pd.Categorical(values, categories=categories, ordered=True)


def _confounded(n=20000, seed=7):
    """`z` drives both `x` and the outcome; `x` has no effect of its own."""
    rng = np.random.default_rng(seed)
    z = rng.choice(['a', 'b'], n)
    x = np.where(rng.random(n) < np.where(z == 'b', 0.8, 0.2), 'u', 'v')
    y = (rng.random(n) < np.where(z == 'b', 0.6, 0.15)).astype(int)
    frame = pd.DataFrame({
        'y': y,
        'x': _cat(x, ['v', 'u']),
        'z': _cat(z, ['a', 'b']),
        'w': rng.uniform(0.5, 1.5, n),
    })
    return frame


def test_category_shares_equal_weights_match_binomial():
    rng = np.random.default_rng(1)
    cats = _cat(rng.choice(['a', 'b', 'c'], 900), ['a', 'b', 'c'])
    outcome = pd.Series((rng.random(900) < 0.3).astype(int))
    out = stats.category_shares(outcome, pd.Series(cats), pd.Series(np.ones(900)))
    for cat in ['a', 'b', 'c']:
        y = outcome[np.asarray(cats) == cat]
        p = y.mean()
        assert out.loc[cat, 'n'] == len(y)
        assert out.loc[cat, 'pct'] == pytest.approx(100 * p, abs=1e-6)
        assert out.loc[cat, 'se'] == pytest.approx(100 * np.sqrt(p * (1 - p) / len(y)), abs=1e-6)
        assert out.loc[cat, 'lo'] == pytest.approx(out.loc[cat, 'pct'] - stats.Z95 * out.loc[cat, 'se'], abs=1e-6)


def test_independence_test_independent_and_associated():
    rng = np.random.default_rng(2)
    n = 3000
    cats = pd.Series(_cat(rng.choice(['a', 'b', 'c'], n), ['a', 'b', 'c']))
    weights = pd.Series(rng.uniform(0.5, 2, n))
    independent = pd.Series((rng.random(n) < 0.4).astype(int))
    res = stats.independence_test(independent, cats, weights)
    assert res['df'] == 2
    assert res['p'] > 0.05
    associated = pd.Series((rng.random(n) < cats.map({'a': 0.2, 'b': 0.4, 'c': 0.6}).astype(float)).astype(int))
    assert stats.independence_test(associated, cats, weights)['p'] < 0.001


def _pearson(outcome, cats, weights):
    """Plain Pearson chi-square of the weighted table, over every cell."""
    table = pd.crosstab(cats, outcome, values=weights, aggfunc='sum', dropna=False).fillna(0.0)
    p = table.to_numpy() / table.to_numpy().sum()
    p0 = np.outer(p.sum(axis=1), p.sum(axis=0))
    return len(outcome) * ((p - p0) ** 2 / p0).sum()


@pytest.mark.parametrize('empty_cell', [False, True])
def test_independence_test_equal_weights_equals_pearson(empty_cell):
    rng = np.random.default_rng(5)
    n = 1500
    cats = pd.Series(_cat(rng.choice(['a', 'b', 'c'], n), ['a', 'b', 'c']))
    outcome = pd.Series((rng.random(n) < cats.map({'a': 0.3, 'b': 0.4, 'c': 0.5}).astype(float)).astype(int))
    if empty_cell:
        outcome[cats == 'c'] = 0
    res = stats.independence_test(outcome, cats, pd.Series(np.ones(n)))
    expected = sps.chi2_contingency(pd.crosstab(cats, outcome).to_numpy(), correction=False)[0]
    assert res['statistic'] == pytest.approx(expected, rel=1e-9)
    assert res['df'] == 2


def test_independence_test_corrects_for_weights():
    """Unequal weights inflate the variance, so the corrected statistic is below the plain weighted Pearson."""
    rng = np.random.default_rng(3)
    n = 3000
    cats = pd.Series(_cat(rng.choice(['a', 'b'], n), ['a', 'b']))
    outcome = pd.Series((rng.random(n) < np.where(cats == 'a', 0.30, 0.35)).astype(int))
    weights = pd.Series(rng.lognormal(0, 1, n))
    res = stats.independence_test(outcome, cats, weights)
    assert res['df'] == 1
    assert 0 < res['statistic'] < _pearson(outcome, cats, weights)
    assert 0 <= res['p'] <= 1


def test_independence_test_degenerate_gives_none():
    cats = pd.Series(_cat(['a', 'a', 'b', 'b'], ['a', 'b']))
    res = stats.independence_test(pd.Series([0, 0, 0, 0]), cats, pd.Series(np.ones(4)))
    assert res == {'statistic': None, 'df': 0, 'p': None}


def test_fit_logit_se_equals_statsmodels_var_weights_hc0():
    frame = _confounded(n=5000)
    out = stats.fit_logit(frame, 'y', {'x': 'v', 'z': 'a'}, 'w')
    w = frame['w'] / frame['w'].mean()
    fit = smf.glm('y ~ C(x, Treatment(reference="v")) + C(z, Treatment(reference="a"))', data=frame,
                  family=families.Binomial(), var_weights=w).fit(cov_type='HC0')
    expected = fit.bse.iloc[1:].to_numpy()
    assert out['se'].astype(float).to_numpy() == pytest.approx(expected, abs=1e-6)


def test_fit_logit_reports_rows_used_in_attrs():
    rng = np.random.default_rng(4)
    n = 1500
    x = rng.choice(['a', 'b', 'c'], n)
    y = np.where(x == 'c', 0, (rng.random(n) < 0.4).astype(int))
    frame = pd.DataFrame({'y': y, 'x': _cat(x, ['a', 'b', 'c']), 'w': np.ones(n)})
    out = stats.fit_logit(frame, 'y', {'x': 'a'}, 'w')
    assert out.attrs['n'] == int((x != 'c').sum())


def test_fit_logit_quasi_separation_is_a_failed_fit():
    """No single category is flat, but the only positives are in one cell: the model separates."""
    x = ['a', 'a', 'b', 'b'] * 50
    z = ['u', 'v', 'u', 'v'] * 50
    y = [0, 0, 0, 1] * 50
    frame = pd.DataFrame({'y': y, 'x': _cat(x, ['a', 'b']), 'z': _cat(z, ['u', 'v']), 'w': np.ones(200)})
    assert stats.fit_logit(frame, 'y', {'x': 'a', 'z': 'u'}, 'w') is None


def test_fit_logit_unmatched_parameter_name_raises(monkeypatch):
    monkeypatch.setattr(stats, '_PARAM', re.compile(r'^never$'))
    with pytest.raises(ValueError, match='no parameter'):
        stats.fit_logit(_confounded(n=500), 'y', {'x': 'v'}, 'w')


def test_fit_logit_confounder_is_discarded_by_adjustment():
    frame = _confounded()
    alone = stats.fit_logit(frame, 'y', {'x': 'v'}, 'w')
    row = alone[(alone['variable'] == 'x') & (alone['category'] == 'u')].iloc[0]
    assert row['odds_ratio'] > 1.5 and row['p'] < 0.001
    adjusted = stats.fit_logit(frame, 'y', {'x': 'v', 'z': 'a'}, 'w')
    row = adjusted[(adjusted['variable'] == 'x') & (adjusted['category'] == 'u')].iloc[0]
    assert 0.85 < row['odds_ratio'] < 1.18 and row['p'] > 0.05
    assert row['lo'] < row['odds_ratio'] < row['hi']


def test_fit_logit_control_never_in_rows():
    frame = _confounded()
    out = stats.fit_logit(frame, 'y', {'x': 'v'}, 'w', controls=('z',))
    assert set(out['variable']) == {'x'}
    row = out.iloc[0]
    assert 0.85 < row['odds_ratio'] < 1.18


def test_zero_positives_category_does_not_raise():
    rng = np.random.default_rng(4)
    n = 1500
    x = rng.choice(['a', 'b', 'c'], n)
    y = np.where(x == 'c', 0, (rng.random(n) < 0.4).astype(int))
    frame = pd.DataFrame({'y': y, 'x': _cat(x, ['a', 'b', 'c']), 'w': np.ones(n)})
    out = stats.fit_logit(frame, 'y', {'x': 'a'}, 'w')
    rows = out.set_index('category')
    assert rows.loc['c', 'odds_ratio'] is None
    assert rows.loc['c', 'p'] is None
    assert rows.loc['b', 'odds_ratio'] is not None
    shares = stats.category_shares(frame['y'], frame['x'], frame['w'])
    assert shares.loc['c', 'pct'] == 0


def test_fit_logit_fails_as_a_whole_gives_none():
    frame = pd.DataFrame({'y': [0] * 50, 'x': _cat(['a', 'b'] * 25, ['a', 'b']), 'w': np.ones(50)})
    assert stats.fit_logit(frame, 'y', {'x': 'a'}, 'w') is None


def test_holm():
    out = stats.holm(pd.Series([0.01, 0.04, 0.03]))
    assert out.tolist() == pytest.approx([0.03, 0.06, 0.06])
    out = stats.holm(pd.Series([0.01, np.nan, 0.5]))
    assert out.iloc[0] == pytest.approx(0.02)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx(0.5)
    assert stats.holm(pd.Series([0.4, 0.9])).max() <= 1


def test_relative_risk_reference_is_one():
    shares = pd.DataFrame({'pct': [10.0, 20.0, 5.0]}, index=['a', 'b', 'c'])
    rr = stats.relative_risk(shares, 'a')
    assert rr['a'] == 1.0
    assert rr['b'] == pytest.approx(2.0)
    assert rr['c'] == pytest.approx(0.5)


def test_categorise_groups_codes_and_orders_reference_first():
    params = {'variables': {
        'estudios': {'column': 'E', 'categories': {'1': 'Bajo', '2': 'Bajo', '3': 'Alto'}, 'reference': 'Alto'},
        'edad': {'column': 'AGE', 'cuts': [24, 34], 'categories': ['18-24', '25-34', '35 o más'],
                 'reference': '25-34'},
    }}
    frame = pd.DataFrame({'E': [1.0, 2.0, 3.0, 9.0, np.nan], 'AGE': [18, 24, 25, 34, 80]})
    out = stats.categorise(frame, params)
    assert out['estudios'].tolist()[:3] == ['Bajo', 'Bajo', 'Alto']
    assert out['estudios'].isna().tolist() == [False, False, False, True, True]
    assert list(out['estudios'].cat.categories) == ['Alto', 'Bajo']
    assert out['edad'].tolist() == ['18-24', '18-24', '25-34', '25-34', '35 o más']
    assert list(out['edad'].cat.categories) == ['25-34', '18-24', '35 o más']


def _params():
    return {
        'alpha': 0.05,
        'votes': ['A', 'Left'],
        'variables': {
            'x': {'column': 'X', 'categories': {'1': 'v', '2': 'u'}, 'reference': 'v'},
            'z': {'column': 'Z', 'categories': {'1': 'a', '2': 'b'}, 'reference': 'a'},
        },
    }


def _respondents(n=6000, seed=11):
    rng = np.random.default_rng(seed)
    z = rng.integers(1, 3, n)
    x = np.where(rng.random(n) < np.where(z == 2, 0.8, 0.2), 2, 1)
    label = np.where(rng.random(n) < np.where(z == 2, 0.6, 0.15), 'A', 'OTHER')
    frame = pd.DataFrame({'X': x, 'Z': z, 'CCAA': rng.integers(1, 4, n), 'ESCIDEOL': rng.integers(1, 11, n)})
    return frame, pd.Series(label), pd.Series(rng.uniform(0.5, 1.5, n))


def test_profile_marks_confounded_row_as_fading():
    frame, votes, weights = _respondents()
    rows, counts = stats.profile(frame, votes, weights, _params(), {'Left': ['A']})
    x_u = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'x' and r['category'] == 'u'][0]
    assert x_u['fades'] is True
    assert x_u['alone']['odds_ratio'] > 1.5
    assert x_u['adjusted']['p'] >= 0.05
    assert x_u['alone']['p_holm'] >= x_u['alone']['p']
    assert x_u['test']['p'] < 0.001
    z_b = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'z' and r['category'] == 'b'][0]
    assert z_b['fades'] is False
    assert z_b['relative_risk'] > 2
    ref = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'x' and r['reference']][0]
    assert ref['relative_risk'] == 1.0 and ref['alone'] is None and ref['fades'] is False
    assert not any(r['variable'] == 'CCAA' for r in rows)
    # one row per vote x variable x category; a bloc is the union of its parties
    assert len(rows) == 2 * 4
    left = [r for r in rows if r['vote'] == 'Left' and r['variable'] == 'z' and r['category'] == 'b'][0]
    a = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'z' and r['category'] == 'b'][0]
    assert left['pct'] == pytest.approx(a['pct'])
    assert {c['vote'] for c in counts} == {'A', 'Left'}
    assert counts[0]['n'] == len(frame) and counts[0]['n_adjusted'] == len(frame)


def test_profile_leaves_out_missing_answers():
    frame, votes, weights = _respondents(n=3000)
    frame.loc[:99, 'X'] = np.nan
    rows, counts = stats.profile(frame, votes, weights, _params(), {'Left': ['A']})
    assert counts[0]['n_adjusted'] == 2900
    x_rows = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'x']
    assert sum(r['n'] for r in x_rows) == 2900
    z_rows = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'z']
    assert sum(r['n'] for r in z_rows) == 3000


def test_profile_category_without_positives_has_none_ratio():
    frame, votes, weights = _respondents(n=3000)
    frame.loc[:59, 'X'] = 3
    votes = votes.copy()
    votes[:60] = 'OTHER'
    params = _params()
    params['variables']['x']['categories']['3'] = 'w'
    rows, counts = stats.profile(frame, votes, weights, params, {'Left': ['A']})
    assert counts[0]['n_adjusted'] == 2940
    row = [r for r in rows if r['vote'] == 'A' and r['variable'] == 'x' and r['category'] == 'w'][0]
    assert row['pct'] == 0
    assert row['alone']['odds_ratio'] is None and row['alone']['p'] is None


def test_ideology_percent_of_vote_by_position():
    frame = pd.DataFrame({'ESCIDEOL': [1, 1, 1, 2, 2, 98, np.nan]})
    votes = pd.Series(['A', 'A', 'B', 'B', 'B', 'A', 'A'])
    weights = pd.Series([1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    rows = stats.ideology(frame, votes, weights)
    by = {(r['position'], r['vote']): r['pct'] for r in rows}
    assert by[(1, 'A')] == pytest.approx(50.0)
    assert by[(1, 'B')] == pytest.approx(50.0)
    assert by[(2, 'B')] == pytest.approx(100.0)
    assert (98, 'A') not in by
